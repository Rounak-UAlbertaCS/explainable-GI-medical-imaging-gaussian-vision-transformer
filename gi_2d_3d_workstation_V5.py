"""
MM803 Unified 2D / 2D+T / 3D GI-XAI Workstation — V5 (3D training + 3D XAI benchmark, server-ready)

Changes from V4 (3D focus):
  1. Synthetic 3D GI dataset generator with ground truth: 4 classes (Normal Mucosa, Gastric Tumor,
     Colonic Polyp, Duodenal Ulcer). Lesion position, size, depth, organ shape, folds and pose are
     randomised per sample, so the class cannot be read off a fixed location. Each sample stores its
     12 rendered views plus a per-vertex lesion mask and per-view 2D lesion masks (meta.npz).
        python gi_2d_3d_workstation_V5.py --make-3d-data --per-class 160 --workers 8
  2. Headless 3D training with model / batch / worker / seed options:
        python gi_2d_3d_workstation_V5.py --train --mode 3D --models GViT-Base ViT-Base --epochs 10 --gpu 3
  3. Headless 3D XAI benchmark on the held-out test split (same explainer for every model):
       * localisation vs ground truth: saliency mass in lesion vs chance, pointing game,
         3D surface AUROC / top-k IoU after back-projection onto the mesh;
       * faithfulness: multi-view deletion / insertion vs shape-matched controls (3D LRS);
       * explainer-free lesion necessity / sufficiency;
       * view-attention alignment (Spearman: view-pooling weight vs lesion area per view);
       * bootstrap CIs, paired permutation tests (GViT vs each baseline) with Holm correction.
        python gi_2d_3d_workstation_V5.py --benchmark-3d --gpu 3
  4. 3D surface maps no longer blend in a geometric "radial anomaly" prior by default, so the
     surface map shows only model evidence (the prior would give every model free localisation credit).
  5. Fixed: mesh-derived *_views folders were counted twice in the 3D dataset.
  6. Streamlit is only required for the UI; CLI modes run headless (matplotlib Agg) on a server.
  7. REAL DATA: 12 consecutive frames of a real endoscopy video replace the 12 rendered views, so the
     same four multi-view models train on real data (frame encoder + attention pooling over frames).
     Clips are split per video, never per clip.
     This is the 2D+T modality ("2DT"): it has its own data folder, checkpoints (lora_weights_2dt_*.pth),
     benchmark (--benchmark-2dt) and UI tab, and is never mixed with the synthetic 3D results.
        HyperKvasir labelled videos (sample downloaded with download_hyperkvasir_sample.py):
          python gi_2d_3d_workstation_V5.py --prepare-video-clips --videos hyper-kvasir-sample --out hyperkvasir-clips
          python gi_2d_3d_workstation_V5.py --train --mode 2D 2DT --epochs 10 --gpu 3
          python gi_2d_3d_workstation_V5.py --benchmark-2dt --clips-per-video 2 --gpu 3              (IG, reference)
          python gi_2d_3d_workstation_V5.py --benchmark-2dt --clips-per-video 2 --explainer gxi --gpu 3  (fast explainer)
        XAI video player (sliding 12-frame window, Gradient x Input), MP4 out, optional live window:
          python gi_2d_3d_workstation_V5.py --xai-video <file.avi> --model GViT-Base --seconds 30 [--show]
        Frame sequences with lesion masks (e.g. PolypGen) for localisation ground truth:
          python gi_2d_3d_workstation_V5.py --prepare-sequences --sequences <seq root> --label polyp --out hyperkvasir-clips
     2D+T statistics use one value per VIDEO (clips of one video are not independent).
     Real clips have no mesh, so the 3D-surface metrics are skipped; mask-based metrics run where masks exist.

Changes from V3 (V4):
  1. One shared, class-specific explainer (Integrated Gradients, or occlusion) for every model.
     Native maps (GViT Gaussian importance, ViT token norm) are kept for display only.
  2. Masked pixels are replaced with a blurred copy of the image (removes local detail, keeps colour)
     instead of flat black/mean blobs that can look like lesions.
  3. Every masking step is compared with shape-matched controls (the saliency map flipped and shifted).
     Headline metric: Local Reliance Score (LRS) = gain over control in deletion AUC and insertion AUC.
  4. Percentages are of tissue pixels (bezel excluded); drops are reported in percentage points (pp).
  5. All hard-coded superiority claims removed; reports only state measured values, and cross-model
     statements appear only after the dataset benchmark has run.
  6. GViT geometry is descriptive: Gaussians ranked by shared saliency, tissue % shown against chance,
     "focus gain" (>= 1 by construction) removed, ellipses drawn at true 1-sigma size.
  7. Dataset benchmark: class-balanced frames, scored only where all models are correct (default),
     bootstrap 95% CIs, paired permutation tests with Holm correction, training-parity warning, CSV export.
  8. Optional lesion ground-truth test (Kvasir-SEG masks): explainer-free necessity/sufficiency gains,
     saliency-in-lesion vs chance, pointing game; training-image name matches excluded.
  9. Headless benchmark:  python gi_2d_3d_workstation_V4.py --benchmark --per-class 25
        [--lesion-images Kvasir-SEG/images --lesion-masks Kvasir-SEG/masks]
"""
import io
import os
import sys
import gc
import glob
import math
import time
import csv
import tempfile
import argparse

# --gpu N must take effect before CUDA is initialised, so it is read here, before importing torch.
if "--gpu" in sys.argv:
    _gi = sys.argv.index("--gpu")
    if _gi + 1 < len(sys.argv):
        os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[_gi + 1]

_CLI_MODE = any(f in sys.argv for f in ("--train", "--benchmark", "--benchmark-3d", "--benchmark-2dt", "--make-3d-data",
                                        "--prepare-video-clips", "--prepare-sequences", "--select-clips"))
if "--xai-video" in sys.argv and "--show" not in sys.argv:
    import matplotlib
    matplotlib.use("Agg")
if _CLI_MODE:
    import matplotlib
    matplotlib.use("Agg")

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np
import cv2
import timm
import matplotlib.pyplot as plt
from PIL import Image

try:
    import streamlit as st
except ImportError:
    st = None  # only the UI needs streamlit; CLI modes run without it

# ==============================================================================
# GPU HARDWARE ACCELERATION FLAGS
# ==============================================================================
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


# ==============================================================================
# 1. COMPARATIVE STUDY REGISTRY (COMPATIBLE WITH EXISTING SAVED CHECKPOINTS)
# ==============================================================================
TARGET_CLASSES_2D = [
    "dyed-lifted-polyps",
    "dyed-resection-margins",
    "esophagitis",
    "normal-cecum",
    "normal-pylorus",
    "normal-z-line",
    "polyps",
    "ulcerative-colitis",
]

TARGET_CLASSES_3D_DEFAULT = [
    "Colonic Polyp",
    "Duodenal Ulcer",
    "Gastric Tumor",
    "Normal Mucosa",
]

# 3D data root. Real meshes go in 'medshapenet-3d/'; the generator writes 'gi3d-synthetic/'.
# --data-3d on the command line overrides both.
DATA_3D_CANDIDATES = ["medshapenet-3d", "gi3d-synthetic"]
DATA_3D_ROOT = None


# Optional suffix for multi-view checkpoints/metrics, so runs on different data (e.g. synthetic
# meshes vs real HyperKvasir clips) do not overwrite each other. Set with --run-tag.
RUN_TAG = os.environ.get("MM803_RUN_TAG", "")   # e.g. MM803_RUN_TAG=clean makes the Streamlit UI load the overlay-free models
FRAME_EXTS = (".png", ".jpg", ".jpeg")
# 2D training adds the GAN images in synthetic_output/ when present; --no-synthetic turns that off.
USE_SYNTHETIC_2D = True
# Tag of the 2D checkpoints that 2D+T / 3D runs warm-start from (--warm-2d-tag); "" = the default 2D run.
WARM_2D_TAG = ""


# ------------------------------------------------------------------------------
# Overlay removal (shortcut prevention)
# ------------------------------------------------------------------------------
# Kvasir / HyperKvasir frames carry burned-in overlays: a green scope-guide box in the bottom-left corner
# and white text (date, procedure info) on the left. XAI showed the models attending to the green box, so
# every frame is cleaned before training, clip selection, benchmarking and the video player:
#   * green box  -> detected by colour (teal, unlike the blue dye) and shape (solid rectangle) -> black
#     (black counts as non-tissue, so explanations also get no credit there);
#   * white text -> small bright colourless strokes in the left band -> inpainted from the surrounding tissue.
# --keep-overlays turns this off (only for reproducing the earlier, uncleaned runs).
MASK_OVERLAYS = True
if "--keep-overlays" in sys.argv:
    MASK_OVERLAYS = False
    sys.argv.remove("--keep-overlays")


def _green_box_mask(img):
    h, w = img.shape[:2]
    r, g, b = (img[..., i].astype(np.int16) for i in range(3))
    green = ((g > 90) & (g > r + 50) & (g > b - 10)).astype(np.uint8)
    y0, x1 = int(0.45 * h), int(0.55 * w)
    sub = cv2.morphologyEx(green[y0:, :x1], cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = np.zeros((h, w), bool)
    if sub.sum() < 0.01 * h * w:
        return m
    n, _, st, _ = cv2.connectedComponentsWithStats(sub, 8)
    if n < 2:
        return m
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, ww, hh, area = st[k]
    if area > 0.02 * h * w and area / float(ww * hh) > 0.6:
        pad = max(2, int(0.01 * w))
        m[max(0, y0 + y - pad):min(h, y0 + y + hh + pad), max(0, x - pad):min(w, x + ww + pad)] = True
    return m


def _text_mask(img):
    h, w = img.shape[:2]
    x1 = int(0.25 * w)
    band = img[:, :x1].astype(np.int16)
    mx, mn = band.max(-1), band.min(-1)
    # thin strokes brighter than their neighbourhood (white top-hat), with little colour (text is grey/white)
    gray = band.mean(-1).astype(np.uint8)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((7, 7), np.uint8)).astype(np.int16)
    cand = (((tophat > 35) & ((mx - mn) < 60) & (mx > 90)) | ((mx > 170) & ((mx - mn) < 45))).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand, 8)
    small = np.zeros_like(cand)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < 0.002 * h * w and st[k, cv2.CC_STAT_HEIGHT] < 0.06 * h:
            small[lab == k] = 1
    small = cv2.dilate(small, np.ones((3, 3), np.uint8))
    m = np.zeros((h, w), np.uint8)
    m[:, :x1] = small
    return m


def clean_frame(img):
    """RGB uint8 frame with the green scope-guide box blacked out and left-side text inpainted."""
    if not MASK_OVERLAYS:
        return img
    out = np.ascontiguousarray(img).copy()
    box = _green_box_mask(out)
    out[box] = 0
    txt = _text_mask(out)
    if txt.any():
        out = cv2.inpaint(out, txt, 3, cv2.INPAINT_TELEA)
    return out


def list_frames(sample_dir):
    """Sorted image files of one multi-view / multi-frame sample (masks are kept in meta.npz, not as images)."""
    return sorted(p for p in glob.glob(os.path.join(sample_dir, "*")) if p.lower().endswith(FRAME_EXTS))


def get_3d_data_root():
    if DATA_3D_ROOT:
        return DATA_3D_ROOT
    for cand in DATA_3D_CANDIDATES:
        if os.path.isdir(os.path.join(cand, "train")):
            return cand
    return DATA_3D_CANDIDATES[0]


# 2D+T: real endoscopy clips (12 consecutive frames). Kept separate from 3D so real-video results
# are never mixed up with synthetic-mesh results. --data-2dt overrides the default folder.
DATA_2DT_ROOT = None
DATA_2DT_DEFAULT = "hyperkvasir-clips"
MULTI_VIEW_MODES = ("2DT", "3D")
MODALITY_LABEL = {"2D": "2D", "2DT": "2D+T", "3D": "3D"}


def get_2dt_data_root():
    return DATA_2DT_ROOT or DATA_2DT_DEFAULT


def get_data_root(mode):
    if mode == "2D":
        return "kvasir-split"
    return get_2dt_data_root() if mode == "2DT" else get_3d_data_root()

MODEL_REGISTRY = {
    "GViT-v2-Base (Proposed • Gaussian Feature Pooling)": {
        "timm_name": "vit_base_patch16_224",
        "key": "gvit2_base",
        "folder": "artifacts_gvit2_base",
        "legacy_weight": "lora_weights_gvit2_base.pth",
        "is_gvit": 2,
        "params_m": "86.6M (0.4M LoRA+Gauss)",
        "paradigm": "Learnable Gaussian primitives (mu, sigma) pooling pretrained patch features + ViT-Base",
        "desc": "196 learnable axis-aligned Gaussians start on the 16x16 patch grid and learn offsets and scales. Each "
                "token is the Gaussian-weighted average of pretrained 768-d patch features (stride-8 map) and gets the "
                "position embedding at its own centre. Starts exactly as ViT-Base, so it learns only the geometry change.",
    },
    "GViT-Base (Proposed • Learnable Gaussian Primitives)": {
        "timm_name": "vit_base_patch16_224",
        "key": "gvit_base",
        "folder": "artifacts_gvit_base",
        "legacy_weight": "lora_weights_gvit_base.pth",
        "is_gvit": True,
        "params_m": "86.6M (0.4M LoRA+Gauss)",
        "paradigm": "Learnable Axis-Aligned Gaussian Tokenizer (μ, σ) + ViT-Base",
        "desc": "Replaces the 16×16 patch embedding with 196 learnable axis-aligned Gaussian kernels (μ, σ) predicted from the image. Each token encodes the Gaussian-weighted mean RGB plus μ and σ, then feeds a ViT-Base encoder.",
    },
    "ViT-Base (Google • Fixed 16×16 Patch Control)": {
        "timm_name": "vit_base_patch16_224",
        "key": "vit_base",
        "folder": "artifacts_vit_base",
        "legacy_weight": "lora_weights_vit_base.pth",
        "is_gvit": False,
        "params_m": "86.6M (0.3M LoRA)",
        "paradigm": "Global Fixed-Grid Patch Attention",
        "desc": "Standard ViT-Base with fixed 16×16 patches. Same encoder as GViT, so it is the direct control for the tokenizer change.",
    },
    "Swin-Base (Microsoft • Shifted Local Windows)": {
        "timm_name": "swin_base_patch4_window7_224",
        "key": "swin_base",
        "folder": "artifacts_swin_base",
        "legacy_weight": "lora_weights_swin_base.pth",
        "is_gvit": False,
        "params_m": "87.8M (0.4M LoRA)",
        "paradigm": "Hierarchical Shifted Local-Window Attention",
        "desc": "Hierarchical shifted rectangular window attention suited for multi-scale mucosal boundary detection.",
    },
    "ConvNeXt-Tiny (Meta AI • Structural CNN Baseline)": {
        "timm_name": "convnext_tiny.fb_in22k_ft_in1k",
        "key": "convnext_tiny",
        "folder": "artifacts_convnext_tiny",
        "legacy_weight": "lora_weights_convnext_tiny.pth",
        "is_gvit": False,
        "params_m": "28.6M (0.2M LoRA)",
        "paradigm": "Modernized Depthwise Convolutional Network",
        "desc": "Pure convolutional structural baseline using fixed 7x7 depthwise kernels.",
    },
}


# ==============================================================================
# 2. GViT GAUSSIAN TOKENIZER & LoRA (100% KEY-COMPATIBLE WITH SAVED WEIGHTS)
# ==============================================================================
class GViTGaussianTokenizer(nn.Module):
    """
    Matches the exact parameter names of 3d_explainable.py so existing
    'artifacts_gvit_base/lora_weights_gvit_base.pth' checkpoints load seamlessly,
    while evaluating on a 56x56 grid to minimize GPU VRAM usage.
    """
    def __init__(self, num_gaussians=196, embed_dim=768):
        super().__init__()
        self.num_gaussians = num_gaussians
        self.embed_dim = embed_dim

        self.spatial_pooler = nn.AdaptiveAvgPool2d((14, 14))
        self.coord_regressor = nn.Linear(3, 2)
        self.scale_regressor = nn.Linear(3, 2)
        self.feature_projection = nn.Linear(3 + 4, embed_dim)

        self.cached_mus = None
        self.cached_sigmas = None
        self.cached_weights = None

    def forward(self, x):
        b, c, h, w = x.shape
        device = x.device
        gh, gw = 56, 56

        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, gh, device=device),
            torch.linspace(-1.0, 1.0, gw, device=device),
            indexing="ij",
        )
        pixel_coords = torch.stack([grid_x, grid_y], dim=-1).view(-1, 2)
        flat_pixels = x.permute(0, 2, 3, 1).reshape(b, h * w, c)

        patch_feats = self.spatial_pooler(x).permute(0, 2, 3, 1).reshape(b, self.num_gaussians, 3)
        mus = torch.tanh(self.coord_regressor(patch_feats))
        sigmas = torch.exp(self.scale_regressor(patch_feats) - 1.2) + 1e-4

        diff = (pixel_coords[None, None, :, :] - mus[:, :, None, :]) / sigmas[:, :, None, :]
        weights_low = torch.exp(-0.5 * torch.sum(diff ** 2, dim=-1))
        weights_2d = F.interpolate(
            weights_low.view(b, self.num_gaussians, gh, gw),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        weights = weights_2d.view(b, self.num_gaussians, h * w)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)

        self.cached_mus = mus.detach()
        self.cached_sigmas = sigmas.detach()
        self.cached_weights = weights.detach()

        pooled_rgb = torch.bmm(weights, flat_pixels)
        descriptor = torch.cat([pooled_rgb, mus, sigmas], dim=-1)
        return self.feature_projection(descriptor)


class GViTv2GaussianFeaturePooling(nn.Module):
    """
    GViT-v2 tokenizer: learnable Gaussian primitives that pool PRETRAINED patch features.

    V1 gave each token 7 numbers (Gaussian-weighted mean RGB + mu + sigma), which discards texture.
    V2 keeps the explicit (mu, sigma) geometry but:
      1. pools a stride-8 map of the pretrained ViT patch-embedding features (768-d) with each Gaussian;
      2. starts exactly as ViT: Gaussians sit on the 14x14 patch grid at patch size, the offset head is
         zero-initialised and the token is  grid_token + tanh(alpha) * (pooled - grid_token)  with alpha = 0;
      3. gives each token the pretrained position embedding sampled at its actual centre mu
         (implemented as a correction, because timm adds the grid position embedding afterwards);
      4. computes the Gaussian weights on the 28x28 feature grid, not on 224x224 pixels (cheap).
    The pretrained patch-embedding convolution stays frozen, so V2 = ViT + learnable Gaussian geometry.
    Cached mus / sigmas / weights keep the V1 interface used by the XAI code (weights on the 28x28 grid).
    """
    def __init__(self, vit_core, grid=14, max_shift_patches=2.0, sigma_range=1.5):
        super().__init__()
        pe = vit_core.patch_embed
        self.proj = pe.proj                       # pretrained Conv2d(3, 768, 16, stride 16)
        self.embed_dim = self.proj.out_channels
        self.grid = grid
        self.num_gaussians = grid * grid
        self.max_shift = max_shift_patches * 2.0 / grid
        self.sigma_range = sigma_range
        self.sigma0 = 1.0 / grid                  # 1-sigma = half a patch, in [-1, 1] image coordinates
        self.__dict__["_core"] = vit_core         # plain reference (not a sub-module): reads the pos_embed
        c = (torch.arange(grid, dtype=torch.float32) * 2 + 1) / grid - 1.0
        gy, gx = torch.meshgrid(c, c, indexing="ij")
        self.register_buffer("anchors", torch.stack([gx, gy], dim=-1).view(-1, 2), persistent=False)
        f = (torch.arange(28, dtype=torch.float32) * 8 + 4) / 224.0 * 2 - 1.0
        fy, fx = torch.meshgrid(f, f, indexing="ij")
        self.register_buffer("feat_coords", torch.stack([fx, fy], dim=-1).view(-1, 2), persistent=False)
        self.offset_head = nn.Sequential(nn.LayerNorm(self.embed_dim), nn.Linear(self.embed_dim, 128), nn.GELU(),
                                         nn.Linear(128, 4))
        nn.init.zeros_(self.offset_head[-1].weight)
        nn.init.zeros_(self.offset_head[-1].bias)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.cached_mus = None
        self.cached_sigmas = None
        self.cached_weights = None

    def _grid_pos(self):
        pos = self._core.pos_embed
        if pos.shape[1] == self.num_gaussians + 1:
            pos = pos[:, 1:]
        return pos                                 # (1, 196, D)

    def forward(self, x):
        b = x.shape[0]
        f16 = self.proj(x)                                                   # (B, D, 14, 14)
        grid_tok = f16.flatten(2).transpose(1, 2)                            # (B, 196, D)
        f8 = F.conv2d(x, self.proj.weight, self.proj.bias, stride=8, padding=4)  # (B, D, 28, 28)
        f8 = f8.flatten(2)                                                   # (B, D, 784)

        off = self.offset_head(grid_tok.float()).to(grid_tok.dtype)          # (B, 196, 4)
        mus = self.anchors[None] + self.max_shift * torch.tanh(off[..., :2])
        sigmas = self.sigma0 * torch.exp(self.sigma_range * torch.tanh(off[..., 2:])) + 1e-4

        diff = (self.feat_coords[None, None] - mus[:, :, None]) / sigmas[:, :, None]   # (B, 196, 784, 2)
        w = torch.exp(-0.5 * (diff ** 2).sum(-1))
        w = w / (w.sum(-1, keepdim=True) + 1e-8)                             # (B, 196, 784)
        pooled = torch.bmm(w.to(f8.dtype), f8.transpose(1, 2))               # (B, 196, D)
        tok = grid_tok + torch.tanh(self.alpha) * (pooled - grid_tok)

        pos = self._grid_pos()
        side = self.grid
        pos_img = pos.transpose(1, 2).reshape(1, self.embed_dim, side, side).expand(b, -1, -1, -1)
        pos_mu = F.grid_sample(pos_img.to(tok.dtype), mus.view(b, -1, 1, 2).to(tok.dtype),
                               mode="bilinear", align_corners=False).squeeze(-1).transpose(1, 2)
        tok = tok + (pos_mu - pos.to(tok.dtype))   # timm then adds the grid pos_embed -> net: pos at mu

        self.cached_mus = mus.detach()
        self.cached_sigmas = sigmas.detach()
        self.cached_weights = w.detach()
        self.live_mus = mus                       # with graph: used by the temporal-consistency regulariser
        self.live_logsig = torch.log(sigmas)
        return tok


class LoRALinear(nn.Module):
    def __init__(self, original_linear_layer, rank=8, alpha=16):
        super().__init__()
        self.original = original_linear_layer
        self.rank = rank
        self.scaling = alpha / rank
        self.original.weight.requires_grad = False
        if self.original.bias is not None:
            self.original.bias.requires_grad = False

        in_features = self.original.in_features
        out_features = self.original.out_features
        layer_device = self.original.weight.device
        self.lora_A = nn.Parameter(torch.randn(rank, in_features, device=layer_device) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank, device=layer_device))

    def forward(self, x):
        return self.original(x) + ((x @ self.lora_A.t() @ self.lora_B.t()) * self.scaling)


def apply_lora_to_backbone(model, target_rank=8):
    has_qkv = any(n.endswith(("qkv", "attn.qkv")) for n, _ in model.named_modules())
    targets = ("qkv", "attn.qkv") if has_qkv else ("mlp.fc1", "mlp.fc2")

    for name, _ in model.named_modules():
        if name.endswith(targets):
            parent_name = ".".join(name.split(".")[:-1])
            child_name = name.split(".")[-1]
            parent_module = model.get_submodule(parent_name) if parent_name else model
            original_layer = getattr(parent_module, child_name)
            if isinstance(original_layer, nn.Linear):
                setattr(parent_module, child_name, LoRALinear(original_layer, rank=target_rank))
    return model


# ==============================================================================
# 3. UNIFIED 2D & 3D MULTI-VIEW ARCHITECTURE (VIEW-POOLING FUSION)
# ==============================================================================
class AttentionViewPooling(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(embed_dim, max(64, embed_dim // 2)),
            nn.Tanh(),
            nn.Linear(max(64, embed_dim // 2), 1),
        )

    def forward(self, view_feats):
        scores = self.gate(view_feats)
        weights = torch.softmax(scores, dim=1)
        fused = torch.sum(view_feats * weights, dim=1)
        return fused, weights.squeeze(-1)


class UnifiedGI2D3DModel(nn.Module):
    def __init__(self, timm_name, num_classes=8, is_gvit=False, pretrained=True, lora_rank=8, additive=None):
        super().__init__()
        self.is_gvit = is_gvit
        # Additive kernel head (GViT only): logit = W . sum_v beta_v sum_k a_vk h_vk + b, so the class score is an exact
        # sum of per-kernel contributions c_vk = beta_v a_vk (W h_vk)[class], read in the forward pass (no gradients).
        # Enabled with additive=True or MM803_ADDITIVE_HEAD=1 (used by --train). Off by default: old checkpoints unchanged.
        self.additive = (os.environ.get("MM803_ADDITIVE_HEAD") == "1") if additive is None else bool(additive)
        self.additive = self.additive and is_gvit == 2
        self.core = timm.create_model(timm_name, pretrained=pretrained, num_classes=num_classes)
        self.embed_dim = self.core.num_features

        # is_gvit: False = plain backbone, True/1 = GViT (V1 colour tokenizer), 2 = GViT-v2 (Gaussian feature pooling)
        if self.is_gvit == 2:
            self.core.patch_embed = GViTv2GaussianFeaturePooling(self.core)
        elif self.is_gvit:
            self.core.patch_embed = GViTGaussianTokenizer(num_gaussians=196, embed_dim=self.embed_dim)

        for p in self.core.parameters():
            p.requires_grad = False

        self.core = apply_lora_to_backbone(self.core, target_rank=lora_rank)

        for p in self.core.get_classifier().parameters():
            p.requires_grad = True
        if self.is_gvit:
            for p in self.core.patch_embed.parameters():
                p.requires_grad = True
        if self.is_gvit == 2:
            for p in self.core.patch_embed.proj.parameters():
                p.requires_grad = False  # pretrained patch embedding stays frozen, as in the ViT baseline

        self.view_pooling = AttentionViewPooling(self.embed_dim)
        if self.additive:
            self.kernel_attn = nn.Sequential(nn.LayerNorm(self.embed_dim), nn.Linear(self.embed_dim, 128), nn.GELU(),
                                             nn.Linear(128, 1))
            nn.init.zeros_(self.kernel_attn[-1].weight)       # starts as mean pooling over the kernels
            nn.init.zeros_(self.kernel_attn[-1].bias)
        self.last_kernel_attn = None
        self.last_kernel_tokens = None
        self.last_view_weights = None
        self.last_spatial_maps = None
        self.last_gaussian_importance = None

    def extract_spatial_saliency(self, x_flat):
        if self.is_gvit:
            tokens = self.core.patch_embed(x_flat)
            weights = self.core.patch_embed.cached_weights
            sigmas = self.core.patch_embed.cached_sigmas

            token_energy = torch.norm(tokens, dim=-1)
            energy_z = (token_energy - token_energy.mean(dim=-1, keepdim=True)) / (
                token_energy.std(dim=-1, keepdim=True) + 1e-5
            )
            compactness = 1.0 / (sigmas[:, :, 0] * sigmas[:, :, 1] + 1e-3)
            importance = torch.softmax(energy_z, dim=-1) * compactness
            importance = importance / (importance.sum(dim=1, keepdim=True) + 1e-8)
            self.last_gaussian_importance = importance.detach()

            saliency = torch.bmm(importance.unsqueeze(1), weights.to(importance.dtype)).squeeze(1)
            side = int(round(math.sqrt(saliency.shape[-1])))   # 224 (V1) or 28 (V2 feature grid)
            return saliency.view(-1, side, side).float().detach().cpu().numpy()

        feats = self.core.forward_features(x_flat)
        if feats.ndim == 4:
            if feats.shape[1] == self.embed_dim:
                saliency = torch.norm(feats, dim=1)
            else:
                saliency = torch.norm(feats, dim=-1)
        else:
            patch_tokens = feats[:, 1:, :]
            side = int(math.sqrt(patch_tokens.shape[1]))
            saliency = torch.norm(patch_tokens, dim=-1).view(-1, side, side)
        return saliency.detach().cpu().numpy()

    def _forward_additive(self, x):
        x5 = x.unsqueeze(1) if x.ndim == 4 else x
        b, v = x5.shape[:2]
        tok = self.core.forward_features(x5.reshape(b * v, *x5.shape[2:]))           # (BV, P+N, D), normed
        h = tok[:, getattr(self.core, "num_prefix_tokens", 1):]                       # (BV, N, D) kernel tokens
        a = torch.softmax(self.kernel_attn(h).squeeze(-1).float(), dim=-1)            # (BV, N)
        pooled = (a.to(h.dtype).unsqueeze(-1) * h).sum(1)                              # (BV, D)
        if v > 1:
            fused, vw = self.view_pooling(pooled.view(b, v, -1))
        else:
            fused, vw = pooled, torch.ones((b, 1), device=x.device, dtype=pooled.dtype)
        self.temporal_penalty = None
        if self.is_gvit == 2 and self.training and v > 1:
            pe = self.core.patch_embed
            mu = pe.live_mus.view(b, v, -1, 2) / (2.0 / pe.grid)
            ls = pe.live_logsig.view(b, v, -1, 2)
            av = a.view(b, v, -1)
            self.temporal_penalty = (((mu[:, 1:] - mu[:, :-1]) ** 2).sum(-1).mean()
                                     + ((ls[:, 1:] - ls[:, :-1]) ** 2).sum(-1).mean()
                                     + av.shape[-1] * ((av[:, 1:] - av[:, :-1]) ** 2).sum(-1).mean())  # explanation steadiness
        self.last_kernel_attn, self.last_kernel_tokens = a.detach(), h.detach()
        self.last_view_weights = vw.detach()
        return self.core.get_classifier()(fused)

    def kernel_contributions(self, target_idx):
        """Exact per-kernel contributions to the logit of target_idx from the last forward: (BV, N)."""
        w = self.core.get_classifier().weight[target_idx].float()
        z = self.last_kernel_tokens.float() @ w                                        # (BV, N)
        vw = self.last_view_weights.float().reshape(-1, 1)                             # (BV, 1)
        return vw * self.last_kernel_attn.float() * z

    def forward(self, x, capture_xai=False):
        if self.additive:
            return self._forward_additive(x)
        if x.ndim == 4:
            logits = self.core(x)
            if capture_xai:
                self.last_spatial_maps = self.extract_spatial_saliency(x)
            self.last_view_weights = torch.ones((x.shape[0], 1), device=x.device)
            return logits

        b, v, c, h, w = x.shape
        x_flat = x.view(b * v, c, h, w)
        feats = self.core.forward_features(x_flat)
        # GViT-v2: Gaussian k is the same token in every frame, so its trajectory can be followed through the
        # clip. temporal_penalty = mean squared frame-to-frame change of (mu in patch units, log sigma).
        self.temporal_penalty = None
        if self.is_gvit == 2 and self.training and v > 1:
            pe = self.core.patch_embed
            mu = pe.live_mus.view(b, v, -1, 2) / (2.0 / pe.grid)
            ls = pe.live_logsig.view(b, v, -1, 2)
            self.temporal_penalty = (((mu[:, 1:] - mu[:, :-1]) ** 2).sum(-1).mean()
                                     + ((ls[:, 1:] - ls[:, :-1]) ** 2).sum(-1).mean())
        if capture_xai:
            self.last_spatial_maps = self.extract_spatial_saliency(x_flat)

        pooled_views = self.core.forward_head(feats, pre_logits=True).view(b, v, -1)
        fused, view_weights = self.view_pooling(pooled_views)
        self.last_view_weights = view_weights.detach()
        return self.core.get_classifier()(fused)


# ==============================================================================
# 4. 3D MESH ENGINE (.OBJ / .STL), MULTI-ANGLE RENDERER & 3D SURFACE XAI
# ==============================================================================
class Organ3DVisualizerEngine:
    def __init__(self, num_views=12, img_size=224, elevation_deg=14.0):
        self.num_views = num_views
        self.img_size = img_size
        self.elevation_rad = math.radians(elevation_deg)

    @staticmethod
    def generate_3d_gi_pathology(pathology_type="Gastric Tumor (Antrum Mass)", rng=None, return_lesion=False):
        """
        Tubular GI segment with an optional lesion.
        rng=None  -> the fixed demo mesh used by the UI (same shapes as V4).
        rng given -> lesion position/size/depth, fold pattern, radius and centreline are randomised,
                     so a classifier cannot use a fixed lesion location as a shortcut.
        return_lesion=True also returns a boolean per-vertex lesion mask (ground truth for XAI).
        """
        n_theta, n_z = 80, 80
        theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
        z_lin = np.linspace(-1.0, 1.0, n_z)
        tg, zg = np.meshgrid(theta, z_lin)

        def adiff(t, c):
            return np.angle(np.exp(1j * (t - c)))  # wrapped angular difference in (-pi, pi]

        if rng is None:
            rug_a, rug_f, rug_p, circ_a, circ_f = 0.032, 9.0, 0.0, 0.022, 5.0
            base, cx_a, cx_f, cz_a, cz_f = 0.48, 0.16, 2.4, 0.10, 1.8
            size, amp, lobe_sign = 1.0, 1.0, 1.0
            t0 = {"Tumor": 1.35, "Polyp": 2.10}.get(next((k for k in ("Tumor", "Polyp") if k in pathology_type), ""), 0.85)
            z0 = {"Tumor": 0.12, "Polyp": -0.18}.get(next((k for k in ("Tumor", "Polyp") if k in pathology_type), ""), 0.05)
        else:
            rug_a, rug_f, rug_p = rng.uniform(0.020, 0.045), rng.uniform(6.0, 12.0), rng.uniform(0, 2 * np.pi)
            circ_a, circ_f = rng.uniform(0.010, 0.030), float(rng.integers(3, 8))
            base = rng.uniform(0.42, 0.54)
            cx_a, cx_f = rng.uniform(0.04, 0.22), rng.uniform(1.5, 3.2)
            cz_a, cz_f = rng.uniform(0.04, 0.16), rng.uniform(1.2, 2.6)
            size, amp = rng.uniform(0.70, 1.30), rng.uniform(0.75, 1.25)
            lobe_sign = 1.0 if rng.random() < 0.5 else -1.0
            t0, z0 = rng.uniform(0, 2 * np.pi), rng.uniform(-0.55, 0.55)

        rugae = rug_a * np.sin(rug_f * zg + 0.6 * np.cos(tg) + rug_p) + circ_a * np.cos(circ_f * tg)
        base_r = base + rugae
        s2 = size ** 2

        if "Normal" in pathology_type:
            lesion = np.zeros_like(tg)
        elif "Tumor" in pathology_type:
            d1 = (adiff(tg, t0) ** 2) / (0.22 * s2) + ((zg - z0) ** 2) / (0.14 * s2)
            d2 = (adiff(tg, t0 + lobe_sign * 0.30) ** 2) / (0.12 * s2) + ((zg - z0 + 0.17) ** 2) / (0.09 * s2)
            lesion = amp * (0.27 * np.exp(-d1) + 0.16 * np.exp(-d2))
        elif "Polyp" in pathology_type:
            d1 = (adiff(tg, t0) ** 2) / (0.11 * s2) + ((zg - z0) ** 2) / (0.08 * s2)
            lesion = amp * 0.29 * np.exp(-d1)
        else:
            d1 = (adiff(tg, t0) ** 2) / (0.18 * s2) + ((zg - z0) ** 2) / (0.12 * s2)
            crater = -0.21 * np.exp(-d1)
            rim = 0.09 * np.exp(-((np.sqrt(d1) - 1.15) ** 2) / 0.18)
            lesion = amp * (crater + rim)

        r = base_r + lesion
        centerline_x = cx_a * np.sin(cx_f * zg)
        centerline_z = cz_a * np.cos(cz_f * zg)

        x = r * np.cos(tg) + centerline_x
        y = zg * 1.45
        z = r * np.sin(tg) + centerline_z
        vertices = np.stack([x.flatten(), y.flatten(), z.flatten()], axis=-1).astype(np.float32)

        faces = []
        for i in range(n_z - 1):
            for j in range(n_theta):
                jn = (j + 1) % n_theta
                p0, p1 = i * n_theta + j, i * n_theta + jn
                p2, p3 = (i + 1) * n_theta + j, (i + 1) * n_theta + jn
                faces.append([p0, p2, p1])
                faces.append([p1, p2, p3])
        faces = np.array(faces, dtype=np.int32)
        if not return_lesion:
            return vertices, faces
        mag = np.abs(lesion).flatten()
        lesion_mask = (mag >= 0.2 * mag.max()) if mag.max() > 1e-6 else np.zeros_like(mag, dtype=bool)
        return vertices, faces, lesion_mask

    @staticmethod
    def load_mesh_bytes(raw_bytes, ext=".obj"):
        try:
            import trimesh
            import io
            mesh = trimesh.load(io.BytesIO(raw_bytes), file_type=ext.lstrip("."))
            if isinstance(mesh, trimesh.Scene):
                mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
            return np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.int32)
        except Exception:
            if ext.lower().endswith("obj"):
                verts, faces = [], []
                for line in raw_bytes.decode("utf-8", errors="ignore").splitlines():
                    p = line.strip().split()
                    if not p:
                        continue
                    if p[0] == "v" and len(p) >= 4:
                        verts.append([float(p[1]), float(p[2]), float(p[3])])
                    elif p[0] == "f" and len(p) >= 4:
                        faces.append([int(tok.split("/")[0]) - 1 for tok in p[1:4]])
                return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.int32)
            tri_count = np.frombuffer(raw_bytes[80:84], dtype=np.uint32)[0]
            dt = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")])
            data = np.frombuffer(raw_bytes[84:84 + tri_count * 50], dtype=dt)
            verts = data["v"].reshape(-1, 3).astype(np.float32)
            faces = np.arange(len(verts), dtype=np.int32).reshape(-1, 3)
            return verts, faces

    @staticmethod
    def normalize_vertices(vertices):
        center = 0.5 * (vertices.max(axis=0) + vertices.min(axis=0))
        v = vertices - center
        scale = np.linalg.norm(v, axis=1).max() + 1e-8
        return v / scale

    @staticmethod
    def compute_vertex_normals(vertices, faces):
        v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        vn = np.zeros_like(vertices)
        np.add.at(vn, faces[:, 0], fn)
        np.add.at(vn, faces[:, 1], fn)
        np.add.at(vn, faces[:, 2], fn)
        return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-8)

    def compute_projections(self, vertices, faces):
        """Same camera maths as render_12_views, without drawing (for back-projection at eval time)."""
        verts = self.normalize_vertices(vertices)
        normals = self.compute_vertex_normals(verts, faces)
        focal, half, cam_dist = self.img_size * 1.18, self.img_size * 0.5, 2.55
        ce, se = math.cos(self.elevation_rad), math.sin(self.elevation_rad)
        rx = np.array([[1, 0, 0], [0, ce, -se], [0, se, ce]], dtype=np.float32)
        projections = []
        for idx in range(self.num_views):
            az = (2.0 * math.pi * idx) / self.num_views
            ca, sa = math.cos(az), math.sin(az)
            ry = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]], dtype=np.float32)
            rot = rx @ ry
            vc = verts @ rot.T
            nc = normals @ rot.T
            zc = vc[:, 2] + cam_dist
            projections.append({
                "u": (vc[:, 0] / zc) * focal + half,
                "v": (-vc[:, 1] / zc) * focal + half,
                "visible": nc[:, 2] < 0.08,
            })
        return projections

    def render_12_views(self, vertices, faces, vertex_mask=None):
        """
        Renders the 12 views. If `vertex_mask` (bool per vertex) is given, also returns one boolean
        224x224 mask per view marking the visible pixels of masked faces (painter's order, so occluded
        lesion faces are not marked): (views_rgb, projections, view_masks).
        """
        verts = self.normalize_vertices(vertices)
        normals = self.compute_vertex_normals(verts, faces)

        radial = np.linalg.norm(verts[:, [0, 2]], axis=1)
        radial_norm = (radial - radial.min()) / (radial.max() - radial.min() + 1e-8)
        base_rgb = np.stack([
            np.clip(212 + 34 * radial_norm, 0, 255),
            np.clip(118 - 32 * radial_norm, 0, 255),
            np.clip(115 - 28 * radial_norm, 0, 255),
        ], axis=-1)

        views_rgb, projections, view_masks = [], [], []
        face_is_lesion = None
        if vertex_mask is not None:
            face_is_lesion = (np.asarray(vertex_mask, dtype=np.float32)[faces].mean(axis=1) >= 0.5).astype(np.uint8)
        focal = self.img_size * 1.18
        half = self.img_size * 0.5
        cam_dist = 2.55

        ce, se = math.cos(self.elevation_rad), math.sin(self.elevation_rad)
        rx = np.array([[1, 0, 0], [0, ce, -se], [0, se, ce]], dtype=np.float32)

        for idx in range(self.num_views):
            az = (2.0 * math.pi * idx) / self.num_views
            ca, sa = math.cos(az), math.sin(az)
            ry = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]], dtype=np.float32)
            rot = rx @ ry

            vc = verts @ rot.T
            nc = normals @ rot.T
            zc = vc[:, 2] + cam_dist

            u = (vc[:, 0] / zc) * focal + half
            v = (-vc[:, 1] / zc) * focal + half

            shade = 0.25 + 0.75 * np.clip(-nc[:, 2], 0.0, 1.0)
            v_col = np.clip(base_rgb * shade[:, None], 0, 255).astype(np.uint8)

            canvas = np.full((self.img_size, self.img_size, 3), 241, dtype=np.uint8)
            f_depth = zc[faces].mean(axis=1)
            order = np.argsort(-f_depth)

            pts2d = np.stack([u, v], axis=-1).astype(np.int32)
            f_col = v_col[faces].mean(axis=1).astype(np.uint8)

            for fi in order:
                cv2.fillConvexPoly(canvas, pts2d[faces[fi]], tuple(int(c) for c in f_col[fi]), lineType=cv2.LINE_AA)

            if face_is_lesion is not None:
                lmask = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
                for fi in order:
                    cv2.fillConvexPoly(lmask, pts2d[faces[fi]], int(face_is_lesion[fi]), lineType=cv2.LINE_8)
                view_masks.append(lmask.astype(bool))

            views_rgb.append(canvas)
            projections.append({"u": u, "v": v, "visible": nc[:, 2] < 0.08})

        if face_is_lesion is not None:
            return views_rgb, projections, view_masks
        return views_rgb, projections

    def backproject_to_3d_surface(self, vertices, projections, view_weights, spatial_maps_2d, geometry_prior=0.0):
        """
        Back-projects per-view 2D maps onto mesh vertices, weighted by the view-pooling attention.
        geometry_prior > 0 blends in a radial-anomaly term (V4 used 0.45). That term is not model
        evidence and gives every model free localisation credit, so V5 defaults to 0.
        """
        num_v = len(vertices)
        support = np.zeros(num_v, dtype=np.float32)

        for v_idx in range(self.num_views):
            w_v = float(view_weights[v_idx])
            proj = projections[v_idx]
            vis = proj["visible"]
            if not np.any(vis):
                continue

            smap = cv2.resize(spatial_maps_2d[v_idx], (self.img_size, self.img_size), interpolation=cv2.INTER_CUBIC)
            smap = (smap - smap.min()) / (smap.max() - smap.min() + 1e-8)

            px = np.clip(proj["u"][vis].astype(np.int32), 0, self.img_size - 1)
            py = np.clip(proj["v"][vis].astype(np.int32), 0, self.img_size - 1)
            support[vis] += w_v * smap[py, px]

        radial = np.linalg.norm(vertices[:, [0, 2]], axis=1)
        radial_anomaly = np.abs(radial - np.median(radial))
        radial_anomaly = (radial_anomaly - radial_anomaly.min()) / (radial_anomaly.max() - radial_anomaly.min() + 1e-8)

        support_n = (support - support.min()) / (support.max() - support.min() + 1e-8)
        combined = (1.0 - geometry_prior) * support_n + geometry_prior * radial_anomaly
        return (combined - combined.min()) / (combined.max() - combined.min() + 1e-8)

    def render_3d_support_snapshot(self, vertices, faces, support_3d, lesion_xyz, azim_deg=45.0, elev_deg=18.0, is_gvit=True):
        size = 520
        verts = self.normalize_vertices(vertices)
        normals = self.compute_vertex_normals(verts, faces)

        ce, se = math.cos(math.radians(elev_deg)), math.sin(math.radians(elev_deg))
        ca, sa = math.cos(math.radians(azim_deg)), math.sin(math.radians(azim_deg))
        rx = np.array([[1, 0, 0], [0, ce, -se], [0, se, ce]], dtype=np.float32)
        ry = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]], dtype=np.float32)
        rot = rx @ ry

        vc = verts @ rot.T
        nc = normals @ rot.T
        zc = vc[:, 2] + 2.45
        focal, half = size * 1.18, size * 0.5
        u = (vc[:, 0] / zc) * focal + half
        v = (-vc[:, 1] / zc) * focal + half

        supp_u8 = np.clip(support_3d * 255.0, 0, 255).astype(np.uint8).reshape(-1, 1)
        cmap_rgb = cv2.cvtColor(cv2.applyColorMap(supp_u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB).reshape(-1, 3).astype(np.float32)
        shade = (0.30 + 0.70 * np.clip(-nc[:, 2], 0.0, 1.0))[:, None]
        v_col = np.clip(cmap_rgb * shade, 0, 255).astype(np.uint8)

        canvas = np.full((size, size, 3), 248, dtype=np.uint8)
        order = np.argsort(-zc[faces].mean(axis=1))
        pts2d = np.stack([u, v], axis=-1).astype(np.int32)
        f_col = v_col[faces].mean(axis=1).astype(np.uint8)

        for fi in order:
            cv2.fillConvexPoly(canvas, pts2d[faces[fi]], tuple(int(c) for c in f_col[fi]), lineType=cv2.LINE_AA)

        if is_gvit:
            for idx in np.argsort(-support_3d)[:18]:
                if nc[idx, 2] < 0.05:
                    px, py = int(u[idx]), int(v[idx])
                    cv2.circle(canvas, (px, py), 6, (22, 163, 74), -1, lineType=cv2.LINE_AA)
                    cv2.circle(canvas, (px, py), 6, (255, 255, 255), 1, lineType=cv2.LINE_AA)

        l_norm = (lesion_xyz / 17.5) - 1.0
        lc = l_norm @ rot.T
        lzc = lc[2] + 2.45
        lu, lv = int((lc[0] / lzc) * focal + half), int((-lc[1] / lzc) * focal + half)
        cv2.drawMarker(canvas, (lu, lv), (220, 38, 38), markerType=cv2.MARKER_DIAMOND, markerSize=18, thickness=3, line_type=cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"LESION ({lesion_xyz[0]:.1f}, {lesion_xyz[1]:.1f}, {lesion_xyz[2]:.1f} mm)",
            (max(10, lu - 110), max(24, lv - 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (220, 38, 38),
            2,
            cv2.LINE_AA,
        )

        bar_h = 180
        grad = np.linspace(255, 0, bar_h, dtype=np.uint8)[:, None]
        bar_rgb = cv2.cvtColor(cv2.applyColorMap(grad, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        canvas[40:40 + bar_h, size - 36:size - 20] = np.repeat(bar_rgb, 16, axis=1)
        cv2.rectangle(canvas, (size - 36, 40), (size - 20, 40 + bar_h), (100, 116, 139), 1)
        cv2.putText(canvas, "1.0", (size - 42, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (15, 23, 42), 1)
        cv2.putText(canvas, "0.0", (size - 42, 40 + bar_h + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (15, 23, 42), 1)
        return canvas


# ==============================================================================
# 5. CHECKPOINT INSPECTION, MEMORY-SAFE INGESTION & LoRA TRAINING
# ==============================================================================
def get_classes_for_modality(mode="2D"):
    root = os.path.join(get_data_root(mode), "train")
    if os.path.isdir(root):
        found = sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])
        if found:
            return found
    if mode == "2DT":
        return ["dyed-lifted-polyps", "dyed-resection-margins", "normal-colon", "polyps", "ulcerative-colitis"]
    return TARGET_CLASSES_2D if mode == "2D" else TARGET_CLASSES_3D_DEFAULT


def _ui_mode_tags():
    """Optional per-modality checkpoint tags for the UI, e.g. MM803_MODE_TAGS="2D=clean,2DT=clean,3D=full3d"."""
    spec = os.environ.get("MM803_MODE_TAGS", "")
    return dict(kv.split("=", 1) for kv in spec.split(",") if "=" in kv)


def get_checkpoint_paths(meta, mode="2D"):
    os.makedirs(meta["folder"], exist_ok=True)
    mt = _ui_mode_tags()
    if mt:   # the UI's final models: each modality has its own tag (the CLI never sets this)
        p2 = os.path.join(meta["folder"], meta["legacy_weight"].replace(".pth", f"_{mt['2D']}.pth") if mt.get("2D") else meta["legacy_weight"])
        if mode == "2D":
            return p2, p2
        prefix, t = ("2dt", mt.get("2DT")) if mode == "2DT" else ("3d", mt.get("3D"))
        return os.path.join(meta["folder"], f"lora_weights_{prefix}_{meta['key']}{'_' + t if t else ''}.pth"), p2
    path_2d = os.path.join(meta["folder"], meta["legacy_weight"])
    tag = f"_{RUN_TAG}" if RUN_TAG else ""
    if mode != "2D" and WARM_2D_TAG:   # 2D+T / 3D warm start from a tagged 2D run (e.g. the clean, overlay-free one)
        path_2d = os.path.join(meta["folder"], meta["legacy_weight"].replace(".pth", f"_{WARM_2D_TAG}.pth"))
    if mode == "2D":
        if RUN_TAG:  # e.g. the real-only comparison: kept apart from the default 2D weights used for warm starts
            tagged = os.path.join(meta["folder"], meta["legacy_weight"].replace(".pth", f"{tag}.pth"))
            return tagged, tagged
        return path_2d, path_2d
    prefix = "2dt" if mode == "2DT" else "3d"
    return os.path.join(meta["folder"], f"lora_weights_{prefix}_{meta['key']}{tag}.pth"), path_2d


def load_checkpoint_payload(ckpt_path):
    if not os.path.exists(ckpt_path):
        return None
    try:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        raw = torch.load(ckpt_path, map_location="cpu")

    if isinstance(raw, dict) and "state_dict" in raw:
        return {
            "state_dict": raw["state_dict"],
            "epochs_trained": int(raw.get("epochs_trained", 1)),
            "best_val_acc": raw.get("best_val_acc", None),
            "classes": raw.get("classes", None),
            "source": "workstation",
        }
    return {
        "state_dict": raw,
        "epochs_trained": 1,
        "best_val_acc": None,
        "classes": None,
        "source": "master_lora_train.py",
    }


def save_confusion_matrix_graphic(all_preds, all_labels, classes, save_path):
    num_classes = len(classes)
    matrix = [[0] * num_classes for _ in range(num_classes)]
    for p, l in zip(all_preds, all_labels):
        if 0 <= l < num_classes and 0 <= p < num_classes:
            matrix[l][p] += 1
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(classes, fontsize=8.5)
    ax.set_xlabel("Predicted Diagnostic Class")
    ax.set_ylabel("True Clinical Class")
    ax.set_title("Multi-Class Confusion Matrix (XAI Verification)")
    max_val = max(map(max, matrix)) if any(matrix) else 1
    for i in range(num_classes):
        for j in range(num_classes):
            ax.text(j, i, str(matrix[i][j]), ha="center", va="center", color="white" if matrix[i][j] > (max_val / 2) else "black")
    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


class UnifiedGIFineTuneDataset(Dataset):
    """
    Memory-safe dataset loader using PIL DCT draft/thumbnail decoding to avoid
    OpenCV large-buffer host allocation failures during multi-epoch training.
    """
    def __init__(self, mode="2D", split="train"):
        self.mode = mode
        self.split = split
        self.classes = get_classes_for_modality(mode)
        self.samples = []

        if split == "train":
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

        if mode == "2D":
            roots = [os.path.join("kvasir-split", split)]
            if split == "train" and USE_SYNTHETIC_2D and os.path.isdir("synthetic_output"):
                roots.append("synthetic_output")  # GAN images: training split only, never val/test

            for root in roots:
                for idx, cls in enumerate(self.classes):
                    cdir = os.path.join(root, cls)
                    if os.path.isdir(cdir):
                        for fname in os.listdir(cdir):
                            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                                self.samples.append((os.path.join(cdir, fname), idx))
        else:
            root = os.path.join(get_data_root(mode), split)
            renderer = Organ3DVisualizerEngine(num_views=12, img_size=224)
            seen = set()
            for idx, cls in enumerate(self.classes):
                cdir = os.path.join(root, cls)
                if not os.path.isdir(cdir):
                    continue
                for mpath in sorted(glob.glob(os.path.join(cdir, "*.obj")) + glob.glob(os.path.join(cdir, "*.stl"))):
                    vdir = os.path.splitext(mpath)[0] + "_views"
                    if not os.path.isdir(vdir):
                        os.makedirs(vdir, exist_ok=True)
                        with open(mpath, "rb") as f:
                            verts, faces = renderer.load_mesh_bytes(f.read(), os.path.splitext(mpath)[1])
                        views, _ = renderer.render_12_views(verts, faces)
                        for vi, im in enumerate(views):
                            Image.fromarray(im).save(os.path.join(vdir, f"view_{vi:02d}.png"))
                    seen.add(os.path.abspath(vdir))
                    self.samples.append((vdir, idx))
                for entry in sorted(os.scandir(cdir), key=lambda e: e.name):
                    if os.path.abspath(entry.path) in seen:
                        continue  # V4 counted mesh-derived *_views folders twice
                    if entry.is_dir() and len(list_frames(entry.path)) >= 12:
                        self.samples.append((entry.path, idx))

        self.use_synthetic = (len(self.samples) == 0)
        if self.use_synthetic and mode == "2DT":
            raise FileNotFoundError(
                f"No 2D+T clips under '{get_2dt_data_root()}/{split}'. Create them with --prepare-video-clips "
                f"(or pass --data-2dt <folder>). 2D+T never falls back to synthetic data.")
        if self.use_synthetic:
            if mode == "3D":
                print(f"WARNING: no 3D data under '{get_3d_data_root()}/{split}'. Falling back to a tiny on-the-fly "
                      f"synthetic set. Run --make-3d-data first for a proper train/val/test split.", flush=True)
            self.renderer = Organ3DVisualizerEngine(num_views=12, img_size=224)
            self.classes = TARGET_CLASSES_3D_DEFAULT
            n = 36 if split == "train" else 12
            self.synth_items = [i % len(self.classes) for i in range(n)]
            self.synth_seed = {"train": 1, "val": 2, "test": 3}.get(split, 4)
            self.synth_train = (split == "train")

    def __len__(self):
        return len(self.synth_items) if self.use_synthetic else len(self.samples)

    @staticmethod
    def _load_pil_safe(path):
        with Image.open(path) as img:
            try:
                img.draft("RGB", (256, 256))
            except Exception:
                pass
            rgb = img.convert("RGB")
            rgb.thumbnail((512, 512), Image.Resampling.BILINEAR)
            if MASK_OVERLAYS:
                rgb = Image.fromarray(clean_frame(np.asarray(rgb)))
            return rgb

    def __getitem__(self, idx):
        if self.use_synthetic:
            label = self.synth_items[idx]
            # train: fresh random mesh each call; val/test: fixed per index so scores are reproducible
            rng = np.random.default_rng() if self.synth_train else np.random.default_rng([self.synth_seed, idx])
            verts, faces = self.renderer.generate_3d_gi_pathology(self.classes[label], rng=rng)
            angle = rng.uniform(-np.pi, np.pi)
            c, s = math.cos(angle), math.sin(angle)
            rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
            views, _ = self.renderer.render_12_views(verts @ rot.T, faces)
            if self.mode == "2D":
                return self.transform(Image.fromarray(views[idx % 12])), label
            return torch.stack([self.transform(Image.fromarray(v)) for v in views], dim=0), label

        path, label = self.samples[idx]
        strong = STRONG_AUG and self.split == "train"
        if self.mode == "2D":
            img = self._load_pil_safe(path)
            return (augment_clip([img])[0] if strong else self.transform(img)), label
        vpaths = list_frames(path)[:12]
        frames = [self._load_pil_safe(vp) for vp in vpaths]
        if strong:
            return torch.stack(augment_clip(frames), dim=0), label
        return torch.stack([self.transform(f) for f in frames], dim=0), label


class VideoBagDataset(Dataset):
    """
    Multiple-instance learning for 2D+T: each item is a bag of `bag` clips drawn at random from ONE training
    video, labelled with the video's label. The model is trained on the bag's mean clip logit, so it only has
    to get the video right, not every clip (video-level labels do not say which clips show the finding).
    """
    def __init__(self, base, bag=4, bags_per_video=2):
        self.base = base
        self.bag = bag
        by = {}
        for i, (p, _) in enumerate(base.samples):
            by.setdefault(sample_group(p, "2DT"), []).append(i)
        self.videos = sorted(by.items())
        self.items = [v for v in self.videos for _ in range(bags_per_video)]
        self.classes = base.classes
        self.use_synthetic = False
        self.samples = [(g, base.samples[idx[0]][1]) for g, idx in self.items]   # one row per bag (class weights)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        import random
        _, idxs = self.items[i]
        pick = random.sample(idxs, self.bag) if len(idxs) >= self.bag else [random.choice(idxs) for _ in range(self.bag)]
        clips = [self.base[j][0] for j in pick]
        return torch.stack(clips, dim=0), self.base.samples[idxs[0]][1]


# Strong training augmentation (--strong-aug). One set of random parameters per clip, applied to all
# frames, so the 12 frames stay consistent with each other (same flip, crop, rotation and colour change).
STRONG_AUG = False
_NORM = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def augment_clip(frames):
    import random
    import torchvision.transforms.functional as TF
    size = 224
    hflip, vflip = random.random() < 0.5, random.random() < 0.5
    angle = random.uniform(-15.0, 15.0)
    side = int(round(size * math.sqrt(random.uniform(0.75, 1.0))))
    ox, oy = random.randint(0, size - side), random.randint(0, size - side)
    bri, con, sat = random.uniform(0.8, 1.2), random.uniform(0.8, 1.2), random.uniform(0.8, 1.2)
    hue = random.uniform(-0.03, 0.03)
    out = []
    for im in frames:
        im = im.resize((size, size), Image.Resampling.BILINEAR)
        im = TF.resized_crop(im, oy, ox, side, side, [size, size])
        if hflip:
            im = TF.hflip(im)
        if vflip:
            im = TF.vflip(im)
        im = TF.rotate(im, angle, fill=0)
        im = TF.adjust_brightness(im, bri)
        im = TF.adjust_contrast(im, con)
        im = TF.adjust_saturation(im, sat)
        im = TF.adjust_hue(im, hue)
        out.append(_NORM(TF.to_tensor(im)))
    return out


def run_lora_finetuning(
    model_display_name,
    mode="2D",
    epochs=3,
    lr=3e-4,
    warmstart_mode="Auto (Resume Saved Checkpoint or Warm-Start 3D from 2D)",
    step_callback=None,
    epoch_callback=None,
    batch_size=None,
    num_workers=0,
    seed=None,
    patience=None,
    balanced_loss=False,
    label_smoothing=0.0,
    select_by_video=False,
    epoch_size=None,
    temporal_reg=0.0,
    mil_bag=0,
    bags_per_video=2,
):
    """
    patience: stop when validation accuracy has not improved for this many epochs (best checkpoint is kept).
    balanced_loss: weight the cross-entropy by inverse class frequency of the training split.
    """
    meta = MODEL_REGISTRY[model_display_name]
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    os.makedirs(meta["folder"], exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = torch.cuda.is_available()
    total_vram_mb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)) if use_cuda else 0.0

    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    train_ds = UnifiedGIFineTuneDataset(mode=mode, split="train")
    val_ds = UnifiedGIFineTuneDataset(mode=mode, split="val")
    active_classes = train_ds.classes
    if mil_bag and mode == "2DT":
        train_ds = VideoBagDataset(train_ds, bag=mil_bag, bags_per_video=bags_per_video)
        print(f"[{mode} | {meta['key']}] MIL: {len(train_ds.videos)} training videos, bags of {mil_bag} clips, "
              f"{bags_per_video} bags per video per epoch", flush=True)

    if batch_size is None:
        batch_size = 16 if mode == "2D" else 2
    accum_steps = 2
    loader_kw = dict(pin_memory=use_cuda, num_workers=num_workers, persistent_workers=num_workers > 0)
    if epoch_size:
        # Equal-compute comparisons: every epoch draws `epoch_size` samples with replacement, so a small
        # dataset gets the same number of updates per epoch as a larger one (e.g. real-only vs real + GAN).
        from torch.utils.data import RandomSampler
        sampler = RandomSampler(train_ds, replacement=True, num_samples=int(epoch_size))
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, **loader_kw)
        print(f"[{mode} | {meta['key']}] epoch size fixed at {int(epoch_size)} samples "
              f"(drawn with replacement from {len(train_ds)})", flush=True)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **loader_kw)
    print(f"[{mode} | {meta['key']}] train {len(train_ds)} / val {len(val_ds)} samples, "
          f"classes {active_classes}, batch {batch_size} x accum {accum_steps}, workers {num_workers}", flush=True)

    model = UnifiedGI2D3DModel(
        timm_name=meta["timm_name"],
        num_classes=len(active_classes),
        is_gvit=meta["is_gvit"],
        pretrained=True,
        lora_rank=8,
    ).to(device)

    ckpt_target, ckpt_2d_ref = get_checkpoint_paths(meta, mode=mode)
    prior_epochs = 0
    best_acc = -1.0
    warmstart_status_msg = "Initialized fresh from pretrained ImageNet weights."

    def apply_state_to_model(raw_sd, load_head=True):
        model_sd = model.state_dict()
        remapped = {}
        for k, v in raw_sd.items():
            target_k = k if k.startswith(("core.", "view_pooling.")) else f"core.{k}"
            if not load_head and ".head" in target_k:
                continue
            if target_k in model_sd and model_sd[target_k].shape == v.shape:
                remapped[target_k] = v
        model.load_state_dict(remapped, strict=False)

    if not warmstart_mode.startswith("Fresh"):
        payload_same = load_checkpoint_payload(ckpt_target)
        payload_2d = load_checkpoint_payload(ckpt_2d_ref)

        if "Cross-Modal" in warmstart_mode and mode in MULTI_VIEW_MODES and payload_2d is not None:
            saved_c = payload_2d["classes"] or TARGET_CLASSES_2D
            apply_state_to_model(payload_2d["state_dict"], load_head=(len(saved_c) == len(active_classes)))
            warmstart_status_msg = f"Cross-modal warm-start: Loaded 2D LoRA weights from '{os.path.basename(ckpt_2d_ref)}'."
        elif payload_same is not None:
            saved_c = payload_same["classes"] or TARGET_CLASSES_2D
            same_num_classes = (len(saved_c) == len(active_classes))
            apply_state_to_model(payload_same["state_dict"], load_head=same_num_classes)
            prior_epochs = payload_same["epochs_trained"]
            if payload_same["best_val_acc"] is not None:
                best_acc = float(payload_same["best_val_acc"])
            warmstart_status_msg = (
                f"Warm-started from '{os.path.basename(ckpt_target)}' "
                f"(source: {payload_same['source']}, prior epochs: {prior_epochs})."
            )
        elif mode in MULTI_VIEW_MODES and payload_2d is not None:
            saved_c = payload_2d["classes"] or TARGET_CLASSES_2D
            apply_state_to_model(payload_2d["state_dict"], load_head=(len(saved_c) == len(active_classes)))
            warmstart_status_msg = (f"Auto warm-start: Transferred 2D LoRA weights from '{os.path.basename(ckpt_2d_ref)}' "
                                    f"into the {MODALITY_LABEL[mode]} model.")

    lr_scale = 0.6 if prior_epochs > 0 else 1.0
    head_params = list(model.core.get_classifier().parameters()) + list(model.view_pooling.parameters())
    if meta["is_gvit"]:
        head_params += list(model.core.patch_embed.parameters())
    head_ids = {id(p) for p in head_params}
    lora_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]

    optimizer = optim.AdamW(
        [
            {"params": head_params, "lr": 1e-3 * lr_scale},
            {"params": lora_params, "lr": lr * lr_scale},
        ],
        weight_decay=0.02,
        foreach=False,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    if balanced_loss:
        if train_ds.use_synthetic:
            lbls = list(train_ds.synth_items)
        else:
            lbls = [l for _, l in train_ds.samples]
        counts = np.bincount(np.asarray(lbls, dtype=np.int64), minlength=len(active_classes)).astype(np.float64)
        w = counts.sum() / (len(active_classes) * np.maximum(counts, 1.0))
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device),
                                        label_smoothing=label_smoothing)
        print(f"[{mode} | {meta['key']}] class-balanced loss: "
              + ", ".join(f"{c} n={int(n)} w={wi:.2f}" for c, n, wi in zip(active_classes, counts, w)), flush=True)
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    epochs_since_best = 0
    best_this_run = -1.0

    print(f"[{mode} | {meta['key']}] {warmstart_status_msg}", flush=True)
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    prec_label = "BF16" if use_bf16 else "FP16"
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and not use_bf16))

    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)

    logs = []
    total_steps_per_epoch = max(1, len(train_loader))
    train_start_wall = time.time()
    last_preds, last_labels = [], []

    for ep in range(1, epochs + 1):
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
        model.train()
        ep_t0 = time.time()
        running_loss = 0.0
        tp_sum, tp_n = 0.0, 0
        optimizer.zero_grad(set_to_none=True)

        for step, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device)
            y = y.to(device)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                if x.ndim == 6:   # MIL bag: (B, K clips, V frames, C, H, W) -> video logit = mean of clip logits
                    bsz, k = x.shape[:2]
                    out = model(x.reshape(bsz * k, *x.shape[2:])).view(bsz, k, -1).mean(dim=1)
                else:
                    out = model(x)
                loss = criterion(out, y) / accum_steps
                tp = getattr(model, "temporal_penalty", None)
                if temporal_reg and tp is not None:
                    loss = loss + temporal_reg * tp.float() / accum_steps
                    tp_sum += float(tp.detach())
                    tp_n += 1

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            step_loss_val = loss.item() * accum_steps
            running_loss += step_loss_val

            if step % accum_steps == 0 or step == total_steps_per_epoch:
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if step % 100 == 0:
                gc.collect()

            if step_callback is not None:
                vram_now = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if use_cuda else 0.0
                step_callback(
                    ep=ep,
                    total_ep=epochs,
                    prior_ep=prior_epochs,
                    step=step,
                    total_steps=total_steps_per_epoch,
                    batch_loss=step_loss_val,
                    avg_loss=running_loss / step,
                    elapsed_total=time.time() - train_start_wall,
                    vram_mb=vram_now,
                    total_vram_mb=total_vram_mb,
                    prec_label=prec_label,
                )

        scheduler.step()
        if use_cuda:
            torch.cuda.synchronize()
        ep_time = time.time() - ep_t0
        peak_vram_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if use_cuda else 0.0

        model.eval()
        correct, total = 0, 0
        ep_preds, ep_labels, ep_probs = [], [], []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)
                logits_v = model(x).float()
                preds = logits_v.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
                ep_preds.extend(preds.cpu().tolist())
                ep_labels.extend(y.cpu().tolist())
                ep_probs.append(torch.softmax(logits_v, dim=1).cpu().numpy())

        last_preds, last_labels = ep_preds, ep_labels
        val_acc = 100.0 * correct / max(1, total)
        # 2D+T: per-video accuracy (mean class probability over a video's clips). Steadier than per-clip
        # accuracy when the validation set has few videos; used for model selection with select_by_video.
        video_acc = None
        if mode == "2DT" and not val_ds.use_synthetic and ep_probs:
            P = np.concatenate(ep_probs, axis=0)
            groups = [sample_group(p, "2DT") for p, _ in val_ds.samples]
            hits = []
            for g in sorted(set(groups)):
                idx = [i for i, gg in enumerate(groups) if gg == g]
                hits.append(int(np.argmax(P[idx].mean(axis=0)) == ep_labels[idx[0]]))
            video_acc = 100.0 * float(np.mean(hits))
        sel_acc = video_acc if (select_by_video and video_acc is not None) else val_acc
        avg_loss = running_loss / total_steps_per_epoch
        cumulative_ep = prior_epochs + ep
        logs.append([cumulative_ep, avg_loss, val_acc, ep_time, peak_vram_mb, train_p, total_p])

        if sel_acc > best_this_run:
            best_this_run = sel_acc
            epochs_since_best = 0
        else:
            epochs_since_best += 1
        if sel_acc >= best_acc:
            best_acc = sel_acc
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "classes": active_classes,
                    "epochs_trained": cumulative_ep,
                    "best_val_acc": best_acc,
                },
                ckpt_target,
            )

        gc.collect()
        if epoch_callback is not None:
            epoch_callback(cumulative_ep, ep, epochs, avg_loss, val_acc, ep_time, peak_vram_mb, best_acc)
        else:
            vtxt = f" | Val Acc per video: {video_acc:.2f}%" if video_acc is not None else ""
            if tp_n:
                vtxt += f" | Gaussian motion penalty: {tp_sum / tp_n:.4f}"
            print(f"[{mode} | {meta['key']}] Epoch {cumulative_ep} ({ep}/{epochs}) | Loss: {avg_loss:.4f} | Val Acc: {val_acc:.2f}%{vtxt} | Time: {ep_time:.1f}s | VRAM: {peak_vram_mb:.0f} MB", flush=True)
        if patience and epochs_since_best >= patience and ep < epochs:
            print(f"[{mode} | {meta['key']}] Early stop: no val improvement for {patience} epochs "
                  f"(best this run {best_this_run:.2f}%).", flush=True)
            break

    suffix = (meta["key"] if mode == "2D" else f"{mode.lower()}_{meta['key']}") + (f"_{RUN_TAG}" if RUN_TAG else "")
    csv_path = os.path.join(meta["folder"], f"training_metrics_{suffix}.csv")
    write_header = (not os.path.exists(csv_path)) or (prior_epochs == 0)
    with open(csv_path, "a" if not write_header else "w", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["Epoch", "Train Loss", "Validation Accuracy", "Time Elapsed Seconds", "Peak VRAM MB", "Trainable Params", "Total Params"])
        w.writerows(logs)

    cm_path = os.path.join(meta["folder"], f"confusion_matrix_{suffix}.png")
    if last_preds:
        save_confusion_matrix_graphic(last_preds, last_labels, active_classes, cm_path)

    return ckpt_target, csv_path, cm_path, warmstart_status_msg


# ==============================================================================
# 6. FAIR, MODEL-AGNOSTIC LOCAL-INFERENCE EVALUATION
# ------------------------------------------------------------------------------
# Every architecture is evaluated with the SAME explainer, the SAME perturbation
# and the SAME control, so differences reflect the models, not the tooling.
#
#   * Shared explainer: Integrated Gradients (default) or occlusion sensitivity,
#     both computed on input pixels for the predicted class. Architecture-native
#     maps (GViT Gaussian importance, ViT token norms) are kept for display only.
#   * Perturbation: masked pixels are replaced by a Gaussian-blurred copy of the
#     image. This removes local structure but keeps global colour, which is what
#     "local inference" means, and avoids the out-of-distribution black blobs
#     that can themselves look like lesions.
#   * Control: the model's own saliency map is randomly flipped and shifted, then
#     the same top-k% of tissue pixels is masked. Same area, same blob shape and
#     smoothness, different location. A model only gets credit for the part of
#     the confidence drop that is SPECIFIC to where its saliency points.
#   * Percentages always refer to tissue (foreground) pixels, not the bezel.
#   * Drops are reported in percentage points (pp) of class probability.
# ==============================================================================
IMNET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMNET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

EXPLAINER_OPTIONS = {
    "Integrated Gradients (shared, class-specific) — recommended": "ig",
    "Occlusion Sensitivity (shared, perturbation-based)": "occlusion",
    "Native architecture map (descriptive only — not comparable)": "native",
}
FILL_OPTIONS = {
    "Gaussian blur (removes local detail, keeps colour) — recommended": "blur",
    "Per-image mean tissue colour": "mean",
    "Black (legacy — out-of-distribution, not recommended)": "black",
}
CURVE_FRACTIONS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
LADDER_FRACTIONS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)

# Verdict thresholds on the Local Reliance Score (pp). Stated explicitly so they
# can be quoted in the report rather than hidden in prose.
LRS_STRONG_PP = 10.0
LRS_MODERATE_PP = 3.0


def rgb_to_tensor(img_rgb):
    arr = (img_rgb.astype(np.float32) / 255.0 - IMNET_MEAN) / IMNET_STD
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def batch_to_tensor(imgs, device):
    return torch.stack([rgb_to_tensor(im) for im in imgs], dim=0).to(device)


def load_rgb_224(path):
    """Loads an image the same way the validation transform does (PIL bilinear resize to 224x224)."""
    with Image.open(path) as im:
        return clean_frame(np.array(im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)))


def compute_mucosal_foreground_mask(img_rgb):
    """
    Dual-threshold mask that removes both the black circular endoscopic bezel
    (RGB < 18 in Kvasir frames) and bright off-white render backgrounds (RGB > 236).
    """
    gray_mean = img_rgb.mean(axis=-1)
    fg = ((gray_mean > 18.0) & (gray_mean < 236.0)).astype(np.float32)
    if fg.sum() > 300:
        fg = cv2.erode(fg, np.ones((7, 7), np.uint8), iterations=1)
    return fg


def get_valid_region(img_rgb):
    fg = compute_mucosal_foreground_mask(img_rgb) > 0.5
    if fg.sum() <= 300:
        fg = np.ones(img_rgb.shape[:2], dtype=bool)
    return fg


def make_fill_image(img_rgb, fill="blur"):
    if fill == "blur":
        return cv2.GaussianBlur(img_rgb, (0, 0), sigmaX=12)
    if fill == "mean":
        valid = get_valid_region(img_rgb)
        colour = img_rgb[valid].reshape(-1, 3).mean(axis=0)
        return np.broadcast_to(colour.astype(np.uint8), img_rgb.shape).copy()
    return np.zeros_like(img_rgb)


def composite_with_fill(img_rgb, fill_img, delete_mask, feather=2.0):
    m = delete_mask.astype(np.float32)
    if feather > 0:
        m = cv2.GaussianBlur(m, (0, 0), feather)
    m = m[:, :, None]
    out = img_rgb.astype(np.float32) * (1.0 - m) + fill_img.astype(np.float32) * m
    return np.clip(out, 0, 255).astype(np.uint8)


def model_probs(model, imgs, device, batch_size=32):
    outs = []
    with torch.no_grad():
        for i in range(0, len(imgs), batch_size):
            x = batch_to_tensor(imgs[i:i + batch_size], device)
            outs.append(torch.softmax(model(x, capture_xai=False).float(), dim=1).cpu().numpy())
    return np.concatenate(outs, axis=0)


# ------------------------------------------------------------------------------
# Shared explainers
# ------------------------------------------------------------------------------
def integrated_gradients_saliency(model, img_rgb, target_idx, device, steps=24, batch_size=8, fill="blur"):
    """Integrated Gradients on the target logit, with the perturbation image as baseline."""
    x = rgb_to_tensor(img_rgb).unsqueeze(0).to(device)
    base = rgb_to_tensor(make_fill_image(img_rgb, fill)).unsqueeze(0).to(device)
    alphas = (torch.arange(steps, device=device, dtype=torch.float32) + 0.5) / steps
    total_grad = torch.zeros_like(x)
    for i in range(0, steps, batch_size):
        a = alphas[i:i + batch_size].view(-1, 1, 1, 1)
        xi = (base + a * (x - base)).detach().requires_grad_(True)
        with torch.enable_grad():
            logits = model(xi, capture_xai=False)
            score = logits[:, target_idx].sum()
            (g,) = torch.autograd.grad(score, xi)
        total_grad += g.sum(dim=0, keepdim=True).detach()
    attr = (x - base) * total_grad / float(steps)
    sal = attr.abs().sum(dim=1)[0].cpu().numpy().astype(np.float32)
    return cv2.GaussianBlur(sal, (0, 0), 3.0)


def occlusion_saliency(model, img_rgb, target_idx, device, window=32, stride=16, fill="blur"):
    """Sliding-window occlusion: how much the target probability drops when each window is filled."""
    fill_img = make_fill_image(img_rgb, fill)
    base_p = model_probs(model, [img_rgb], device)[0, target_idx]
    coords, imgs = [], []
    for y in range(0, 224 - window + 1, stride):
        for x in range(0, 224 - window + 1, stride):
            m = np.zeros((224, 224), dtype=bool)
            m[y:y + window, x:x + window] = True
            imgs.append(composite_with_fill(img_rgb, fill_img, m, feather=0))
            coords.append((y, x))
    probs = model_probs(model, imgs, device)[:, target_idx]
    sal = np.zeros((224, 224), dtype=np.float32)
    cnt = np.zeros_like(sal)
    for (y, x), p in zip(coords, probs):
        sal[y:y + window, x:x + window] += float(base_p - p)
        cnt[y:y + window, x:x + window] += 1.0
    sal = np.maximum(sal / np.maximum(cnt, 1.0), 0.0)
    return cv2.GaussianBlur(sal, (0, 0), 3.0)


def native_saliency(model, img_rgb, device):
    x = rgb_to_tensor(img_rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        model(x, capture_xai=True)
    smap = model.last_spatial_maps[0].astype(np.float32)
    return cv2.resize(smap, (224, 224), interpolation=cv2.INTER_CUBIC)


def compute_saliency(model, img_rgb, target_idx, device, method="ig", fill="blur"):
    if method == "ig":
        sal = integrated_gradients_saliency(model, img_rgb, target_idx, device, fill=fill)
    elif method == "occlusion":
        sal = occlusion_saliency(model, img_rgb, target_idx, device, fill=fill)
    else:
        sal = native_saliency(model, img_rgb, device)
    sal = np.maximum(sal - sal.min(), 0.0)
    return sal / (sal.max() + 1e-12)


# ------------------------------------------------------------------------------
# Masks and controls
# ------------------------------------------------------------------------------
def top_fraction_mask(score_map, valid, frac):
    """Boolean mask of the top `frac` of VALID (tissue) pixels by score. Deterministic tie-breaking."""
    vals = score_map[valid].astype(np.float64)
    k = max(1, int(round(frac * vals.size)))
    jitter = np.random.default_rng(0).random(vals.size) * 1e-9
    order = np.argsort(-(vals + jitter), kind="stable")
    sel = np.zeros(vals.size, dtype=bool)
    sel[order[:k]] = True
    out = np.zeros(valid.shape, dtype=bool)
    out[valid] = sel
    return out


def shifted_control_maps(score_map, n, seed=0):
    """Random flip + circular shift (>= 1/4 image) of the saliency map: same shape statistics, new location."""
    rng = np.random.default_rng(seed)
    h, w = score_map.shape
    maps = []
    for _ in range(n):
        m = score_map
        if rng.random() < 0.5:
            m = m[:, ::-1]
        if rng.random() < 0.5:
            m = m[::-1, :]
        dy = int(rng.integers(h // 4, 3 * h // 4))
        dx = int(rng.integers(w // 4, 3 * w // 4))
        maps.append(np.roll(np.roll(m, dy, axis=0), dx, axis=1).copy())
    return maps


def _auc(fracs, values):
    xs = np.concatenate([[0.0], np.asarray(fracs, dtype=np.float64)])
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trap(values, xs) / (xs[-1] - xs[0]))


def evaluate_local_reliance(
    model,
    img_rgb,
    target_idx,
    saliency,
    device,
    class_names=None,
    fill="blur",
    fractions=CURVE_FRACTIONS,
    n_controls=6,
    seed=0,
    keep_visuals=False,
):
    """
    Deletion (necessity) and insertion (sufficiency) of the model's salient region,
    each compared against shape-matched shifted controls.

    Returns per-fraction probabilities and summary scores:
      del_gain_pp : (control deletion AUC - salient deletion AUC) x 100
      ins_gain_pp : (salient insertion AUC - control insertion AUC) x 100
      lrs_pp      : Local Reliance Score = mean of the two gains
    AUCs are on probability normalised by the unmasked probability.
    """
    valid = get_valid_region(img_rgb)
    fill_img = make_fill_image(img_rgb, fill)
    ctrl_maps = shifted_control_maps(saliency, n_controls, seed=seed)

    imgs = [img_rgb, composite_with_fill(img_rgb, fill_img, valid)]
    sal_masks, ctrl_masks = {}, {}
    for f in fractions:
        dm = top_fraction_mask(saliency, valid, f)
        sal_masks[f] = dm
        imgs.append(composite_with_fill(img_rgb, fill_img, dm))                 # delete salient
        imgs.append(composite_with_fill(img_rgb, fill_img, valid & ~dm))        # insert salient only
        ctrl_masks[f] = []
        for cm_src in ctrl_maps:
            cm = top_fraction_mask(cm_src, valid, f)
            ctrl_masks[f].append(cm)
            imgs.append(composite_with_fill(img_rgb, fill_img, cm))             # delete control
            imgs.append(composite_with_fill(img_rgb, fill_img, valid & ~cm))    # insert control only

    probs = model_probs(model, imgs, device)
    p0 = float(probs[0, target_idx])
    p_empty = float(probs[1, target_idx])

    steps = []
    i = 2
    for f in fractions:
        del_s = probs[i]
        ins_s = probs[i + 1]
        i += 2
        del_c, ins_c = [], []
        for _ in range(n_controls):
            del_c.append(float(probs[i, target_idx]))
            ins_c.append(float(probs[i + 1, target_idx]))
            i += 2
        new_top = int(np.argmax(del_s))
        step = {
            "frac": float(f),
            "pct": int(round(f * 100)),
            "p_del_sal": float(del_s[target_idx]),
            "p_del_ctrl": float(np.mean(del_c)),
            "p_del_ctrl_sd": float(np.std(del_c)),
            "p_ins_sal": float(ins_s[target_idx]),
            "p_ins_ctrl": float(np.mean(ins_c)),
            "drop_sal_pp": (p0 - float(del_s[target_idx])) * 100.0,
            "drop_ctrl_pp": (p0 - float(np.mean(del_c))) * 100.0,
            "new_top_idx": new_top,
            "new_top_cls": class_names[new_top] if class_names else str(new_top),
            "flipped": new_top != target_idx,
        }
        step["gain_pp"] = step["drop_sal_pp"] - step["drop_ctrl_pp"]
        if keep_visuals:
            step["masked_img"] = imgs[2 + 2 * (1 + n_controls) * fractions.index(f)]
            step["ctrl_img"] = composite_with_fill(img_rgb, fill_img, ctrl_masks[f][0]) if n_controls else None
            step["sal_mask"] = sal_masks[f]
            step["ctrl_mask"] = ctrl_masks[f][0] if n_controls else None
        steps.append(step)

    norm = max(p0, 1e-8)
    del_sal_curve = [1.0] + [s["p_del_sal"] / norm for s in steps]
    del_ctrl_curve = [1.0] + [s["p_del_ctrl"] / norm for s in steps]
    ins_sal_curve = [p_empty / norm] + [s["p_ins_sal"] / norm for s in steps]
    ins_ctrl_curve = [p_empty / norm] + [s["p_ins_ctrl"] / norm for s in steps]

    del_auc_sal = _auc(fractions, del_sal_curve)
    del_auc_ctrl = _auc(fractions, del_ctrl_curve)
    ins_auc_sal = _auc(fractions, ins_sal_curve)
    ins_auc_ctrl = _auc(fractions, ins_ctrl_curve)
    del_gain = (del_auc_ctrl - del_auc_sal) * 100.0
    ins_gain = (ins_auc_sal - ins_auc_ctrl) * 100.0

    sal_sum = float(saliency.sum()) + 1e-12
    return {
        "p0": p0,
        "p_empty": p_empty,
        "steps": steps,
        "fractions": list(fractions),
        "del_sal_curve": del_sal_curve,
        "del_ctrl_curve": del_ctrl_curve,
        "ins_sal_curve": ins_sal_curve,
        "ins_ctrl_curve": ins_ctrl_curve,
        "del_auc_sal": del_auc_sal,
        "del_auc_ctrl": del_auc_ctrl,
        "ins_auc_sal": ins_auc_sal,
        "ins_auc_ctrl": ins_auc_ctrl,
        "del_gain_pp": del_gain,
        "ins_gain_pp": ins_gain,
        "lrs_pp": 0.5 * (del_gain + ins_gain),
        "on_tissue_pct": 100.0 * float((saliency * valid).sum()) / sal_sum,
        "tissue_chance_pct": 100.0 * float(valid.mean()),
        "n_controls": n_controls,
        "fill": fill,
    }


def step_at(result, pct):
    return next((s for s in result["steps"] if s["pct"] == pct), None)


def lrs_verdict(result):
    lrs = result["lrs_pp"]
    if lrs >= LRS_STRONG_PP:
        title, col = "STRONG LOCALIZED RELIANCE", "#16A34A"
        desc = "The highlighted region matters much more than an equally sized, equally shaped region elsewhere on the tissue."
    elif lrs >= LRS_MODERATE_PP:
        title, col = "MODERATE LOCALIZED RELIANCE", "#2563EB"
        desc = "The highlighted region matters more than a shape-matched region elsewhere, but the margin is modest."
    elif lrs > -LRS_MODERATE_PP:
        title, col = "NO EVIDENCE OF LOCALIZED RELIANCE", "#D97706"
        desc = "Masking the highlighted region has about the same effect as masking a shape-matched region elsewhere."
    else:
        title, col = "SALIENCY POINTS AWAY FROM DECISIVE EVIDENCE", "#DC2626"
        desc = "Masking a shape-matched region elsewhere hurts the prediction more than masking the highlighted region."
    s15 = step_at(result, 15)
    fragile = bool(s15 and s15["drop_ctrl_pp"] >= 20.0)
    return title, col, desc, fragile


# ------------------------------------------------------------------------------
# GViT geometry (descriptive only)
# ------------------------------------------------------------------------------
def compute_gvit_geometric_metrics(model, img_rgb, device, saliency=None, top_k=24):
    """
    Descriptive GViT geometry for one frame (re-runs the tokenizer on this frame so cached
    values are not stale). Gaussians are ranked by how much SHARED saliency they cover,
    so the ranking does not favour small Gaussians by construction.

    - anisotropy_top / anisotropy_all: mean sigma_max/sigma_min (axis-aligned; GViT has no rotation)
    - tissue_pct: % of top Gaussian centres on tissue, vs tissue_chance_pct (area of tissue)
    Not comparable to other architectures: ViT/Swin patches are 1:1 by definition.
    """
    if not getattr(model, "is_gvit", False):
        return None
    x = rgb_to_tensor(img_rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        model.core.patch_embed(x)
    pe = model.core.patch_embed
    sigmas = pe.cached_sigmas[0].cpu().numpy()
    mus = pe.cached_mus[0].cpu().numpy()

    if saliency is not None:
        side = int(round(math.sqrt(pe.cached_weights.shape[-1])))   # 224 (V1) or 28 (V2)
        s = torch.tensor(cv2.resize(saliency.astype(np.float32), (side, side), interpolation=cv2.INTER_AREA).reshape(-1),
                         device=pe.cached_weights.device, dtype=pe.cached_weights.dtype)
        scores = (pe.cached_weights[0] @ s).cpu().numpy()
    else:
        scores = np.ones(len(sigmas), dtype=np.float32)
    top_idx = np.argsort(-scores)[:top_k]

    def _aniso(sig):
        return float(np.mean(np.maximum(sig[:, 0], sig[:, 1]) / (np.minimum(sig[:, 0], sig[:, 1]) + 1e-6)))

    valid = get_valid_region(img_rgb)
    inside = 0
    for idx in top_idx:
        cx = int(np.clip(((mus[idx, 0] + 1.0) * 0.5) * 224, 0, 223))
        cy = int(np.clip(((mus[idx, 1] + 1.0) * 0.5) * 224, 0, 223))
        inside += int(valid[cy, cx])

    return {
        "anisotropy_top": _aniso(sigmas[top_idx]),
        "anisotropy_all": _aniso(sigmas),
        "tissue_pct": 100.0 * inside / max(1, len(top_idx)),
        "tissue_chance_pct": 100.0 * float(valid.mean()),
        "mus": mus,
        "sigmas": sigmas,
        "top_idx": top_idx,
    }


# ------------------------------------------------------------------------------
# Lightweight faithfulness check for the 3D and video tabs (native maps)
# ------------------------------------------------------------------------------
def compute_xai_faithfulness_metrics(model, input_tensor, img_rgb, spatial_map, pred_idx, orig_conf, device,
                                     delete_pct=15.0, fill="blur", n_controls=4, view_index=0):
    """
    Masks the top `delete_pct`% of tissue pixels of `spatial_map` (blur fill) and the same area at
    shape-matched shifted locations. Returns signed drops in pp and the localization gain.
    For multi-view input (B, V, C, H, W) only view `view_index` is perturbed.
    """
    valid = get_valid_region(img_rgb)
    fill_img = make_fill_image(img_rgb, fill)
    smap = cv2.resize(spatial_map.astype(np.float32), (224, 224), interpolation=cv2.INTER_CUBIC)
    masks = [top_fraction_mask(smap, valid, delete_pct / 100.0)]
    masks += [top_fraction_mask(c, valid, delete_pct / 100.0) for c in shifted_control_maps(smap, n_controls)]
    views = batch_to_tensor([composite_with_fill(img_rgb, fill_img, m) for m in masks], device)

    with torch.no_grad():
        if input_tensor.ndim == 5:
            batch = input_tensor.repeat(len(masks), 1, 1, 1, 1)
            batch[:, view_index] = views
            probs = torch.softmax(model(batch, capture_xai=False), dim=1)[:, pred_idx].cpu().numpy()
        else:
            probs = torch.softmax(model(views, capture_xai=False), dim=1)[:, pred_idx].cpu().numpy()

    drop = (orig_conf - float(probs[0])) * 100.0
    ctrl = (orig_conf - float(np.mean(probs[1:]))) * 100.0 if n_controls else 0.0
    return {"drop_pp": drop, "ctrl_drop_pp": ctrl, "gain_pp": drop - ctrl}


# ------------------------------------------------------------------------------
# Statistics
# ------------------------------------------------------------------------------
def bootstrap_ci(values, n_boot=2000, seed=0, alpha=0.05):
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    if v.size == 1:
        return float(v[0]), float(v[0]), float(v[0])
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_permutation_test(a, b, n_perm=20000, seed=0):
    """Two-sided paired sign-flip permutation test on mean(a - b). No scipy needed."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if d.size < 2:
        return float("nan"), float("nan")
    obs = d.mean()
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, d.size))
    null = (signs * d).mean(axis=1)
    p = (np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1.0) / (n_perm + 1.0)
    return float(obs), float(p)


def holm_correction(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = p.size
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adj[idx] = running
    return adj.tolist()


def fmt_pp(v):
    return f"{v:+.1f} pp"


# ------------------------------------------------------------------------------
# Plain-English report (measured values only)
# ------------------------------------------------------------------------------
def build_local_inference_report(model_name, is_gvit, pred_class, result, geom_metrics,
                                 explainer_label, fill_label, benchmark_summary=None):
    short_model = model_name.split(" (")[0]
    p0 = result["p0"] * 100.0
    title, col, desc, fragile = lrs_verdict(result)
    s15 = step_at(result, 15)

    step_lines_html, step_lines_txt = [], []
    for s in result["steps"]:
        if s["pct"] not in [int(f * 100) for f in LADDER_FRACTIONS]:
            continue
        flip = f" → flips to <strong>{s['new_top_cls']}</strong>" if s["flipped"] else ""
        step_lines_html.append(
            f"<li><strong>Top {s['pct']}% of tissue:</strong> salient region {fmt_pp(-s['drop_sal_pp'])} "
            f"vs control {fmt_pp(-s['drop_ctrl_pp'])} → localization gain <strong>{fmt_pp(s['gain_pp'])}</strong>{flip}</li>"
        )
        step_lines_txt.append(
            f"   - Top {s['pct']:>2}%: salient {-s['drop_sal_pp']:+6.1f} pp | control {-s['drop_ctrl_pp']:+6.1f} pp "
            f"| gain {s['gain_pp']:+6.1f} pp" + (f" | flips to {s['new_top_cls']}" if s["flipped"] else "")
        )

    fragile_html = (
        f"<p style='font-size:0.88rem;color:#92400E;'><strong>Note:</strong> masking a shape-matched control region already drops "
        f"confidence by {s15['drop_ctrl_pp']:.1f} pp at 15%, so this model is sensitive to masking in general; only the gain over "
        f"the control is evidence of localized reliance.</p>"
        if fragile else ""
    )

    if is_gvit and geom_metrics is not None:
        geom_html = (
            f"<strong>5. GViT geometry (descriptive, not a comparison):</strong> the 24 Gaussians covering the most saliency have mean "
            f"axis ratio <strong>{geom_metrics['anisotropy_top']:.2f}</strong> (all 196: {geom_metrics['anisotropy_all']:.2f}); "
            f"{geom_metrics['tissue_pct']:.0f}% of their centres lie on tissue (tissue covers {geom_metrics['tissue_chance_pct']:.0f}% of the frame). "
            f"Gaussians are axis-aligned, so they elongate but do not rotate or bend."
        )
        geom_txt = (
            f"5. GVIT GEOMETRY (descriptive): top-24 axis ratio {geom_metrics['anisotropy_top']:.2f} (all: {geom_metrics['anisotropy_all']:.2f}); "
            f"{geom_metrics['tissue_pct']:.0f}% of top centres on tissue (tissue area {geom_metrics['tissue_chance_pct']:.0f}%)."
        )
    else:
        geom_html = f"<strong>5. Geometry:</strong> {short_model} uses a fixed tokenisation; no per-frame geometry to report."
        geom_txt = f"5. GEOMETRY: {short_model} uses a fixed tokenisation."

    if benchmark_summary:
        rows = "".join(
            f"<li><strong>{r['Architecture']}</strong>: LRS {r['LRS mean (pp)']:+.1f} pp "
            f"[{r['LRS 95% CI low']:+.1f}, {r['LRS 95% CI high']:+.1f}], n={r['n']}</li>"
            for r in benchmark_summary["rows"]
        )
        tests = "".join(f"<li>{t}</li>" for t in benchmark_summary.get("test_lines", []))
        cmp_html = (
            f"<strong>6. Cross-architecture evidence (dataset benchmark, {benchmark_summary['protocol']}):</strong>"
            f"<ul style='margin:0.25rem 0 0.2rem 0;padding-left:1.3rem;'>{rows}</ul>"
            + (f"<ul style='margin:0;padding-left:1.3rem;'>{tests}</ul>" if tests else "")
        )
        cmp_txt = "6. CROSS-ARCHITECTURE EVIDENCE (dataset benchmark):\n" + "\n".join(
            f"   - {r['Architecture']}: LRS {r['LRS mean (pp)']:+.1f} pp [{r['LRS 95% CI low']:+.1f}, {r['LRS 95% CI high']:+.1f}], n={r['n']}"
            for r in benchmark_summary["rows"]
        ) + ("\n" + "\n".join(f"   - {t}" for t in benchmark_summary.get("test_lines", [])) if benchmark_summary.get("test_lines") else "")
    else:
        cmp_html = (
            "<strong>6. Cross-architecture comparison:</strong> a single frame cannot support claims about one architecture "
            "versus another. Run the dataset benchmark (last tab); its results will appear here."
        )
        cmp_txt = "6. CROSS-ARCHITECTURE COMPARISON: not available from a single frame; run the dataset benchmark."

    html_report = f"""
        <div style="background-color:#F8FAFC; border:1px solid #CBD5E1; border-left:6px solid {col};
                    border-radius:6px; padding:1.15rem 1.35rem; margin-top:0.8rem; margin-bottom:1rem;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.5rem; gap:0.6rem; flex-wrap:wrap;">
                <span style="font-size:1.02rem; font-weight:700; color:#004B87;">📋 LOCAL-INFERENCE REPORT — {short_model}</span>
                <span style="background-color:{col}; color:white; padding:3px 10px; border-radius:4px; font-size:0.74rem; font-weight:700;">{title}</span>
            </div>
            <p style="font-size:0.91rem; color:#1E293B; margin-bottom:0.55rem;">
                <strong>1. Prediction:</strong> {short_model} predicts <strong>{pred_class}</strong> at <strong>{p0:.2f}%</strong>.
            </p>
            <p style="font-size:0.91rem; color:#1E293B; margin-bottom:0.55rem;">
                <strong>2. Protocol:</strong> saliency from <em>{explainer_label.split(' —')[0]}</em>; masked pixels filled with
                <em>{fill_label.split(' —')[0].split(' (')[0].lower()}</em>; each step is compared with {result['n_controls']} controls that mask the
                same number of tissue pixels using the saliency map flipped and shifted to another location.
            </p>
            <div style="font-size:0.91rem; color:#1E293B; margin-bottom:0.55rem;">
                <strong>3. Step-by-step (change in {pred_class} probability):</strong>
                <ul style="margin-top:0.25rem; margin-bottom:0.35rem; padding-left:1.3rem;">{''.join(step_lines_html)}</ul>
            </div>
            <p style="font-size:0.91rem; color:#1E293B; margin-bottom:0.55rem;">
                <strong>4. Summary:</strong> deletion AUC {result['del_auc_sal']:.3f} (control {result['del_auc_ctrl']:.3f}),
                insertion AUC {result['ins_auc_sal']:.3f} (control {result['ins_auc_ctrl']:.3f}).
                Local Reliance Score <strong>{fmt_pp(result['lrs_pp'])}</strong>. {desc}
                Saliency mass on tissue: {result['on_tissue_pct']:.0f}% (tissue area {result['tissue_chance_pct']:.0f}%).
            </p>
            {fragile_html}
            <p style="font-size:0.91rem; color:#1E293B; margin-bottom:0.55rem;">{geom_html}</p>
            <div style="background-color:#F1F5F9; border-left:4px solid #64748B; padding:0.65rem 0.9rem;
                        border-radius:4px; font-size:0.90rem; color:#1E293B;">{cmp_html}</div>
        </div>
    """

    text_report = (
        "====================================================================\n"
        f"MM803 GI-XAI LOCAL-INFERENCE REPORT ({short_model})\n"
        "====================================================================\n"
        f"1. PREDICTION: {pred_class} at {p0:.2f}%\n"
        f"2. PROTOCOL: explainer = {explainer_label}; fill = {fill_label}; "
        f"{result['n_controls']} shape-matched shifted controls per step; percentages are of tissue pixels.\n"
        "3. STEP-BY-STEP (change in predicted-class probability, percentage points):\n"
        + "\n".join(step_lines_txt) + "\n"
        f"4. SUMMARY: deletion AUC {result['del_auc_sal']:.3f} (control {result['del_auc_ctrl']:.3f}); "
        f"insertion AUC {result['ins_auc_sal']:.3f} (control {result['ins_auc_ctrl']:.3f}); "
        f"Local Reliance Score {result['lrs_pp']:+.1f} pp -> {title}\n"
        f"   Saliency on tissue {result['on_tissue_pct']:.0f}% (tissue area {result['tissue_chance_pct']:.0f}%).\n"
        + (f"   Note: control masking alone drops {s15['drop_ctrl_pp']:.1f} pp at 15%; model is generally masking-sensitive.\n" if fragile else "")
        + f"{geom_txt}\n{cmp_txt}\n"
        f"Verdict thresholds: strong >= {LRS_STRONG_PP:.0f} pp, moderate >= {LRS_MODERATE_PP:.0f} pp, none within +/-{LRS_MODERATE_PP:.0f} pp.\n"
        "Single-frame result. Claims about architectures require the dataset benchmark.\n"
        "====================================================================\n"
    )
    return html_report, text_report


# ------------------------------------------------------------------------------
# Dataset-level benchmark (usable from Streamlit and from the command line)
# ------------------------------------------------------------------------------
def select_benchmark_samples(split="val", n_per_class=4, seed=0):
    ds = UnifiedGIFineTuneDataset(mode="2D", split=split)
    if ds.use_synthetic or not ds.samples:
        return [], ds.classes
    rng = np.random.default_rng(seed)
    by_cls = {}
    for path, lbl in ds.samples:
        by_cls.setdefault(lbl, []).append(path)
    chosen = []
    for lbl in sorted(by_cls):
        paths = sorted(by_cls[lbl])
        take = min(n_per_class, len(paths))
        for j in rng.choice(len(paths), size=take, replace=False):
            chosen.append((paths[int(j)], lbl))
    return chosen, ds.classes


def run_local_inference_benchmark(models, samples, class_names, device, method="ig", fill="blur",
                                  n_controls=6, only_all_correct=True, progress=None, seed=0):
    """
    models: dict short_name -> model. samples: list of (path, label).
    Returns (per_image_rows, summary) where summary holds per-model stats, mean curves and paired tests.
    """
    images = [load_rgb_224(p) for p, _ in samples]
    labels = [int(l) for _, l in samples]

    # Pass 1: predictions (accuracy on the full sample, and the shared evaluation set)
    preds = {}
    for name, m in models.items():
        preds[name] = model_probs(m, images, device)
    acc = {n: 100.0 * float(np.mean(np.argmax(p, 1) == np.array(labels))) for n, p in preds.items()}
    if only_all_correct:
        keep = [i for i in range(len(images)) if all(int(np.argmax(preds[n][i])) == labels[i] for n in models)]
    else:
        keep = list(range(len(images)))

    rows = []
    curves = {n: {"del_sal": [], "del_ctrl": [], "ins_sal": [], "ins_ctrl": []} for n in models}
    total = max(1, len(keep) * len(models))
    done = 0
    for i in keep:
        for name, m in models.items():
            pred = int(np.argmax(preds[name][i]))
            sal = compute_saliency(m, images[i], pred, device, method=method, fill=fill)
            r = evaluate_local_reliance(m, images[i], pred, sal, device, class_names, fill=fill,
                                        n_controls=n_controls, seed=seed + i)
            s15 = step_at(r, 15)
            rows.append({
                "model": name,
                "image": os.path.basename(samples[i][0]),
                "true": class_names[labels[i]],
                "pred": class_names[pred],
                "p0": r["p0"],
                "del_auc_sal": r["del_auc_sal"],
                "del_auc_ctrl": r["del_auc_ctrl"],
                "ins_auc_sal": r["ins_auc_sal"],
                "ins_auc_ctrl": r["ins_auc_ctrl"],
                "del_gain_pp": r["del_gain_pp"],
                "ins_gain_pp": r["ins_gain_pp"],
                "lrs_pp": r["lrs_pp"],
                "drop15_sal_pp": s15["drop_sal_pp"],
                "drop15_ctrl_pp": s15["drop_ctrl_pp"],
                "gain15_pp": s15["gain_pp"],
                "on_tissue_pct": r["on_tissue_pct"],
                "tissue_chance_pct": r["tissue_chance_pct"],
            })
            for k_src, k_dst in (("del_sal_curve", "del_sal"), ("del_ctrl_curve", "del_ctrl"),
                                 ("ins_sal_curve", "ins_sal"), ("ins_ctrl_curve", "ins_ctrl")):
                curves[name][k_dst].append(r[k_src])
            done += 1
            if progress:
                progress(done / total, f"{name}: image {keep.index(i) + 1}/{len(keep)}")

    summary_rows = []
    for name in models:
        mr = [r for r in rows if r["model"] == name]
        lrs = [r["lrs_pp"] for r in mr]
        mean, lo, hi = bootstrap_ci(lrs, seed=seed)
        summary_rows.append({
            "Architecture": name,
            "Accuracy on sample (%)": acc[name],
            "n": len(mr),
            "LRS mean (pp)": mean,
            "LRS 95% CI low": lo,
            "LRS 95% CI high": hi,
            "Deletion gain (pp)": float(np.mean([r["del_gain_pp"] for r in mr])) if mr else float("nan"),
            "Insertion gain (pp)": float(np.mean([r["ins_gain_pp"] for r in mr])) if mr else float("nan"),
            "Drop@15% salient (pp)": float(np.mean([r["drop15_sal_pp"] for r in mr])) if mr else float("nan"),
            "Drop@15% control (pp)": float(np.mean([r["drop15_ctrl_pp"] for r in mr])) if mr else float("nan"),
            "Saliency on tissue (%)": float(np.mean([r["on_tissue_pct"] for r in mr])) if mr else float("nan"),
        })

    test_lines, tests = [], []
    gvit_names = sorted([n for n in models if n.lower().startswith("gvit")], key=lambda n: "v2" not in n.lower())
    if gvit_names and len(keep) >= 2:
        g = gvit_names[0]
        g_lrs = {r["image"]: r["lrs_pp"] for r in rows if r["model"] == g}
        raw = []
        for other in models:
            if other == g:
                continue
            o_lrs = {r["image"]: r["lrs_pp"] for r in rows if r["model"] == other}
            common = sorted(set(g_lrs) & set(o_lrs))
            diff, p = paired_permutation_test([g_lrs[k] for k in common], [o_lrs[k] for k in common], seed=seed)
            raw.append((other, diff, p, len(common)))
        adj = holm_correction([t[2] for t in raw]) if raw else []
        for (other, diff, p, n), pa in zip(raw, adj):
            tests.append({"comparison": f"{g} - {other}", "mean_diff_pp": diff, "p_raw": p, "p_holm": pa, "n": n})
            verdict = "higher" if diff > 0 else "lower"
            sig = "significant" if pa < 0.05 else "not significant"
            test_lines.append(
                f"{g} LRS is {abs(diff):.1f} pp {verdict} than {other} (paired permutation test, n={n}, Holm-adjusted p={pa:.3g}: {sig} at 0.05)"
            )

    mean_curves = {
        n: {k: (np.mean(np.array(v), axis=0).tolist() if v else []) for k, v in c.items()} for n, c in curves.items()
    }
    summary = {
        "rows": summary_rows,
        "tests": tests,
        "test_lines": test_lines,
        "curves": mean_curves,
        "fractions": [0.0] + list(CURVE_FRACTIONS),
        "n_sampled": len(images),
        "n_evaluated": len(keep),
        "protocol": f"{method.upper()} saliency, {fill} fill, {n_controls} controls, "
                    f"{'frames correctly classified by all models' if only_all_correct else 'all sampled frames'}",
    }
    return rows, summary


def run_lesion_mask_benchmark(models, image_dir, mask_dir, target_idx, class_names, device, n_images=40,
                              method="ig", fill="blur", n_controls=6, exclude_names=None, progress=None, seed=0):
    """
    Ground-truth lesion test (e.g. Kvasir-SEG images + masks) for the target class (e.g. 'polyps').
      * Explainer-free: blur the lesion vs blur shifted lesion-shaped regions -> lesion necessity gain (pp);
        keep only the lesion vs keep only a shifted region -> lesion sufficiency gain (pp).
      * Explainer-based: share of saliency inside the lesion vs lesion area (chance), and pointing-game hit.
    """
    exts = (".jpg", ".jpeg", ".png")
    names = sorted(f for f in os.listdir(image_dir) if f.lower().endswith(exts))
    excluded = 0
    if exclude_names:
        before = len(names)
        names = [n for n in names if os.path.splitext(n)[0] not in exclude_names]
        excluded = before - len(names)
    pairs = []
    for n in names:
        stem = os.path.splitext(n)[0]
        mpath = next((os.path.join(mask_dir, stem + e) for e in exts if os.path.exists(os.path.join(mask_dir, stem + e))), None)
        if mpath:
            pairs.append((os.path.join(image_dir, n), mpath))
    rng = np.random.default_rng(seed)
    if len(pairs) > n_images:
        pairs = [pairs[int(i)] for i in sorted(rng.choice(len(pairs), size=n_images, replace=False))]

    rows = []
    total = max(1, len(pairs) * len(models))
    done = 0
    for pi, (ip, mp) in enumerate(pairs):
        img = load_rgb_224(ip)
        with Image.open(mp) as mi:
            lesion = np.array(mi.convert("L").resize((224, 224), Image.Resampling.NEAREST)) > 127
        valid = get_valid_region(img)
        lesion &= valid
        if lesion.sum() < 30:
            continue
        fill_img = make_fill_image(img, fill)
        # Area-matched controls: shifted lesion shape, re-thresholded to the same number of tissue pixels
        lesion_frac = float(lesion.sum()) / float(valid.sum())
        ctrl = []
        for cmap in shifted_control_maps(lesion.astype(np.float32), n_controls, seed=seed + pi):
            ctrl.append(top_fraction_mask(cv2.GaussianBlur(cmap, (0, 0), 5.0), valid, lesion_frac))
        batch = [img, composite_with_fill(img, fill_img, lesion), composite_with_fill(img, fill_img, valid & ~lesion)]
        for c in ctrl:
            batch += [composite_with_fill(img, fill_img, c), composite_with_fill(img, fill_img, valid & ~c)]
        for name, m in models.items():
            pr = model_probs(m, batch, device)[:, target_idx]
            p0 = float(pr[0])
            nec = (p0 - float(pr[1])) * 100.0 - (p0 - float(np.mean(pr[3::2]))) * 100.0
            suf = (float(pr[2]) - float(np.mean(pr[4::2]))) * 100.0
            sal = compute_saliency(m, img, target_idx, device, method=method, fill=fill)
            in_mass = 100.0 * float((sal * lesion).sum()) / (float((sal * valid).sum()) + 1e-12)
            peak = np.unravel_index(np.argmax(sal * valid), sal.shape)
            rows.append({
                "model": name,
                "image": os.path.basename(ip),
                "p_target": p0,
                "lesion_area_pct": 100.0 * float(lesion.sum()) / float(valid.sum()),
                "necessity_gain_pp": nec,
                "sufficiency_gain_pp": suf,
                "saliency_in_lesion_pct": in_mass,
                "pointing_hit": int(lesion[peak]),
            })
            done += 1
            if progress:
                progress(done / total, f"{name}: lesion image {pi + 1}/{len(pairs)}")

    summary_rows = []
    for name in models:
        mr = [r for r in rows if r["model"] == name]
        nec = bootstrap_ci([r["necessity_gain_pp"] for r in mr], seed=seed)
        suf = bootstrap_ci([r["sufficiency_gain_pp"] for r in mr], seed=seed)
        summary_rows.append({
            "Architecture": name,
            "n": len(mr),
            "Necessity gain (pp)": nec[0], "Nec. 95% CI": f"[{nec[1]:+.1f}, {nec[2]:+.1f}]",
            "Sufficiency gain (pp)": suf[0], "Suf. 95% CI": f"[{suf[1]:+.1f}, {suf[2]:+.1f}]",
            "Saliency in lesion (%)": float(np.mean([r["saliency_in_lesion_pct"] for r in mr])) if mr else float("nan"),
            "Lesion area (chance, %)": float(np.mean([r["lesion_area_pct"] for r in mr])) if mr else float("nan"),
            "Pointing game (%)": 100.0 * float(np.mean([r["pointing_hit"] for r in mr])) if mr else float("nan"),
        })

    test_lines = []
    gvit_names = sorted([n for n in models if n.lower().startswith("gvit")], key=lambda n: "v2" not in n.lower())
    if gvit_names:
        g = gvit_names[0]
        for metric in ("necessity_gain_pp", "saliency_in_lesion_pct"):
            gv = {r["image"]: r[metric] for r in rows if r["model"] == g}
            raw = []
            for other in models:
                if other == g:
                    continue
                ov = {r["image"]: r[metric] for r in rows if r["model"] == other}
                common = sorted(set(gv) & set(ov))
                diff, p = paired_permutation_test([gv[k] for k in common], [ov[k] for k in common], seed=seed)
                raw.append((other, diff, p, len(common)))
            adj = holm_correction([t[2] for t in raw]) if raw else []
            for (other, diff, p, n), pa in zip(raw, adj):
                test_lines.append(f"{metric}: {g} - {other} = {diff:+.1f} (n={n}, Holm p={pa:.3g})")

    return rows, {"rows": summary_rows, "test_lines": test_lines, "n_pairs": len(pairs), "excluded": excluded}


def write_csv(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot_benchmark_figure(summary):
    palette = {"GViT-v2-Base": "#DC2626", "GViT-Base": "#16A34A", "ViT-Base": "#004B87", "Swin-Base": "#7C3AED", "ConvNeXt-Tiny": "#D97706"}
    xs = np.array(summary["fractions"]) * 100.0
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15.5, 4.3), dpi=150)
    fig.patch.set_facecolor("white")
    for name, c in summary["curves"].items():
        if not c["del_sal"]:
            continue
        col = palette.get(name, "#334155")
        a1.plot(xs, c["del_sal"], color=col, lw=2.2, marker="o", ms=3.5, label=f"{name} salient")
        a1.plot(xs, c["del_ctrl"], color=col, lw=1.4, ls="--", label=f"{name} control")
        a2.plot(xs, c["ins_sal"], color=col, lw=2.2, marker="o", ms=3.5, label=f"{name} salient")
        a2.plot(xs, c["ins_ctrl"], color=col, lw=1.4, ls="--", label=f"{name} control")
    a1.set_title("Deletion: lower solid vs dashed = more local", fontweight="bold", color="#004B87")
    a1.set_xlabel("Tissue pixels blurred (%)")
    a1.set_ylabel("Probability / unmasked probability")
    a2.set_title("Insertion: higher solid vs dashed = more local", fontweight="bold", color="#004B87")
    a2.set_xlabel("Tissue pixels kept sharp (%)")
    for a in (a1, a2):
        a.grid(True, ls="--", alpha=0.45)
        a.legend(fontsize=7, ncol=2)

    names = [r["Architecture"] for r in summary["rows"]]
    means = [r["LRS mean (pp)"] for r in summary["rows"]]
    lo = [m - r["LRS 95% CI low"] for m, r in zip(means, summary["rows"])]
    hi = [r["LRS 95% CI high"] - m for m, r in zip(means, summary["rows"])]
    a3.bar(names, means, yerr=[lo, hi], capsize=5, color=[palette.get(n, "#334155") for n in names], edgecolor="#1E293B", width=0.55)
    a3.axhline(0, color="#475569", lw=1)
    a3.set_title("Local Reliance Score (mean, 95% bootstrap CI)", fontweight="bold", color="#004B87")
    a3.set_ylabel("pp")
    a3.grid(axis="y", ls="--", alpha=0.45)
    fig.tight_layout()
    return fig


# ==============================================================================
# 7. SYNTHETIC 3D GI DATASET WITH LESION GROUND TRUTH
# ------------------------------------------------------------------------------
# Layout (read by UnifiedGIFineTuneDataset(mode="3D")):
#   gi3d-synthetic/<split>/<class>/<sample>/view_00.png ... view_11.png, meta.npz
# meta.npz: vertices (normalised), faces, lesion_vertex_mask (bool per vertex),
#           view_lesion_masks (12 x 224 x 224, bit-packed on the last axis).
# ==============================================================================
SPLIT_SEEDS = {"train": 11, "val": 22, "test": 33}


def _rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)


def _rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)


def _make_3d_sample(job):
    out_root, cls_name, cls_idx, split, idx, seed = job
    sdir = os.path.join(out_root, split, cls_name, f"{split}_{cls_idx}_{idx:05d}")
    if os.path.exists(os.path.join(sdir, "meta.npz")):
        return sdir
    rng = np.random.default_rng([seed, SPLIT_SEEDS[split], cls_idx, idx])
    eng = Organ3DVisualizerEngine(num_views=12, img_size=224)
    verts, faces, lmask = eng.generate_3d_gi_pathology(cls_name, rng=rng, return_lesion=True)
    rot = _rot_x(rng.uniform(-0.25, 0.25)) @ _rot_y(rng.uniform(-np.pi, np.pi))
    verts = eng.normalize_vertices(verts @ rot.T).astype(np.float32)
    views, _, vmasks = eng.render_12_views(verts, faces, vertex_mask=lmask)
    os.makedirs(sdir, exist_ok=True)
    for vi, im in enumerate(views):
        Image.fromarray(im).save(os.path.join(sdir, f"view_{vi:02d}.png"))
    np.savez_compressed(
        os.path.join(sdir, "meta.npz"),
        vertices=verts,
        faces=faces,
        lesion_vertex_mask=lmask,
        view_lesion_masks=np.packbits(np.stack(vmasks, axis=0), axis=-1),
        cls=np.array(cls_name),
    )
    return sdir


def generate_synthetic_3d_dataset(out_root="gi3d-synthetic", per_class=160, val_per_class=None,
                                  test_per_class=None, seed=0, workers=4):
    val_pc = val_per_class if val_per_class is not None else max(4, per_class // 4)
    test_pc = test_per_class if test_per_class is not None else max(4, per_class // 4)
    jobs = []
    for split, n in (("train", per_class), ("val", val_pc), ("test", test_pc)):
        for ci, cls in enumerate(TARGET_CLASSES_3D_DEFAULT):
            for i in range(n):
                jobs.append((out_root, cls, ci, split, i, seed))
    print(f"Generating {len(jobs)} 3D samples into '{out_root}/' "
          f"(train {per_class}, val {val_pc}, test {test_pc} per class; {workers} workers) ...", flush=True)
    t0 = time.time()
    if workers > 1:
        import multiprocessing as mp
        with mp.Pool(workers) as pool:
            for k, _ in enumerate(pool.imap_unordered(_make_3d_sample, jobs, chunksize=4), start=1):
                if k % 20 == 0 or k == len(jobs):
                    print(f"  {k}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    else:
        for k, job in enumerate(jobs, start=1):
            _make_3d_sample(job)
            if k % 20 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(out_root, "DATASET_INFO.txt"), "w") as f:
        f.write(
            "Synthetic 3D GI dataset generated by gi_2d_3d_workstation_V5.py --make-3d-data\n"
            f"classes: {TARGET_CLASSES_3D_DEFAULT}\nper class: train {per_class}, val {val_pc}, test {test_pc}\n"
            f"seed: {seed}\nProcedural tubular meshes with randomised lesion position/size/depth, folds, radius,\n"
            "centreline and pose. meta.npz holds the per-vertex and per-view lesion ground truth.\n"
            "These are NOT patient scans; report results as synthetic.\n"
        )
    print(f"Done in {time.time() - t0:.0f}s.", flush=True)


# ==============================================================================
# 7b. REAL DATA: ENDOSCOPY VIDEO CLIPS (HyperKvasir videos, PolypGen sequences)
# ------------------------------------------------------------------------------
# A clip of 12 real frames replaces the 12 rendered views, so the same multi-view
# models (frame encoder + attention pooling over frames) train on real data.
# Output layout is the same as the synthetic set, so --train / --benchmark-3d
# work unchanged with --data-3d <clips folder>:
#   <out>/<split>/<class>/<video>_c<k>/f_00.jpg ... f_11.jpg  [+ meta.npz with masks]
# Splits are made per VIDEO / SEQUENCE (never per clip), so frames of one video
# never appear in both training and test.
# ==============================================================================
VIDEO_EXTS = (".avi", ".mp4", ".mov", ".mkv", ".mpg", ".mpeg")


def _norm_label(s):
    out = "".join(ch if ch.isalnum() else "-" for ch in str(s).strip().lower())
    while "--" in out:
        out = out.replace("--", "-")
    return out.strip("-")


def _split_groups(groups_by_class, val_frac, test_frac, seed):
    """groups_by_class: {class: [group ids]} -> {group id: split}, stratified per class."""
    rng = np.random.default_rng(seed)
    assign = {}
    for cls in sorted(groups_by_class):
        g = sorted(groups_by_class[cls])
        rng.shuffle(g)
        n = len(g)
        n_test = max(1, int(round(test_frac * n))) if n >= 3 else 0
        n_val = max(1, int(round(val_frac * n))) if n >= 3 else 0
        for i, gid in enumerate(g):
            assign[gid] = "test" if i < n_test else ("val" if i < n_test + n_val else "train")
    return assign


def _clip_is_usable(frames_bgr, dark_thresh=20.0):
    """Rejects clips that are mostly black (scope outside the body / transition frames)."""
    dark = sum(1 for f in frames_bgr if float(f.mean()) < dark_thresh)
    return dark <= len(frames_bgr) // 3


def _extract_video_clips(job):
    vpath, out_dirs, n_clips, n_frames, stride, size = job
    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        return vpath, 0, "cannot open"
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    span = (n_frames - 1) * stride + 1
    if total <= 0:
        # Some AVI files report no frame count: count by grabbing
        while cap.grab():
            total += 1
        cap.release()
        cap = cv2.VideoCapture(vpath)
    if total < span:
        stride = max(1, (total - 1) // max(1, n_frames - 1))
        span = (n_frames - 1) * stride + 1
        if total < span:
            cap.release()
            return vpath, 0, f"too short ({total} frames)"
    starts = sorted(set(np.linspace(0, total - span, n_clips).round().astype(int).tolist()))
    wanted = {}
    for ci, st0 in enumerate(starts):
        for fi in range(n_frames):
            wanted.setdefault(st0 + fi * stride, []).append((ci, fi))
    frames = {ci: [None] * n_frames for ci in range(len(starts))}
    last = max(wanted)
    idx = 0
    while idx <= last:
        if idx in wanted:
            ok, fr = cap.read()
            if not ok:
                break
            fr = cv2.resize(fr, (size, size), interpolation=cv2.INTER_AREA)
            for ci, fi in wanted[idx]:
                frames[ci][fi] = fr
        elif not cap.grab():
            break
        idx += 1
    cap.release()
    written = 0
    for ci in range(len(starts)):
        fr = frames[ci]
        if any(f is None for f in fr) or not _clip_is_usable(fr):
            continue
        cdir = out_dirs[ci] if ci < len(out_dirs) else None
        if cdir is None:
            continue
        os.makedirs(cdir, exist_ok=True)
        for fi, f in enumerate(fr):
            cv2.imwrite(os.path.join(cdir, f"f_{fi:02d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
        written += 1
    return vpath, written, "ok"


def prepare_video_clips(video_dir, labels_csv=None, out_root="hyperkvasir-clips", id_col=None, label_col=None,
                        clips_per_video=8, frames_per_clip=12, frame_stride=6, min_videos=6, include=None,
                        class_map=None, val_frac=0.15, test_frac=0.15, seed=0, workers=4, size=224):
    """
    Cuts fixed-length clips out of labelled endoscopy videos (e.g. HyperKvasir labeled-videos).
    Labels come from `labels_csv` (video id + finding columns, auto-detected) or, without a CSV,
    from each video's parent folder name. `class_map` = JSON file {"substring or regex": "class"}
    to merge raw findings into project classes; `include` keeps only the listed classes.
    """
    import re
    import json
    vids = {}
    for dp, _, fs in os.walk(video_dir):
        for f in fs:
            if f.lower().endswith(VIDEO_EXTS):
                vids[os.path.splitext(f)[0]] = os.path.join(dp, f)
    if not vids:
        sys.exit(f"No video files ({', '.join(VIDEO_EXTS)}) found under {video_dir}")

    raw = {}
    if labels_csv:
        with open(labels_csv, newline="", encoding="utf-8-sig") as f:
            sample = f.read(4096)
            f.seek(0)
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
            reader = csv.DictReader(f, dialect=dialect)
            cols = reader.fieldnames or []
            lower = {c.lower().replace(" ", "").replace("_", ""): c for c in cols}

            def _pick(cands):
                for k in cands:  # exact match first, then prefix (HyperKvasir: "Video file", "Finding 1")
                    if k in lower:
                        return lower[k]
                for k in cands:
                    hit = next((orig for norm, orig in lower.items() if norm.startswith(k)), None)
                    if hit:
                        return hit
                return None

            idc = id_col or _pick(("videofile", "videoid", "video", "filename", "file", "id", "name"))
            lbc = label_col or _pick(("finding", "label", "class", "category"))
            print(f"CSV columns: {cols} -> id column '{idc}', label column '{lbc}'")
            if not idc or not lbc:
                sys.exit("Could not detect the id/label columns: pass --id-col and --label-col.")
            for row in reader:
                vid = os.path.splitext(os.path.basename(str(row[idc]).strip()))[0]
                if vid in vids:
                    raw[vid] = str(row[lbc]).strip()
        missing = len(vids) - len(raw)
        if missing:
            print(f"Note: {missing} video files have no row in the CSV and are ignored.")
    else:
        raw = {vid: os.path.basename(os.path.dirname(p)) for vid, p in vids.items()}

    rules = []
    if class_map:
        with open(class_map, encoding="utf-8") as f:
            rules = [(re.compile(k, re.IGNORECASE), _norm_label(v)) for k, v in json.load(f).items()]

    def map_label(lbl):
        for rx, cls in rules:
            if rx.search(lbl):
                return cls
        return None if rules else _norm_label(lbl)

    by_class = {}
    for vid, lbl in raw.items():
        cls = map_label(lbl)
        if cls and (not include or cls in [_norm_label(c) for c in include]):
            by_class.setdefault(cls, []).append(vid)
    print("Videos per class (before the minimum filter):")
    for cls in sorted(by_class, key=lambda c: -len(by_class[c])):
        print(f"  {cls:<40} {len(by_class[cls])}")
    by_class = {c: v for c, v in by_class.items() if len(v) >= min_videos}
    if len(by_class) < 2:
        sys.exit(f"Fewer than 2 classes have >= {min_videos} videos. Lower --min-videos or merge findings with --class-map.")
    print(f"Kept {len(by_class)} classes with >= {min_videos} videos: {sorted(by_class)}")

    assign = _split_groups(by_class, val_frac, test_frac, seed)
    jobs, manifest = [], []
    for cls, vlist in by_class.items():
        for vid in vlist:
            split = assign[vid]
            out_dirs = [os.path.join(out_root, split, cls, f"{_norm_label(vid)}_c{k:02d}") for k in range(clips_per_video)]
            jobs.append((vids[vid], out_dirs, clips_per_video, frames_per_clip, frame_stride, size))
            manifest.append({"video": vid, "raw_label": raw[vid], "class": cls, "split": split})
    os.makedirs(out_root, exist_ok=True)
    write_csv(os.path.join(out_root, "video_split_manifest.csv"), manifest)

    print(f"Extracting up to {clips_per_video} clips x {frames_per_clip} frames (stride {frame_stride}) "
          f"from {len(jobs)} videos with {workers} workers ...", flush=True)
    t0 = time.time()
    results = []
    if workers > 1:
        import multiprocessing as mp
        with mp.Pool(workers) as pool:
            for k, res in enumerate(pool.imap_unordered(_extract_video_clips, jobs), start=1):
                results.append(res)
                print(f"  [{k}/{len(jobs)}] {os.path.basename(res[0])}: {res[1]} clips ({res[2]}) {time.time() - t0:.0f}s", flush=True)
    else:
        for k, job in enumerate(jobs, start=1):
            res = _extract_video_clips(job)
            results.append(res)
            print(f"  [{k}/{len(jobs)}] {os.path.basename(res[0])}: {res[1]} clips ({res[2]}) {time.time() - t0:.0f}s", flush=True)

    counts = {}
    for split in ("train", "val", "test"):
        for cls in by_class:
            d = os.path.join(out_root, split, cls)
            counts[(split, cls)] = len([e for e in os.scandir(d) if e.is_dir()]) if os.path.isdir(d) else 0
    print("\nClips written (split x class):")
    for cls in sorted(by_class):
        print(f"  {cls:<40} train {counts[('train', cls)]:>5}  val {counts[('val', cls)]:>4}  test {counts[('test', cls)]:>4}")
    with open(os.path.join(out_root, "DATASET_INFO.txt"), "w") as f:
        f.write(f"Real endoscopy clips from {video_dir} (labels: {labels_csv or 'folder names'})\n"
                f"{frames_per_clip} frames per clip, stride {frame_stride}, up to {clips_per_video} clips per video\n"
                f"split per video (val {val_frac}, test {test_frac}, seed {seed}); see video_split_manifest.csv\n"
                "Note: a video's label applies to the whole video, so some clips may not show the finding.\n")


def prepare_frame_sequences(seq_root, label, out_root="polypgen-clips", images_subdir="images", masks_subdir="masks",
                            frames_per_clip=12, frame_stride=1, val_frac=0.15, test_frac=0.15, seed=0, size=224):
    """
    Frame sequences with optional per-frame lesion masks (e.g. PolypGen sequence data).
    Expected layout: <seq_root>/<sequence>/<images_subdir>/*.jpg|png and, optionally,
    <seq_root>/<sequence>/<masks_subdir>/<same stem>[_mask].jpg|png.
    Each sequence is cut into non-overlapping clips of `frames_per_clip` consecutive frames.
    Masks are stored in meta.npz so --benchmark-3d can score localisation against them.
    """
    seqs = sorted(e.path for e in os.scandir(seq_root) if e.is_dir() and os.path.isdir(os.path.join(e.path, images_subdir)))
    if not seqs:
        sys.exit(f"No '<sequence>/{images_subdir}/' folders under {seq_root}. Pass --images-subdir / --masks-subdir.")
    cls = _norm_label(label)
    assign = _split_groups({cls: [os.path.basename(s) for s in seqs]}, val_frac, test_frac, seed)
    total = 0
    for sp in seqs:
        name = os.path.basename(sp)
        frames = list_frames(os.path.join(sp, images_subdir))
        mdir = os.path.join(sp, masks_subdir)
        masks = {}
        if os.path.isdir(mdir):
            for mp_ in list_frames(mdir):
                stem = os.path.splitext(os.path.basename(mp_))[0]
                for suf in ("_mask", "-mask", "_seg", "_gt"):
                    if stem.endswith(suf):
                        stem = stem[: -len(suf)]
                masks[stem] = mp_
        span = (frames_per_clip - 1) * frame_stride + 1
        n_written = 0
        for c0 in range(0, len(frames) - span + 1, span):
            idxs = [c0 + i * frame_stride for i in range(frames_per_clip)]
            cdir = os.path.join(out_root, assign[name], cls, f"{_norm_label(name)}_c{n_written:03d}")
            os.makedirs(cdir, exist_ok=True)
            mstack, have_mask = [], False
            for fi, ix in enumerate(idxs):
                img = cv2.imread(frames[ix])
                cv2.imwrite(os.path.join(cdir, f"f_{fi:02d}.jpg"), cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA),
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                stem = os.path.splitext(os.path.basename(frames[ix]))[0]
                if stem in masks:
                    m = cv2.imread(masks[stem], cv2.IMREAD_GRAYSCALE)
                    mstack.append(cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST) > 127)
                    have_mask = True
                else:
                    mstack.append(np.zeros((size, size), dtype=bool))
            if have_mask:
                np.savez_compressed(os.path.join(cdir, "meta.npz"),
                                    view_lesion_masks=np.packbits(np.stack(mstack, axis=0), axis=-1))
            n_written += 1
        total += n_written
        print(f"  {name} -> {assign[name]}: {len(frames)} frames, {len(masks)} masks, {n_written} clips", flush=True)
    print(f"Wrote {total} clips of class '{cls}' into {out_root}/")


# ------------------------------------------------------------------------------
# Confident-clip selection (training split only)
# ------------------------------------------------------------------------------
# Video labels apply to the whole video, but many clips do not show the finding
# (scope moving, a different stage of the procedure). A trained 2D Kvasir model
# scores many candidate clips per TRAINING video and only the clips where the
# video's own finding is most visible are kept. Validation and test clips are
# copied unchanged, so evaluation stays identical and unbiased.
# ------------------------------------------------------------------------------
def _read_candidate_clips(vpath, n_clips, n_frames, stride, size=224):
    """Evenly spaced candidate clips: list of (start_frame, [BGR frames]). One sequential pass over the video."""
    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        while cap.grab():
            total += 1
        cap.release()
        cap = cv2.VideoCapture(vpath)
    span = (n_frames - 1) * stride + 1
    if total < span:
        stride = max(1, (total - 1) // max(1, n_frames - 1))
        span = (n_frames - 1) * stride + 1
        if total < span:
            cap.release()
            return []
    starts = sorted(set(np.linspace(0, total - span, n_clips).round().astype(int).tolist()))
    wanted = {}
    for ci, st0 in enumerate(starts):
        for fi in range(n_frames):
            wanted.setdefault(st0 + fi * stride, []).append((ci, fi))
    frames = {ci: [None] * n_frames for ci in range(len(starts))}
    idx, last = 0, max(wanted)
    while idx <= last:
        if idx in wanted:
            ok, fr = cap.read()
            if not ok:
                break
            fr = cv2.resize(fr, (size, size), interpolation=cv2.INTER_AREA)
            for ci, fi in wanted[idx]:
                frames[ci][fi] = fr
        elif not cap.grab():
            break
        idx += 1
    cap.release()
    return [(starts[ci], fr) for ci, fr in frames.items() if all(f is not None for f in fr) and _clip_is_usable(fr)]


def _finding_score(probs2d, classes2d, video_cls):
    """Per-frame evidence for the video's class from the 2D model (None if the class has no 2D counterpart)."""
    idx = {c: i for i, c in enumerate(classes2d)}
    if video_cls in idx:
        return probs2d[:, idx[video_cls]]
    if video_cls.startswith("normal"):
        findings = [idx[c] for c in classes2d if not c.startswith("normal")]
        return 1.0 - probs2d[:, findings].sum(axis=1)
    return None


def select_confident_clips(videos_root, src_clips, out_root, scorer, scorer_classes, device, candidates=40, keep=8,
                           frames_per_clip=12, stride=6, workers=6, batch=96):
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    manifest = os.path.join(src_clips, "video_split_manifest.csv")
    if not os.path.exists(manifest):
        sys.exit(f"{manifest} not found: run --prepare-video-clips first (the split is reused from it).")
    with open(manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    vids = {}
    for dp, _, fs in os.walk(videos_root):
        for fn in fs:
            if fn.lower().endswith(VIDEO_EXTS):
                vids[os.path.splitext(fn)[0]] = os.path.join(dp, fn)

    os.makedirs(out_root, exist_ok=True)
    # val / test: identical copies of the original clips
    for split in ("val", "test"):
        src, dst = os.path.join(src_clips, split), os.path.join(out_root, split)
        if os.path.isdir(src) and not os.path.isdir(dst):
            shutil.copytree(src, dst)
    shutil.copy(manifest, os.path.join(out_root, "video_split_manifest.csv"))

    train_rows = [r for r in rows if r["split"] == "train" and r["video"] in vids]
    print(f"Scoring {candidates} candidate clips for each of {len(train_rows)} training videos, keeping the best {keep} ...",
          flush=True)
    scorer.eval()
    report, t0 = [], time.time()

    def load(r):
        return r, _read_candidate_clips(vids[r["video"]], candidates, frames_per_clip, stride)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, (r, clips) in enumerate(pool.map(load, train_rows), start=1):
            cls = r["class"]
            if not clips:
                print(f"  [{k}/{len(train_rows)}] {r['video']}: no usable clips", flush=True)
                continue
            flat = [clean_frame(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for _, fr in clips for f in fr]
            probs = []
            with torch.no_grad(), _amp_ctx(device):
                for i in range(0, len(flat), batch):
                    xb = batch_to_tensor(flat[i:i + batch], device)
                    probs.append(torch.softmax(scorer(xb).float(), dim=1).cpu().numpy())
            probs = np.concatenate(probs, axis=0)
            fs = _finding_score(probs, scorer_classes, cls)
            if fs is None:
                clip_scores = np.zeros(len(clips))
                order = np.linspace(0, len(clips) - 1, min(keep, len(clips))).round().astype(int)
            else:
                clip_scores = fs.reshape(len(clips), frames_per_clip).mean(axis=1)
                order = np.argsort(-clip_scores)[:keep]
            kept = set(int(o) for o in order)
            for rank, o in enumerate(sorted(kept)):
                start, fr = clips[o]
                cdir = os.path.join(out_root, "train", cls, f"{_norm_label(r['video'])}_c{rank:02d}")
                os.makedirs(cdir, exist_ok=True)
                for fi, f in enumerate(fr):
                    cv2.imwrite(os.path.join(cdir, f"f_{fi:02d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
            for o, (start, _) in enumerate(clips):
                report.append({"video": r["video"], "class": cls, "start_frame": start,
                               "score": float(clip_scores[o]), "kept": int(o in kept)})
            ks = [clip_scores[o] for o in kept]
            print(f"  [{k}/{len(train_rows)}] {cls:<24} {r['video'][:8]}: kept {len(kept)}/{len(clips)} "
                  f"(kept mean {np.mean(ks):.2f}, all mean {clip_scores.mean():.2f}) {time.time() - t0:.0f}s", flush=True)

    write_csv(os.path.join(out_root, "clip_selection_report.csv"), report)
    print("\nPer-class 2D-model evidence for the video's label (mean over clips):")
    for cls in sorted({r["class"] for r in report}):
        rr = [x for x in report if x["class"] == cls]
        allm = np.mean([x["score"] for x in rr])
        keptm = np.mean([x["score"] for x in rr if x["kept"]])
        print(f"  {cls:<24} all candidates {allm:.2f} -> kept {keptm:.2f}")
    with open(os.path.join(out_root, "DATASET_INFO.txt"), "w") as f:
        f.write(f"Confident-clip selection from {videos_root}: {candidates} candidates per training video, best {keep} kept "
                f"by a 2D scorer ({scorer_classes}). val/test copied unchanged from {src_clips}.\n")
    print(f"Done in {time.time() - t0:.0f}s -> {out_root}/")


# ==============================================================================
# 8. 3D MULTI-VIEW XAI BENCHMARK (SHARED EXPLAINER, LESION GROUND TRUTH)
# ------------------------------------------------------------------------------
# For every test mesh and every model, with Integrated Gradients on all 12 views
# at once (so the view-pooling layer is part of what is explained):
#   * Faithfulness (3D LRS): blur the top-k% of tissue pixels across all views
#     vs shape-matched shifted controls; deletion and insertion AUC gains.
#   * Localisation vs ground truth (lesion classes): saliency mass inside the
#     rendered lesion vs its area (chance), pointing game, and after back-
#     projection onto the mesh: vertex AUROC, top-k IoU, lesion energy share.
#   * Explainer-free lesion necessity / sufficiency (blur the true lesion vs
#     an equal-area shifted region).
#   * View-attention alignment: Spearman rho between view-pooling weights and
#     visible lesion area per view.
# The explained class is the TRUE class; by default only meshes that every model
# classifies correctly are scored, so all models are compared on the same set.
# ==============================================================================
def _amp_ctx(device):
    if device.type == "cuda":
        dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast("cuda", dtype=dt)
    import contextlib
    return contextlib.nullcontext()


def mv_tensor(views, device):
    return torch.stack([rgb_to_tensor(v) for v in views], dim=0).unsqueeze(0).to(device)


def model_probs_mv(model, view_sets, device, batch_size=4):
    outs = []
    with torch.no_grad(), _amp_ctx(device):
        for i in range(0, len(view_sets), batch_size):
            x = torch.cat([mv_tensor(vs, device) for vs in view_sets[i:i + batch_size]], dim=0)
            outs.append(torch.softmax(model(x).float(), dim=1).cpu().numpy())
    return np.concatenate(outs, axis=0)


def integrated_gradients_mv(model, views, target_idx, device, steps=16, batch_size=2, fill="blur"):
    """IG on the 12-view input (baseline = blurred views). Returns (V, 224, 224), normalised jointly over views."""
    x = mv_tensor(views, device)
    base = mv_tensor([make_fill_image(v, fill) for v in views], device)
    alphas = (torch.arange(steps, device=device, dtype=torch.float32) + 0.5) / steps
    total = torch.zeros_like(x)
    for i in range(0, steps, batch_size):
        a = alphas[i:i + batch_size].view(-1, 1, 1, 1, 1)
        xi = (base + a * (x - base)).detach().requires_grad_(True)
        with torch.enable_grad(), _amp_ctx(device):
            score = model(xi)[:, target_idx].float().sum()
        (g,) = torch.autograd.grad(score, xi)
        total += g.float().sum(dim=0, keepdim=True).detach()
    attr = ((x - base) * total / float(steps)).abs().sum(dim=2)[0].cpu().numpy().astype(np.float32)
    sal = np.stack([cv2.GaussianBlur(s, (0, 0), 3.0) for s in attr], axis=0)
    sal = np.maximum(sal - sal.min(), 0.0)
    return sal / (sal.max() + 1e-12)


def top_fraction_mask_mv(score_maps, valids, frac):
    """Top `frac` of tissue pixels pooled over all views (views that matter more get more pixels)."""
    vals = np.concatenate([s[v] for s, v in zip(score_maps, valids)]).astype(np.float64)
    k = max(1, int(round(frac * vals.size)))
    jitter = np.random.default_rng(0).random(vals.size) * 1e-9
    sel = np.zeros(vals.size, dtype=bool)
    sel[np.argsort(-(vals + jitter), kind="stable")[:k]] = True
    out, pos = [], 0
    for v in valids:
        n = int(v.sum())
        m = np.zeros(v.shape, dtype=bool)
        m[v] = sel[pos:pos + n]
        pos += n
        out.append(m)
    return out


def _mask_views(views, fills, masks):
    return [composite_with_fill(v, f, m) for v, f, m in zip(views, fills, masks)]


def evaluate_local_reliance_mv(model, views, target_idx, sal, device, fill="blur",
                               fractions=CURVE_FRACTIONS, n_controls=4, seed=0):
    valids = [get_valid_region(v) for v in views]
    fills = [make_fill_image(v, fill) for v in views]
    ctrl_src = [shifted_control_maps(sal[k], n_controls, seed=seed * 101 + k) for k in range(len(views))]
    sets = [views, _mask_views(views, fills, valids)]
    for f in fractions:
        dm = top_fraction_mask_mv(sal, valids, f)
        sets.append(_mask_views(views, fills, dm))
        sets.append(_mask_views(views, fills, [va & ~d for va, d in zip(valids, dm)]))
        for c in range(n_controls):
            cm = top_fraction_mask_mv([ctrl_src[k][c] for k in range(len(views))], valids, f)
            sets.append(_mask_views(views, fills, cm))
            sets.append(_mask_views(views, fills, [va & ~d for va, d in zip(valids, cm)]))
    p = model_probs_mv(model, sets, device)[:, target_idx]
    p0, p_empty = float(p[0]), float(p[1])
    norm = max(p0, 1e-8)
    del_s, ins_s, del_c, ins_c = [1.0], [p_empty / norm], [1.0], [p_empty / norm]
    i = 2
    for _ in fractions:
        del_s.append(p[i] / norm)
        ins_s.append(p[i + 1] / norm)
        i += 2
        dc, ic = [], []
        for _c in range(n_controls):
            dc.append(p[i] / norm)
            ic.append(p[i + 1] / norm)
            i += 2
        del_c.append(float(np.mean(dc)))
        ins_c.append(float(np.mean(ic)))
    del_gain = (_auc(fractions, del_c) - _auc(fractions, del_s)) * 100.0
    ins_gain = (_auc(fractions, ins_s) - _auc(fractions, ins_c)) * 100.0
    return {
        "p0": p0, "del_gain_pp": del_gain, "ins_gain_pp": ins_gain, "lrs_pp": 0.5 * (del_gain + ins_gain),
        "del_sal_curve": [float(v) for v in del_s], "del_ctrl_curve": del_c,
        "ins_sal_curve": [float(v) for v in ins_s], "ins_ctrl_curve": ins_c,
    }


def _rank_avg(a):
    a = np.asarray(a, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    sa = a[order]
    ranks = np.empty(a.size, dtype=np.float64)
    i = 0
    while i < a.size:
        j = i
        while j + 1 < a.size and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def _auroc(scores, labels):
    labels = np.asarray(labels, dtype=bool)
    pos, neg = int(labels.sum()), int((~labels).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    r = _rank_avg(scores)
    return float((r[labels].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def _spearman(a, b):
    ra, rb = _rank_avg(a), _rank_avg(b)
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def backproject_mean(projections, sal, img_size=224):
    """Vertex support = mean saliency over the views in which the vertex faces the camera (no priors)."""
    n = len(projections[0]["u"])
    acc = np.zeros(n, dtype=np.float64)
    cnt = np.zeros(n, dtype=np.float64)
    for k, pr in enumerate(projections):
        vis = pr["visible"]
        px = np.clip(pr["u"][vis].astype(np.int32), 0, img_size - 1)
        py = np.clip(pr["v"][vis].astype(np.int32), 0, img_size - 1)
        acc[vis] += sal[k][py, px]
        cnt[vis] += 1.0
    return (acc / np.maximum(cnt, 1.0)).astype(np.float32)


def load_3d_sample(sdir):
    """
    One multi-view (mesh) or multi-frame (video clip) sample.
    meta.npz is optional: 'view_lesion_masks' gives 2D lesion ground truth (meshes, PolypGen clips);
    'vertices'/'faces'/'lesion_vertex_mask' additionally enable the 3D surface metrics (meshes only).
    """
    vpaths = list_frames(sdir)[:12]
    s = {"dir": sdir, "views": [load_rgb_224(p) for p in vpaths], "has_masks": False, "has_mesh": False}
    mpath = os.path.join(sdir, "meta.npz")
    if os.path.exists(mpath):
        d = np.load(mpath)
        if "view_lesion_masks" in d.files:
            s["has_masks"] = True
            s["view_masks"] = np.unpackbits(d["view_lesion_masks"], axis=-1)[..., :224].astype(bool)[:len(vpaths)]
        if "vertices" in d.files:
            s.update({"has_mesh": True, "vertices": d["vertices"], "faces": d["faces"],
                      "lesion_v": d["lesion_vertex_mask"].astype(bool)})
    return s


def grad_x_input_mv(model, views, target_idx, device, x=None):
    """
    Gradient x Input on the multi-frame input: one forward + one backward pass, fast enough for
    live video. Returns (V, 224, 224) normalised jointly over frames (same format as IG).
    """
    if x is None:
        x = mv_tensor(views, device)
    xi = x.detach().clone().requires_grad_(True)
    with torch.enable_grad(), _amp_ctx(device):
        score = model(xi)[:, target_idx].float().sum()
    (g,) = torch.autograd.grad(score, xi)
    attr = (xi.detach() * g.float()).abs().sum(dim=2)[0].cpu().numpy().astype(np.float32)
    sal = np.stack([cv2.GaussianBlur(s, (0, 0), 3.0) for s in attr], axis=0)
    sal = np.maximum(sal - sal.min(), 0.0)
    return sal / (sal.max() + 1e-12)


def _token_layer(model):
    core = model.core
    return core.patch_embed if hasattr(core, "patch_embed") else core.stem


def token_attribution_mv(model, views, target_idx, device, x=None, return_extra=False):
    """
    Token-space Gradient x Input ("Gaussian attribution" for GViT): relevance of every input token for the
    target class, from one forward + one backward pass, mapped back to the image through the model's own
    tokenizer geometry -- the learned Gaussians for GViT / GViT-v2, the fixed patch grid for ViT, the stem
    grid for Swin / ConvNeXt. The same rule is applied to every model, so the maps are comparable.
    Returns (V, 224, 224) normalised jointly over frames (+ token relevances and logits if return_extra).
    """
    if x is None:
        x = mv_tensor(views, device)
    store = {}
    layer = _token_layer(model)
    h = layer.register_forward_hook(lambda mod, inp, out: store.__setitem__("t", out))
    try:
        xi = x.detach().clone().requires_grad_(True)
        with torch.enable_grad(), _amp_ctx(device):
            logits = model(xi)
            tok = store["t"]
            if target_idx is None:          # explain the predicted class
                target_idx = int(logits.detach().float().argmax(dim=1)[0])
            (g,) = torch.autograd.grad(logits[:, target_idx].float().sum(), tok)
    finally:
        h.remove()
    t, g = tok.detach().float(), g.float()
    if t.ndim == 3:                                   # (BV, N, C): ViT / GViT tokens
        rel = (t * g).sum(-1).abs()                   # (BV, N)
        weights = getattr(layer, "cached_weights", None)
        if getattr(model, "is_gvit", False) and weights is not None:
            maps = torch.bmm(rel.unsqueeze(1), weights.float()).squeeze(1)   # Gaussian splatting
        else:
            maps = rel
        side = int(round(math.sqrt(maps.shape[-1])))
        maps = maps.view(-1, side, side)
    elif t.shape[1] == t.shape[2]:                    # (BV, H, W, C): Swin, channels last
        rel = maps = (t * g).sum(-1).abs()
    else:                                             # (BV, C, H, W): ConvNeXt stem
        rel = maps = (t * g).sum(1).abs()
    sal = np.stack([cv2.GaussianBlur(cv2.resize(mm, (224, 224), interpolation=cv2.INTER_CUBIC), (0, 0), 3.0)
                    for mm in maps.cpu().numpy().astype(np.float32)], axis=0)
    sal = np.maximum(sal - sal.min(), 0.0)
    sal = sal / (sal.max() + 1e-12)
    if return_extra:
        return sal, rel.cpu().numpy(), logits.detach().float()
    return sal


def temporal_stability(sal, valids):
    """
    How smoothly an explanation moves through a clip: mean Pearson correlation of consecutive frame maps
    (on tissue present in both frames) and mean distance (px, 224 grid) between consecutive map peaks.
    Higher correlation / smaller jumps = less flicker. Frames are ~0.24 s apart, so true motion is small.
    """
    corrs, jumps, prev_peak = [], [], None
    for k in range(len(sal)):
        m = sal[k] * valids[k]
        peak = np.unravel_index(int(np.argmax(m)), m.shape)
        if prev_peak is not None:
            jumps.append(float(np.hypot(peak[0] - prev_peak[0], peak[1] - prev_peak[1])))
            both = valids[k] & valids[k - 1]
            if both.sum() > 100:
                a, b = sal[k - 1][both], sal[k][both]
                if a.std() > 1e-8 and b.std() > 1e-8:
                    corrs.append(float(np.corrcoef(a, b)[0, 1]))
        prev_peak = peak
    return (float(np.mean(corrs)) if corrs else float("nan")), (float(np.mean(jumps)) if jumps else float("nan"))


EXPLAINERS_MV = {"ig": "Integrated Gradients", "gxi": "Gradient x Input", "gtok": "Token-space attribution (Gaussian for GViT)"}


def sample_group(sample_dir, modality):
    """Independent unit for statistics: the source video for 2D+T clips ('<video>_cNN'), the mesh for 3D."""
    base = os.path.basename(os.path.normpath(sample_dir))
    if modality == "2DT" and "_c" in base and base.rsplit("_c", 1)[1].isdigit():
        return base.rsplit("_c", 1)[0]
    return base


def _blank_3d_row():
    keys = ["model", "sample", "group", "true", "pred", "correct", "p_true", "lrs_pp", "del_gain_pp", "ins_gain_pp",
            "lesion_area_pct", "saliency_in_lesion_pct", "lesion_enrichment", "pointing_hit", "view_pointing_pct",
            "auroc_3d", "topk_iou_3d_pct", "lesion_energy_3d_pct", "lesion_vertex_pct",
            "necessity_gain_pp", "sufficiency_gain_pp", "view_attention_rho", "temporal_corr", "peak_jump_px"]
    return {k: float("nan") for k in keys}


def run_3d_xai_benchmark(models, samples, class_names, device, fill="blur", n_controls=4, ig_steps=16,
                         only_all_correct=True, seed=0, out="benchmark_3d_results", n_examples=4,
                         modality="3D", explainer="ig"):
    """
    Multi-view (3D meshes) or multi-frame (2D+T clips) XAI benchmark.
    Statistics use one value per independent unit (sample_group): per video for 2D+T, so the many
    near-identical clips of one video are not counted as independent evidence.
    """
    os.makedirs(out, exist_ok=True)
    mod = MODALITY_LABEL.get(modality, modality)
    pre = modality.lower()
    unit = "clips" if modality == "2DT" else "meshes"
    renderer = Organ3DVisualizerEngine(num_views=12, img_size=224)
    normal_idx = {i for i, c in enumerate(class_names) if c.lower().startswith("normal")}
    data = [load_3d_sample(p) for p, _ in samples]
    labels = [int(l) for _, l in samples]
    groups = [sample_group(p, modality) for p, _ in samples]

    # Pass 1: predictions and view/frame-pooling weights on every test sample
    print(f"Pass 1: classifying {len(data)} test {unit} ({len(set(groups))} independent units) "
          f"with {len(models)} models ...", flush=True)
    preds, vweights = {}, {}
    for name, m in models.items():
        P, W = [], []
        for s in data:
            with torch.no_grad(), _amp_ctx(device):
                P.append(torch.softmax(m(mv_tensor(s["views"], device)).float(), dim=1)[0].cpu().numpy())
            W.append(m.last_view_weights[0].float().cpu().numpy())
        preds[name], vweights[name] = np.stack(P), np.stack(W)
        save_confusion_matrix_graphic(np.argmax(preds[name], 1).tolist(), labels, class_names,
                                      os.path.join(out, f"confusion_{pre}_{name}.png"))
    acc = {n: 100.0 * float(np.mean(np.argmax(p, 1) == np.array(labels))) for n, p in preds.items()}
    # Unit-level accuracy: average the class probabilities of all samples of one video/mesh
    unit_acc = {}
    for n, p in preds.items():
        hits = []
        for g in sorted(set(groups)):
            idx = [i for i in range(len(data)) if groups[i] == g]
            hits.append(int(np.argmax(p[idx].mean(axis=0)) == labels[idx[0]]))
        unit_acc[n] = 100.0 * float(np.mean(hits))
    for n in models:
        extra = f" | per-video accuracy {unit_acc[n]:.1f}% (n={len(set(groups))} videos)" if modality == "2DT" else ""
        print(f"  {n:<14} test accuracy {acc[n]:.1f}% (n={len(data)} {unit}){extra}", flush=True)

    keep = [i for i in range(len(data))
            if not only_all_correct or all(int(np.argmax(preds[n][i])) == labels[i] for n in models)]
    print(f"Pass 2: {EXPLAINERS_MV[explainer]} XAI on {len(keep)} {unit} "
          f"({'correct for every model' if only_all_correct else 'all test samples'}) ...", flush=True)

    rows, curves, examples = [], {n: {"del_sal": [], "del_ctrl": [], "ins_sal": [], "ins_ctrl": []} for n in models}, []
    t0 = time.time()
    for done, i in enumerate(keep, start=1):
        s, y = data[i], labels[i]
        is_lesion, use_mesh = False, False
        if s["has_masks"] and y not in normal_idx:
            valids = [get_valid_region(v) for v in s["views"]]
            L = [lm & va for lm, va in zip(s["view_masks"], valids)]
            is_lesion = sum(int(l.sum()) for l in L) >= 30
            use_mesh = is_lesion and s["has_mesh"] and bool(s["lesion_v"].any())
            if use_mesh:
                projections = renderer.compute_projections(s["vertices"], s["faces"])
        # examples: prefer samples with ground truth; samples without masks are used when none have masks
        any_masks = any(d["has_masks"] for d in data)
        want_ex = len(examples) < n_examples and (is_lesion or not any_masks)
        ex_entry = {"sample": s, "maps": {}, "is_lesion": is_lesion, "use_mesh": use_mesh} if want_ex else None
        for name, m in models.items():
            row = _blank_3d_row()
            pred = int(np.argmax(preds[name][i]))
            row.update({"model": name, "sample": os.path.basename(s["dir"]), "group": groups[i], "true": class_names[y],
                        "pred": class_names[pred], "correct": int(pred == y), "p_true": float(preds[name][i][y])})
            if explainer == "gxi":
                sal = grad_x_input_mv(m, s["views"], y, device)
            elif explainer == "gtok":
                sal = token_attribution_mv(m, s["views"], y, device)
            else:
                sal = integrated_gradients_mv(m, s["views"], y, device, steps=ig_steps, fill=fill)
            r = evaluate_local_reliance_mv(m, s["views"], y, sal, device, fill=fill, n_controls=n_controls, seed=seed + i)
            row.update({"lrs_pp": r["lrs_pp"], "del_gain_pp": r["del_gain_pp"], "ins_gain_pp": r["ins_gain_pp"]})
            t_corr, t_jump = temporal_stability(sal, [get_valid_region(v) for v in s["views"]])
            row.update({"temporal_corr": t_corr, "peak_jump_px": t_jump})
            for a, b in (("del_sal_curve", "del_sal"), ("del_ctrl_curve", "del_ctrl"),
                         ("ins_sal_curve", "ins_sal"), ("ins_ctrl_curve", "ins_ctrl")):
                curves[name][b].append(r[a])
            if ex_entry is not None:
                ex_entry["maps"][name] = (sal, None)
                ex_entry["true"] = class_names[y]
                ex_entry["explainer"] = {"ig": "IG", "gxi": "GradxInput", "gtok": "Gaussian/token attr."}.get(explainer, explainer)
                ex_entry.setdefault("preds", {})[name] = (class_names[pred], float(preds[name][i][pred]))

            if is_lesion:
                tissue = float(sum(va.sum() for va in valids))
                l_area = float(sum(l.sum() for l in L))
                sal_t = float(sum((sv * va).sum() for sv, va in zip(sal, valids))) + 1e-12
                in_mass = 100.0 * float(sum((sv * l).sum() for sv, l in zip(sal, L))) / sal_t
                chance = 100.0 * l_area / max(tissue, 1.0)
                masked = np.stack([sv * va for sv, va in zip(sal, valids)])
                kv, py, px = np.unravel_index(np.argmax(masked), masked.shape)
                vis_views = [k for k in range(len(L)) if L[k].sum() >= 30]
                vhits = [int(L[k][np.unravel_index(np.argmax(masked[k]), masked[k].shape)]) for k in vis_views]

                support = None
                if use_mesh:
                    support = backproject_mean(projections, sal)
                    lv = s["lesion_v"]
                    top = np.zeros_like(lv)
                    top[np.argsort(-support)[:int(lv.sum())]] = True
                    iou = float((top & lv).sum()) / float((top | lv).sum() + 1e-8)
                    row.update({
                        "auroc_3d": _auroc(support, lv),
                        "topk_iou_3d_pct": 100.0 * iou,
                        "lesion_energy_3d_pct": 100.0 * float(support[lv].sum()) / (float(support.sum()) + 1e-12),
                        "lesion_vertex_pct": 100.0 * float(lv.mean()),
                    })

                fills = [make_fill_image(v, fill) for v in s["views"]]
                frac = l_area / max(tissue, 1.0)
                ctrl_sets_del, ctrl_sets_ins = [], []
                ctrl_src = [shifted_control_maps(l.astype(np.float32), n_controls, seed=seed + i * 7 + k) for k, l in enumerate(L)]
                for c in range(n_controls):
                    cm = top_fraction_mask_mv([cv2.GaussianBlur(ctrl_src[k][c], (0, 0), 5.0) for k in range(len(L))], valids, frac)
                    ctrl_sets_del.append(_mask_views(s["views"], fills, cm))
                    ctrl_sets_ins.append(_mask_views(s["views"], fills, [va & ~c_ for va, c_ in zip(valids, cm)]))
                sets = [s["views"], _mask_views(s["views"], fills, L),
                        _mask_views(s["views"], fills, [va & ~l for va, l in zip(valids, L)])]
                sets += ctrl_sets_del + ctrl_sets_ins
                pr = model_probs_mv(m, sets, device)[:, y]
                p0 = float(pr[0])
                nec = (p0 - float(pr[1])) - (p0 - float(np.mean(pr[3:3 + n_controls])))
                suf = float(pr[2]) - float(np.mean(pr[3 + n_controls:]))

                row.update({
                    "lesion_area_pct": chance,
                    "saliency_in_lesion_pct": in_mass,
                    "lesion_enrichment": in_mass / max(chance, 1e-6),
                    "pointing_hit": int(L[kv][py, px]),
                    "view_pointing_pct": 100.0 * float(np.mean(vhits)) if vhits else float("nan"),
                    "necessity_gain_pp": nec * 100.0,
                    "sufficiency_gain_pp": suf * 100.0,
                    "view_attention_rho": _spearman(vweights[name][i], [l.sum() for l in L]),
                })
                if ex_entry is not None:
                    ex_entry["maps"][name] = (sal, support)
            rows.append(row)
        if ex_entry is not None:
            examples.append(ex_entry)
        el = time.time() - t0
        print(f"  [{done}/{len(keep)}] {os.path.basename(s['dir'])} ({el:.0f}s, ~{el / done * (len(keep) - done):.0f}s left)", flush=True)

    # Summary with bootstrap CIs over independent units (videos for 2D+T, meshes for 3D)
    metric_keys = ["lrs_pp", "del_gain_pp", "ins_gain_pp", "saliency_in_lesion_pct", "lesion_area_pct",
                   "lesion_enrichment", "pointing_hit", "view_pointing_pct", "auroc_3d", "topk_iou_3d_pct",
                   "lesion_energy_3d_pct", "lesion_vertex_pct", "necessity_gain_pp", "sufficiency_gain_pp",
                   "view_attention_rho", "temporal_corr", "peak_jump_px"]
    unit_rows = _unit_means(rows, metric_keys)
    write_csv(os.path.join(out, f"xai{pre}_per_unit.csv"), unit_rows)
    labels_map = metric_labels(modality)
    summary_rows = []
    for name in models:
        mr = [r for r in unit_rows if r["model"] == name]
        srow = {"Architecture": name, "Test accuracy (%)": acc[name], "Per-unit accuracy (%)": unit_acc[name],
                "n scored units": len(mr), "n scored samples": len([r for r in rows if r["model"] == name])}
        for key in metric_keys:
            label = labels_map[key]
            vals = [r[key] for r in mr if not math.isnan(r[key])]
            mean, lo, hi = bootstrap_ci(vals, seed=seed)
            srow[label] = mean
            srow[label + " CI"] = f"[{lo:.3g}, {hi:.3g}]"
            srow[label + " n"] = len(vals)
        summary_rows.append(srow)

    tests = []
    gv = sorted([n for n in models if n.lower().startswith("gvit")], key=lambda n: "v2" not in n.lower())
    if gv:
        g = gv[0]
        test_keys = ["lrs_pp", "saliency_in_lesion_pct", "necessity_gain_pp"] + (
            ["auroc_3d"] if modality == "3D" else ["temporal_corr", "peak_jump_px"])
        for key in test_keys:
            label = labels_map[key]
            gmap = {r["group"]: r[key] for r in unit_rows if r["model"] == g and not math.isnan(r[key])}
            raw = []
            for other in models:
                if other == g:
                    continue
                omap = {r["group"]: r[key] for r in unit_rows if r["model"] == other and not math.isnan(r[key])}
                common = sorted(set(gmap) & set(omap))
                diff, p = paired_permutation_test([gmap[k] for k in common], [omap[k] for k in common], seed=seed)
                raw.append((other, diff, p, len(common)))
            adj = holm_correction([t[2] for t in raw]) if raw else []
            for (other, diff, p, n), pa in zip(raw, adj):
                tests.append({"metric": label, "comparison": f"{g} - {other}", "mean_diff": diff,
                              "p_raw": p, "p_holm": pa, "n": n})

    write_csv(os.path.join(out, f"xai{pre}_per_sample.csv"), rows)
    write_csv(os.path.join(out, f"xai{pre}_summary.csv"), summary_rows)
    write_csv(os.path.join(out, f"xai{pre}_tests.csv"), tests)
    fig = plot_3d_benchmark_figure(unit_rows, summary_rows, curves, models, seed, modality=modality, explainer=explainer)
    fig.savefig(os.path.join(out, f"MM803_{mod.replace('+', '')}_XAI_Benchmark_{explainer}_300dpi.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    for ei, ex in enumerate(examples):
        fig = plot_3d_example(ex, models, renderer)
        fig.savefig(os.path.join(out, f"example_{ei:02d}_{os.path.basename(ex['sample']['dir'])}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
    return rows, summary_rows, tests, acc, len(keep)


def metric_labels(modality="3D"):
    mod = MODALITY_LABEL.get(modality, modality)
    unit = "frame" if modality == "2DT" else "view"
    return {
        "lrs_pp": f"{mod} LRS (pp)", "del_gain_pp": "Deletion gain (pp)", "ins_gain_pp": "Insertion gain (pp)",
        "saliency_in_lesion_pct": "Saliency in lesion (%)", "lesion_area_pct": "Lesion area = chance (%)",
        "lesion_enrichment": "Lesion enrichment (x chance)", "pointing_hit": "Pointing game (hit rate)",
        "view_pointing_pct": f"Per-{unit} pointing (%)", "auroc_3d": "3D surface AUROC",
        "topk_iou_3d_pct": "3D top-k IoU (%)", "lesion_energy_3d_pct": "3D lesion energy (%)",
        "lesion_vertex_pct": "Lesion vertices = chance (%)", "necessity_gain_pp": "Lesion necessity gain (pp)",
        "sufficiency_gain_pp": "Lesion sufficiency gain (pp)", "view_attention_rho": f"{unit.capitalize()}-attention rho",
        "temporal_corr": f"Explanation stability (corr, next {unit})", "peak_jump_px": f"Explanation peak jump (px per {unit})",
    }


def _unit_means(rows, keys):
    """One row per (model, group): NaN-aware mean of each metric over that group's samples."""
    out = []
    by = {}
    for r in rows:
        by.setdefault((r["model"], r["group"]), []).append(r)
    for (model, group), rs in sorted(by.items()):
        u = {"model": model, "group": group, "true": rs[0]["true"], "n_samples": len(rs)}
        for k in keys:
            vals = [r[k] for r in rs if not math.isnan(r[k])]
            u[k] = float(np.mean(vals)) if vals else float("nan")
        out.append(u)
    return out


def plot_3d_benchmark_figure(rows, summary_rows, curves, models, seed=0, modality="3D", explainer="ig"):
    palette = {"GViT-v2-Base": "#DC2626", "GViT-Base": "#16A34A", "ViT-Base": "#004B87", "Swin-Base": "#7C3AED", "ConvNeXt-Tiny": "#D97706"}
    names = list(models)
    cols = [palette.get(n, "#334155") for n in names]
    mod = MODALITY_LABEL.get(modality, modality)
    unit = "frame" if modality == "2DT" else "view"
    if modality == "3D":
        third, fifth = ("auroc_3d", "3D surface AUROC vs lesion", 0.5), ("pointing_hit", "Pointing game hit rate", None)
    else:
        third = ("temporal_corr", "Explanation stability (corr. between frames)", None)
        fifth = ("peak_jump_px", "Explanation peak jump (px per frame, lower = steadier)", None)
    panels = [("lrs_pp", f"{mod} Local Reliance Score (pp)", 0.0),
              ("lesion_enrichment", "Saliency in lesion / chance (x)", 1.0),
              third,
              ("necessity_gain_pp", "Lesion necessity gain (pp)", 0.0),
              fifth,
              ("view_attention_rho", f"{unit.capitalize()} attention vs lesion area (rho)", 0.0)]
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.2), dpi=150)
    axes = axes.ravel()
    for ax, (key, title, ref) in zip(axes[:6], panels):
        means, lo, hi = [], [], []
        for n in names:
            vals = [r[key] for r in rows if r["model"] == n and not math.isnan(r[key])]
            m, l, h = bootstrap_ci(vals, seed=seed)
            means.append(m)
            lo.append(0 if math.isnan(m) else m - l)
            hi.append(0 if math.isnan(m) else h - m)
        ax.bar(names, means, yerr=[lo, hi], capsize=4, color=cols, edgecolor="#1E293B", width=0.6)
        if ref is not None:
            ax.axhline(ref, color="#DC2626", lw=1, ls="--", label="chance / no effect")
            ax.legend(fontsize=7)
        ax.set_title(title, fontsize=10, fontweight="bold", color="#004B87")
        ax.tick_params(axis="x", labelsize=8, rotation=15)
        ax.grid(axis="y", ls="--", alpha=0.4)
    xs = np.array([0.0] + list(CURVE_FRACTIONS)) * 100.0
    for ax, (s_key, c_key, title) in zip(axes[6:], (("del_sal", "del_ctrl", "Deletion (lower solid = more local)"),
                                                    ("ins_sal", "ins_ctrl", "Insertion (higher solid = more local)"))):
        for n, col in zip(names, cols):
            if curves[n][s_key]:
                ax.plot(xs, np.mean(curves[n][s_key], axis=0), color=col, lw=2, marker="o", ms=3, label=f"{n}")
                ax.plot(xs, np.mean(curves[n][c_key], axis=0), color=col, lw=1.2, ls="--")
        ax.set_title(title, fontsize=10, fontweight="bold", color="#004B87")
        ax.set_xlabel(f"Tissue pixels (%) over 12 {unit}s")
        ax.grid(True, ls="--", alpha=0.4)
        ax.legend(fontsize=7)
    per = "per-video means" if modality == "2DT" else "per-mesh values"
    fig.suptitle(f"{mod} XAI benchmark ({EXPLAINERS_MV.get(explainer, explainer)}, blur fill, {per}, mean and 95% "
                 "bootstrap CI). Dashed curves = shape-matched controls. Empty panels: no lesion masks in this data.",
                 fontsize=11)
    fig.tight_layout()
    return fig


def plot_3d_example(ex, models, renderer):
    """Rows: input (+ ground truth) then one row per model with IG overlays. Last column: surface map (meshes only)."""
    s = ex["sample"]
    n_v = len(s["views"])
    has_masks = s["has_masks"]
    use_mesh = ex.get("use_mesh", False)
    unit = "View" if s["has_mesh"] else "Frame"
    if has_masks:
        areas = np.array([m.sum() for m in s["view_masks"]])
        show = sorted(np.argsort(-areas)[:4 if use_mesh else 5].tolist())
    else:
        show = np.linspace(0, n_v - 1, 5).round().astype(int).tolist()
    n_cols = len(show) + (1 if use_mesh else 0)
    if use_mesh:
        lv = s["lesion_v"]
        centroid_mm = (s["vertices"][lv].mean(axis=0) + 1.0) * 17.5

    def _gt(img, k, colour):
        return outline_mask(img, s["view_masks"][k], colour=colour) if has_masks else img

    names = [n for n in models if n in ex["maps"]]
    fig, axes = plt.subplots(len(names) + 1, n_cols, figsize=(3.2 * n_cols, 3.3 * (len(names) + 1)), dpi=120)
    axes = np.atleast_2d(axes)
    for j, k in enumerate(show):
        axes[0, j].imshow(_gt(s["views"][k], k, (0, 200, 0)))
        axes[0, j].set_title(f"{unit} {k}" + (" + GT lesion" if has_masks else ""), fontsize=8)
    if use_mesh:
        axes[0, -1].imshow(renderer.render_3d_support_snapshot(s["vertices"], s["faces"], lv.astype(np.float32), centroid_mm,
                                                               azim_deg=show[0] * 30.0, elev_deg=14.0, is_gvit=False))
        axes[0, -1].set_title("Ground-truth lesion on mesh", fontsize=8)
    for r, n in enumerate(names, start=1):
        sal, support = ex["maps"][n]
        for j, k in enumerate(show):
            ov = render_2d_xai_overlay(s["views"][k], sal[k], None, False)
            axes[r, j].imshow(_gt(ov, k, (255, 255, 255)))
            axes[r, j].set_title(f"{n}: {ex.get('explainer', 'XAI')} {unit.lower()} {k}", fontsize=8)
        if use_mesh and support is not None:
            axes[r, -1].imshow(renderer.render_3d_support_snapshot(s["vertices"], s["faces"],
                                                                   (support - support.min()) / (support.max() - support.min() + 1e-8),
                                                                   centroid_mm, azim_deg=show[0] * 30.0, elev_deg=14.0, is_gvit=False))
            axes[r, -1].set_title(f"{n}: {ex.get('explainer', 'XAI')} on the 3D surface", fontsize=8)
    for a in axes.ravel():
        a.axis("off")
    pred_txt = "  |  ".join(f"{n}: {c} ({p * 100:.0f}%)" for n, (c, p) in ex.get("preds", {}).items())
    fig.suptitle(f"{os.path.basename(s['dir'])}  -  true: {ex.get('true', '?')}  -  predicted: {pred_txt}"
                 + ("\noutline = ground-truth lesion" if has_masks else ""), fontsize=10)
    fig.tight_layout()
    return fig


# ==============================================================================
# 8b. VIDEO-LEVEL EVALUATION (aggregating all clips of a video, TTA, ensembles)
# ------------------------------------------------------------------------------
# Every clip of every video is scored once (optionally + horizontal-flip TTA). Video predictions are then
# formed with several aggregation rules and model combinations. The rule is CHOSEN ON VALIDATION and then
# reported once on test, so the test number is not tuned on the test set.
# ==============================================================================
def _clip_probs(model, ds, device, tta=False, batch=4):
    out = []
    with torch.no_grad(), _amp_ctx(device):
        for i in range(0, len(ds.samples), batch):
            vs = [[load_rgb_224(p) for p in list_frames(s)[:12]] for s, _ in ds.samples[i:i + batch]]
            x = torch.cat([mv_tensor(v, device) for v in vs], dim=0)
            p = torch.softmax(model(x).float(), dim=1)
            if tta:
                p = 0.5 * (p + torch.softmax(model(torch.flip(x, dims=[-1])).float(), dim=1))
            out.append(p.cpu().numpy())
    return np.concatenate(out, axis=0)


def _video_acc(P, samples, rule):
    groups = [sample_group(s, "2DT") for s, _ in samples]
    labels = [l for _, l in samples]
    hits, n_videos = 0, 0
    for g in sorted(set(groups)):
        idx = [i for i, gg in enumerate(groups) if gg == g]
        Pg = P[idx]
        if rule == "mean":
            v = Pg.mean(0)
        elif rule == "confidence":       # clips the model is sure about count more
            w = Pg.max(1) ** 2
            v = (Pg * w[:, None]).sum(0) / w.sum()
        elif rule == "logmean":          # geometric mean of probabilities
            v = np.log(Pg + 1e-8).mean(0)
        else:                            # majority vote
            v = np.bincount(Pg.argmax(1), minlength=Pg.shape[1]).astype(float)
        hits += int(np.argmax(v) == labels[idx[0]])
        n_videos += 1
    return 100.0 * hits / max(1, n_videos), hits, n_videos


def run_video_level_eval(model_names, device, tta_options=(False, True), out=None, tags=None):
    """tags: list of run tags; every (model, tag) checkpoint is one member, and all members together form
    an extra ensemble (e.g. the 5 cross-validation fold models: tags cv0 ... cv4)."""
    global RUN_TAG
    rules = ("mean", "confidence", "logmean", "vote")
    tags = list(tags) if tags else [RUN_TAG]
    members = [(f"{s}@{t}" if len(tags) > 1 else s, s, t) for s in model_names for t in tags]
    cache = {}
    for split in ("val", "test"):
        ds = UnifiedGIFineTuneDataset(mode="2DT", split=split)
        for label, short, tag in members:
            disp = next(d for d in MODEL_REGISTRY if d.split(" (")[0] == short)
            meta = MODEL_REGISTRY[disp]
            RUN_TAG = tag
            payload = load_checkpoint_payload(get_checkpoint_paths(meta, mode="2DT")[0])
            if payload is None:
                print(f"SKIP {short}: no 2D+T checkpoint for tag '{tag}'")
                continue
            m = UnifiedGI2D3DModel(meta["timm_name"], num_classes=len(ds.classes), is_gvit=meta["is_gvit"], pretrained=False)
            m.load_state_dict(payload["state_dict"], strict=False)
            m = m.to(device).eval()
            for tta in tta_options:
                t0 = time.time()
                cache[(split, label, tta)] = _clip_probs(m, ds, device, tta=tta)
                print(f"  scored {split} {label} tta={tta}: {len(ds.samples)} clips in {time.time() - t0:.0f}s", flush=True)
            del m
            if device.type == "cuda":
                torch.cuda.empty_cache()
        cache[(split, "_samples")] = ds.samples
    present = sorted({k[1] for k in cache if len(k) == 3})
    combos = [(n,) for n in present]
    if len(present) > 1:
        combos.append(tuple(present))
        if len(tags) > 1:      # per-model ensembles over tags (e.g. cross-validation folds)
            for s in model_names:
                mem = tuple(p for p in present if p.split("@")[0] == s)
                if 1 < len(mem) < len(present):
                    combos.append(mem)
        elif "GViT-v2-Base" in present and "ViT-Base" in present and len(present) > 2:
            combos.append(("GViT-v2-Base", "ViT-Base"))
    rows = []
    for combo in combos:
        for tta in tta_options:
            for rule in rules:
                res = {}
                for split in ("val", "test"):
                    P = np.mean([cache[(split, n, tta)] for n in combo], axis=0)
                    res[split] = _video_acc(P, cache[(split, "_samples")], rule)
                rows.append({"models": "+".join(combo), "tta": tta, "rule": rule,
                             "val_video_acc": res["val"][0], "val_hits": f"{res['val'][1]}/{res['val'][2]}",
                             "test_video_acc": res["test"][0], "test_hits": f"{res['test'][1]}/{res['test'][2]}"})
    if out:
        write_csv(out, rows)
    print("\nPer-video accuracy for every setting (choose on VAL, report the matching TEST once):")
    for r in sorted(rows, key=lambda r: -r["val_video_acc"]):
        print(f"  {r['models']:<44} tta={str(r['tta']):<5} {r['rule']:<10} val {r['val_video_acc']:5.1f}% ({r['val_hits']})"
              f"   test {r['test_video_acc']:5.1f}% ({r['test_hits']})")
    for scope in sorted({r["models"] for r in rows}):
        rr = [r for r in rows if r["models"] == scope]
        best = max(rr, key=lambda r: (r["val_video_acc"], r["rule"] == "mean", not r["tta"]))
        print(f"VAL-SELECTED  {scope:<44} tta={best['tta']} rule={best['rule']}: "
              f"val {best['val_video_acc']:.1f}% -> TEST {best['test_video_acc']:.1f}% ({best['test_hits']})")
    return rows


# ==============================================================================
# 9. 2D+T XAI VIDEO PLAYER (sliding 12-frame window, near-real-time explanation)
# ------------------------------------------------------------------------------
# At every processed frame t the model sees frames t-11*stride ... t (same spacing
# as training) and we show, for the newest frame:
#   * heatmap: Gradient x Input (1 forward + 1 backward) or the native map;
#   * the predicted class with all class probabilities;
#   * the frame-attention weights over the 12 frames in the window.
# Used by the Streamlit 2D+T tab and by:  --xai-video <file> --model GViT-Base
# ==============================================================================
_PANEL_COLOURS = [(22, 163, 74), (0, 75, 135), (124, 58, 237), (217, 119, 6), (220, 38, 38), (14, 116, 144),
                  (190, 24, 93), (100, 116, 139)]


def _compose_video_panel(frame_rgb, overlay_rgb, probs, classes, weights, t_sec, latency_ms, model_name, explainer):
    size = 448
    left = cv2.resize(frame_rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    right = cv2.resize(overlay_rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    bar_h = 40 + 22 * len(classes) + 46
    panel = np.full((size + bar_h, size * 2, 3), 248, dtype=np.uint8)
    panel[:size, :size] = left
    panel[:size, size:] = right
    font = cv2.FONT_HERSHEY_SIMPLEX
    pred = int(np.argmax(probs))
    cv2.putText(panel, f"t = {t_sec:6.2f} s", (10, 24), font, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(panel, f"{model_name} | {explainer} | {latency_ms:.0f} ms/frame", (size + 10, 24), font, 0.55,
                (255, 255, 255), 2, cv2.LINE_AA)
    y0 = size + 28
    cv2.putText(panel, f"Prediction: {classes[pred]} ({probs[pred] * 100:.1f}%)", (10, y0), font, 0.62, (15, 23, 42), 2, cv2.LINE_AA)
    for ci, cname in enumerate(classes):
        y = y0 + 12 + ci * 22
        w = int(probs[ci] * (size - 190))
        col = _PANEL_COLOURS[ci % len(_PANEL_COLOURS)]
        cv2.rectangle(panel, (180, y), (180 + w, y + 15), col, -1)
        cv2.putText(panel, cname[:22], (10, y + 13), font, 0.45, (15, 23, 42), 1, cv2.LINE_AA)
        cv2.putText(panel, f"{probs[ci] * 100:5.1f}%", (180 + w + 6, y + 13), font, 0.42, (15, 23, 42), 1, cv2.LINE_AA)
    # frame-attention strip (oldest -> newest)
    ys = y0 + 12 + len(classes) * 22 + 8
    cv2.putText(panel, "Frame attention (old -> now):", (size + 10, y0), font, 0.5, (15, 23, 42), 1, cv2.LINE_AA)
    wmax = float(np.max(weights)) + 1e-8
    cell = (size - 20) // len(weights)
    for k, wv in enumerate(weights):
        h = int(60 * wv / wmax)
        x0 = size + 10 + k * cell
        cv2.rectangle(panel, (x0, y0 + 80 - h), (x0 + cell - 4, y0 + 80), (0, 75, 135), -1)
        cv2.putText(panel, f"{wv * 100:.0f}", (x0, y0 + 96), font, 0.38, (15, 23, 42), 1, cv2.LINE_AA)
    cv2.putText(panel, "Heatmap explains the newest frame; percentages are attention weights.", (10, ys + 24), font,
                0.45, (71, 85, 105), 1, cv2.LINE_AA)
    return panel


def prediction_banner_html(label, conf, sub=""):
    """Large highlighted prediction line shown above every live view in the UI."""
    return (f'<div style="background:#FEF3C7;border-left:10px solid #D97706;border-radius:8px;padding:12px 18px;'
            f'margin-bottom:8px;font-family:sans-serif;"><span style="font-size:30px;font-weight:800;color:#7C2D12;">'
            f'{label}</span><span style="font-size:30px;font-weight:700;color:#1E293B;"> &nbsp;{conf * 100:.1f}%</span>'
            f'<div style="font-size:16px;color:#475569;margin-top:2px;">{sub}</div></div>')


def loop_player_html(frames, banners, captions, interval_ms=2000, img_height=420):
    """Self-contained HTML player that loops through pre-computed frames in the browser forever
    (the Python script is not blocked, so the other tabs keep working)."""
    import base64, json
    srcs = []
    for f in frames:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
        srcs.append("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode())
    return f"""
<div id="banner"></div><img id="frame" style="width:100%;height:auto;max-height:{img_height}px;object-fit:contain;background:#0B1220;border-radius:8px;">
<div id="cap" style="font:14px sans-serif;color:#64748B;margin-top:6px;"></div>
<script>
const S={json.dumps(srcs)},B={json.dumps(banners)},C={json.dumps(captions)};let i=0;
function show(){{document.getElementById('frame').src=S[i];document.getElementById('banner').innerHTML=B[i];
document.getElementById('cap').textContent='LIVE (looping) · '+(i+1)+'/'+S.length+' · '+C[i];i=(i+1)%S.length;}}
show();setInterval(show,{int(interval_ms)});
</script>"""


def run_video_xai(model, classes, video_path, device, stride=6, start_s=0.0, max_seconds=20.0, every=5,
                  explainer="gxi", model_name="model", out_mp4=None, show=False, progress=None, show_top=None,
                  on_step=None):
    """
    Slides a 12-frame window (frame spacing `stride`, as in training) over a video and explains the
    newest frame every `every` input frames. Returns a list of per-step records (with panel images).
    """
    from collections import deque
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if start_s > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)
    need = 11 * stride + 1
    buf = deque(maxlen=need)
    max_frames = int(max_seconds * fps) + need
    writer = None
    records = []
    model.eval()
    fidx = 0
    n_steps_est = max(1, (min(max_frames, total or max_frames) - need) // max(1, every) + 1)
    while fidx < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        buf.append(clean_frame(cv2.cvtColor(cv2.resize(fr, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)))
        fidx += 1
        if len(buf) < need or (fidx - need) % every != 0:
            continue
        window = list(buf)[::stride]
        t0 = time.time()
        x = mv_tensor(window, device)
        rel_last = None
        if explainer == "gtok":
            sal_all, rel, logits = token_attribution_mv(model, window, None, device, x=x, return_extra=True)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
            pred = int(np.argmax(probs))
            sal = sal_all[-1]
            rel_last = rel[-1].reshape(-1) if rel.ndim == 2 else None
        elif explainer == "gxi":
            xi = x.detach().clone().requires_grad_(True)
            with torch.enable_grad(), _amp_ctx(device):
                logits = model(xi)
            probs = torch.softmax(logits.detach().float(), dim=1)[0].cpu().numpy()
            pred = int(np.argmax(probs))
            (g,) = torch.autograd.grad(logits[:, pred].float().sum(), xi)
            sal = (xi.detach() * g.float()).abs().sum(dim=2)[0, -1].cpu().numpy().astype(np.float32)
            sal = cv2.GaussianBlur(sal, (0, 0), 3.0)
        else:
            with torch.no_grad(), _amp_ctx(device):
                logits = model(x, capture_xai=True)
            probs = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
            pred = int(np.argmax(probs))
            sal = cv2.resize(model.last_spatial_maps[-1].astype(np.float32), (224, 224), interpolation=cv2.INTER_CUBIC)
        weights = model.last_view_weights[0].float().cpu().numpy()
        if device.type == "cuda":
            torch.cuda.synchronize()
        latency = (time.time() - t0) * 1000.0
        sal = np.maximum(sal - sal.min(), 0.0)
        sal = sal / (sal.max() + 1e-12)
        tissue = get_valid_region(window[-1])
        st = sal[tissue]
        thr = np.quantile(st, 0.9) if st.size else 1.0
        focus = float(st[st >= thr].sum() / (st.sum() + 1e-12)) if st.size else 0.0   # attribution mass in top 10% of tissue
        if show_top:
            cut = np.quantile(st, 1.0 - show_top) if st.size else 1.0
            sal = np.where(tissue & (sal >= cut), sal, 0.0)   # display only the most relevant share of tissue
        pe = model.core.patch_embed if hasattr(model.core, "patch_embed") else None
        mus_w = getattr(pe, "cached_mus", None) if getattr(model, "is_gvit", False) else None
        if mus_w is not None and mus_w.shape[0] == len(window):
            # GViT: draw the most relevant Gaussians (1-sigma ellipses) on the newest frame and their
            # trajectories through the 12-frame window (Gaussian k is the same token in every frame).
            mus_np = mus_w.float().cpu().numpy()
            sig_last = pe.cached_sigmas[-1].float().cpu().numpy()
            px = np.clip(((mus_np[-1] + 1.0) * 0.5 * 223).astype(int), 0, 223)
            on_tissue = get_valid_region(window[-1])[px[:, 1], px[:, 0]]   # never mark Gaussians in the black border
            score = rel_last if (rel_last is not None and rel_last.shape[0] == mus_np.shape[1]) else sal[px[:, 1], px[:, 0]]
            top = [k for k in np.argsort(-score) if on_tissue[k]][:8]
            overlay = render_2d_xai_overlay(window[-1], sal, model, True, override_mus=mus_np[-1],
                                            override_sigmas=sig_last, top_indices=top)
            for k in top:
                pts = np.stack([((mus_np[:, k, 0] + 1.0) * 0.5 * 224), ((mus_np[:, k, 1] + 1.0) * 0.5 * 224)], -1)
                cv2.polylines(overlay, [pts.astype(np.int32).reshape(-1, 1, 2)], False, (250, 204, 21), 1, cv2.LINE_AA)
        else:
            overlay = render_2d_xai_overlay(window[-1], sal, None, False)
        t_sec = start_s + (fidx - 1) / fps
        short_expl = {"gtok": "Gaussian/token attr.", "gxi": "Grad x Input"}.get(explainer, "native map")
        panel = _compose_video_panel(window[-1], overlay, probs, classes, weights, t_sec, latency, model_name, short_expl)
        if out_mp4 is not None:
            if writer is None:
                os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
                writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, fps / every),
                                         (panel.shape[1], panel.shape[0]))
            writer.write(cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
        if show:
            cv2.imshow("MM803 2D+T XAI (q to quit)", cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        records.append({"t": t_sec, "probs": probs, "pred": pred, "weights": weights, "latency_ms": latency,
                        "panel": panel, "focus": focus})
        if on_step is not None:   # e.g. the Streamlit UI streams each explained frame live
            on_step(records[-1])
        if progress:
            progress(min(1.0, len(records) / n_steps_est), f"t = {t_sec:.1f} s, {latency:.0f} ms")
    cap.release()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    return records


def summarize_video_xai(records, classes):
    if not records:
        return {}
    P = np.stack([r["probs"] for r in records])
    lat = np.array([r["latency_ms"] for r in records[1:]] or [records[0]["latency_ms"]])
    mean_p = P.mean(axis=0)
    return {
        "video_prediction": classes[int(np.argmax(mean_p))],
        "video_confidence": float(mean_p.max()),
        "steps": len(records),
        "median_latency_ms": float(np.median(lat)),
        "max_explained_fps": 1000.0 / max(1e-6, float(np.median(lat))),
    }


def compute_3d_localization_iou(vertices, support_3d):
    radial = np.linalg.norm(vertices[:, [0, 2]], axis=1)
    geom_anomaly = np.abs(radial - np.median(radial))
    gt_mask = geom_anomaly >= np.percentile(geom_anomaly, 82)
    pred_mask = support_3d >= np.percentile(support_3d, 82)
    inter = np.logical_and(gt_mask, pred_mask).sum()
    union = np.logical_or(gt_mask, pred_mask).sum() + 1e-8
    return float(inter / union) * 100.0


def render_2d_xai_overlay(img_rgb, spatial_map, model, is_gvit, override_mus=None, override_sigmas=None,
                          trail_pts=None, top_indices=None):
    """
    Heatmap overlay. For GViT, draws the 1-sigma ellipses of the selected Gaussians
    (axis-aligned, radius = sigma * 112 px since mu/sigma live in [-1, 1] over 224 px).
    Pass `override_mus/override_sigmas/top_indices` from compute_gvit_geometric_metrics so the
    drawn Gaussians belong to this frame and are ranked by the shared saliency.
    """
    smap = cv2.resize(spatial_map.astype(np.float32), (224, 224), interpolation=cv2.INTER_CUBIC)

    fg_mask = compute_mucosal_foreground_mask(img_rgb)
    if fg_mask.sum() > 300:
        smap = smap * fg_mask
    smap = (smap - smap.min()) / (smap.max() - smap.min() + 1e-8)

    heatmap = cv2.applyColorMap(np.uint8(255 * smap), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(img_rgb, 0.58, heatmap, 0.42, 0)

    if is_gvit and (override_mus is not None or model.core.patch_embed.cached_mus is not None):
        mus = override_mus if override_mus is not None else model.core.patch_embed.cached_mus[0].cpu().numpy()
        sigmas = override_sigmas if override_sigmas is not None else model.core.patch_embed.cached_sigmas[0].cpu().numpy()

        if top_indices is None:
            # Rank Gaussians by how much of the displayed map they cover
            gx = np.clip(((mus[:, 0] + 1.0) * 0.5 * 223).astype(int), 0, 223)
            gy = np.clip(((mus[:, 1] + 1.0) * 0.5 * 223).astype(int), 0, 223)
            top_indices = np.argsort(-smap[gy, gx])[:24]

        for idx in top_indices:
            cx = int(((mus[idx, 0] + 1.0) * 0.5) * 224)
            cy = int(((mus[idx, 1] + 1.0) * 0.5) * 224)
            rx = max(3, int(sigmas[idx, 0] * 112))
            ry = max(3, int(sigmas[idx, 1] * 112))
            cv2.ellipse(blended, (cx, cy), (rx, ry), 0, 0, 360, (22, 163, 74), 1, lineType=cv2.LINE_AA)
            cv2.circle(blended, (cx, cy), 2, (255, 255, 255), -1, lineType=cv2.LINE_AA)

    if trail_pts is not None and len(trail_pts) > 1:
        for i in range(1, len(trail_pts)):
            cv2.line(blended, trail_pts[i - 1], trail_pts[i], (250, 204, 21), 2, lineType=cv2.LINE_AA)
        cv2.circle(blended, trail_pts[-1], 5, (220, 38, 38), -1, lineType=cv2.LINE_AA)
        cv2.circle(blended, trail_pts[-1], 6, (255, 255, 255), 1, lineType=cv2.LINE_AA)

    return blended


def outline_mask(img_rgb, mask, colour=(220, 38, 38)):
    vis = img_rgb.copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, colour, 1, lineType=cv2.LINE_AA)
    return vis


def build_3d_organ_figure(vertices, faces, support_3d, model, is_gvit):
    import plotly.graph_objects as go

    verts_mm = (vertices + 1.0) * 17.5
    hotspot_mask = support_3d >= np.percentile(support_3d, 95)
    lesion_xyz = verts_mm[hotspot_mask].mean(axis=0) if np.any(hotspot_mask) else np.array([17.5, 17.5, 17.5])

    clinical_colorscale = [
        [0.00, "#1E3A8A"],
        [0.35, "#E08E92"],
        [0.65, "#F59E0B"],
        [0.85, "#EA580C"],
        [1.00, "#DC2626"],
    ]

    organ_surface = go.Mesh3d(
        x=verts_mm[:, 0],
        y=verts_mm[:, 1],
        z=verts_mm[:, 2],
        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],
        intensity=support_3d,
        colorscale=clinical_colorscale,
        colorbar=dict(title="Spatial<br>Support", thickness=14, len=0.72),
        lighting=dict(ambient=0.55, diffuse=0.85, specular=0.45, roughness=0.35),
        lightposition=dict(x=40, y=50, z=60),
        opacity=0.96,
        name="3D GI Organ Surface",
        hovertemplate="X: %{x:.1f} mm<br>Y: %{y:.1f} mm<br>Z: %{z:.1f} mm<br>XAI Support: %{intensity:.2f}<extra></extra>",
    )

    traces = [organ_surface]

    if is_gvit and model.core.patch_embed.cached_mus is not None:
        hotspot_indices = np.argsort(-support_3d)[:18]
        g_pts = verts_mm[hotspot_indices]
        traces.append(
            go.Scatter3d(
                x=g_pts[:, 0],
                y=g_pts[:, 1],
                z=g_pts[:, 2],
                mode="markers",
                marker=dict(size=6, color="#16A34A", opacity=0.9, line=dict(color="#FFFFFF", width=1)),
                name="GViT 3D Gaussian Primitives",
            )
        )

    traces.append(
        go.Scatter3d(
            x=[lesion_xyz[0]],
            y=[lesion_xyz[1]],
            z=[lesion_xyz[2]],
            mode="markers+text",
            marker=dict(size=12, color="#DC2626", symbol="diamond", line=dict(color="#FFFFFF", width=2.5)),
            text=[f"⚠️ LESION TARGET ({lesion_xyz[0]:.1f}, {lesion_xyz[1]:.1f}, {lesion_xyz[2]:.1f} mm)"],
            textposition="top center",
            textfont=dict(color="#DC2626", size=11, family="Arial"),
            name="3D Lesion Centroid",
        )
    )

    fig = go.Figure(data=traces)
    fig.update_layout(
        margin=dict(l=0, r=0, b=0, t=10),
        paper_bgcolor="#FFFFFF",
        legend=dict(bgcolor="rgba(248,250,252,0.9)", bordercolor="#E2E8F0", borderwidth=1, x=0.01, y=0.99),
        scene=dict(
            xaxis=dict(title="Lateral X (mm)", gridcolor="#E2E8F0", backgroundcolor="#F8FAFC"),
            yaxis=dict(title="Longitudinal Y (mm)", gridcolor="#E2E8F0", backgroundcolor="#F8FAFC"),
            zaxis=dict(title="Depth Z (mm)", gridcolor="#E2E8F0", backgroundcolor="#F8FAFC"),
            aspectmode="data",
            camera=dict(eye=dict(x=1.55, y=1.35, z=1.15)),
        ),
        height=540,
    )
    return fig, lesion_xyz


def build_polar_view_chart(view_weights):
    import plotly.graph_objects as go

    angles_deg = [i * 30 for i in range(12)]
    angles_closed = angles_deg + [0]
    weights_pct = (view_weights * 100.0).tolist()
    weights_closed = weights_pct + [weights_pct[0]]

    fig = go.Figure(
        data=go.Scatterpolar(
            r=weights_closed,
            theta=angles_closed,
            fill="toself",
            fillcolor="rgba(0, 75, 135, 0.20)",
            line=dict(color="#004B87", width=2.5),
            marker=dict(size=7, color="#DC2626"),
            name="View Attention α (%)",
        )
    )
    fig.update_layout(
        polar=dict(
            angularaxis=dict(direction="clockwise", rotation=90, tickmode="array", tickvals=angles_deg),
            radialaxis=dict(visible=True, ticksuffix="%"),
        ),
        margin=dict(l=25, r=25, t=20, b=20),
        height=290,
        paper_bgcolor="white",
    )
    return fig


def render_architecture_banner(meta, geom_metrics=None):
    """Neutral description of the active architecture and of the evaluation protocol. No unmeasured claims."""
    border_col = "#16A34A" if meta["is_gvit"] else "#004B87"
    badge = "PROPOSED MODEL" if meta["is_gvit"] else "BASELINE"
    geom_line = ""
    if geom_metrics is not None:
        geom_line = (
            f"<div style='margin-top:0.35rem;'><strong>This frame (descriptive):</strong> salient Gaussians' axis ratio "
            f"{geom_metrics['anisotropy_top']:.2f} (all: {geom_metrics['anisotropy_all']:.2f}); "
            f"{geom_metrics['tissue_pct']:.0f}% of their centres on tissue (tissue area {geom_metrics['tissue_chance_pct']:.0f}%).</div>"
        )
    st.markdown(f"""
        <div style="background:#F8FAFC; border-left:5px solid {border_col}; border:1px solid #E2E8F0;
                    border-left-width:5px; padding:0.9rem 1.1rem; border-radius:6px; margin-bottom:1rem; font-size:0.87rem; color:#1E293B;">
            <div style="display:flex; justify-content:space-between; align-items:center; gap:0.6rem; flex-wrap:wrap; margin-bottom:0.3rem;">
                <strong style="color:#004B87; font-size:0.96rem;">{meta['paradigm']}</strong>
                <span style="background-color:{border_col}; color:white; padding:2px 9px; border-radius:4px;
                             font-size:0.72rem; font-weight:700;">{badge}</span>
            </div>
            <div>{meta['desc']}</div>
            <div style="margin-top:0.35rem;"><strong>Evaluation protocol (identical for every model):</strong> shared explainer on input pixels,
            masked pixels replaced by a blurred copy of the image, and every result compared against shape-matched control
            masks at other locations. Only the difference from the control counts as evidence of localized reliance.</div>
            {geom_line}
        </div>
    """, unsafe_allow_html=True)


# ==============================================================================
# 7. STREAMLIT WORKSTATION MAIN UI
# ==============================================================================
def main():
    if st is None:
        raise ImportError("The UI needs streamlit: run 'pip install streamlit', then 'streamlit run gi_2d_3d_workstation_V5.py'.")
    st.set_page_config(page_title="2D, 2D+T & 3D GI-XAI Workstation", layout="wide", initial_sidebar_state="expanded")
    st.markdown("""
        <style>
            .stApp { background-color: #FFFFFF; color: #111827; }
            [data-testid="stSidebar"] { background-color: #F8FAFC !important; border-right: 1px solid #E2E8F0; }
            .main-header { font-size:2.1rem !important; font-weight: 700 !important; color: #004B87; margin-bottom: 0.2rem; }
            .sub-header { font-size:0.98rem !important; color: #64748B; margin-bottom: 1.2rem; letter-spacing: 0.4px; }
            .card-container {
                background-color: #F8FAFC;
                padding: 1.05rem 1.1rem;
                border-radius: 0.45rem;
                border: 1px solid #E2E8F0;
                margin-bottom: 0.7rem;
                box-shadow: 0 1px 3px rgba(0,0,0,0.05);
                min-height: 118px;
                display: flex;
                flex-direction: column;
                justify-content: space-between;
            }
            .metric-title { font-size: 0.78rem; font-weight: 700; color: #004B87; text-transform: uppercase; letter-spacing: 0.8px; }
            .metric-value { font-size: 1.38rem; font-weight: 700; color: #0F172A; margin-top: 0.2rem; }
            .metric-sub { font-size: 0.78rem; color: #475569; margin-top: 0.25rem; line-height: 1.3; }
            h1, h2, h3, h4, h5, h6, label { color: #004B87 !important; font-weight: 600 !important; }
            .stButton>button { background-color: #004B87 !important; color: white !important; border: 1px solid #003366 !important; border-radius: 0.3rem !important; font-weight: 600 !important; }
            .stButton>button:hover { background-color: #003366 !important; }
        </style>
    """, unsafe_allow_html=True)

    st.markdown('<div class="main-header">[DIAGNOSTIC ENGINE] Unified 2D, 2D+T Video & 3D Explainable AI GI Console</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">GViT Gaussian Primitives (μ, σ) • 12-Angle Virtual Endoscopy • Controlled Local-Inference Evaluation • Warm-Start LoRA • MM803</div>', unsafe_allow_html=True)
    st.markdown("---")

    st.sidebar.markdown("### [CONTROL] Comparative Architecture")
    selected_model_name = st.sidebar.selectbox("Active SOTA Paradigm:", list(MODEL_REGISTRY.keys()),
                                               format_func=lambda k: k.replace("GViT-v2-Base", "GViT"))
    meta = MODEL_REGISTRY[selected_model_name]

    ckpt_3d, ckpt_2d = get_checkpoint_paths(meta, mode="3D")
    payload_2d = load_checkpoint_payload(ckpt_2d)
    payload_3d = load_checkpoint_payload(ckpt_3d)

    st.sidebar.markdown("---")
    with st.sidebar.expander("View Architectural & Checkpoint Hooks", expanded=True):
        backbone_label = "gvit_base (Gaussian Tokenizer + ViT-Base Encoder)" if meta["is_gvit"] else meta["timm_name"]
        st.markdown(f"**Backbone:** `{backbone_label}`")
        st.markdown(f"**Folder:** `{meta['folder']}/`")
        st.markdown(f"**Paradigm:** `{meta['paradigm']}`")
        if payload_2d:
            acc_str = f" • Best {payload_2d['best_val_acc']:.1f}%" if payload_2d["best_val_acc"] is not None else ""
            st.markdown(f"<span style='color:#16A34A;font-weight:bold;'>[2D WEIGHTS] BOUND ({payload_2d['epochs_trained']} ep{acc_str})</span>", unsafe_allow_html=True)
        else:
            st.markdown("<span style='color:#D97706;font-weight:bold;'>[2D WEIGHTS] PRETRAINED BASE</span>", unsafe_allow_html=True)

        if payload_3d:
            acc_str3 = f" • Best {payload_3d['best_val_acc']:.1f}%" if payload_3d["best_val_acc"] is not None else ""
            st.markdown(f"<span style='color:#16A34A;font-weight:bold;'>[3D WEIGHTS] BOUND ({payload_3d['epochs_trained']} ep{acc_str3})</span>", unsafe_allow_html=True)
        elif payload_2d:
            st.markdown("<span style='color:#2563EB;font-weight:bold;'>[3D WEIGHTS] CROSS-MODAL 2D BOUND</span>", unsafe_allow_html=True)
        else:
            st.markdown("<span style='color:#D97706;font-weight:bold;'>[3D WEIGHTS] PRETRAINED BASE</span>", unsafe_allow_html=True)

        ckpt_2dt = get_checkpoint_paths(meta, mode="2DT")[0]
        payload_2dt = load_checkpoint_payload(ckpt_2dt)
        if payload_2dt:
            acc_str4 = f" • Best {payload_2dt['best_val_acc']:.1f}%" if payload_2dt["best_val_acc"] is not None else ""
            st.markdown(f"<span style='color:#16A34A;font-weight:bold;'>[2D+T WEIGHTS] BOUND ({payload_2dt['epochs_trained']} ep{acc_str4})</span>", unsafe_allow_html=True)
        else:
            st.markdown("<span style='color:#D97706;font-weight:bold;'>[2D+T WEIGHTS] NOT TRAINED (run --train --mode 2DT)</span>", unsafe_allow_html=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @st.cache_resource
    def get_modality_model(timm_name, is_gvit, ckpt_primary, ckpt_fallback_2d, mode_label):
        classes = get_classes_for_modality(mode_label)
        payload = load_checkpoint_payload(ckpt_primary)
        if payload is None and mode_label in MULTI_VIEW_MODES:
            payload = load_checkpoint_payload(ckpt_fallback_2d)
        if payload and payload["classes"] and len(payload["classes"]) == len(classes):
            classes = payload["classes"]

        m = UnifiedGI2D3DModel(timm_name=timm_name, num_classes=len(classes), is_gvit=is_gvit, pretrained=True)
        if payload is not None:
            model_sd = m.state_dict()
            remapped = {}
            for k, v in payload["state_dict"].items():
                tk = k if k.startswith(("core.", "view_pooling.")) else f"core.{k}"
                if tk in model_sd and model_sd[tk].shape == v.shape:
                    remapped[tk] = v
            m.load_state_dict(remapped, strict=False)
        return m.to(device).eval(), classes

    model_3d, classes_3d = get_modality_model(meta["timm_name"], meta["is_gvit"], ckpt_3d, ckpt_2d, "3D")
    model_2d, classes_2d = get_modality_model(meta["timm_name"], meta["is_gvit"], ckpt_2d, ckpt_2d, "2D")

    tab_2d, tab_video, tab_3d, tab_train = st.tabs([
        "🔬 2D Endoscopic Image XAI",
        "🎬 2D+T Video XAI Player (Real Clips)",
        "🌐 3D Multi-View Organ XAI (12-Angle + Surface Map)",
        "⚡ Warm-Start LoRA & Local-Inference Benchmark",
    ])
    demo_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "realtime_demo")
    best_2d_imgs = sorted(glob.glob(os.path.join(demo_dir, "best_2d", "*.*")))
    best_3d_dirs = sorted(d for d in glob.glob(os.path.join(demo_dir, "best_3d", "*")) if os.path.isdir(d))

    # ==========================================================================
    # TAB 1: 3D MULTI-VIEW ORGAN SURFACE XAI & PARADIGM ARENA
    # ==========================================================================
    with tab_3d:
        import streamlit.components.v1 as components
        up3 = st.file_uploader(
            "Upload a 3D sample: open one test-mesh folder and select ALL its files (view_00.png … view_11.png + "
            "meta.npz, Ctrl+A), or upload one .obj / .stl mesh:",
            type=["png", "jpg", "npz", "obj", "stl"], accept_multiple_files=True, key="mesh_up") or []
        mesh_files = [f for f in up3 if f.name.lower().endswith((".obj", ".stl"))]
        view_files = sorted([f for f in up3 if f.name.lower().endswith((".png", ".jpg"))], key=lambda f: f.name)
        npz_files = [f for f in up3 if f.name.lower().endswith(".npz")]
        sig3 = tuple((f.name, f.size) for f in up3)
        renderer = Organ3DVisualizerEngine(num_views=12, img_size=224)
        best_sample, have_3d = None, False
        if mesh_files:
            verts, faces = renderer.load_mesh_bytes(mesh_files[0].getvalue(), os.path.splitext(mesh_files[0].name)[1])
            verts = renderer.normalize_vertices(verts)
            views_rgb, projections = renderer.render_12_views(verts, faces)
            have_3d = True
        elif len(view_files) >= 12 and npz_files:
            tmp3 = os.path.join(tempfile.gettempdir(), "mm803_3d_upload")
            os.makedirs(tmp3, exist_ok=True)
            for old in glob.glob(os.path.join(tmp3, "*")):
                os.remove(old)
            for f_up in view_files[:12] + npz_files[:1]:
                with open(os.path.join(tmp3, "meta.npz" if f_up.name.lower().endswith(".npz") else f_up.name), "wb") as fh:
                    fh.write(f_up.getvalue())
            best_sample = load_3d_sample(tmp3)
            if best_sample["has_mesh"]:   # the exact 12 views of the sample, and the matching camera maths
                verts, faces = best_sample["vertices"], best_sample["faces"]
                views_rgb = best_sample["views"]
                projections = renderer.compute_projections(verts, faces)
                verts = renderer.normalize_vertices(verts)
                have_3d = True
            else:
                st.error("This meta.npz has no mesh (vertices/faces). Use a folder from gi3d-synthetic or realtime_demo/best_3d.")
        elif up3:
            st.warning(f"A 3D sample needs 12 view images + meta.npz (got {len(view_files)} images and "
                       f"{len(npz_files)} meta.npz), or one .obj / .stl mesh.")
        else:
            st.info("Upload a 3D sample to start, for example every file in a folder of realtime_demo/best_3d/.")
        t0 = time.time()

        if have_3d:

            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            v_tensors = [torch.tensor((v.astype(np.float32) / 255.0 - mean) / std).permute(2, 0, 1) for v in views_rgb]
            input_3d = torch.stack(v_tensors, dim=0).unsqueeze(0).to(device)

            with torch.no_grad():
                logits = model_3d(input_3d, capture_xai=True)
                probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
                pred_idx = int(np.argmax(probs))
                view_weights = model_3d.last_view_weights.squeeze(0).cpu().numpy()
                best_view_idx = int(np.argmax(view_weights))
                spatial_maps_2d = model_3d.last_spatial_maps
            if meta["is_gvit"]:   # GViT: the Gaussian/token attribution used in the 3D benchmark (class-specific)
                spatial_maps_2d = list(token_attribution_mv(model_3d, views_rgb, pred_idx, device))

            latency_ms = (time.time() - t0) * 1000.0
            support_3d = renderer.backproject_to_3d_surface(verts, projections, view_weights, spatial_maps_2d)
            fig_3d, lesion_xyz = build_3d_organ_figure(verts, faces, support_3d, model_3d, meta["is_gvit"])
            iou_3d = compute_3d_localization_iou(verts, support_3d)
            faith_3d = compute_xai_faithfulness_metrics(
                model_3d, input_3d, views_rgb[best_view_idx], spatial_maps_2d[best_view_idx], pred_idx,
                float(probs[pred_idx]), device, view_index=best_view_idx,
            )
            geom_3d = compute_gvit_geometric_metrics(model_3d, views_rgb[best_view_idx], device, saliency=cv2.resize(
                spatial_maps_2d[best_view_idx].astype(np.float32), (224, 224)))

            render_architecture_banner(meta, geom_3d)
            st.caption("3D tab: native architecture maps on synthetic meshes — illustrative only. "
                       "Use the 2D tab and the dataset benchmark for comparisons between models.")

            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(f'<div class="card-container"><div class="metric-title">[3D ANALYSIS] Pathology</div><div class="metric-value" style="color:#004B87;">{classes_3d[pred_idx]}</div><div class="metric-sub">3D multi-view consensus</div></div>', unsafe_allow_html=True)
            k2.markdown(f'<div class="card-container"><div class="metric-title">[METRIC] Confidence</div><div class="metric-value" style="color:#16A34A;">{probs[pred_idx]*100:.2f}%</div><div class="metric-sub">Unmasked baseline certainty</div></div>', unsafe_allow_html=True)
            k3.markdown(f'<div class="card-container"><div class="metric-title">[VIEW-POOLING] Peak Angle</div><div class="metric-value" style="color:#DC2626;">View #{best_view_idx+1} ({best_view_idx*30}°)</div><div class="metric-sub">Highest diagnostic attention</div></div>', unsafe_allow_html=True)
            k4.markdown(f'<div class="card-container"><div class="metric-title">[3D XAI] Proxy IoU / Gain @15%</div><div class="metric-value" style="color:#2563EB;">{iou_3d:.1f}% / {fmt_pp(faith_3d["gain_pp"])}</div><div class="metric-sub">IoU vs geometric-anomaly proxy; drop {-faith_3d["drop_pp"]:+.1f} pp vs control {-faith_3d["ctrl_drop_pp"]:+.1f} pp</div></div>', unsafe_allow_html=True)

            col_3d, col_peak = st.columns([1.65, 1])
            with col_3d:
                st.markdown("### [3D XAI] Explicit Spatial Support Map on Organ Surface")
                render_mode_3d = st.radio(
                    "3D Surface Viewport:",
                    ["Rotatable 3D Surface Render (Zero-WebGL)", "Interactive WebGL Mesh"],
                    horizontal=True,
                )
                if render_mode_3d.startswith("Rotatable"):
                    rc1, rc2 = st.columns(2)
                    azim_user = rc1.slider("3D Azimuth Yaw (°)", 0, 360, int(best_view_idx * 30), step=5)
                    elev_user = rc2.slider("3D Elevation Pitch (°)", -45, 45, 16, step=2)
                    snap_3d = renderer.render_3d_support_snapshot(
                        verts, faces, support_3d, lesion_xyz, azim_deg=azim_user, elev_deg=elev_user, is_gvit=meta["is_gvit"]
                    )
                    live_rot = st.toggle("▶ Live 360° rotation (loops: surface map + the explained camera view)", key="rot3d")
                    if live_rot:
                        rkey = (meta["key"], sig3, elev_user)
                        if st.session_state.get("rot3d_sig") != rkey:   # render the turn once, then loop it in the browser
                            r_frames, r_banners, r_caps = [], [], []
                            for az in range(0, 360, 15):
                                vi = int(round(az / 30.0)) % 12
                                snap = np.ascontiguousarray(renderer.render_3d_support_snapshot(
                                    verts, faces, support_3d, lesion_xyz, azim_deg=az, elev_deg=elev_user,
                                    is_gvit=meta["is_gvit"])[..., :3]).astype(np.uint8)
                                ov = render_2d_xai_overlay(views_rgb[vi], spatial_maps_2d[vi], model_3d, meta["is_gvit"])
                                pair = np.hstack([views_rgb[vi], ov]).astype(np.uint8)
                                pair = cv2.resize(pair, (snap.shape[1], int(pair.shape[0] * snap.shape[1] / pair.shape[1])))
                                r_frames.append(np.vstack([snap, pair]))
                                r_banners.append(prediction_banner_html(classes_3d[pred_idx], float(probs[pred_idx]),
                                                                        f"GViT 3D prediction · yaw {az}° · camera view {vi + 1} "
                                                                        f"(attention α = {view_weights[vi]*100:.1f}%)"))
                                r_caps.append("Top: explanation on the organ surface | bottom: that camera view, input and GViT explanation")
                            st.session_state["rot3d_sig"] = rkey
                            st.session_state["rot3d_html"] = loop_player_html(r_frames, r_banners, r_caps, interval_ms=400, img_height=640)
                        components.html(st.session_state["rot3d_html"], height=800)
                    else:
                        st.image(snap_3d, caption=f"3D Explicit Spatial Support Map (Yaw {azim_user}°, Pitch {elev_user}°) • Green markers = GViT surface hotspots", width="stretch")
                else:
                    st.plotly_chart(fig_3d, width="stretch")
            with col_peak:
                st.markdown(f"### [PEAK VIEW #{best_view_idx+1} • {best_view_idx*30}°] 2D XAI")
                peak_2d_xai = render_2d_xai_overlay(
                    views_rgb[best_view_idx], spatial_maps_2d[best_view_idx], model_3d, meta["is_gvit"],
                    override_mus=geom_3d["mus"] if geom_3d else None,
                    override_sigmas=geom_3d["sigmas"] if geom_3d else None,
                    top_indices=geom_3d["top_idx"] if geom_3d else None,
                )
                st.image(peak_2d_xai, caption=f"Attention α = {view_weights[best_view_idx]*100:.1f}% • Latency: {latency_ms:.0f} ms", width="stretch")
                st.markdown("#### [VIEW-POOLING] 360° Azimuth Attention")
                st.plotly_chart(build_polar_view_chart(view_weights), width="stretch")

            is_abn = not classes_3d[pred_idx].lower().startswith("normal")
            b_col = "#DC2626" if is_abn else "#16A34A"
            st.markdown(f"""
                <div style="background-color:#F8FAFC; border-left:5px solid {b_col}; padding:1.1rem; border-radius:5px; border:1px solid #E2E8F0;">
                    <strong style="color:#004B87;">📋 AUTOMATED 3D CLINICAL & XAI AUDIT BRIEF</strong> —
                    Predicted <strong>{classes_3d[pred_idx]}</strong> ({probs[pred_idx]*100:.2f}%) |
                    3D Lesion Centroid: <strong>({lesion_xyz[0]:.1f}, {lesion_xyz[1]:.1f}, {lesion_xyz[2]:.1f} mm)</strong> |
                    Critical View: <strong>#{best_view_idx+1} ({best_view_idx*30}°)</strong> |
                    Surface IoU vs. geometric-anomaly proxy: <strong>{iou_3d:.1f}%</strong> |
                    15% masking (peak view): <strong>{-faith_3d["drop_pp"]:+.1f} pp</strong> vs control <strong>{-faith_3d["ctrl_drop_pp"]:+.1f} pp</strong>
                    (gain {fmt_pp(faith_3d["gain_pp"])})
                </div>
            """, unsafe_allow_html=True)

            st.markdown("---")
            st.markdown("### [MULTI-VIEW SEQUENCE] 12 Virtual Camera Angles Around Organ Axis")
            film_cols = st.columns(6)
            for vi in range(12):
                with film_cols[vi % 6]:
                    tag = f"🔴 {vi*30}° (α={view_weights[vi]*100:.1f}%)" if vi == best_view_idx else f"{vi*30}° (α={view_weights[vi]*100:.1f}%)"
                    st.image(views_rgb[vi], caption=tag, width="stretch")

            st.markdown("---")
            st.markdown("### ⚔️ Side-by-Side Native Maps (descriptive — each model's own map, not a fair comparison)")
            arena_models = list(MODEL_REGISTRY.keys())
            a_cols = st.columns(len(arena_models))
            for acol, am_name in zip(a_cols, arena_models):
                am_meta = MODEL_REGISTRY[am_name]
                am_c3d, am_c2d = get_checkpoint_paths(am_meta, mode="3D")
                if not os.path.exists(am_c3d):
                    with acol:
                        st.markdown(f"**{am_name.split(' (')[0].replace('GViT-v2-Base', 'GViT')}**")
                        st.caption("No trained 3D weights on this machine.")
                    continue
                am_model, am_classes = get_modality_model(am_meta["timm_name"], am_meta["is_gvit"], am_c3d, am_c2d, "3D")
                with torch.no_grad():
                    ap = torch.softmax(am_model(input_3d, capture_xai=True), dim=1).squeeze().cpu().numpy()
                    avw = am_model.last_view_weights.squeeze(0).cpu().numpy()
                    asmap = am_model.last_spatial_maps
                api = int(np.argmax(ap))
                apv = int(np.argmax(avw))
                a_geom = compute_gvit_geometric_metrics(am_model, views_rgb[apv], device, saliency=cv2.resize(asmap[apv].astype(np.float32), (224, 224)))
                aov = render_2d_xai_overlay(
                    views_rgb[apv], asmap[apv], am_model, am_meta["is_gvit"],
                    override_mus=a_geom["mus"] if a_geom else None,
                    override_sigmas=a_geom["sigmas"] if a_geom else None,
                    top_indices=a_geom["top_idx"] if a_geom else None,
                )
                asupp = renderer.backproject_to_3d_surface(verts, projections, avw, asmap)
                aiou = compute_3d_localization_iou(verts, asupp)
                with acol:
                    st.markdown(f"**{am_name.split(' (')[0].replace('GViT-v2-Base', 'GViT')}**")
                    st.image(aov, caption=f"Peak {apv*30}° • Proxy IoU: {aiou:.1f}%", width="stretch")
                    st.caption(f"Diagnosis: **{am_classes[api]}** ({ap[api]*100:.1f}%)")

    # ==========================================================================
    # TAB 2: 2D ENDOSCOPIC FRAME — LOCAL-INFERENCE ANALYSIS (SHOW -> TEST -> REPORT)
    # ==========================================================================
    with tab_2d:
        import streamlit.components.v1 as components
        uploads = st.file_uploader("Upload one or more endoscopic images (.png / .jpg):", type=["png", "jpg", "jpeg"],
                                   key="img_2d_up", accept_multiple_files=True) or []
        uploaded_img = best_img_path = None
        if not uploads:
            st.info("Upload one or more endoscopic images to start. With several images, GViT explains them in a "
                    "looping live slideshow.")
        else:
            uploaded_img = st.selectbox("Image for the detailed analysis below:", uploads, key="up_pick",
                                        format_func=lambda f: f.name)
            sig = tuple((f.name, f.size) for f in uploads)
            if st.session_state.get("live2d_sig") != sig:      # explain each upload once, then loop in the browser
                frames, banners, caps = [], [], []
                bar2 = st.progress(0.0, text="GViT is explaining the uploaded images ...")
                k_er = np.ones((25, 25), np.uint8)
                for n_i, f_up in enumerate(uploads):
                    tf = time.time()
                    im = clean_frame(np.array(Image.open(io.BytesIO(f_up.getvalue())).convert("RGB")
                                              .resize((224, 224), Image.Resampling.BILINEAR)))
                    pr = model_probs(model_2d, [im], device)[0]
                    pi = int(np.argmax(pr))
                    sl = cv2.GaussianBlur(compute_saliency(model_2d, im, pi, device, method="ig").astype(np.float32), (0, 0), 5.0)
                    tis = cv2.erode(get_valid_region(im).astype(np.uint8), k_er).astype(bool)   # ignore the rim / overlay edges
                    st_t = sl[tis]
                    cut = np.quantile(st_t, 0.85) if st_t.size else 0.0
                    sl = np.where(tis & (sl >= cut), sl, 0.0)            # top 15% of inner tissue only
                    gm = compute_gvit_geometric_metrics(model_2d, im, device, saliency=sl)
                    top = None
                    if gm:
                        cxy = np.clip(((gm["mus"] + 1.0) * 0.5 * 223).astype(int), 0, 223)
                        top = [k for k in gm["top_idx"] if tis[cxy[k, 1], cxy[k, 0]]][:6]
                    ov = render_2d_xai_overlay(im, sl, model_2d, meta["is_gvit"],
                                               override_mus=gm["mus"] if gm else None,
                                               override_sigmas=gm["sigmas"] if gm else None, top_indices=top)
                    lat = (time.time() - tf) * 1000.0
                    frames.append(np.hstack([im, ov]))
                    banners.append(prediction_banner_html(classes_2d[pi], float(pr[pi]),
                                                          f"GViT prediction · {f_up.name} · {lat:.0f} ms"))
                    caps.append("Input | GViT explanation: strongest 15% of tissue attribution + the most relevant Gaussian spotlights")
                    bar2.progress((n_i + 1) / len(uploads))
                bar2.empty()
                st.session_state["live2d_sig"] = sig
                st.session_state["live2d_html"] = loop_player_html(frames, banners, caps, interval_ms=2500, img_height=480)
            st.markdown("#### ▶ Live slideshow (loops through every uploaded image)")
            components.html(st.session_state["live2d_html"], height=600)
        if uploaded_img is not None:
            cfg1, cfg2, cfg3 = st.columns([1.3, 1.3, 0.8])
            explainer_label = cfg1.selectbox("Saliency method (same for every model):", list(EXPLAINER_OPTIONS.keys()), key="exp_2d")
            fill_label = cfg2.selectbox("Masked pixels are replaced with:", list(FILL_OPTIONS.keys()), key="fill_2d")
            n_ctrl_2d = cfg3.slider("Control masks per step:", min_value=2, max_value=12, value=6, key="nctrl_2d")
            method_2d = EXPLAINER_OPTIONS[explainer_label]
            fill_2d = FILL_OPTIONS[fill_label]
            if method_2d == "native":
                st.warning("Native maps differ by architecture (GViT Gaussian importance vs. ViT token norms), so their numbers "
                           "are not comparable across models. Use a shared method for any comparison.")
            if method_2d == "occlusion":
                st.info("Occlusion maps are built from the same kind of masking used in the test below, so they tend to score well on it. "
                        "Integrated Gradients is the more independent choice.")

            if uploaded_img is not None:
                file_bytes = np.asarray(bytearray(uploaded_img.getvalue()), dtype=np.uint8)
                img_rgb = cv2.cvtColor(cv2.imdecode(file_bytes, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                img_resized = np.array(Image.fromarray(img_rgb).resize((224, 224), Image.Resampling.BILINEAR))
                img_key = f"{uploaded_img.name}-{len(file_bytes)}"
                img_resized = clean_frame(img_resized)   # same overlay removal as the clean training data

            cache_key = (meta["key"], img_key, method_2d, fill_2d, n_ctrl_2d)
            cache = st.session_state.setdefault("li_cache", {})
            if cache_key not in cache:
                with st.spinner("Computing shared saliency and running masking tests..."):
                    probs_2d = model_probs(model_2d, [img_resized], device)[0]
                    pred_2d = int(np.argmax(probs_2d))
                    sal_2d = compute_saliency(model_2d, img_resized, pred_2d, device, method=method_2d, fill=fill_2d)
                    res_2d = evaluate_local_reliance(model_2d, img_resized, pred_2d, sal_2d, device, classes_2d,
                                                     fill=fill_2d, n_controls=n_ctrl_2d, keep_visuals=True)
                    geom_2d = compute_gvit_geometric_metrics(model_2d, img_resized, device, saliency=sal_2d)
                cache.clear()
                cache[cache_key] = (probs_2d, pred_2d, sal_2d, res_2d, geom_2d)
            probs_2d, pred_2d, sal_2d, res_2d, geom_2d = cache[cache_key]

            render_architecture_banner(meta, geom_2d)

            orig_conf_pct = res_2d["p0"] * 100.0
            pred_cls_name = classes_2d[pred_2d]
            short_model_name = selected_model_name.split(" (")[0]
            s15 = step_at(res_2d, 15)
            v_title, v_col, v_desc, v_fragile = lrs_verdict(res_2d)

            m1, m2, m3, m4 = st.columns(4)
            m1.markdown(f'<div class="card-container"><div class="metric-title">[2D ANALYSIS] Prediction</div>'
                        f'<div class="metric-value" style="color:#004B87;">{pred_cls_name}</div>'
                        f'<div class="metric-sub">Predicted GI class</div></div>', unsafe_allow_html=True)
            m2.markdown(f'<div class="card-container"><div class="metric-title">Baseline Probability</div>'
                        f'<div class="metric-value" style="color:#16A34A;">{orig_conf_pct:.2f}%</div>'
                        f'<div class="metric-sub">Before any masking</div></div>', unsafe_allow_html=True)
            m3.markdown(f'<div class="card-container"><div class="metric-title">Drop at 15%: Salient vs Control</div>'
                        f'<div class="metric-value" style="color:#DC2626;">{-s15["drop_sal_pp"]:+.1f} / {-s15["drop_ctrl_pp"]:+.1f} pp</div>'
                        f'<div class="metric-sub">Gain over control: {fmt_pp(s15["gain_pp"])}</div></div>', unsafe_allow_html=True)
            m4.markdown(f'<div class="card-container"><div class="metric-title">Local Reliance Score</div>'
                        f'<div class="metric-value" style="color:{v_col};">{fmt_pp(res_2d["lrs_pp"])}</div>'
                        f'<div class="metric-sub">{v_title.title()}</div></div>', unsafe_allow_html=True)

            left_explain = (
                f"<strong>📉 Salient vs. control drop:</strong> Replacing the <strong>top 15% of tissue pixels</strong> in "
                f"{short_model_name}'s saliency map with blurred pixels changes <strong>{pred_cls_name}</strong> probability by "
                f"<strong>{-s15['drop_sal_pp']:+.1f} pp</strong>. Masking the same amount of tissue with the same blob shape somewhere else "
                f"changes it by <strong>{-s15['drop_ctrl_pp']:+.1f} pp</strong> (mean of {res_2d['n_controls']} controls). "
                f"Only the difference, <strong>{fmt_pp(s15['gain_pp'])}</strong>, shows that the location matters."
            )
            right_explain = (
                f"<strong>🎯 Local Reliance Score ({fmt_pp(res_2d['lrs_pp'])}):</strong> the average of two gains over the control, measured "
                f"across 5–50% masking: deletion (does removing the region hurt more than removing another region?) "
                f"{fmt_pp(res_2d['del_gain_pp'])}, and insertion (does keeping only the region preserve the prediction better?) "
                f"{fmt_pp(res_2d['ins_gain_pp'])}. {v_desc}"
            )
            st.markdown(
                f"""
                <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(280px, 1fr)); gap:0.85rem; margin-bottom:0.9rem;">
                    <div style="background-color:#FEF2F2; border-left:4px solid #DC2626; padding:0.7rem 0.95rem;
                                border-radius:4px; font-size:0.87rem; color:#1E293B; line-height:1.42;">{left_explain}</div>
                    <div style="background-color:#EFF6FF; border-left:4px solid #2563EB; padding:0.7rem 0.95rem;
                                border-radius:4px; font-size:0.87rem; color:#1E293B; line-height:1.42;">{right_explain}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if v_fragile:
                st.warning(f"Masking a control region alone drops confidence by {s15['drop_ctrl_pp']:.1f} pp at 15%: this model is "
                           "sensitive to masking anywhere, so the raw drop overstates how much it relies on the highlighted spot.")

            # 1. SHOW
            xai_2d_img = render_2d_xai_overlay(
                img_resized, sal_2d, model_2d, meta["is_gvit"],
                override_mus=geom_2d["mus"] if geom_2d else None,
                override_sigmas=geom_2d["sigmas"] if geom_2d else None,
                top_indices=geom_2d["top_idx"] if geom_2d else None,
            )
            v1, v2 = st.columns(2)
            with v1:
                st.markdown("### [PREPROCESSED] Input Frame (224×224)")
                st.image(img_resized, width="stretch")
            with v2:
                method_short = explainer_label.split(" (")[0]
                title_xai = f"### {method_short} Saliency + GViT Gaussians (1σ)" if meta["is_gvit"] else f"### {method_short} Saliency"
                st.markdown(title_xai)
                st.image(xai_2d_img, width="stretch")

            # 2. TEST
            st.markdown("---")
            st.markdown("### 🔍 Step-by-Step Masking Test: Salient Region vs. Shape-Matched Control")
            st.markdown(
                """
                <div style="background-color:#EFF6FF; border-left:4px solid #2563EB; padding:0.75rem 1rem;
                            border-radius:4px; font-size:0.90rem; color:#1E3A8A; margin-bottom:0.8rem;">
                    <strong>How to read this:</strong> each step blurs the top <em>N%</em> of tissue pixels ranked by the saliency map
                    (top row, outlined in red) and, separately, the same number of pixels in a flipped and shifted copy of that map
                    (bottom row, one of the controls shown). A model that really uses local evidence where its saliency points loses
                    <strong>more</strong> confidence in the top row than in the bottom row.
                </div>
                """,
                unsafe_allow_html=True,
            )
            ladder_steps = [s for s in res_2d["steps"] if s["pct"] in [int(f * 100) for f in LADDER_FRACTIONS]]
            strip_cols = st.columns(len(ladder_steps))
            for scol, s_item in zip(strip_cols, ladder_steps):
                with scol:
                    st.image(outline_mask(s_item["masked_img"], s_item["sal_mask"]),
                             caption=f"Salient {s_item['pct']}%: {s_item['p_del_sal']*100:.1f}%", width="stretch")
                    if s_item.get("ctrl_img") is not None:
                        st.image(outline_mask(s_item["ctrl_img"], s_item["ctrl_mask"], (37, 99, 235)),
                                 caption=f"Control {s_item['pct']}%: {s_item['p_del_ctrl']*100:.1f}%", width="stretch")

            ladder_table = [{
                "Tissue Masked": "0% (original)",
                f"{pred_cls_name} Prob. (salient masked)": f"{orig_conf_pct:.2f}%",
                "Change, Salient (pp)": "—",
                "Change, Control (pp, mean ± sd)": "—",
                "Localization Gain (pp)": "—",
                "Top Class After Salient Mask": f"✅ {pred_cls_name}",
            }]
            for s in ladder_steps:
                ladder_table.append({
                    "Tissue Masked": f"Top {s['pct']}%",
                    f"{pred_cls_name} Prob. (salient masked)": f"{s['p_del_sal']*100:.2f}%",
                    "Change, Salient (pp)": f"{-s['drop_sal_pp']:+.1f}",
                    "Change, Control (pp, mean ± sd)": f"{-s['drop_ctrl_pp']:+.1f} ± {s['p_del_ctrl_sd']*100:.1f}",
                    "Localization Gain (pp)": f"{s['gain_pp']:+.1f}",
                    "Top Class After Salient Mask": f"⚠️ {s['new_top_cls']}" if s["flipped"] else f"✅ {s['new_top_cls']}",
                })
            st.table(ladder_table)

            fig_step, (sax1, sax2) = plt.subplots(1, 2, figsize=(11.2, 3.7), dpi=145)
            fig_step.patch.set_facecolor("white")
            xs = [0.0] + [f * 100 for f in res_2d["fractions"]]
            sax1.plot(xs, res_2d["del_sal_curve"], color="#DC2626", marker="o", lw=2.4, label=f"Salient (AUC {res_2d['del_auc_sal']:.3f})")
            sax1.plot(xs, res_2d["del_ctrl_curve"], color="#2563EB", marker="s", lw=2.0, ls="--", label=f"Control (AUC {res_2d['del_auc_ctrl']:.3f})")
            sax1.fill_between(xs, res_2d["del_sal_curve"], res_2d["del_ctrl_curve"], color="#DC2626", alpha=0.10)
            sax1.set_title("Deletion: probability as tissue is blurred", fontweight="bold", color="#004B87")
            sax1.set_xlabel("Tissue pixels blurred (%)")
            sax1.set_ylabel("Probability / unmasked probability")
            sax1.set_ylim(0, 1.15)
            sax1.grid(True, ls="--", alpha=0.45)
            sax1.legend(fontsize=8.5)

            sax2.plot(xs, res_2d["ins_sal_curve"], color="#16A34A", marker="o", lw=2.4, label=f"Salient kept (AUC {res_2d['ins_auc_sal']:.3f})")
            sax2.plot(xs, res_2d["ins_ctrl_curve"], color="#2563EB", marker="s", lw=2.0, ls="--", label=f"Control kept (AUC {res_2d['ins_auc_ctrl']:.3f})")
            sax2.fill_between(xs, res_2d["ins_sal_curve"], res_2d["ins_ctrl_curve"], color="#16A34A", alpha=0.10)
            sax2.set_title("Insertion: probability when only a region stays sharp", fontweight="bold", color="#004B87")
            sax2.set_xlabel("Tissue pixels kept sharp (%)")
            sax2.set_ylabel("Probability / unmasked probability")
            sax2.grid(True, ls="--", alpha=0.45)
            sax2.legend(fontsize=8.5)
            fig_step.tight_layout()
            st.pyplot(fig_step)
            plt.close(fig_step)

            # 3. REPORT
            st.markdown("---")
            html_rep, txt_rep = build_local_inference_report(
                model_name=selected_model_name,
                is_gvit=meta["is_gvit"],
                pred_class=pred_cls_name,
                result=res_2d,
                geom_metrics=geom_2d,
                explainer_label=explainer_label,
                fill_label=fill_label,
                benchmark_summary=st.session_state.get("benchmark_summary"),
            )
            st.markdown(html_rep, unsafe_allow_html=True)
            st.download_button(
                label="📥 Download Local-Inference Report (.TXT)",
                data=txt_rep,
                file_name=f"Local_Inference_Report_{meta['key']}_{pred_cls_name}.txt",
                mime="text/plain",
            )

    # ==========================================================================
    # TAB 3: 2D+T TEMPORAL VIDEO & CONTINUOUS SWEEP GAUSSIAN TRACKING
    # ==========================================================================
    with tab_video:
        render_architecture_banner(meta)
        st.markdown("### [2D+T VIDEO XAI] Sliding 12-Frame Window on Real Endoscopy Video")
        st.caption(
            "The 2D+T model sees the last 12 frames (spaced like the training clips) and predicts the class; the heatmap "
            "explains the newest frame. Gradient x Input is fast enough for near-real-time use; its faithfulness is "
            "checked against Integrated Gradients in --benchmark-2dt --explainer gxi."
        )
        ckpt_2dt_tab = get_checkpoint_paths(meta, mode="2DT")[0]
        if load_checkpoint_payload(ckpt_2dt_tab) is None:
            st.warning(f"No 2D+T checkpoint `{ckpt_2dt_tab}` for this architecture. Predictions below come from the 2D "
                       "warm-start or ImageNet weights with an untrained head and are not meaningful. Train with "
                       "`--train --mode 2DT` first.")
        model_2dt, classes_2dt = get_modality_model(meta["timm_name"], meta["is_gvit"], ckpt_2dt_tab, ckpt_2d, "2DT")

        local_videos = sorted(glob.glob(os.path.join("hyper-kvasir-sample", "*", "*.avi"))
                              + glob.glob(os.path.join("hyper-kvasir", "**", "*.avi"), recursive=True))
        vc1, vc2 = st.columns([1.3, 1.0])
        video_path = None
        if True:
            up = vc1.file_uploader("Upload an endoscopy video (.mp4 / .avi / .mov):", type=["mp4", "avi", "mov"], key="vid_up")
            if up is not None:
                tmp_dir = os.path.join(tempfile.gettempdir(), "mm803_xai_video")
                os.makedirs(tmp_dir, exist_ok=True)
                video_path = os.path.join(tmp_dir, up.name)
                with open(video_path, "wb") as f:
                    f.write(up.getbuffer())

        c1, c2, c3, c4 = vc2.columns(4)
        start_s = c1.number_input("Start (s)", min_value=0.0, value=0.0, step=5.0)
        dur_s = c2.number_input("Length (s)", min_value=2.0, max_value=120.0, value=30.0, step=2.0)
        every = c3.number_input("Explain every N frames", min_value=1, max_value=25, value=3)
        vid_expl = c4.selectbox("Explainer", ["gtok", "gxi", "native"],
                                format_func=lambda k: {"gtok": "Token / Gaussian attribution", "gxi": "Gradient x Input", "native": "Native map"}[k])
        live_play = vc2.checkbox("Live playback (play the explained video in real time while it runs)", value=True)
        run_vid = vc2.button("▶ Run 2D+T XAI on this segment", disabled=video_path is None)

        state_key = f"vidxai::{selected_model_name}"
        if run_vid and video_path:
            bar = st.progress(0.0, text="Processing ...")
            live_cap = st.empty()   # prediction banner, above the video
            live_box = st.empty()
            clock = {"wall0": None, "t0": None}

            def _show_live(rec):
                # Pace to video time: each explained frame is shown when its timestamp is reached,
                # so the clip plays at its true speed if the model keeps up (otherwise as fast as it can).
                now = time.time()
                if clock["wall0"] is None:
                    clock["wall0"], clock["t0"] = now, rec["t"]
                wait = (rec["t"] - clock["t0"]) - (now - clock["wall0"])
                if wait > 0:
                    time.sleep(wait)
                live_box.image(rec["panel"], width="stretch")
                p = rec["probs"]
                live_cap.markdown(prediction_banner_html(classes_2dt[int(np.argmax(p))], float(np.max(p)),
                                                         f"LIVE GViT prediction · t = {rec['t']:.1f} s · "
                                                         f"{rec['latency_ms']:.0f} ms per explained frame"),
                                  unsafe_allow_html=True)

            recs = run_video_xai(model_2dt, classes_2dt, video_path, device, stride=6, start_s=float(start_s),
                                 max_seconds=float(dur_s), every=int(every), explainer=vid_expl,
                                 model_name=selected_model_name.split(" (")[0].replace("GViT-v2-Base", "GViT"),
                                 progress=lambda f, msg: bar.progress(f, text=msg),
                                 on_step=_show_live if live_play else None, show_top=0.2 if live_play else None)
            bar.empty()
            live_box.empty()
            live_cap.empty()
            st.session_state[state_key] = {"records": recs, "video": video_path, "classes": classes_2dt}

        res = st.session_state.get(state_key)
        if not res or not res["records"]:
            st.info("Upload a video, set the start time, and press Run. The segment must be longer than one window "
                    f"({11 * 6 + 1} frames, about 2.7 s at 25 fps).")
        else:
            recs, cls_v = res["records"], res["classes"]
            summ = summarize_video_xai(recs, cls_v)
            truth = os.path.basename(res["video"])[:28]   # uploaded file name (label not known)
            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(f'<div class="card-container"><div class="metric-title">[SEGMENT] Prediction</div><div class="metric-value" style="color:#004B87;">{summ["video_prediction"]}</div><div class="metric-sub">Mean probability over {summ["steps"]} windows ({summ["video_confidence"]*100:.1f}%)</div></div>', unsafe_allow_html=True)
            k2.markdown(f'<div class="card-container"><div class="metric-title">[FILE] Uploaded video</div><div class="metric-value" style="color:#16A34A;font-size:1.1rem;">{truth}</div><div class="metric-sub">Analysed segment</div></div>', unsafe_allow_html=True)
            k3.markdown(f'<div class="card-container"><div class="metric-title">[SPEED] Median latency</div><div class="metric-value" style="color:#DC2626;">{summ["median_latency_ms"]:.0f} ms</div><div class="metric-sub">Prediction + explanation per window</div></div>', unsafe_allow_html=True)
            k4.markdown(f'<div class="card-container"><div class="metric-title">[REAL-TIME] Explained frames / s</div><div class="metric-value" style="color:#2563EB;">{summ["max_explained_fps"]:.1f}</div><div class="metric-sub">On this machine ({device.type.upper()})</div></div>', unsafe_allow_html=True)

            sel = st.slider("Scrub through the processed windows:", 1, len(recs), 1) - 1
            st.image(recs[sel]["panel"], caption=f"t = {recs[sel]['t']:.2f} s", width="stretch")

            fig_v, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 3.6), dpi=140)
            ts = [r["t"] for r in recs]
            P = np.stack([r["probs"] for r in recs])
            for ci, cname in enumerate(cls_v):
                ax1.plot(ts, P[:, ci] * 100.0, lw=2, label=cname)
            ax1.axvline(recs[sel]["t"], color="#16A34A", ls=":", lw=2)
            ax1.set_title("Class probability over time", fontweight="bold", color="#004B87")
            ax1.set_xlabel("Time (s)")
            ax1.set_ylabel("%")
            ax1.grid(True, ls="--", alpha=0.45)
            ax1.legend(fontsize=7.5)
            W = np.stack([r["weights"] for r in recs])
            im = ax2.imshow(W.T, aspect="auto", cmap="Blues", origin="lower",
                            extent=[ts[0], ts[-1] if len(ts) > 1 else ts[0] + 1, 0.5, W.shape[1] + 0.5])
            ax2.set_title("Frame attention inside each window (1 = oldest, 12 = newest)", fontweight="bold", color="#004B87")
            ax2.set_xlabel("Time (s)")
            ax2.set_ylabel("Frame in window")
            fig_v.colorbar(im, ax=ax2, fraction=0.04)
            fig_v.tight_layout()
            st.pyplot(fig_v)
            plt.close(fig_v)

            if st.button("💾 Export this segment as MP4"):
                out_p = os.path.join("xai_videos", f"{os.path.splitext(os.path.basename(res['video']))[0]}_"
                                     f"{meta['key']}_{vid_expl}.mp4")
                os.makedirs("xai_videos", exist_ok=True)
                h, w = recs[0]["panel"].shape[:2]
                fps_in = cv2.VideoCapture(res["video"]).get(cv2.CAP_PROP_FPS) or 25.0
                vw = cv2.VideoWriter(out_p, cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, fps_in / int(every)), (w, h))
                for r in recs:
                    vw.write(cv2.cvtColor(r["panel"], cv2.COLOR_RGB2BGR))
                vw.release()
                with open(out_p, "rb") as f:
                    st.download_button("Download MP4", f.read(), file_name=os.path.basename(out_p), mime="video/mp4")
                st.caption(f"Saved to `{out_p}`.")

    # ==========================================================================
    # TAB 4: WARM-START LoRA FINE-TUNING & DATASET-WIDE XAI FAITHFULNESS BENCHMARK
    # ==========================================================================
    with tab_train:
        st.markdown("### [PEFT ENGINE] Warm-Start LoRA Fine-Tuning (Mixed-Precision Acceleration)")

        fc1, fc2, fc3 = st.columns([1.4, 0.8, 0.8])
        ft_model = fc1.selectbox("Architecture to Fine-Tune:", list(MODEL_REGISTRY.keys()), key="ft_m")
        ft_mode = fc2.selectbox("Modality:", ["2D", "2DT", "3D"], key="ft_mode",
                                format_func=lambda m: {"2D": "2D (Kvasir images)", "2DT": "2D+T (real video clips)",
                                                       "3D": "3D (synthetic meshes)"}[m])
        ft_epochs = fc3.slider("Additional Epochs:", min_value=1, max_value=20, value=3)

        ft_meta = MODEL_REGISTRY[ft_model]
        target_ckpt, ckpt_2d_ref = get_checkpoint_paths(ft_meta, mode=ft_mode)
        existing_info = load_checkpoint_payload(target_ckpt)
        existing_2d_info = load_checkpoint_payload(ckpt_2d_ref)

        if existing_info:
            acc_note = f" • Best Val Acc: {existing_info['best_val_acc']:.2f}%" if existing_info["best_val_acc"] is not None else ""
            st.info(
                f"💾 **Saved {ft_mode} Checkpoint Detected:** `{target_ckpt}` "
                f"(source: `{existing_info['source']}`, trained **{existing_info['epochs_trained']} epoch(s)**{acc_note}). "
                f"Your saved LoRA & Gaussian weights will be warm-started automatically."
            )
        elif ft_mode in MULTI_VIEW_MODES and existing_2d_info:
            st.info(
                f"🔗 **Saved 2D Checkpoint Detected for Cross-Modal Warm-Start:** `{ckpt_2d_ref}` "
                f"({existing_2d_info['epochs_trained']} epochs). Auto mode will initialize the 3D multi-view backbone from these 2D weights."
            )
        else:
            st.warning(f"⚡ No saved checkpoint in `{ft_meta['folder']}/`. Training will initialize from pretrained ImageNet weights.")

        warmstart_choice = st.selectbox(
            "Checkpoint Warm-Start Strategy:",
            [
                "Auto (Resume Saved Checkpoint or Warm-Start 3D from 2D)",
                "Continue Fine-Tuning Existing Saved Checkpoint (Same Modality)",
                "Cross-Modal Warm-Start (Initialize 3D Backbone from Saved 2D Weights)",
                "Fresh Start (Pretrained ImageNet Weights Only — Overwrite)",
            ],
        )

        if st.button("🚀 Start / Resume LoRA Fine-Tuning"):
            st.cache_resource.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            st.markdown("#### Live Training Telemetry")
            ep_label = st.empty()
            epoch_bar = st.progress(0)
            step_label = st.empty()
            step_bar = st.progress(0)
            live_stats_box = st.empty()
            epoch_log_box = st.empty()
            epoch_history_lines = []

            def on_step(ep, total_ep, prior_ep, step, total_steps, batch_loss, avg_loss, elapsed_total, vram_mb, total_vram_mb, prec_label):
                overall_frac = ((ep - 1) + (step / total_steps)) / total_ep
                epoch_bar.progress(min(100, max(0, int(overall_frac * 100))))
                step_bar.progress(min(100, max(0, int((step / total_steps) * 100))))

                eta_sec = (elapsed_total / max(1e-5, overall_frac)) * (1.0 - overall_frac) if overall_frac > 0.01 else 0.0
                ep_label.markdown(f"**Overall Epoch Progress:** Epoch **{ep} / {total_ep}** *(Cumulative: {prior_ep + ep})*")
                step_label.markdown(f"**Current Epoch Batch Step:** Step **{step} / {total_steps}** ({100.0 * step / total_steps:.1f}%)")

                vram_txt = f"{vram_mb:.0f} / {total_vram_mb:.0f} MB ({prec_label})" if vram_mb > 0 else "CPU Mode"
                live_stats_box.markdown(
                    f"""
                    <div style="background-color:#F8FAFC; border:1px solid #CBD5E1; border-radius:6px; padding:0.8rem 1rem;
                                display:grid; grid-template-columns:repeat(4, 1fr); gap:0.8rem; font-size:0.9rem;">
                        <div><strong>Batch Loss:</strong> {batch_loss:.4f}</div>
                        <div><strong>Running Epoch Loss:</strong> {avg_loss:.4f}</div>
                        <div><strong>Elapsed / ETA:</strong> {elapsed_total:.1f}s / {eta_sec:.1f}s</div>
                        <div><strong>GPU VRAM:</strong> {vram_txt}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            def on_epoch(cum_ep, ep, total_ep, avg_loss, val_acc, ep_time, peak_vram_mb, best_acc):
                epoch_history_lines.append(
                    f"✅ **Epoch {cum_ep}** (Run {ep}/{total_ep}) — Train Loss: `{avg_loss:.4f}` | "
                    f"Val Acc: **`{val_acc:.2f}%`** (Best: `{best_acc:.2f}%`) | Time: `{ep_time:.1f}s` | Peak VRAM: `{peak_vram_mb:.0f} MB`"
                )
                epoch_log_box.markdown("\n\n".join(epoch_history_lines))

            ckpt_saved, csv_saved, cm_saved, ws_msg = run_lora_finetuning(
                ft_model,
                mode=ft_mode,
                epochs=ft_epochs,
                warmstart_mode=warmstart_choice,
                step_callback=on_step,
                epoch_callback=on_epoch,
            )
            st.success(f"**Training Complete!** {ws_msg}\n\nSaved weights to `{ckpt_saved}` and telemetry to `{csv_saved}`.")
            if os.path.exists(cm_saved):
                st.image(cm_saved, caption="Updated Multi-Class Confusion Matrix", width=520)
            st.cache_resource.clear()

        # ======================================================================
        # DATASET-WIDE LOCAL-INFERENCE BENCHMARK (FAIR, PAIRED, WITH CONTROLS)
        # ======================================================================
        st.markdown("---")
        st.markdown("### 📉 [LOCAL-INFERENCE BENCHMARK] Dataset-Wide Comparison Across Architectures")
        st.markdown(
            """
            <div style="background-color:#F1F5F9; border-left:4px solid #64748B; padding:0.75rem 1rem;
                        border-radius:4px; font-size:0.90rem; color:#1E293B; margin-bottom:0.8rem;">
                <strong>Protocol:</strong> the same class-balanced validation frames, the same saliency method, the same blur fill
                and the same shape-matched controls for every model. The headline metric is the
                <strong>Local Reliance Score (LRS)</strong>: how much more the model depends on the region its saliency highlights
                than on an equally sized, equally shaped region elsewhere (deletion and insertion, 5–50% of tissue).
                By default, only frames that <em>every</em> model classifies correctly are scored, so differences in accuracy
                or confidence do not leak into the comparison. GViT is compared against each baseline with a paired permutation
                test (Holm-corrected).
            </div>
            """,
            unsafe_allow_html=True,
        )

        model_short = {k.split(" (")[0]: k for k in MODEL_REGISTRY}
        bq1, bq2, bq3 = st.columns([1.4, 1.0, 1.0])
        bench_models = bq1.multiselect("Architectures:", list(model_short.keys()), default=list(model_short.keys()), key="bench_models")
        bench_split = bq2.selectbox("Split:", ["val", "test"], key="bench_split")
        n_per_class = bq3.slider("Frames per class:", min_value=2, max_value=40, value=8, key="bench_npc")
        bq4, bq5, bq6, bq7 = st.columns([1.3, 1.3, 0.8, 1.0])
        bench_exp_label = bq4.selectbox("Saliency method:", [k for k in EXPLAINER_OPTIONS if EXPLAINER_OPTIONS[k] != "native"], key="bench_exp")
        bench_fill_label = bq5.selectbox("Fill:", list(FILL_OPTIONS.keys()), key="bench_fill")
        bench_nctrl = bq6.slider("Controls:", 2, 12, 6, key="bench_nctrl")
        bench_only_correct = bq7.checkbox("Only frames all models get right", value=True, key="bench_correct")

        # Training parity check: unequal training budgets confound any comparison
        parity_rows = []
        for sn in bench_models:
            pinfo = load_checkpoint_payload(get_checkpoint_paths(MODEL_REGISTRY[model_short[sn]], mode="2D")[0])
            parity_rows.append({
                "Architecture": sn,
                "2D checkpoint": "found" if pinfo else "none (ImageNet only)",
                "Epochs trained": pinfo["epochs_trained"] if pinfo else 0,
                "Best val acc (%)": f"{pinfo['best_val_acc']:.2f}" if pinfo and pinfo["best_val_acc"] is not None else "n/a",
            })
        st.table(parity_rows)
        if len({r["Epochs trained"] for r in parity_rows}) > 1:
            st.warning("Models were trained for different numbers of epochs. Train them to the same budget (or to convergence) "
                       "before drawing conclusions; otherwise differences may reflect training, not architecture.")

        if st.button("🧪 Run Local-Inference Benchmark", key="run_bench") and bench_models:
            samples, bench_classes = select_benchmark_samples(split=bench_split, n_per_class=n_per_class, seed=0)
            if not samples:
                st.error(f"No real images found under kvasir-split/{bench_split}/<class>/. The benchmark needs real frames "
                         "(synthetic renders would not support any claim).")
            else:
                bench_bar = st.progress(0)
                bench_txt = st.empty()
                b_models = {}
                for sn in bench_models:
                    info = MODEL_REGISTRY[model_short[sn]]
                    _, c2d = get_checkpoint_paths(info, mode="2D")
                    b_models[sn], _ = get_modality_model(info["timm_name"], info["is_gvit"], c2d, c2d, "2D")

                def _bench_progress(frac, msg):
                    bench_bar.progress(min(100, int(frac * 100)))
                    bench_txt.caption(msg)

                rows_b, summary_b = run_local_inference_benchmark(
                    b_models, samples, bench_classes, device,
                    method=EXPLAINER_OPTIONS[bench_exp_label], fill=FILL_OPTIONS[bench_fill_label],
                    n_controls=bench_nctrl, only_all_correct=bench_only_correct, progress=_bench_progress,
                )
                st.session_state["benchmark_summary"] = summary_b
                st.session_state["benchmark_rows"] = rows_b

        summary_b = st.session_state.get("benchmark_summary")
        if summary_b:
            st.markdown(f"**Frames sampled:** {summary_b['n_sampled']} • **Frames scored:** {summary_b['n_evaluated']} • "
                        f"**Protocol:** {summary_b['protocol']}")
            if summary_b["n_evaluated"] < 20:
                st.warning("Fewer than 20 frames were scored; confidence intervals will be wide. Increase frames per class.")
            st.table([{k: (f"{v:+.2f}" if isinstance(v, float) and ("pp" in k or "CI" in k) else (f"{v:.1f}" if isinstance(v, float) else v))
                       for k, v in r.items()} for r in summary_b["rows"]])
            if summary_b["test_lines"]:
                st.markdown("**Paired tests (GViT vs. each baseline, on the same frames):**")
                for line in summary_b["test_lines"]:
                    st.markdown(f"- {line}")
            elif summary_b["n_evaluated"] >= 2:
                st.caption("Include GViT-Base in the selection to run paired tests against it.")

            fig_xai = plot_benchmark_figure(summary_b)
            st.pyplot(fig_xai)
            os.makedirs("benchmark_results", exist_ok=True)
            xai_fig_path = os.path.join("benchmark_results", "MM803_Local_Inference_Benchmark_300dpi.png")
            fig_xai.savefig(xai_fig_path, dpi=300, bbox_inches="tight")
            plt.close(fig_xai)
            write_csv(os.path.join("benchmark_results", "local_inference_per_image.csv"), st.session_state.get("benchmark_rows", []))
            write_csv(os.path.join("benchmark_results", "local_inference_summary.csv"), summary_b["rows"])
            write_csv(os.path.join("benchmark_results", "local_inference_tests.csv"), summary_b["tests"])
            dl1, dl2 = st.columns(2)
            with open(xai_fig_path, "rb") as f:
                dl1.download_button("📥 Benchmark Figure (300 DPI .PNG)", data=f.read(),
                                    file_name="MM803_Local_Inference_Benchmark.png", mime="image/png")
            with open(os.path.join("benchmark_results", "local_inference_per_image.csv"), "rb") as f:
                dl2.download_button("📥 Per-Image Results (.CSV)", data=f.read(),
                                    file_name="local_inference_per_image.csv", mime="text/csv")

        # ----------------------------------------------------------------------
        # Ground-truth lesion test (e.g. Kvasir-SEG): the most direct test of local inference
        # ----------------------------------------------------------------------
        st.markdown("---")
        st.markdown("### 🎯 [LESION GROUND TRUTH] Does the Model Use the Lesion Itself? (Kvasir-SEG style masks)")
        st.markdown(
            """
            <div style="background-color:#F1F5F9; border-left:4px solid #64748B; padding:0.75rem 1rem;
                        border-radius:4px; font-size:0.90rem; color:#1E293B; margin-bottom:0.8rem;">
                Uses expert lesion masks instead of saliency maps. <strong>Necessity gain</strong>: drop in target-class probability when the
                lesion is blurred, minus the drop when an equally sized lesion-shaped region elsewhere is blurred.
                <strong>Sufficiency gain</strong>: probability when only the lesion stays sharp, minus when only a control region stays sharp.
                These two need no explainer at all. <strong>Saliency in lesion</strong> and the <strong>pointing game</strong> check whether
                each model's saliency lands on the lesion (compare with the lesion-area column, which is the chance level).
                Kvasir-SEG images also appear in Kvasir v2, so images whose names match training files are excluded automatically.
            </div>
            """,
            unsafe_allow_html=True,
        )
        lq1, lq2 = st.columns(2)
        lesion_img_dir = lq1.text_input("Lesion images folder:", value=os.path.join("Kvasir-SEG", "images"), key="les_img")
        lesion_mask_dir = lq2.text_input("Lesion masks folder:", value=os.path.join("Kvasir-SEG", "masks"), key="les_mask")
        lq3, lq4, lq5 = st.columns([1.0, 1.0, 1.4])
        default_target = classes_2d.index("polyps") if "polyps" in classes_2d else 0
        lesion_target = lq3.selectbox("Target class:", classes_2d, index=default_target, key="les_target")
        lesion_n = lq4.slider("Images:", 10, 200, 40, step=10, key="les_n")
        lesion_models = lq5.multiselect("Architectures:", list(model_short.keys()), default=list(model_short.keys()), key="les_models")

        if st.button("🧪 Run Lesion Ground-Truth Test", key="run_lesion") and lesion_models:
            if not (os.path.isdir(lesion_img_dir) and os.path.isdir(lesion_mask_dir)):
                st.error("Both folders must exist. Download Kvasir-SEG and point these fields at its images/ and masks/ folders.")
            else:
                train_names = set()
                tr_dir = os.path.join("kvasir-split", "train")
                if os.path.isdir(tr_dir):
                    for _, _, fs in os.walk(tr_dir):
                        train_names.update(os.path.splitext(f)[0] for f in fs)
                l_models = {}
                for sn in lesion_models:
                    info = MODEL_REGISTRY[model_short[sn]]
                    _, c2d = get_checkpoint_paths(info, mode="2D")
                    l_models[sn], _ = get_modality_model(info["timm_name"], info["is_gvit"], c2d, c2d, "2D")
                les_bar = st.progress(0)
                les_txt = st.empty()

                def _les_progress(frac, msg):
                    les_bar.progress(min(100, int(frac * 100)))
                    les_txt.caption(msg)

                les_rows, les_summary = run_lesion_mask_benchmark(
                    l_models, lesion_img_dir, lesion_mask_dir, classes_2d.index(lesion_target), classes_2d, device,
                    n_images=lesion_n, method=EXPLAINER_OPTIONS[bench_exp_label], fill=FILL_OPTIONS[bench_fill_label],
                    n_controls=bench_nctrl, exclude_names=train_names, progress=_les_progress,
                )
                st.session_state["lesion_summary"] = les_summary
                write_csv(os.path.join("benchmark_results", "lesion_per_image.csv"), les_rows)
                write_csv(os.path.join("benchmark_results", "lesion_summary.csv"), les_summary["rows"])

        les_summary = st.session_state.get("lesion_summary")
        if les_summary:
            st.markdown(f"**Image/mask pairs used:** {les_summary['n_pairs']} • **Excluded (name matches a training image):** {les_summary['excluded']}")
            st.table([{k: (f"{v:.1f}" if isinstance(v, float) else v) for k, v in r.items()} for r in les_summary["rows"]])
            for line in les_summary["test_lines"]:
                st.markdown(f"- {line}")

        # Comparative Study Table & 300-DPI Efficiency Figure
        st.markdown("---")
        st.markdown("### [COMPARATIVE STUDY] Efficiency vs. Diagnostic Accuracy")
        st.caption("Read from each model's training CSV. Rows without a logged peak VRAM are left out of the VRAM plot.")

        rows = []
        for m_disp, m_info in MODEL_REGISTRY.items():
            for csv_f in sorted(glob.glob(os.path.join(m_info["folder"], "training_metrics_*.csv"))):
                bname = os.path.basename(csv_f)
                mod_tag = "3D" if "_3d_" in bname else "2D"
                with open(csv_f, "r") as f:
                    data = list(csv.DictReader(f))
                if data:
                    last = data[-1]
                    acc_col = "Validation Accuracy" if "Validation Accuracy" in last else "Val_Accuracy"
                    time_col = "Time Elapsed Seconds" if "Time Elapsed Seconds" in last else "Epoch_Time_s"
                    vram_val = float(last.get("Peak VRAM MB", 0.0) or 0.0)
                    rows.append({
                        "Modality": mod_tag,
                        "Architecture": m_disp.split(" (")[0],
                        "Epochs": last["Epoch"],
                        "Best Val Acc (%)": f"{max(float(r[acc_col]) for r in data):.2f}",
                        "Epoch Time (s)": f"{float(last[time_col]):.2f}",
                        "Peak VRAM (MB)": f"{vram_val:.0f}" if vram_val > 0 else "Legacy Log",
                    })

        if rows:
            st.table(rows)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0), dpi=150)
            fig.patch.set_facecolor("white")
            labels = [f"{r['Modality']}-{r['Architecture']}" for r in rows]
            accs = [float(r["Best Val Acc (%)"]) for r in rows]
            vrams = [float(r["Peak VRAM (MB)"]) if r["Peak VRAM (MB)"].isdigit() else None for r in rows]
            times = [float(r["Epoch Time (s)"]) for r in rows]
            colors = ["#16A34A" if "gvit" in lbl.lower() else "#004B87" for lbl in labels]

            for i, lbl in enumerate(labels):
                if vrams[i] is None:
                    continue
                ax1.scatter(vrams[i], accs[i], s=140, color=colors[i], edgecolor="black", zorder=4)
                ax1.annotate(lbl, (vrams[i], accs[i]), textcoords="offset points", xytext=(6, 5), fontsize=8.5, fontweight="bold")
            ax1.set_title("Validation Accuracy vs. Peak VRAM (Green = GViT)", fontweight="bold", color="#004B87")
            ax1.set_xlabel("Peak GPU VRAM (MB) — Lower is Better")
            ax1.set_ylabel("Best Validation Accuracy (%)")
            ax1.grid(True, linestyle="--", alpha=0.45)

            bars = ax2.barh(labels, times, color=colors, edgecolor="#1E293B")
            ax2.set_title("Training Speed per Epoch (Seconds)", fontweight="bold", color="#004B87")
            ax2.set_xlabel("Seconds / Epoch — Lower is Faster")
            ax2.grid(axis="x", linestyle="--", alpha=0.45)
            for b in bars:
                w = b.get_width()
                ax2.text(w + 0.05, b.get_y() + b.get_height() / 2, f"{w:.2f}s", va="center", fontsize=8.5, fontweight="bold")

            fig.tight_layout()
            st.pyplot(fig)

            os.makedirs("artifacts_gvit_base", exist_ok=True)
            pareto_path = os.path.join("artifacts_gvit_base", "MM803_GI_Comparative_Study_300dpi.png")
            fig.savefig(pareto_path, dpi=300, bbox_inches="tight")
            plt.close(fig)
            with open(pareto_path, "rb") as f:
                st.download_button(
                    label="📥 Download 300-DPI Comparative Benchmark Figure (.PNG)",
                    data=f.read(),
                    file_name="MM803_GI_Comparative_Study.png",
                    mime="image/png",
                )
        else:
            st.info("No CSV metrics found yet. Click **Start / Resume LoRA Fine-Tuning** above to generate 2D/3D comparative metrics.")


def _load_model_for_cli(meta, device):
    classes = get_classes_for_modality("2D")
    ckpt_2d = get_checkpoint_paths(meta, mode="2D")[0]
    payload = load_checkpoint_payload(ckpt_2d)
    if payload and payload["classes"] and len(payload["classes"]) == len(classes):
        classes = payload["classes"]
    m = UnifiedGI2D3DModel(timm_name=meta["timm_name"], num_classes=len(classes), is_gvit=meta["is_gvit"], pretrained=True)
    if payload is not None:
        model_sd = m.state_dict()
        remapped = {}
        for k, v in payload["state_dict"].items():
            tk = k if k.startswith(("core.", "view_pooling.")) else f"core.{k}"
            if tk in model_sd and model_sd[tk].shape == v.shape:
                remapped[tk] = v
        m.load_state_dict(remapped, strict=False)
    else:
        print(f"WARNING: no 2D checkpoint for {meta['key']} - using ImageNet weights with an untrained head.")
    return m.to(device).eval(), classes


def run_benchmark_cli(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, classes = {}, None
    for disp, meta in MODEL_REGISTRY.items():
        short = disp.split(" (")[0]
        if args.models and short not in args.models:
            continue
        models[short], classes = _load_model_for_cli(meta, device)
    out = args.out
    os.makedirs(out, exist_ok=True)

    samples, ds_classes = select_benchmark_samples(split=args.split, n_per_class=args.per_class, seed=args.seed)
    if samples:
        print(f"Local-inference benchmark on {len(samples)} frames from kvasir-split/{args.split} ...")
        rows, summary = run_local_inference_benchmark(
            models, samples, ds_classes, device, method=args.method, fill=args.fill, n_controls=args.controls,
            only_all_correct=not args.all_frames, seed=args.seed,
            progress=lambda f, msg: print(f"  [{f*100:5.1f}%] {msg}", end="\r"),
        )
        print()
        write_csv(os.path.join(out, "local_inference_per_image.csv"), rows)
        write_csv(os.path.join(out, "local_inference_summary.csv"), summary["rows"])
        write_csv(os.path.join(out, "local_inference_tests.csv"), summary["tests"])
        fig = plot_benchmark_figure(summary)
        fig.savefig(os.path.join(out, "MM803_Local_Inference_Benchmark_300dpi.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Scored {summary['n_evaluated']} of {summary['n_sampled']} frames ({summary['protocol']}).")
        for r in summary["rows"]:
            print(f"  {r['Architecture']:<14} acc {r['Accuracy on sample (%)']:5.1f}%  LRS {r['LRS mean (pp)']:+6.2f} pp "
                  f"[{r['LRS 95% CI low']:+.2f}, {r['LRS 95% CI high']:+.2f}]  n={r['n']}")
        for line in summary["test_lines"]:
            print("  " + line)
    else:
        print(f"No images under kvasir-split/{args.split}; skipping the saliency benchmark.")

    if args.lesion_images and args.lesion_masks:
        train_names = set()
        tr_dir = os.path.join("kvasir-split", "train")
        if os.path.isdir(tr_dir):
            for _, _, fs in os.walk(tr_dir):
                train_names.update(os.path.splitext(f)[0] for f in fs)
        target = classes.index(args.lesion_class)
        print(f"Lesion ground-truth test on up to {args.lesion_n} images ...")
        l_rows, l_sum = run_lesion_mask_benchmark(
            models, args.lesion_images, args.lesion_masks, target, classes, device, n_images=args.lesion_n,
            method=args.method, fill=args.fill, n_controls=args.controls, exclude_names=train_names, seed=args.seed,
        )
        write_csv(os.path.join(out, "lesion_per_image.csv"), l_rows)
        write_csv(os.path.join(out, "lesion_summary.csv"), l_sum["rows"])
        print(f"Used {l_sum['n_pairs']} pairs ({l_sum['excluded']} excluded as training-name matches).")
        for r in l_sum["rows"]:
            print("  " + ", ".join(f"{k}: {v:.2f}" if isinstance(v, float) else f"{k}: {v}" for k, v in r.items()))
        for line in l_sum["test_lines"]:
            print("  " + line)
    print(f"Results written to {out}/")


if __name__ == "__main__":
    if "--benchmark" in sys.argv:
        parser = argparse.ArgumentParser(description="Fair local-inference benchmark (GViT vs. baselines)")
        parser.add_argument("--benchmark", action="store_true")
        parser.add_argument("--split", default="val")
        parser.add_argument("--per-class", type=int, default=25)
        parser.add_argument("--method", choices=["ig", "occlusion"], default="ig")
        parser.add_argument("--fill", choices=["blur", "mean", "black"], default="blur")
        parser.add_argument("--controls", type=int, default=6)
        parser.add_argument("--all-frames", action="store_true", help="score all sampled frames, not only those every model gets right")
        parser.add_argument("--models", nargs="*", default=None, help="e.g. GViT-Base ViT-Base")
        parser.add_argument("--lesion-images", default=None)
        parser.add_argument("--lesion-masks", default=None)
        parser.add_argument("--lesion-class", default="polyps")
        parser.add_argument("--lesion-n", type=int, default=100)
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--out", default="benchmark_results")
        parser.add_argument("--run-tag", default="", help="tag of the 2D run to evaluate (e.g. clean)")
        parser.add_argument("--gpu", default=None, help="GPU index (sets CUDA_VISIBLE_DEVICES)")
        _bargs = parser.parse_args()
        RUN_TAG = _bargs.run_tag
        run_benchmark_cli(_bargs)
    elif "--prepare-video-clips" in sys.argv:
        parser = argparse.ArgumentParser(description="Cut labelled endoscopy videos (e.g. HyperKvasir) into 12-frame clips")
        parser.add_argument("--prepare-video-clips", action="store_true")
        parser.add_argument("--videos", required=True, help="folder with the video files (searched recursively)")
        parser.add_argument("--labels-csv", default=None, help="CSV with video id + finding; without it, parent folder = class")
        parser.add_argument("--id-col", default=None)
        parser.add_argument("--label-col", default=None)
        parser.add_argument("--class-map", default=None, help='JSON {"regex": "class"} to merge findings into classes')
        parser.add_argument("--include", nargs="*", default=None, help="keep only these classes (after mapping)")
        parser.add_argument("--out", default="hyperkvasir-clips")
        parser.add_argument("--clips-per-video", type=int, default=8)
        parser.add_argument("--frames", type=int, default=12, help="frames per clip (the models expect 12)")
        parser.add_argument("--stride", type=int, default=6, help="frame step inside a clip (6 at 30 fps = 0.2 s)")
        parser.add_argument("--min-videos", type=int, default=6, help="drop classes with fewer videos")
        parser.add_argument("--val-frac", type=float, default=0.15)
        parser.add_argument("--test-frac", type=float, default=0.15)
        parser.add_argument("--workers", type=int, default=4)
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--gpu", default=None, help=argparse.SUPPRESS)
        args = parser.parse_args()
        prepare_video_clips(args.videos, args.labels_csv, args.out, args.id_col, args.label_col, args.clips_per_video,
                            args.frames, args.stride, args.min_videos, args.include, args.class_map,
                            args.val_frac, args.test_frac, args.seed, args.workers)
    elif "--eval-video" in sys.argv:
        parser = argparse.ArgumentParser(description="Video-level 2D+T accuracy: all clips per video, TTA, ensembles")
        parser.add_argument("--eval-video", action="store_true")
        parser.add_argument("--data-2dt", default=None)
        parser.add_argument("--run-tag", default="")
        parser.add_argument("--models", nargs="+", default=["GViT-v2-Base", "ViT-Base"])
        parser.add_argument("--out", default=None, help="CSV with every setting")
        parser.add_argument("--tags", nargs="*", default=None,
                            help="several run tags (e.g. cv0 cv1 cv2 cv3 cv4): evaluates each and their ensemble")
        parser.add_argument("--gpu", default=None)
        args = parser.parse_args()
        if args.data_2dt:
            DATA_2DT_ROOT = args.data_2dt
        RUN_TAG = args.run_tag
        run_video_level_eval(args.models, torch.device("cuda" if torch.cuda.is_available() else "cpu"), out=args.out,
                             tags=args.tags)
    elif "--select-clips" in sys.argv:
        parser = argparse.ArgumentParser(description="Confident-clip selection for 2D+T training with a trained 2D model")
        parser.add_argument("--select-clips", action="store_true")
        parser.add_argument("--videos", default="hyper-kvasir-sample", help="folder with the videos (class sub-folders)")
        parser.add_argument("--src-clips", default="hyperkvasir-clips", help="existing clips folder (split + val/test reused)")
        parser.add_argument("--out", default="hyperkvasir-clips-sel")
        parser.add_argument("--scorer", default="auto", help="2D model short name, or auto = best 2D validation accuracy")
        parser.add_argument("--candidates", type=int, default=40, help="candidate clips scored per training video")
        parser.add_argument("--keep", type=int, default=8, help="clips kept per training video")
        parser.add_argument("--stride", type=int, default=6)
        parser.add_argument("--workers", type=int, default=6, help="video-decoding threads")
        parser.add_argument("--scorer-tag", default="", help="tag of the 2D run used as scorer (e.g. clean)")
        parser.add_argument("--gpu", default=None, help="GPU index (sets CUDA_VISIBLE_DEVICES)")
        args = parser.parse_args()
        RUN_TAG = args.scorer_tag
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        best = None
        for disp, meta in MODEL_REGISTRY.items():
            short = disp.split(" (")[0]
            if args.scorer != "auto" and short != args.scorer:
                continue
            pl = load_checkpoint_payload(get_checkpoint_paths(meta, mode="2D")[0])
            if pl is None:
                continue
            acc = pl["best_val_acc"] if pl["best_val_acc"] is not None else -1.0
            print(f"2D candidate scorer {short}: best val {acc}")
            if best is None or acc > best[0]:
                best = (acc, short, meta, pl)
        if best is None:
            sys.exit("No trained 2D model found: run --train --mode 2D first.")
        acc, short, meta, pl = best
        sc_classes = list(pl["classes"] or TARGET_CLASSES_2D)
        sc = UnifiedGI2D3DModel(meta["timm_name"], num_classes=len(sc_classes), is_gvit=meta["is_gvit"], pretrained=False)
        sd = {(k if k.startswith(("core.", "view_pooling.")) else f"core.{k}"): v for k, v in pl["state_dict"].items()}
        sc.load_state_dict(sd, strict=False)
        print(f"Scorer: {short} (2D, best val {acc}), classes {sc_classes}")
        select_confident_clips(args.videos, args.src_clips, args.out, sc.to(device), sc_classes, device,
                               candidates=args.candidates, keep=args.keep, stride=args.stride, workers=args.workers)
    elif "--prepare-sequences" in sys.argv:
        parser = argparse.ArgumentParser(description="Cut frame sequences (+ optional masks, e.g. PolypGen) into 12-frame clips")
        parser.add_argument("--prepare-sequences", action="store_true")
        parser.add_argument("--sequences", required=True, help="folder whose sub-folders are sequences")
        parser.add_argument("--label", required=True, help="class name for all these sequences, e.g. polyp")
        parser.add_argument("--out", default="polypgen-clips")
        parser.add_argument("--images-subdir", default="images")
        parser.add_argument("--masks-subdir", default="masks")
        parser.add_argument("--frames", type=int, default=12)
        parser.add_argument("--stride", type=int, default=1)
        parser.add_argument("--val-frac", type=float, default=0.15)
        parser.add_argument("--test-frac", type=float, default=0.15)
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--gpu", default=None, help=argparse.SUPPRESS)
        args = parser.parse_args()
        prepare_frame_sequences(args.sequences, args.label, args.out, args.images_subdir, args.masks_subdir,
                                args.frames, args.stride, args.val_frac, args.test_frac, args.seed)
    elif "--make-3d-data" in sys.argv:
        parser = argparse.ArgumentParser(description="Generate the synthetic 3D GI dataset with lesion ground truth")
        parser.add_argument("--make-3d-data", action="store_true")
        parser.add_argument("--out", default="gi3d-synthetic")
        parser.add_argument("--per-class", type=int, default=160, help="training meshes per class")
        parser.add_argument("--val-per-class", type=int, default=None, help="default: per-class / 4")
        parser.add_argument("--test-per-class", type=int, default=None, help="default: per-class / 4")
        parser.add_argument("--workers", type=int, default=4)
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--gpu", default=None, help=argparse.SUPPRESS)
        args = parser.parse_args()
        generate_synthetic_3d_dataset(args.out, args.per_class, args.val_per_class, args.test_per_class,
                                      seed=args.seed, workers=args.workers)
    elif "--benchmark-3d" in sys.argv or "--benchmark-2dt" in sys.argv:
        modality = "2DT" if "--benchmark-2dt" in sys.argv else "3D"
        mod = MODALITY_LABEL[modality]
        parser = argparse.ArgumentParser(
            description=f"{mod} XAI benchmark ({'real video clips' if modality == '2DT' else 'synthetic meshes with lesion ground truth'})")
        parser.add_argument("--benchmark-3d", action="store_true")
        parser.add_argument("--benchmark-2dt", action="store_true")
        parser.add_argument("--data-3d", default=None, help="3D data root (default: medshapenet-3d or gi3d-synthetic)")
        parser.add_argument("--data-2dt", default=None, help=f"2D+T clips folder (default: {DATA_2DT_DEFAULT})")
        parser.add_argument("--split", default="test")
        parser.add_argument("--models", nargs="*", default=None, help="short names, e.g. GViT-Base ViT-Base Swin-Base ConvNeXt-Tiny")
        parser.add_argument("--per-class", type=int, default=None,
                            help="max test videos (2D+T) or meshes (3D) per class (default: all)")
        parser.add_argument("--clips-per-video", type=int, default=None, help="2D+T: max clips per test video, spread evenly")
        parser.add_argument("--explainer", choices=["ig", "gxi", "gtok"], default="ig",
                            help="ig = Integrated Gradients (reference); gxi = Gradient x Input (fast); "
                                 "gtok = token-space attribution through each model's tokenizer (Gaussians for GViT)")
        parser.add_argument("--controls", type=int, default=4)
        parser.add_argument("--ig-steps", type=int, default=16)
        parser.add_argument("--fill", choices=["blur", "mean", "black"], default="blur")
        parser.add_argument("--all-samples", action="store_true", help="score every test sample, not only those all models get right")
        parser.add_argument("--examples", type=int, default=4, help="number of example figures to save")
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--out", default=None, help=f"default: benchmark_{modality.lower()}_results")
        parser.add_argument("--run-tag", default="", help="checkpoint tag used with --train")
        parser.add_argument("--gpu", default=None, help="GPU index (sets CUDA_VISIBLE_DEVICES)")
        args = parser.parse_args()
        if args.data_3d:
            DATA_3D_ROOT = args.data_3d
        if args.data_2dt:
            DATA_2DT_ROOT = args.data_2dt
        RUN_TAG = args.run_tag
        out_dir = args.out or f"benchmark_{modality.lower()}_results"
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ds = UnifiedGIFineTuneDataset(mode=modality, split=args.split)
        if ds.use_synthetic:
            sys.exit(f"No {mod} samples under {get_data_root(modality)}/{args.split}. "
                     + ("Run --make-3d-data first." if modality == "3D" else "Run --prepare-video-clips first."))
        classes = ds.classes
        rng = np.random.default_rng(args.seed)
        samples = []
        for ci in range(len(classes)):
            items = sorted(p for p, l in ds.samples if l == ci)
            by_unit = {}
            for p in items:
                by_unit.setdefault(sample_group(p, modality), []).append(p)
            units = sorted(by_unit)
            if args.per_class and len(units) > args.per_class:
                units = [units[int(j)] for j in sorted(rng.choice(len(units), size=args.per_class, replace=False))]
            for u in units:
                clips = sorted(by_unit[u])
                if args.clips_per_video and modality == "2DT" and len(clips) > args.clips_per_video:
                    pick = np.linspace(0, len(clips) - 1, args.clips_per_video).round().astype(int)
                    clips = [clips[int(j)] for j in sorted(set(pick.tolist()))]
                samples += [(p, ci) for p in clips]
        models = {}
        for disp, meta in MODEL_REGISTRY.items():
            short = disp.split(" (")[0]
            if args.models and short not in args.models:
                continue
            ck = get_checkpoint_paths(meta, mode=modality)[0]
            payload = load_checkpoint_payload(ck)
            if payload is None:
                print(f"SKIP {short}: no {mod} checkpoint {ck} (train it with --train --mode {modality}).")
                continue
            if payload["classes"] and list(payload["classes"]) != list(classes):
                print(f"SKIP {short}: checkpoint classes {payload['classes']} differ from data classes {classes}.")
                continue
            m = UnifiedGI2D3DModel(meta["timm_name"], num_classes=len(classes), is_gvit=meta["is_gvit"], pretrained=False)
            m.load_state_dict(payload["state_dict"], strict=False)
            models[short] = m.to(device).eval()
            print(f"Loaded {short} ({mod}, {payload['epochs_trained']} epochs, best val {payload['best_val_acc']}).")
        if not models:
            sys.exit(f"No trained {mod} models to evaluate.")
        n_units = len({sample_group(p, modality) for p, _ in samples})
        print(f"{mod} XAI benchmark: {len(samples)} samples ({n_units} independent units) from "
              f"{get_data_root(modality)}/{args.split}, classes {classes}")
        rows, summary, tests, acc, n_scored = run_3d_xai_benchmark(
            models, samples, classes, device, fill=args.fill, n_controls=args.controls, ig_steps=args.ig_steps,
            only_all_correct=not args.all_samples, seed=args.seed, out=out_dir, n_examples=args.examples,
            modality=modality, explainer=args.explainer,
        )
        lab = metric_labels(modality)
        keys = ["lrs_pp", "lesion_enrichment", "pointing_hit", "necessity_gain_pp", "view_attention_rho"]
        if modality == "3D":
            keys[3:3] = ["auroc_3d", "topk_iou_3d_pct"]
        else:
            keys += ["temporal_corr", "peak_jump_px"]
        print(f"\n=== {mod} XAI SUMMARY ({EXPLAINERS_MV[args.explainer]}; mean [95% CI] over independent units) ===")
        for r in summary:
            print(f"{r['Architecture']:<14} acc {r['Test accuracy (%)']:5.1f}% | per-unit acc {r['Per-unit accuracy (%)']:5.1f}% "
                  f"| scored units {r['n scored units']}")
            for k in keys:
                if r[lab[k] + " n"]:
                    print(f"    {lab[k]:<30} {r[lab[k]]:8.3f} {r[lab[k] + ' CI']}  (n={r[lab[k] + ' n']})")
        if modality == "2DT" and all(r[lab["lesion_enrichment"] + " n"] == 0 for r in summary):
            print("  (No lesion masks in these clips, so only faithfulness (LRS) is reported. "
                  "Add PolypGen clips via --prepare-sequences for localisation ground truth.)")
        for t in tests:
            sig = "significant" if t["p_holm"] < 0.05 else "n.s."
            print(f"  {t['metric']}: {t['comparison']} = {t['mean_diff']:+.3f} (n={t['n']}, Holm p={t['p_holm']:.3g}, {sig})")
        print(f"Results written to {out_dir}/")
    elif "--xai-video" in sys.argv:
        parser = argparse.ArgumentParser(description="2D+T XAI video player: sliding 12-frame window over a real video")
        parser.add_argument("--xai-video", required=True, help="video file (.avi / .mp4 / .mov)")
        parser.add_argument("--model", default="GViT-Base", help="GViT-Base | ViT-Base | Swin-Base | ConvNeXt-Tiny")
        parser.add_argument("--out", default=None, help="output MP4 (default: xai_videos/<video>_<model>_<explainer>.mp4)")
        parser.add_argument("--start", type=float, default=0.0, help="start time (s)")
        parser.add_argument("--seconds", type=float, default=30.0, help="length of the segment to process (s)")
        parser.add_argument("--every", type=int, default=5, help="explain every N-th input frame (5 at 25 fps = 5 per second)")
        parser.add_argument("--stride", type=int, default=6, help="frame spacing inside the window (use the training value)")
        parser.add_argument("--explainer", choices=["gtok", "gxi", "native"], default="gtok", help="gtok = token-space attribution (Gaussian for GViT); gxi = Gradient x Input; native = model's own map")
        parser.add_argument("--show", action="store_true", help="also show a live window (needs a display; q quits)")
        parser.add_argument("--run-tag", default="")
        parser.add_argument("--gpu", default=None, help="GPU index (sets CUDA_VISIBLE_DEVICES)")
        args = parser.parse_args()
        RUN_TAG = args.run_tag
        disp = next((d for d in MODEL_REGISTRY if d.split(" (")[0] == args.model), None)
        if disp is None:
            sys.exit(f"Unknown model {args.model}. Choose from {[d.split(' (')[0] for d in MODEL_REGISTRY]}.")
        meta = MODEL_REGISTRY[disp]
        ck = get_checkpoint_paths(meta, mode="2DT")[0]
        payload = load_checkpoint_payload(ck)
        if payload is None or not payload["classes"]:
            sys.exit(f"No 2D+T checkpoint {ck}. Train it with --train --mode 2DT first.")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        classes = list(payload["classes"])
        m = UnifiedGI2D3DModel(meta["timm_name"], num_classes=len(classes), is_gvit=meta["is_gvit"], pretrained=False)
        m.load_state_dict(payload["state_dict"], strict=False)
        m = m.to(device).eval()
        out_mp4 = args.out or os.path.join(
            "xai_videos", f"{os.path.splitext(os.path.basename(args.xai_video))[0]}_{meta['key']}_{args.explainer}.mp4")
        print(f"{args.model} 2D+T on {args.xai_video} ({args.start:.1f}s + {args.seconds:.1f}s, every {args.every} frames) "
              f"on {device.type.upper()} ...", flush=True)
        recs = run_video_xai(m, classes, args.xai_video, device, stride=args.stride, start_s=args.start,
                             max_seconds=args.seconds, every=args.every, explainer=args.explainer,
                             model_name=args.model, out_mp4=out_mp4, show=args.show,
                             progress=lambda f, msg: print(f"  [{f * 100:5.1f}%] {msg}", end="\r", flush=True))
        print()
        s = summarize_video_xai(recs, classes)
        if not s:
            sys.exit("Segment too short: it must be longer than one 12-frame window.")
        print(f"Segment prediction: {s['video_prediction']} ({s['video_confidence'] * 100:.1f}%) over {s['steps']} windows")
        print(f"Median latency {s['median_latency_ms']:.0f} ms per explained frame -> up to {s['max_explained_fps']:.1f} explained frames/s")
        print(f"Saved {out_mp4}")
    elif "--train" in sys.argv:
        parser = argparse.ArgumentParser(description="Unified 2D / 2D+T / 3D GI Warm-Start LoRA Fine-Tuning")
        parser.add_argument("--train", action="store_true")
        parser.add_argument("--mode", nargs="+", default=["BOTH"],
                            choices=["2D", "2DT", "3D", "BOTH", "ALL"],
                            help="2D = Kvasir images, 2DT = real video clips, 3D = synthetic meshes; "
                                 "BOTH = 2D 3D (V4 behaviour), ALL = 2D 2DT 3D. 2D runs first so later modes can warm-start from it.")
        parser.add_argument("--epochs", type=int, default=3)
        parser.add_argument("--models", nargs="*", default=None, help="short names, e.g. GViT-Base ViT-Base Swin-Base ConvNeXt-Tiny")
        parser.add_argument("--data-3d", default=None, help="3D data root (default: medshapenet-3d or gi3d-synthetic)")
        parser.add_argument("--data-2dt", default=None, help=f"2D+T clips folder (default: {DATA_2DT_DEFAULT})")
        parser.add_argument("--batch-size", type=int, default=None, help="default: 16 for 2D, 2 for 2D+T/3D (each sample = 12 frames)")
        parser.add_argument("--workers", type=int, default=4, help="DataLoader workers")
        parser.add_argument("--lr", type=float, default=3e-4)
        parser.add_argument("--warmstart", choices=["auto", "fresh", "cross"], default="auto",
                            help="auto: resume same checkpoint, else 2D+T/3D from 2D; fresh: ImageNet only; cross: from 2D")
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--run-tag", default="", help="suffix for 2D+T/3D checkpoint and metric files")
        parser.add_argument("--patience", type=int, default=None, help="early stop after N epochs without val improvement")
        parser.add_argument("--balanced", action="store_true", help="class-balanced cross-entropy (inverse class frequency)")
        parser.add_argument("--no-synthetic", action="store_true", help="2D: do not add the GAN images in synthetic_output/")
        parser.add_argument("--strong-aug", action="store_true",
                            help="training augmentation: flips, rotation, crop, colour jitter (same for all frames of a clip)")
        parser.add_argument("--label-smoothing", type=float, default=0.0)
        parser.add_argument("--warm-2d-tag", default="", help="2D+T/3D: warm-start from the 2D run with this tag")
        parser.add_argument("--mil-bag", type=int, default=0, help="2D+T: train on bags of N clips per video (MIL)")
        parser.add_argument("--bags-per-video", type=int, default=2, help="MIL: bags drawn per video per epoch")
        parser.add_argument("--temporal-reg", type=float, default=0.0,
                            help="GViT-v2, 2D+T/3D: weight of the Gaussian temporal-consistency penalty (e.g. 0.1)")
        parser.add_argument("--epoch-size", type=int, default=None,
                            help="samples per epoch, drawn with replacement (equal-compute comparisons)")
        parser.add_argument("--select-by-video", action="store_true",
                            help="2D+T: choose the best epoch and early-stop on per-video validation accuracy")
        parser.add_argument("--gpu", default=None, help="GPU index (sets CUDA_VISIBLE_DEVICES)")
        args = parser.parse_args()
        if args.data_3d:
            DATA_3D_ROOT = args.data_3d
        if args.data_2dt:
            DATA_2DT_ROOT = args.data_2dt
        RUN_TAG = args.run_tag
        USE_SYNTHETIC_2D = not args.no_synthetic
        STRONG_AUG = args.strong_aug
        WARM_2D_TAG = args.warm_2d_tag
        ws = {"auto": "Auto (Resume Saved Checkpoint or Warm-Start 3D from 2D)",
              "fresh": "Fresh (ImageNet pretrained only)",
              "cross": "Cross-Modal (Warm-Start 3D from 2D)"}[args.warmstart]

        modes = []
        for md in args.mode:
            for x in {"BOTH": ["2D", "3D"], "ALL": ["2D", "2DT", "3D"]}.get(md, [md]):
                if x not in modes:
                    modes.append(x)
        modes.sort(key=["2D", "2DT", "3D"].index)
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'all')})")
        print(f"Modes: {[MODALITY_LABEL[m] for m in modes]} | data: "
              + ", ".join(f"{MODALITY_LABEL[m]} -> {get_data_root(m)}" for m in modes))
        for m_name in MODEL_REGISTRY.keys():
            if args.models and m_name.split(" (")[0] not in args.models:
                continue
            for md in modes:
                print(f"\n=== Fine-Tuning {m_name} [{MODALITY_LABEL[md]}] ===", flush=True)
                ck, csv_p, cm_p, msg = run_lora_finetuning(m_name, mode=md, epochs=args.epochs, lr=args.lr,
                                                           warmstart_mode=ws, batch_size=args.batch_size,
                                                           num_workers=args.workers, seed=args.seed,
                                                           patience=args.patience, balanced_loss=args.balanced,
                                                           label_smoothing=args.label_smoothing,
                                                           select_by_video=args.select_by_video,
                                                           epoch_size=args.epoch_size,
                                                           temporal_reg=args.temporal_reg,
                                                           mil_bag=args.mil_bag, bags_per_video=args.bags_per_video)
                print(f"Saved: {ck} | metrics: {csv_p} | confusion matrix: {cm_p}", flush=True)
    else:
        main()