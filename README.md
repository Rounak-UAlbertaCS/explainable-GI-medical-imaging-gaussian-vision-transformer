# GViT: Explainable GI Medical Imaging with a Gaussian Vision Transformer

A pre-registered evaluation of a Gaussian Vision Transformer on endoscopy images, colonoscopy video and 3D CT.

GViT replaces the fixed square patches of a Vision Transformer (ViT) with Gaussian tokens. Each token has a
learnable centre and size, so the model can show which region each part of its decision came from. We ask two
questions:

1. Do GViT's lesion maps match expert outlines better than ViT-Base, Swin-Base and ConvNeXt-Tiny?
2. Does its most relevant Gaussian lie on the lesion, and does *moving* the Gaussians help?

Rounak Mazumder. MM803 group project (Group 8), University of Alberta. This is our own implementation of the idea in
Hernandez et al. [1], not their official code.

> **Research code only. Not a medical device and not validated for clinical use.**

## Contents

[Findings](#findings) · [Method](#method) · [Results](#results) · [Repository layout](#repository-layout) ·
[Installation](#installation) · [Data](#data) · [Usage](#usage) · [Reproducing the video results](#reproducing-the-video-results) ·
[Limitations](#limitations) · [Author](#author) · [Citation](#citation) · [License](#license) · [References](#references)

## Findings

- **2D and video frames:** GViT-v3 lesion maps beat ViT-Base, Swin-Base and ConvNeXt-Tiny on all four test sets.
- **3D CT:** GViT beat all three on 2 of 6 external test sets (both colorectal liver metastases).
- **Resolution matters more than movement:** a fixed grid with the same number of tokens (ViT-28 in 2D,
  Fixed-490 in 3D) was as good or better. Moving the Gaussians helped only with 9 to 16 tokens.
- **Video explanations:** GViT's built-in map was steadier and flickered less than Grad-CAM on 144
  REAL-Colon segments, and needs no gradients. It was not faster, and did not point at the polyp more often.

## Method

```
image / video frame / CT surface views
  -> frozen patch features (stride 8, 28 x 28)
  -> Gaussian tokenizer: offset head moves centre mu_k and rescales sigma_k, then Gaussian pooling
  -> ViT-Base, 12 blocks, ImageNet weights frozen, LoRA (rank 8, alpha 16) on qkv
  -> lesion-map head      m(p) = sum_i g_i(p) s_i / sum_i g_i(p)
  -> additive kernel head score = sum_k c_k + b        (video)
```

Token: `t_k = t_grid + tanh(alpha) * (sum_p g_k(p) F(p) - t_grid)`, with the position embedding resampled at `mu_k`.

| Model | Tokens | Notes |
|---|---|---|
| GViT-v1 | 196 | Colour descriptor only; poor maps |
| GViT-v2 | 196 | Pools patch features; starts exactly as ViT (gate = 0). Used for video |
| GViT-v3 | 784 | 28 x 28 grid, moves up to 12 cells. Used for the 2D results |
| ViT-28 | 784 | Control: same tokens as v3, no Gaussian geometry |
| GViT-3D / GViT-AD | 490 | Surface Gaussians on organ meshes; AD = adaptive density |

The **lesion-map head** is trained with binary cross-entropy plus soft Dice against expert masks. With the
**additive kernel head**, the class score is the sum of one contribution per Gaussian plus a bias, so the
explanation is the computation itself. On 183 checked frames the sum matched the score within 0.005.

## Results

### Lesion-map Dice, 2D and video frames (mean of 3 seeds)

| Test set (units) | GViT-v3 | ViT-28 (fixed) | ViT-Base | Swin-Base | ConvNeXt-Tiny |
|---|---|---|---|---|---|
| Kvasir-SEG (174) | **0.890** | 0.900 | 0.866 | 0.783 | 0.779 |
| PolypGen images (1,006) | **0.752** | 0.765 | 0.708 | 0.617 | 0.607 |
| CVC-ClinicDB + ETIS (122) | **0.677** | 0.688 | 0.602 | 0.476 | 0.474 |
| PolypGen video (21 sequences) | **0.647** | 0.658 | 0.603 | 0.549 | 0.546 |

Bold: significantly better than ViT-Base, Swin-Base and ConvNeXt-Tiny (Holm p <= 0.00015).

### 3D vertex Dice, external CT test sets

| Test set (patients) | GViT | Fixed grid | ViT-Base | Swin-Base | ConvNeXt-Tiny | Beats all three? |
|---|---|---|---|---|---|---|
| KiTS19 kidney (41) | 0.683 | 0.727 | 0.706 | 0.665 | 0.718 | no |
| KiTS23 kidney (270) | 0.681 | 0.700 | 0.665 | 0.616 | 0.663 | 2 of 3 |
| CRLM liver (143) | **0.382** | 0.383 | 0.289 | 0.162 | 0.245 | yes |
| HCC-TACE-Seg (92) | 0.272 | 0.293 | 0.202 | 0.195 | 0.235 | 2 of 3 |
| WAW-TACE (194) | 0.254 | 0.288 | 0.200 | 0.212 | 0.283 | 2 of 3 |
| WORC liver (60) | **0.364** | 0.379 | 0.318 | 0.175 | 0.256 | yes |

### Is the top Gaussian on the lesion?

| Data | GViT | Chance |
|---|---|---|
| PolypGen images | 37.7% | 9.4% |
| PolypGen video frames | 40.7% | 9.5% |
| WORC liver CT | 49.4% | 12.9% |

This is well above chance, but in the one head-to-head test it was not significantly better than the top patch of
ViT-Base or ViT-28 (Holm p = 0.47 for both).

### Does moving the Gaussians help?

| Tokens | Comparison | Test set | Dice difference [95% CI] |
|---|---|---|---|
| 49 | moving vs fixed | CVC-ColonDB | -0.004 [-0.029, 0.021] |
| 196 | moving vs fixed | CVC-ColonDB | -0.005 [-0.025, 0.015] |
| 49 | moving + coverage loss vs fixed | BKAI-IGH | -0.000 [-0.009, 0.009] |
| 16 | moving + coverage loss vs fixed (size also learned) | BKAI-IGH | +0.075 [0.065, 0.085] |
| 16 | position + size vs size only | Kvasir-SEG | +0.034 [0.021, 0.048] |
| 9 | position + size vs size only | Kvasir-SEG | +0.031 [0.015, 0.048] |
| 16 | size only vs fixed | Kvasir-SEG | +0.234 [0.210, 0.258] |

### Stability of video explanations (REAL-Colon, 144 segments, equal smoothing)

| Method | Steadiness (higher better) | Hotspot jump, px (lower) | Flicker (lower) | Faithfulness, pp (higher) |
|---|---|---|---|---|
| GViT, built-in | 0.896 | 45 | 0.076 | +1.4 |
| ViT + Grad-CAM | 0.838 | 60 | 0.087 | +2.2 |
| ViT + Grad-CAM++ | 0.805 | 65 | 0.095 | +1.2 |
| ViT + attention rollout | 0.977 | 52 | 0.023 | -2.8 |

- GViT vs Grad-CAM and Grad-CAM++: steadiness, jump and flicker all p < 0.001. Faithfulness vs Grad-CAM: not significant.
- Rollout is steadier, but removing what it highlights does not lower the score.
- **PolypGen, 19 sequences:** flicker 0.061 vs 0.084 for Grad-CAM (p = 0.0005). Steadiness, jump and pointing
  (20% vs 15%) were not significant.
- **Robustness to small image changes, 107 clips:** map similarity 0.70 vs 0.63 for Grad-CAM (p < 0.001).
- **Speed, matched run on one RTX A4000:** GViT 112 ms, Grad-CAM 97 ms, Grad-CAM++ 61 ms per frame.

### Kvasir v2 classification baselines (8 classes)

| Model | Evaluation | Accuracy (%) | Macro F1 |
|---|---|---|---|
| Swin-Tiny | held-out test, 1,600 images | 92.87 | 0.929 |
| Swin-Tiny | 10-fold CV | 93.31 ± 0.88 | 0.933 |
| ConvNeXt-Tiny + MixUp/CutMix | 5-fold CV (validation) | 93.89 ± 0.39 | - |
| ConvNeXt-Tiny, basic augmentation | 5-fold CV (validation) | 92.00 ± 0.91 | - |
| ConvMixer + attention | held-out test, 1,200 images | 85.08 | 0.842 |

Splits and recipes differ, so these rows should not be ranked against each other.

### Protocol for the lesion-map studies

Hypothesis, data and test were frozen before each study. Models had to pass data and code checks and a pilot
before any test image was used, and each test set was evaluated once. Units are patients, video sequences or
near-duplicate image groups. Tests are paired sign-flip permutations (20,000) with Holm correction and bootstrap
95% confidence intervals (5,000). "GViT is better" requires beating all three standard models.

## Repository layout

Suggested layout: keep the scripts in the root, because several of them load the main program by file name.

```
.
|-- README.md, requirements.txt, .gitignore, LICENSE
|-- gi_2d_3d_workstation_V5.py      main program: models, training, explanations, benchmarks, Streamlit UI
|
|-- download_hyperkvasir_sample.py  HyperKvasir labelled videos
|-- dl_all.py, check_ds.py          open GI video datasets; dataset sizes
|-- make_cv_folds.py                5 cross-validation folds, split by video
|-- crlm_get.py, crlm_prep.py       liver-metastasis CT download and slices
|
|-- seg_guided_ft.py                fine-tune so the explanation falls inside the lesion mask
|-- seg_faith_ft.py                 mask + faithfulness fine-tuning, additive head
|-- crlm_gvit.py                    liver CT slice test (exploratory, not in the report)
|
|-- rt_jitter_eval.py               stability on 34 HyperKvasir videos (development)
|-- polypgen_confirm.py             confirmatory test, PolypGen
|-- realcolon_confirm.py            confirmatory test, REAL-Colon; also extracts the frames used
|-- realcolon_ext.py                REAL-Colon with all baselines (table above)
|-- rt_bench.py, rt_speed2.py       robustness and speed; matched speed run
|-- dense_cv_eval.py, summ.py, select_best_samples.py
|
|-- demo_*.py, real3d_demo.py, lesion_demo.py    demo videos
|-- realtime_demo/                  live demo and helpers (own README)
|-- *.sh                            pipelines; paths and GPU numbers need editing
`-- studies/                        code for Studies 1-26 (to be added)
```

## Installation

Tested with Python 3.8.10 on Linux and NVIDIA RTX A4000 GPUs.

```bash
git clone https://github.com/Rounak-UAlbertaCS/explainable-GI-medical-imaging-gaussian-vision-transformer.git gvit && cd gvit
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` (versions used):

```
torch==2.4.1
torchvision==0.19.1
timm==1.0.30
transformers==4.45.2
numpy==1.24.4
scipy==1.10.1
pandas==2.0.3
opencv-python-headless
pillow==10.4.0
matplotlib==3.7.5
plotly
streamlit==1.40.1
trimesh==4.12.2
pydicom==2.4.4
requests==2.32.4
tqdm
```

- `opencv-python-headless` has no display window. For `--show` or `realtime_demo/realtime_xai.py`, install
  `opencv-python` instead.
- ImageNet weights are downloaded by `timm` on first use.
- `transformers` is needed only for `real3d_demo.py` (estimated depth).

## Data

No dataset is included. Download each from its official source, follow its terms, and do not redistribute it.

| Dataset | Used for | Expected location |
|---|---|---|
| Kvasir v2 [2] | 2D classification | `kvasir-split/{train,val}/<class>/` |
| Kvasir-SEG [3] | Lesion masks | `ext_data/kvasir-seg/Kvasir-SEG/{images,masks}/` |
| HyperKvasir videos [4] | Video training and development | `hyper-kvasir-sample/<class>/` |
| PolypGen sequences [5] | Video confirmation | `ext_data/shared_data/polypgen_seq/seq*/{images,masks}/` (path set in the scripts) |
| REAL-Colon [6] | Video confirmation | `ext_data/real-colon/` |
| CRLM, TCIA [7] | Exploratory liver CT | `ext_data/crlm/` |
| Synthetic 3D GI meshes | 3D classification | `gi3d-synthetic/` (generated, see below) |

Studies 1-26 also used CVC-ClinicDB, CVC-ColonDB, ETIS-Larib, BKAI-IGH, MSD Liver, KiTS19/23, HCC-TACE-Seg,
WAW-TACE, WORC and ACRIN 6664.

## Usage

Main program (add `--gpu N` to choose a GPU):

```bash
P="python gi_2d_3d_workstation_V5.py"

# Data
python download_hyperkvasir_sample.py --out hyper-kvasir-sample
$P --prepare-video-clips --videos hyper-kvasir-sample --out hyperkvasir-clips
$P --make-3d-data --per-class 160 --workers 8

# 2D training
$P --train --mode 2D --no-synthetic --models GViT-v2-Base ViT-Base --run-tag clean \
   --epochs 6 --patience 2 --strong-aug --label-smoothing 0.1

# Choose informative clips, then train on video
$P --select-clips --scorer-tag clean --videos hyper-kvasir-sample --src-clips hyperkvasir-clips \
   --out hyperkvasir-clips-selc --candidates 40 --keep 8
$P --train --mode 2DT --data-2dt hyperkvasir-clips-selc --warmstart cross --warm-2d-tag clean \
   --models GViT-v2-Base ViT-Base --run-tag clean --balanced --strong-aug --label-smoothing 0.1 \
   --select-by-video --epochs 15 --patience 4

# Synthetic 3D training
$P --train --mode 3D --models GViT-v2-Base ViT-Base --epochs 10 --run-tag full3d

# Explanation benchmarks
$P --benchmark-2dt --data-2dt hyperkvasir-clips-selc --run-tag clean --clips-per-video 2 --explainer gtok
$P --benchmark-3d --run-tag full3d --explainer gtok

# Explain one video (writes an MP4)
$P --xai-video <video.avi> --model GViT-v2-Base --run-tag clean --seconds 30

# Web interface: 2D, video and 3D tabs
MM803_MODE_TAGS="2D=clean,2DT=clean,3D=full3d" streamlit run gi_2d_3d_workstation_V5.py
```

| Setting | Meaning |
|---|---|
| `--explainer gtok` / `gxi` / `ig` | Token (Gaussian) attribution / Gradient x Input / Integrated Gradients |
| `--run-tag` | Name added to checkpoints and result files |
| `MM803_ADDITIVE_HEAD=1` | Train GViT with the additive kernel head |
| `MM803_MODE_TAGS`, `MM803_RUN_TAG` | Which checkpoints the interface loads |

Checkpoint tags: `clean` = overlay-free frames, `add` = additive head, `segdel` = mask + faithfulness fine-tuning,
`segdelt5` = the video model built from `segdel`, `cv0`-`cv4` = folds, `full3d` = synthetic 3D.

## Reproducing the video results

First train the `clean` models above (ViT-Base `clean` is the Grad-CAM baseline). Then:

```bash
# 1. 2D GViT with the additive head
MM803_ADDITIVE_HEAD=1 python gi_2d_3d_workstation_V5.py --train --mode 2D --no-synthetic --models GViT-v2-Base \
  --run-tag add --epochs 6 --patience 2 --strong-aug --label-smoothing 0.1

# 2. Mask + faithfulness fine-tuning (needs Kvasir-SEG)
python seg_faith_ft.py --tag segdel

# 3. Video model
MM803_ADDITIVE_HEAD=1 python gi_2d_3d_workstation_V5.py --train --mode 2DT --data-2dt hyperkvasir-clips-selc \
  --warmstart cross --warm-2d-tag segdel --models GViT-v2-Base --run-tag segdelt5 --temporal-reg 0.5 \
  --balanced --strong-aug --label-smoothing 0.1 --select-by-video --epochs 15 --patience 4

# 4. Tests
python polypgen_confirm.py
python dl_all.py                       # large download; paths are set to ~/mm803
python realcolon_confirm.py --gvit segdelt5=artifacts_gvit2_base/lora_weights_2dt_gvit2_base_segdelt5.pth
python realcolon_ext.py                # all baselines
python realcolon_ext.py --stats        # writes stats.json
python rt_bench.py                     # robustness and speed
python rt_speed2.py                    # matched speed run
```

The shell scripts and `dl_all.py` assume the project is in `~/mm803`; change this to your folder.

## Limitations

- Lesion-map models are trained with expert masks, so their maps are trained outputs.
- One backbone (ViT-Base with LoRA) and one training recipe. The video models use a single split and one seed.
- 2D units are near-duplicate image groups, not patients.
- Some test sets were chosen after earlier results were known.
- The synthetic 3D meshes are for development and are separate from the CT results above.
- No GAN results are reported, and no clinician study was done.

**Next steps:** a loss that pulls Gaussians onto the lesion, tested with 9 to 49 tokens; re-testing pointing on
video; larger adaptive Gaussians for 3D tumours; a study with endoscopists.

## Author

**Rounak Mazumder**, University of Alberta.

Developed as part of the MM803 group project (Group 8). It covers:

- Studies 1-26: lesion maps in 2D, video frames and 3D CT, surface Gaussians, and the movable-token studies
- Video explanations: additive kernel head, fine-tuning, REAL-Colon and PolypGen stability tests, robustness, speed
- Kvasir v2 classification baselines
- The 2D / video / 3D workstation and the demo videos

The code for Studies 1-26 is not in this repository yet; it will go under `studies/`.

## Citation

```bibtex
@misc{mazumder_gvit_2026,
  title        = {GViT: Explainable GI Medical Imaging with a Gaussian Vision Transformer},
  author       = {Mazumder, Rounak},
  year         = {2026},
  howpublished = {GitHub repository},
  note         = {MM803 group project (Group 8), University of Alberta}
}
```

## License

**TODO:** choose a license (for example MIT) and add a `LICENSE` file. Datasets and pretrained
weights keep their own licenses.

## References

1. J. Hernandez et al., "GViT: Representing images as Gaussians for visual recognition," arXiv:2506.23532, 2025.
2. K. Pogorelov et al., "Kvasir: A multi-class image dataset for computer aided gastrointestinal disease detection," ACM MMSys, 2017.
3. D. Jha et al., "Kvasir-SEG: A segmented polyp dataset," MMM, 2020.
4. H. Borgli et al., "HyperKvasir, a comprehensive multi-class image and video dataset for gastrointestinal endoscopy," Sci. Data 7, 283, 2020.
5. S. Ali et al., "A multi-centre polyp detection and segmentation dataset for generalisability assessment," Sci. Data 10, 75, 2023.
6. C. Biffi et al., "REAL-Colon: A dataset for developing real-world AI applications in colonoscopy," Sci. Data 11, 2024.
7. A. L. Simpson et al., "Preoperative CT and survival data for patients undergoing resection of colorectal liver metastases," Sci. Data 11, 2024.
8. A. Dosovitskiy et al., "An image is worth 16x16 words," ICLR, 2021.
9. E. J. Hu et al., "LoRA: Low-rank adaptation of large language models," ICLR, 2022.
10. R. R. Selvaraju et al., "Grad-CAM," ICCV, 2017.

The full reference list is in the project report.
