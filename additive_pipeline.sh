cd ~/mm803 && source venv/bin/activate && mkdir -p logs
echo "== 1. sanity check: contributions add up to the class score"
CUDA_VISIBLE_DEVICES=5 python - <<'EOF'
import importlib.util, torch
spec = importlib.util.spec_from_file_location("v5", "gi_2d_3d_workstation_V5.py"); v5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v5)
m = v5.UnifiedGI2D3DModel("vit_base_patch16_224", num_classes=5, is_gvit=2, pretrained=False, additive=True).cuda().eval()
torch.nn.init.normal_(m.kernel_attn[-1].weight, std=0.05)
with torch.no_grad():
    x = torch.randn(1, 12, 3, 224, 224, device="cuda"); lg = m(x)
    c = m.kernel_contributions(2); b = m.core.get_classifier().bias[2]
print("logit-bias", float(lg[0, 2] - b), "sum of contributions", float(c.sum()), "shape", tuple(c.shape))
print("SANITY OK" if abs(float(lg[0, 2] - b) - float(c.sum())) < 1e-2 else "SANITY FAILED")
EOF
echo "== 2. 2D fine-tune with the additive head (warm start from the clean 2D GViT)"
python - <<'EOF'
import torch
p = torch.load("artifacts_gvit2_base/lora_weights_gvit2_base_clean.pth", map_location="cpu")
p["best_val_acc"] = None; p["epochs_trained"] = 0
torch.save(p, "artifacts_gvit2_base/lora_weights_gvit2_base_add.pth"); print("warm-start file ready")
EOF
MM803_ADDITIVE_HEAD=1 python gi_2d_3d_workstation_V5.py --train --mode 2D --no-synthetic --models GViT-v2-Base --run-tag add \
  --epochs 6 --patience 2 --strong-aug --label-smoothing 0.1 --workers 12 --gpu 5 > logs/train_2d_add.log 2>&1
grep -E "Epoch|Saved|Early" logs/train_2d_add.log | tail -8 | cut -c1-170
echo "== 3. 2D+T with the additive head + temporal regulariser 0.5 (kernels + explanation steadiness)"
MM803_ADDITIVE_HEAD=1 python gi_2d_3d_workstation_V5.py --train --mode 2DT --data-2dt hyperkvasir-clips-selc --warmstart cross \
  --warm-2d-tag add --balanced --strong-aug --label-smoothing 0.1 --select-by-video --epochs 15 --patience 4 --workers 12 \
  --models GViT-v2-Base --run-tag addt5 --temporal-reg 0.5 --gpu 5 > logs/train_2dt_addt5.log 2>&1
grep -E "Epoch|Saved|Early" logs/train_2dt_addt5.log | tail -6 | cut -c1-170
echo "== 4. evaluation on the 34 test videos (exploratory, amendment 3)"
CUDA_VISIBLE_DEVICES=5 python rt_jitter_eval.py --skip-base --out rt_jitter_extra2 --extra \
  "gvit_w_additive=gvit2_base|artifacts_gvit2_base/lora_weights_2dt_gvit2_base_addt5.pth|additive" \
  "gvit_w_additive_ks=gvit2_base|artifacts_gvit2_base/lora_weights_2dt_gvit2_base_addt5.pth|additive_ks" \
  "gvit_w_builtin_ks=gvit2_base|artifacts_gvit2_base/lora_weights_2dt_gvit2_base_clean.pth|builtin_ks" \
  "vit_w_gradcam_ema2=vit_base|artifacts_vit_base/lora_weights_2dt_vit_base_clean.pth|gradcam_ema" > logs/rt_jitter_extra2.log 2>&1
tail -3 logs/rt_jitter_extra2.log
echo "ADDITIVE PIPELINE DONE"
