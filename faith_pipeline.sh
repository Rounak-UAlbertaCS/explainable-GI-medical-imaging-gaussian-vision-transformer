cd ~/mm803 && source venv/bin/activate && mkdir -p logs
echo "== 1. faithfulness-guided 2D fine-tune (GPU 7)"
CUDA_VISIBLE_DEVICES=7 python -u seg_faith_ft.py --tag segdel > logs/seg_faith.log 2>&1
grep -E "^start|^epoch|^SELECTED" logs/seg_faith.log
if [ -f artifacts_gvit2_base/lora_weights_gvit2_base_segdel.pth ]; then
  echo "== 2. video model: additive head + temporal regulariser 0.5, warm start segdel"
  MM803_ADDITIVE_HEAD=1 python gi_2d_3d_workstation_V5.py --train --mode 2DT --data-2dt hyperkvasir-clips-selc --warmstart cross \
    --warm-2d-tag segdel --balanced --strong-aug --label-smoothing 0.1 --select-by-video --epochs 15 --patience 4 --workers 12 \
    --models GViT-v2-Base --run-tag segdelt5 --temporal-reg 0.5 --gpu 7 > logs/train_2dt_segdelt5.log 2>&1
  grep -E "Early|Saved" logs/train_2dt_segdelt5.log | cut -c1-150
  echo "== 3. evaluation on the 34 test videos"
  CUDA_VISIBLE_DEVICES=7 python rt_jitter_eval.py --skip-base --out rt_jitter_extra3 --extra \
    "gvit_w_additive_segdel=gvit2_base|artifacts_gvit2_base/lora_weights_2dt_gvit2_base_segdelt5.pth|additive" \
    "gvit_w_additive_ks_segdel=gvit2_base|artifacts_gvit2_base/lora_weights_2dt_gvit2_base_segdelt5.pth|additive_ks" \
    > logs/rt_jitter_extra3.log 2>&1
  tail -2 logs/rt_jitter_extra3.log
fi
echo "FAITH PIPELINE DONE"
