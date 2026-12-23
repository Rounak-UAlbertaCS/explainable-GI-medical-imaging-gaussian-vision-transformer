#!/usr/bin/env bash
# Re-run the cross-validation part of cv_mil.sh (clip selection for all non-test videos, folds, 5 fold models,
# ensemble test). Also evaluates all 5 clean 2D+T models per video (all clips) while the GPU is free.
GPU="${1:?usage: bash cv_only.sh <gpu>}"
cd ~/mm803 || exit 1
source venv/bin/activate
PY="python gi_2d_3d_workstation_V5.py"
stamp() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [cv] $*" | tee -a logs/pipeline.log; }
REG="--balanced --strong-aug --label-smoothing 0.1"
rm -rf cv hyperkvasir-clips-selcv

stamp "0. video-level eval, all 5 clean 2D+T models"
$PY --eval-video --data-2dt hyperkvasir-clips-selc --run-tag clean \
    --models GViT-v2-Base GViT-Base ViT-Base Swin-Base ConvNeXt-Tiny --out logs/eval_video_clean_all.csv \
    --gpu "$GPU" 2>&1 | grep -vE "Warning|warn" | tee logs/cv_eval_clean_all.log &
EVAL_PID=$!

stamp "1. clip selection for all non-test videos"
$PY --select-clips --scorer-tag clean --videos hyper-kvasir-sample --src-clips hyperkvasir-clips-cvsrc \
    --out hyperkvasir-clips-selcv --candidates 40 --keep 8 --workers 8 --gpu "$GPU" 2>&1 | tail -n 8 | tee logs/cv_select.log
stamp "2. folds"
python make_cv_folds.py --k 5 2>&1 | tee logs/cv_folds.log
for k in 0 1 2 3 4; do
  stamp "3. fold $k: GViT-v2 (tag cv$k)"
  $PY --train --mode 2DT --models GViT-v2-Base --data-2dt "cv/fold$k" --warmstart cross --warm-2d-tag clean \
      --run-tag "cv$k" $REG --select-by-video --epochs 15 --patience 4 --workers 12 --gpu "$GPU" 2>&1 | tee "logs/cv_fold$k.log"
done
wait $EVAL_PID
stamp "4. 5-fold ensemble on the test videos"
$PY --eval-video --data-2dt hyperkvasir-clips-selc --models GViT-v2-Base --tags cv0 cv1 cv2 cv3 cv4 \
    --out logs/eval_video_cv5.csv --gpu "$GPU" 2>&1 | grep -vE "Warning|warn" | tee logs/cv_eval_cv5.log
stamp "CV FINISHED"
