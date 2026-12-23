#!/usr/bin/env bash
# Push 2D+T per-video accuracy (GViT-v2, clean frames), alongside the other queues on the same GPU:
#   1. MIL: video-level training on bags of 4 clips per video (single split, tag clean_mil) + video-level eval
#   2. 5-fold cross-validation by video: clip selection for all non-test videos, folds, 5 models (tags cv0..cv4)
#   3. test evaluation of the 5-fold ensemble (rule fixed in advance: mean over all clips, no TTA)
# Usage: bash cv_mil.sh <gpu>
GPU="${1:?usage: bash cv_mil.sh <gpu>}"
cd ~/mm803 || exit 1
source venv/bin/activate
PY="python gi_2d_3d_workstation_V5.py"
stamp() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [cv-mil] $*" | tee -a logs/pipeline.log; }
REG="--balanced --strong-aug --label-smoothing 0.1"

stamp "1. MIL training, GViT-v2 (tag clean_mil)"
$PY --train --mode 2DT --models GViT-v2-Base --data-2dt hyperkvasir-clips-selc --warmstart cross --warm-2d-tag clean \
    --run-tag clean_mil $REG --select-by-video --mil-bag 4 --bags-per-video 2 --batch-size 1 --epochs 15 --patience 4 \
    --workers 12 --gpu "$GPU" 2>&1 | tee logs/cv_mil_train_mil.log
$PY --eval-video --data-2dt hyperkvasir-clips-selc --run-tag clean_mil --models GViT-v2-Base \
    --out logs/eval_video_clean_mil.csv --gpu "$GPU" 2>&1 | grep -vE "Warning|warn" | tee logs/cv_mil_eval_mil.log

stamp "2a. clip selection for all non-test videos"
mkdir -p hyperkvasir-clips-cvsrc
awk -F, 'BEGIN{OFS=","} {sub(/\r$/, "")} NR==1 {print; next} {if ($4=="val") $4="train"; print}' \
    hyperkvasir-clips/video_split_manifest.csv > hyperkvasir-clips-cvsrc/video_split_manifest.csv
$PY --select-clips --scorer-tag clean --videos hyper-kvasir-sample --src-clips hyperkvasir-clips-cvsrc \
    --out hyperkvasir-clips-selcv --candidates 40 --keep 8 --workers 8 --gpu "$GPU" 2>&1 | tail -n 8 | tee logs/cv_mil_select.log
stamp "2b. folds"
python make_cv_folds.py --k 5 2>&1 | tee logs/cv_mil_folds.log

for k in 0 1 2 3 4; do
  stamp "2c. fold $k: GViT-v2 (tag cv$k)"
  $PY --train --mode 2DT --models GViT-v2-Base --data-2dt "cv/fold$k" --warmstart cross --warm-2d-tag clean \
      --run-tag "cv$k" $REG --select-by-video --epochs 15 --patience 4 --workers 12 --gpu "$GPU" 2>&1 | tee "logs/cv_mil_fold$k.log"
done

stamp "3. 5-fold ensemble on the test videos"
$PY --eval-video --data-2dt hyperkvasir-clips-selc --models GViT-v2-Base --tags cv0 cv1 cv2 cv3 cv4 \
    --out logs/eval_video_cv5.csv --gpu "$GPU" 2>&1 | grep -vE "Warning|warn" | tee logs/cv_mil_eval_cv.log
stamp "CV + MIL FINISHED"
