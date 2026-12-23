#!/usr/bin/env bash
# MM803 pipeline v2 on one GPU (each stage logs to logs/, timeline in logs/pipeline.log):
#   0. wait for the 2D+T baseline training to finish, then cancel its queued benchmarks
#   1. 2D    : Kvasir + GAN, strong augmentation, label smoothing, max 6 epochs, patience 2
#   2. select: the best 2D model scores 40 candidate clips per TRAINING video, keeps the 8 showing the finding
#   3. 2D+T  : selected clips, warm-start from 2D, balanced loss, strong aug, label smoothing,
#              epoch chosen on per-video val accuracy, max 15 epochs, patience 4          (tag sel)
#   4. 2D+T  : XAI benchmarks (IG + Gradient x Input) + demo XAI videos for the tag-sel models
#   5. 3D    : synthetic meshes, warm-start from 2D, max 10 epochs, patience 3 + 3D XAI benchmark
#   6. ablation: 2D+T warm-start WITHOUT clip selection (tag ws2d), to measure what selection adds
#   7. 2D XAI benchmark
# Usage: bash pipeline_v2.sh <gpu>
GPU="${1:?usage: bash pipeline_v2.sh <gpu>}"
cd ~/mm803 || exit 1
source venv/bin/activate
mkdir -p logs
PY="python gi_2d_3d_workstation_V5.py"
stamp() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a logs/pipeline.log; }
REG="--balanced --strong-aug --label-smoothing 0.1"

stamp "v2 0. waiting for the 2D+T baseline training to finish"
while pgrep -u "$USER" -f "^python gi_2d_3d_workstation_V5.py --train --mode 2DT --epochs 10" >/dev/null; do sleep 20; done
tmux kill-window -t mm803:train2dt 2>/dev/null && stamp "   cancelled the baseline benchmarks (train2dt window closed)"
sleep 3
pkill -u "$USER" -f "^python gi_2d_3d_workstation_V5.py --benchmark-2dt" 2>/dev/null
pkill -u "$USER" -f "^python gi_2d_3d_workstation_V5.py --xai-video" 2>/dev/null

stamp "1. 2D training (Kvasir + GAN, strong aug)"
$PY --train --mode 2D --epochs 6 --patience 2 --strong-aug --label-smoothing 0.1 --workers 12 --gpu "$GPU" \
    2>&1 | tee logs/train_2d.log
ok2d=${PIPESTATUS[0]}

oksel=1
if [ "$ok2d" = "0" ]; then
  stamp "2. confident-clip selection"
  $PY --select-clips --videos hyper-kvasir-sample --src-clips hyperkvasir-clips --out hyperkvasir-clips-sel \
      --candidates 40 --keep 8 --workers 8 --gpu "$GPU" 2>&1 | tee logs/select_clips.log
  oksel=${PIPESTATUS[0]}
fi

ok2dt=1
if [ "$oksel" = "0" ]; then
  stamp "3. 2D+T on selected clips (tag sel)"
  $PY --train --mode 2DT --data-2dt hyperkvasir-clips-sel --warmstart cross --run-tag sel $REG --select-by-video \
      --epochs 15 --patience 4 --workers 12 --gpu "$GPU" 2>&1 | tee logs/train_2dt_sel.log
  ok2dt=${PIPESTATUS[0]}
fi

if [ "$ok2dt" = "0" ]; then
  stamp "4a. 2D+T benchmark, Integrated Gradients"
  $PY --benchmark-2dt --data-2dt hyperkvasir-clips-sel --run-tag sel --clips-per-video 2 --out benchmark_2dt_sel_ig \
      --gpu "$GPU" 2>&1 | tee logs/bench_2dt_sel_ig.log
  stamp "4b. 2D+T benchmark, Gradient x Input"
  $PY --benchmark-2dt --data-2dt hyperkvasir-clips-sel --run-tag sel --clips-per-video 2 --explainer gxi \
      --out benchmark_2dt_sel_gxi --gpu "$GPU" 2>&1 | tee logs/bench_2dt_sel_gxi.log
  stamp "4c. demo XAI videos (GViT-Base and ViT-Base)"
  for m in GViT-Base ViT-Base; do
    for cls in polyps dyed-lifted-polyps ulcerative-colitis; do
      VID="$(ls hyper-kvasir-sample/$cls/*.avi | head -1)"
      $PY --xai-video "$VID" --model "$m" --run-tag sel --seconds 30 --gpu "$GPU" 2>&1 | tee -a logs/xai_video.log
    done
  done
fi

stamp "5a. 3D meshes"
$PY --make-3d-data --per-class 160 --workers 16 2>&1 | tee logs/make_3d.log
stamp "5b. 3D training (warm-start from 2D)"
$PY --train --mode 3D --epochs 10 --patience 3 --workers 12 --gpu "$GPU" 2>&1 | tee logs/train_3d.log \
  && { stamp "5c. 3D benchmark"; $PY --benchmark-3d --per-class 25 --gpu "$GPU" 2>&1 | tee logs/bench_3d.log; }

if [ "$ok2d" = "0" ]; then
  stamp "6. ablation: 2D+T warm-start without clip selection (tag ws2d)"
  $PY --train --mode 2DT --warmstart cross --run-tag ws2d $REG --select-by-video --epochs 15 --patience 4 \
      --workers 12 --gpu "$GPU" 2>&1 | tee logs/train_2dt_ws2d.log
  stamp "7. 2D benchmark (Kvasir)"
  $PY --benchmark --per-class 25 --gpu "$GPU" 2>&1 | tee logs/bench_2d.log
fi
stamp "PIPELINE V2 FINISHED"
