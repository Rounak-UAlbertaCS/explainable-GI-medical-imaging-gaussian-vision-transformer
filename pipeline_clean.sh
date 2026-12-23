#!/usr/bin/env bash
# Clean (overlay-free) pipeline: every frame has the green scope-guide box blacked out and the text
# inpainted (V5 default). All checkpoints use the tag "clean", so earlier runs are kept for comparison.
# GViT-v2 (proposed) and ViT-Base (its direct control) go first; the other models follow.
#   1. 2D clean, real-only (GAN images did not help), GViT-v2 + ViT
#   2. confident-clip selection with the clean 2D scorer          -> hyperkvasir-clips-selc
#   3. 2D+T clean (selected clips, warm-start from clean 2D)    GViT-v2 + ViT          tag clean
#   4. 2D+T clean + Gaussian temporal regulariser               GViT-v2               tag cleant
#   5. demo videos (test polyp + dyed-lifted video)  +  XAI benchmarks (token/Gaussian attribution, IG)
#   6. remaining models (GViT v1, Swin, ConvNeXt): 2D clean -> 2D+T clean, then the 5-model benchmark
# Usage: bash pipeline_clean.sh <gpu>
GPU="${1:?usage: bash pipeline_clean.sh <gpu>}"
cd ~/mm803 || exit 1
source venv/bin/activate
mkdir -p logs
PY="python gi_2d_3d_workstation_V5.py"
stamp() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [clean] $*" | tee -a logs/pipeline.log; }
REG="--balanced --strong-aug --label-smoothing 0.1"
MAIN="GViT-v2-Base ViT-Base"
REST="GViT-Base Swin-Base ConvNeXt-Tiny"
T2D="--mode 2D --no-synthetic --run-tag clean --epochs 6 --patience 2 --strong-aug --label-smoothing 0.1 --workers 12"
T2DT="--mode 2DT --data-2dt hyperkvasir-clips-selc --warmstart cross --warm-2d-tag clean $REG --select-by-video --epochs 15 --patience 4 --workers 12"

stamp "1. 2D clean: $MAIN"
$PY --train $T2D --models $MAIN --gpu "$GPU" 2>&1 | tee logs/clean_train_2d_main.log

stamp "2. clip selection with the clean 2D scorer"
$PY --select-clips --scorer-tag clean --videos hyper-kvasir-sample --src-clips hyperkvasir-clips \
    --out hyperkvasir-clips-selc --candidates 40 --keep 8 --workers 8 --gpu "$GPU" 2>&1 | tee logs/clean_select.log

stamp "3. 2D+T clean: $MAIN"
$PY --train $T2DT --models $MAIN --run-tag clean --gpu "$GPU" 2>&1 | tee logs/clean_train_2dt_main.log

stamp "4. 2D+T clean + temporal regulariser: GViT-v2"
$PY --train $T2DT --models GViT-v2-Base --run-tag cleant --temporal-reg 0.1 --gpu "$GPU" 2>&1 | tee logs/clean_train_2dt_t.log

stamp "5a. demo videos (clean models)"
bash make_xai_demo.sh "$GPU" polyps 0 40 clean 2>&1 | tee logs/clean_demo_polyps.log
bash make_xai_demo.sh "$GPU" dyed-lifted-polyps 0 40 clean 2>&1 | tee logs/clean_demo_dlp.log

for ex in gtok ig; do
  stamp "5b. 2D+T benchmark ($ex): GViT-v2 vs ViT, clean"
  $PY --benchmark-2dt --data-2dt hyperkvasir-clips-selc --run-tag clean --models $MAIN --clips-per-video 2 \
      --explainer "$ex" --out "benchmark_2dt_clean_main_$ex" --gpu "$GPU" 2>&1 | tee "logs/clean_bench_main_$ex.log"
done
for tag in clean cleant; do
  stamp "5c. GViT-v2 $tag, Gaussian attribution, all test clips"
  $PY --benchmark-2dt --data-2dt hyperkvasir-clips-selc --run-tag "$tag" --models GViT-v2-Base --all-samples \
      --clips-per-video 2 --explainer gtok --out "benchmark_2dt_gvit2_${tag}_gtok" --gpu "$GPU" 2>&1 | tee "logs/clean_bench_gvit2_${tag}.log"
done

stamp "6. remaining models: $REST"
$PY --train $T2D --models $REST --gpu "$GPU" 2>&1 | tee logs/clean_train_2d_rest.log
$PY --train $T2DT --models $REST --run-tag clean --gpu "$GPU" 2>&1 | tee logs/clean_train_2dt_rest.log
$PY --benchmark-2dt --data-2dt hyperkvasir-clips-selc --run-tag clean --clips-per-video 2 --explainer gtok \
    --out benchmark_2dt_clean_all_gtok --gpu "$GPU" 2>&1 | tee logs/clean_bench_all_gtok.log
stamp "CLEAN PIPELINE FINISHED"
