#!/usr/bin/env bash
# 方案 B（魔搭 CPU）入口：x416 + 水平翻转 TTA + WBF + 按类阈值。
# 用法（在 /mnt/workspace/NEU_X811 下）:
#   bash yolov5x_811/start_b.sh verify val            # 验证集复现（约 8~15 分钟）
#   bash yolov5x_811/start_b.sh verify test           # 测试集复现
#   bash yolov5x_811/start_b.sh verify val --max-images 20   # 冒烟（只跑 20 张）
#   bash yolov5x_811/start_b.sh predict --source datasets/neu_x811/images/test --out results/predict_b --zip
set -euo pipefail
cd "$(dirname "$0")/.."
case "$PWD/" in
  /mnt/workspace/*|/workspace/*) ;;
  *) echo '请在魔搭 /mnt/workspace 内运行。' >&2; exit 2 ;;
esac
mode="${1:-verify}"
shift || true
case "$mode" in
  verify|predict) ;;
  *) echo '使用 verify 或 predict。' >&2; exit 2 ;;
esac
python -m py_compile yolov5x_811/predict_b_cloud.py
version=$(python -c 'import sys,torch; print("%d.%d-" % sys.version_info[:2] + torch.__version__)')
env_dir=".venv-x-$version"
if [[ ! -e "$env_dir/bin/python" ]]; then
  echo "未找到 $env_dir，请先在项目根目录运行过一次 bash yolov5x_811/start.sh check --device cpu" >&2
  exit 2
fi
py="$env_dir/bin/python"
mkdir -p logs
export MPLBACKEND=Agg YOLOV5_AUTOINSTALL=false TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export X811_LOG="$PWD/logs/b_${mode}_$(date +%Y%m%d_%H%M%S)_$$.log"
"$py" -u yolov5x_811/predict_b_cloud.py "$mode" "$@" 2>&1 | tee "$X811_LOG"
