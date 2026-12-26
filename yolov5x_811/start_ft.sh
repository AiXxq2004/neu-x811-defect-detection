#!/usr/bin/env bash
# 龟裂定向微调入口。在魔搭终端执行，复用 start.sh 建好的 .venv-x-* 环境。
set -euo pipefail
cd "$(dirname "$0")/.."
case "$PWD/" in
  /mnt/workspace/*|/workspace/*) ;;
  *) echo '请在魔搭 /mnt/workspace 内运行。' >&2; exit 2 ;;
esac
task="${1:-train}"
case "$task" in
  train|resume|val|test|pack) ;;
  *) echo '使用 train、resume、val、test 或 pack。' >&2; exit 2 ;;
esac
python -m py_compile yolov5x_811/prepare.py yolov5x_811/run.py yolov5x_811/finetune.py yolov5x_811/augment_ft.py
version=$(python -c 'import sys,torch; print("%d.%d-" % sys.version_info[:2] + torch.__version__)')
env_dir=".venv-x-$version"
if [[ ! -e "$env_dir/bin/python" ]]; then
  echo "未找到 $env_dir，请先在项目根目录运行过一次 bash yolov5x_811/start.sh check --device cpu" >&2
  exit 2
fi
py="$env_dir/bin/python"
mkdir -p logs
export MPLBACKEND=Agg YOLOv5_AUTOINSTALL=false TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export X811_LOG="$PWD/logs/${task}_$(date +%Y%m%d_%H%M%S)_$$.log"
"$py" -u yolov5x_811/finetune.py "$@" 2>&1 | tee "$X811_LOG"
