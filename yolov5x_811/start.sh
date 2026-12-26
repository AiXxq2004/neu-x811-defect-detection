#!/usr/bin/env bash
# 从魔搭终端调用。在项目专属环境内复用 CPU 或 GPU 镜像的 PyTorch。
set -euo pipefail
cd "$(dirname "$0")/.."
case "$PWD/" in
  /mnt/workspace/*|/workspace/*) ;;
  *) echo '请在魔搭 /mnt/workspace 内运行。' >&2; exit 2 ;;
esac
task="${1:-check}"
case "$task" in
  check|train|resume|val|test|prepare|pack) ;;
  *) echo '使用 check、prepare、train、resume、val、test 或 pack。' >&2; exit 2 ;;
esac
python -m py_compile yolov5x_811/prepare.py yolov5x_811/run.py
if [[ "$task" == prepare ]]; then
  python yolov5x_811/prepare.py
  exit
fi
version=$(python -c 'import sys,torch; print("%d.%d-" % sys.version_info[:2] + torch.__version__)')
echo "魔搭 Python / PyTorch $version"
env_dir=".venv-x-$version"
if [[ ! -e "$env_dir/bin/python" ]]; then
  python -m venv --system-site-packages "$env_dir"
fi
py="$env_dir/bin/python"
if [[ ! -e "$env_dir/.ready" || yolov5x_811/requirements-cloud.txt -nt "$env_dir/.ready" ]]; then
  "$py" -m pip install -r yolov5x_811/requirements-cloud.txt
  if ! "$py" -c 'import cv2' 2>/dev/null; then
    "$py" -m pip install 'opencv-python-headless<4.12; python_version < "3.13"' \
      'opencv-python-headless; python_version >= "3.13"' 'numpy<2; python_version < "3.13"'
  fi
  "$py" -c 'import cv2, torch, torchvision, pkg_resources, git, seaborn, thop, tensorboard'
  touch "$env_dir/.ready"
fi
mkdir -p logs
export MPLBACKEND=Agg YOLOv5_AUTOINSTALL=false TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export X811_LOG="$PWD/logs/${task}_$(date +%Y%m%d_%H%M%S)_$$.log"
"$py" -u yolov5x_811/run.py "$@" 2>&1 | tee "$X811_LOG"
