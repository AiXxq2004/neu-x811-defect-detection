# NEU-X811 钢材表面缺陷检测 —— CPU 推理镜像（Gradio 界面，端口 7860）
#
# 构建（在项目根目录；需先准备权重）:
#   docker build -t neu-x811-defect-detection:latest .
# 运行:
#   docker run --rm -p 7860:7860 neu-x811-defect-detection:latest
# 权重: 从 GitHub Release 下载 x416_ft_v2.pt / x416_ft_crazing.pt 放到 weights/trained/
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    GRADIO_ANALYTICS_ENABLED=False

WORKDIR /app

# OpenCV 运行库 + torch CPU 线程库
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 先装 CPU 版 torch / torchvision，避免拉取 CUDA 大包
# 注意: --extra-index-url 提供构建依赖(flit_core 等); torch 仍选 2.7.1+cpu(本地版本号优先)
RUN pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
        torch==2.7.1 torchvision==0.22.1

COPY requirements.txt ./
RUN pip install -r requirements.txt

# 只拷贝推理所需代码、示例图与发布权重
COPY project_scripts ./project_scripts
COPY yolov5 ./yolov5
COPY examples ./examples
COPY weights/trained/*.pt ./weights/trained/

RUN useradd --create-home --uid 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/', timeout=4)" || exit 1

CMD ["python", "project_scripts/app_gradio.py", "--host", "0.0.0.0", "--port", "7860"]
