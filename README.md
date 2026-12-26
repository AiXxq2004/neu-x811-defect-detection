# NEU-X811 钢材表面缺陷检测

基于 YOLOv5x 的 NEU-DET 六类钢材表面缺陷检测：从数据转换、魔搭 DSW-CPU 训练与微调，到 L320 推理口径优化（按类阈值 / 水平翻转 TTA / WBF 融合），再到评估报告、Gradio 交互界面与 Docker 镜像。

<p align="center">
  <img src="results/gradio_preview/rolled_in_800.png" width="560" alt="Gradio 界面检测结果示例：轧入氧化皮" />
</p>

## 结果速览

测试集 180 张 / 429 框，验证集 180 张 / 440 框；L320 口径（200×200 内容缩放到 320 + 四周 16px 灰边 → 352 输入）、NMS IoU 0.60、WBF 聚簇 IoU 0.55。

| 配置 | 前向次数 | 验证 mAP50 / mAP50-95 | 测试 mAP50 / mAP50-95 |
|---|---:|---:|---:|
| 单模型 `x416_ft_v2` | 1 | 74.49 / 40.37 | 73.45 / 39.39 |
| 方案B：`x416_ft_v2` + 翻转 TTA + WBF | 2 | 75.95 / 41.54 | 75.92 / 40.35 |
| `x416_ft_crazing` + 翻转 TTA + WBF | 2 | 76.16 / 41.43 | 76.46 / 40.74 |
| **双模型融合 `x416_ft_v2` + `x416_ft_crazing` + 翻转 TTA + WBF（推荐）** | **4** | **76.73 / 42.22** | **76.34 / 40.84** |

部署口径（按类阈值：龟裂 0.08、其余 0.13；NMS IoU 0.60；`multi_label=0`）：

| 配置 | 验证 P / R | 验证龟裂 P / R | 测试 P / R | 测试龟裂 P / R |
|---|---:|---:|---:|---:|
| 方案B | 58.9 / 77.7 | 27.6 / 67.6 | 58.3 / 76.9 | 28.0 / 68.1 |
| 双模型融合 | 58.7 / 79.5 | 29.2 / 70.4 | 59.2 / 79.3 | 32.1 / 72.5 |

双模型融合在**测试集**上的逐类指标（部署口径）：

| 缺陷 | P（%） | R（%） | AP50（%） | AP50-95（%） |
|---|---:|---:|---:|---:|
| 龟裂 crazing | 32.1 | 72.5 | 49.3 | 16.7 |
| 夹杂物 inclusion | 82.8 | 73.7 | 83.2 | 44.1 |
| 斑块 patches | 84.4 | 81.2 | 89.2 | 56.9 |
| 麻点表面 pitted_surface | 85.1 | 68.9 | 77.6 | 44.0 |
| 轧入氧化皮 rolled-in_scale | 58.0 | 61.4 | 60.8 | 23.6 |
| 划痕 scratches | 88.6 | 93.1 | 98.0 | 59.8 |
| **整体** | **59.2** | **79.3** | **76.34** | **40.84** |

<p align="center">
  <img src="results/model_metrics_test_lines_grid.png" width="92%" alt="九组配置六类指标折线总览" />
</p>

要点：

- 推理端增益来自三件事：**按类阈值**（龟裂阈值降到 0.08 换召回）、**水平翻转 TTA + WBF**、**互补模型融合**（`x416_ft_v2` 与龟裂过采样微调的 `x416_ft_crazing`）。
- 融合的收益主要在龟裂、夹杂物与斑块；麻点表面在融合后 AP50 略降（−3.0）。
- 龟裂仍是最大短板：AP50-95 只有 16.7，瓶颈在框定位精度，而不是分类或阈值。
- 详细报告：[results/report_final_6models.md](results/report_final_6models.md)、[results/per_class_all_models.md](results/per_class_all_models.md)、[results/ensemble_test_x416cr/report.md](results/ensemble_test_x416cr/report.md)；12 页汇报 PPT：[模型指标对比汇报/模型指标对比汇报.pptx](模型指标对比汇报/模型指标对比汇报.pptx)。

## 快速开始

### 1. 获取 YOLOv5 v7.0 源码（推理框架，不入库）

模型代码依赖 YOLOv5 v7.0 作为推理/训练框架，上游源码不提交到本仓库（本地若已有 `yolov5/` 目录且与 v7.0 一致，可直接跳过）：

```bash
git clone --depth 1 --branch v7.0 https://github.com/ultralytics/yolov5.git yolov5
```

### 2. 获取权重

权重不提交到 Git（单文件约 173 MB），请从 [Release v1.0.0](https://github.com/AiXxq2004/neu-x811-defect-detection/releases/tag/v1.0.0) 下载，放到 `weights/trained/`：

| 文件 | 说明 |
|---|---|
| `x416_ft_v2.pt` | x416 训练 + 龟裂微调后的主模型 |
| `x416_ft_crazing.pt` | 以 `x416_ft_v2` 热启动、龟裂 2 倍过采样微调 8 轮的互补模型 |

```bash
gh release download v1.0.0 -R AiXxq2004/neu-x811-defect-detection -D weights/trained
# 或手动把两个 .pt 放进 weights/trained/
```

> **多平台下载**（三处权重与模型卡一致，SHA256 见 [model_release/README.md](model_release/README.md)）：
>
> | 平台 | 地址 |
> |---|---|
> | 魔搭 ModelScope | <https://modelscope.cn/models/AiCBL2004/neu-x811-defect-detection> |
> | Hugging Face | <https://huggingface.co/AiCBL/neu-x811-defect-detection> |
> | GitHub Release | <https://github.com/AiXxq2004/neu-x811-defect-detection/releases/tag/v1.0.0> |
>
> 可用 `model_release/upload.py` 把权重与模型卡重新同步到魔搭 / Hugging Face（`--dry-run` 可先演练）。

### 3. 本地运行 Gradio 界面

```bash
pip install -r requirements.txt        # torch / torchvision 按本机 CUDA 或 CPU 版本安装
python project_scripts/app_gradio.py   # 浏览器打开 http://127.0.0.1:7860
```

- 上传 / 拖拽 / 粘贴图片后自动检测，输出带框结果、按类统计表与逐帧明细；示例图来自 `examples/`（测试集每类一张）。
- 可选配置：双模型融合（默认，4 次前向）、方案B（2 次）、单模型 x416（1 次）；两个阈值滑块对应龟裂与其余五类。
- 命令行参数：`--host 0.0.0.0`（局域网访问）、`--port`、`--share`（临时公网链接）、`--selftest`（只跑推理自检）。
- 测速参考：RTX 4050 Laptop GPU 上单模型约 20–25 ms/张、方案B 约 45 ms、双模型融合约 0.1 s；CPU 上双模型融合约 0.9 s/张（多核），Docker 容器（2 vCPU）实测约 2.8–3 s/张。

命令行推理（不启动界面）：

```bash
python project_scripts/predict_b.py --source examples/crazing_11.jpg --out results/predict_b_demo
python project_scripts/predict_b.py --source examples/crazing_11.jpg --conf-crazing 0.06   # 龟裂更高召回
```

### 4. Docker

**方式一：直接拉取已构建镜像（Docker Hub）**

```bash
docker pull aicbl01ai/neu-x811-defect-detection:latest
# 运行后打开 http://127.0.0.1:7860
docker run --rm -p 7860:7860 aicbl01ai/neu-x811-defect-detection:latest
```

Docker Hub 地址：https://hub.docker.com/r/aicbl01ai/neu-x811-defect-detection （标签 `latest` 与 `v1.0.0` 指向同一镜像，amd64/linux；由 GitHub Actions 自动构建推送，工作流见 `.github/workflows/docker-publish.yml`）。

**方式二：本地构建**

```bash
# 在项目根目录构建（需先按第 2 步准备权重；构建时会自动拉取 YOLOv5 v7.0 源码）
docker build -t neu-x811-defect-detection:latest .
# 运行后打开 http://127.0.0.1:7860
docker run --rm -p 7860:7860 neu-x811-defect-detection:latest
```

镜像为 CPU 版（`python:3.10-slim` + CPU 版 torch，含两个权重；压缩后约 1 GB），容器内运行同一 Gradio 界面，端口 7860、非 root 用户。需要 GPU 时可改用 CUDA 基础镜像并安装对应 CUDA 版 torch/torchvision，`--gpus all` 运行即可，代码无需改动。

### 5. 复现评估

仓库不含 NEU-DET 数据。请从东北大学 NEU-DET 公开页面或 Kaggle 下载解压为 `datasets/NEU-DET/raw/NEU-DET/{IMAGES,ANNOTATIONS}`，然后：

```bash
python project_scripts/convert_voc_to_yolo.py     # VOC XML → YOLO 标签：datasets/NEU-DET/processed/yolo/labels_all
python project_scripts/ensemble_eval.py --split test --device 0 --out results/ensemble_test
python project_scripts/predict_b.py --verify test --device 0     # 方案B 复现：应为 P 58.3 / R 76.9 / 龟裂 R 68.1
```

固定划分为 `data/split.csv`（1800 张 → 1440 / 180 / 180，按类别分层、按像素哈希去重；所有实验沿用同一 SHA256 `83dfc3b9…`）。测试集只在最终评估使用。

## 目录结构

```text
.
├── README.md
├── LICENSE                     GPL-3.0（继承自 YOLOv5）
├── Dockerfile / .dockerignore
├── .gitignore / .gitattributes
├── .github/workflows/docker-publish.yml   CI：构建并推送镜像到 Docker Hub
├── requirements.txt
├── data/split.csv              固定 8:1:1 划分（1440 / 180 / 180）
├── examples/                   六类缺陷示例图（来自测试集，6 张）
├── project_configs/NEU-DET.yaml   数据集配置（类别名与路径）
├── weights/
│   ├── README.md               权重说明与下载方式
│   └── trained/                发布权重放置目录（.pt 不入 Git，从 Release 下载）
├── project_scripts/            推理 / 评估 / 数据与绘图脚本（17 个 .py）
│   ├── app_gradio.py           Gradio 交互界面
│   ├── predict_b.py            方案B / 单模型命令行推理与 --verify 复现
│   ├── ensemble_eval.py        按类阈值 / WBF / 翻转 TTA 融合评估
│   ├── evaluate_test.py / sweep_infer.py    测试集评估、输入尺寸 × NMS IoU × 置信度扫描
│   ├── convert_voc_to_yolo.py  NEU-DET XML → YOLO 标签
│   ├── split_dataset.py        分层划分
│   ├── plot_model_metrics.py / plot_model_metrics_ppt.py / plot_progress.py   折线图与进度图
│   ├── inspect_dataset.py / visualize_labels.py / reanno_check.py   数据核对与可视化
│   ├── modelscope_run.py / monitor_cloud.py / train_baseline.py   云端训练辅助
│   └── diag_map.py             历史 mAP 诊断脚本
├── yolov5x_811/                本项目的训练 / 微调 / 推理 / 打包脚本与说明
│   ├── run.py / finetune.py / prepare.py / augment_ft.py
│   ├── hyp.neu.yaml / hyp.neu_aug.yaml / requirements-cloud.txt
│   ├── start.sh / start_ft.sh / start_b.sh
│   └── README.md / README_FT.md
├── results/                    各实验评估报告（report.md / summary.json / csv 与图表）
│   ├── gradio_preview/         README 展示用的三张检测结果图
│   ├── model_metrics_test_lines/   九组配置六类指标折线图
│   ├── ensemble_test_x416cr/   双模型融合测试集评估
│   ├── sweep_*/                各配置推理扫描结果（阈值 / NMS / 输入尺寸）
│   ├── training_performance/   训练过程曲线
│   └── ...
├── model_release/              模型卡（ModelScope / Hugging Face 通用）与 upload.py 同步脚本
├── 模型指标对比汇报/            汇报 PPT 与逐配置折线素材
└── docs/
    ├── ModelScope.md           魔搭 DSW-CPU 运行说明
    └── history/                过程记录（交接文档、讲解页、验证记录、evidence/ 截图等）
```

> 说明：`yolov5/`（YOLOv5 v7.0 推理框架源码）**不在本仓库中**，按「快速开始」第 1 步克隆到本地即可（Docker 构建时也会自动拉取）。历史消融脚本（如 `diag_map.py`、`sweep_infer.py` 中的 ft1/v2 权重）默认指向未随仓库分发的历史实验权重，仅作方法参考，需用参数显式指定权重路径。`docs/history/` 中的记录保留了当时的相对链接，指向已归档的实验目录。

## 数据与训练

- **数据**：仅使用 NEU-DET（东北大学，6 类热轧带钢表面缺陷，各 300 张，共 1800 张）；数据不随仓库分发，获取方式见「快速开始 → 5. 复现评估」。
- **训练环境**：魔搭 ModelScope DSW-CPU 实例（约 86.2M 参数、51.2 GFLOPs），流程见 [docs/ModelScope.md](docs/ModelScope.md) 与 [yolov5x_811/README_FT.md](yolov5x_811/README_FT.md)。
- **实验路线**（共 9 组）：e10 / e20 / e40 轮数对照 → 龟裂微调（ft1、v2）→ 增强与 mosaic（aug_e40、mosaic02）→ 416 输入微调 `x416_ft_v2` → 龟裂 2 倍过采样 8 轮微调 `x416_ft_crazing` → 推理端按类阈值 / 翻转 TTA / WBF / 双模型融合。
- **发布权重**：只发布构成最优融合的两个模型；其余实验的结果与报告保留在 `results/` 中，完整训练日志与权重未随仓库分发。

## 已知限制

- 龟裂（crazing）AP50-95 仅 16.7：阈值可换召回，但框贴合度提升有限，精确率仍偏低。
- 麻点表面（pitted_surface）在双模型融合后 AP50 回落约 3 个百分点。
- 类别极不平衡（斑点/划痕易、龟裂/轧入氧化皮难），模型面向研究与课程实验，不宜直接作为产线质检依据。
- 输入规范为 NEU-DET 的 200×200 灰度钢材表面图；其他分辨率图片也可推理，但分布差异会影响效果。
- 项目仅使用 NEU-DET 单一数据集完成训练与评估，未在其他钢材表面缺陷数据集上训练或测试，跨产线/跨成像条件的泛化能力未验证。

## 许可与致谢

- 代码基于 [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5) v7.0（GPL-3.0），本仓库沿用 **GPL-3.0**，见 [LICENSE](LICENSE)。
- 数据集：NEU-DET — K. Song, Y. Yan, *A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects*, Applied Surface Science, 2013.
- 训练平台：魔搭社区 ModelScope DSW-CPU。
