# 在魔搭运行 NEU-DET 项目

本机项目根目录保存源码和讲解材料。以下命令只在魔搭 Code Editor 底部的 **终端** 中执行。新入口会拒绝在 Windows 下启动模型，原来的六个脚本仍保留原行为。

## 1. 上传和解压

在 [魔搭 Notebook](https://modelscope.cn/my/mynotebook) 打开实例。已有的 DSW-CPU 可以演示推理。正式训练时，在实例页面选择可用的 NVIDIA GPU 和 PyTorch 镜像，先确认额度和计费。建议用 Python 3.10 或 3.11，以便复用这个项目的旧版 YOLOv5 依赖。

1. 按 Esc 关闭“将文件夹添加到工作区”。这个窗口用来选择云上已有的目录。
2. 在左侧资源管理器中右键 `/mnt/workspace` 或其下的空白区域，选“上传 / Upload…”，选择本机的 `CV_Project_ModelScope.zip`。无需分享作品或公开项目。
3. 等上传完成，点底部“终端”，新建终端。首次解压使用下面的命令。若已有同名目录，先保留它，给新目录换个名字。

```bash
cd /mnt/workspace
mkdir CV_Project && python -m zipfile -e CV_Project_ModelScope.zip CV_Project
cd /mnt/workspace/CV_Project
```

压缩包内是直接可用的项目文件，含三份已划分数据、原版框架、项目脚本、数据配置、预训练权重和基线最佳权重。原始 XML、转换中间文件、旧缓存和历次训练快照留在本机。云端无需重新转换或划分数据。

## 2. 首次准备云环境

在云端项目目录下执行。使用独立虚拟环境，并复用镜像中配套的 PyTorch 和 torchvision。更换镜像时，请在新环境下重新准备依赖。

```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r yolov5/requirements.txt "setuptools<81" "Pillow>=9.1,<10"
python -c "import torch, torchvision, cv2; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```

最后显示 `False` 时可以在云 CPU 上演示。要训练，请确认云端 `nvidia-smi` 能看到 GPU，且上面的检查显示 `True`。如果提示找不到 `libGL.so.1`，可在这个云虚拟环境内安装 `python -m pip install opencv-python-headless`。旧版 YOLOv5 绘图用到 Pillow 的 `getsize`，使用上面的版本范围时建议选择 Python 3.10 或 3.11 镜像。

## 3. 先跑六张图

每次新开终端，先进入项目并激活环境。

```bash
cd /mnt/workspace/CV_Project
source .venv/bin/activate
python project_scripts/modelscope_run.py demo
```

在 `runs/modelscope/demo_时间戳/` 中，`inputs/` 是验证集原图，`output/` 是模型画框后的图，`output/labels/` 保存检测到的框和置信度，`run.log` 记录设备、权重、参数和输出。演示阈值为 0.25。某张图没有框，可能是预测未过阈值，可用作漏检案例。六张图不能代表全量精度。

## 4. 评估与训练

每次只执行所需的一行。验证集用于比较方案，测试集留给确定后的方案。

```bash
# 用包内已有的 best.pt 跑验证集
python project_scripts/modelscope_run.py val

# 用包内已有的 best.pt 跑测试集
python project_scripts/modelscope_run.py test

# 以下两项只在云 GPU 上运行。先跑 1 轮验证流程，再决定是否正式训练
python project_scripts/modelscope_run.py train --epochs 1
python project_scripts/modelscope_run.py train --epochs 100
```

训练从 `weights/yolov5n.pt` 开始，沿用输入 640、批量 8、随机种子 42、早停耐心值 30。两条训练命令各自启动一次独立实验。请预留足够的实例时间。新训练的模型不会自动替换包里的基线权重。

评估新模型时，把下面的 `train_实际时间戳` 换成终端打印的目录名。也可替换为 `demo` 或 `test` 任务。旧版检查点只使用本项目生成或来源可靠的文件。

```bash
python project_scripts/modelscope_run.py val --weights runs/modelscope/train_实际时间戳/output/weights/best.pt
```

## 5. 带回本机讲解

运行成功后，终端会打印 `runs/modelscope/` 下的同名 ZIP 路径。右键 ZIP 选择“下载”。在本机项目根目录下新建 `cloud_results/本次实验名/`，将结果包解压到里面，保留原始项目文件。源码与日志一起归档，训练包还会保留 `best.pt` 和 `last.pt`。运行未完成时可先下载已有的日志和权重。

本机和云端不会自动同步。在云端改过代码后，请下载对应的结果包或改过的文件。讲解时按[本机讲解提纲](ProjectWalkthrough.md)打开脚本和图表即可。

上传下载操作参见 [阿里云 DSW 文件传输说明](https://help.aliyun.com/zh/pai/upload-or-download-data-files)，实例选择参见 [魔搭 Notebook 使用介绍](https://www.modelscope.cn/posts/434591)。
