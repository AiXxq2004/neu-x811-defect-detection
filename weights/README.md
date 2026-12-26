# weights/

发布权重不直接提交到 Git（单文件约 173 MB，超出 GitHub 100 MB 限制），请从 GitHub Release 下载后放到 `trained/`：

| 文件 | 说明 |
|---|---|
| `trained/x416_ft_v2.pt` | x416 训练 + 龟裂微调主模型（`x416_ft_v2`） |
| `trained/x416_ft_crazing.pt` | 以 `x416_ft_v2` 热启动、龟裂 2 倍过采样微调的互补模型（`x416_ft_crazing`） |

```bash
gh release download v1.0.0 -R AiXxq2004/neu-x811-defect-detection -D weights/trained
```

下载后可在项目根目录运行 `python project_scripts/app_gradio.py`，或 `docker build -t neu-x811-defect-detection:latest .`。
