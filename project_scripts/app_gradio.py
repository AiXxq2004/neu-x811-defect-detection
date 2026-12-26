"""
NEU-X811 钢材表面缺陷检测 · Gradio 前端

上传一张图片 -> 预处理(L320) -> 模型推理 -> 画框 + 统计表 + 明细表。

三种检测配置:
  - 单模型 x416_ft_v2              : 1 次前向, 最快
  - 方案B x416_ft_v2 + 翻转 TTA    : 2 次前向 + WBF
  - 双模型融合 x416 + x416_ft_crazing + 翻转 TTA : 4 次前向 + WBF, 精度最高

口径与 results/ensemble_test_x416cr 完全一致: L320 输入(200 内容放大到 320 + 16px 灰边),
NMS IoU 0.60, 融合 IoU 0.55, 按类阈值(龟裂默认 0.08, 其余 0.13)。

权重: 从 GitHub Release 下载 x416_ft_v2.pt、x416_ft_crazing.pt 到 weights/trained/。

用法:
  python project_scripts/app_gradio.py
  python project_scripts/app_gradio.py --port 7860 --host 127.0.0.1
  python project_scripts/app_gradio.py --selftest   # 不起服务, 只验证推理

界面默认只监听本机; 局域网访问用 --host 0.0.0.0 (注意本机防火墙), 公网分享加 --share。
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import predict_b as P          # noqa: E402  L320 预处理 / 坐标还原
import sweep_infer as S        # noqa: E402  模型加载 / NMS / 类别名
import ensemble_eval as E      # noqa: E402  WBF 融合

CLASS_NAMES = S.CLASS_NAMES
CRAZING = 0

# 中文类名 / 框颜色(RGB) / 表格顺序
CN = ["龟裂", "夹杂物", "斑块", "麻点表面", "轧入氧化皮", "划痕"]
COLORS = [
    (230, 57, 70),    # 龟裂     红
    (244, 138, 38),   # 夹杂物   橙
    (42, 157, 143),   # 斑块     青绿
    (58, 134, 255),   # 麻点     蓝
    (155, 93, 229),   # 轧入氧化皮 紫
    (124, 181, 24),   # 划痕     绿
]

# 模型权重（与 GitHub Release 附件同名，放在 weights/trained/ 下）
WEIGHT_KEYS = ("x416", "x416cr")
WEIGHT_FILES = {
    "x416": "weights/trained/x416_ft_v2.pt",
    "x416cr": "weights/trained/x416_ft_crazing.pt",
}

# 检测配置: key -> (界面标签, [(权重键, 是否翻转), ...])
MODE_PLANS = {
    "双模型融合（推荐 · 4 次前向）": ("x416", [("x416", False), ("x416", True), ("x416cr", False), ("x416cr", True)]),
    "方案B x416 + 翻转 TTA（2 次前向）": ("b", [("x416", False), ("x416", True)]),
    "单模型 x416（最快 · 1 次前向）": ("single", [("x416", False)]),
}
DEFAULT_MODE = "双模型融合（推荐 · 4 次前向）"

CONF_LOW = 0.001      # 融合前候选框最低置信度
IOU_PRE = 0.60        # 融合前 NMS
IOU_FUSE = 0.55       # WBF 聚簇 / 融合后 NMS

STAT_HEADERS = ["缺陷类别", "数量", "最高置信度", "平均置信度"]
DETAIL_HEADERS = ["#", "缺陷类别", "置信度", "x1", "y1", "x2", "y2"]

EMPTY_SUMMARY = "### 等待上传\n上传钢材表面图片后会自动检测；也可以点下方的示例图片。"
LOADING_SUMMARY = "### 模型加载中\n请稍候几秒再上传。"

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MODELS = {}
LOADED = False

EXAMPLES = [ROOT / "examples" / f"{n}.jpg" for n in (
    "crazing_11", "inclusion_121", "patches_108",
    "pitted_surface_113", "rolled-in_scale_102", "scratches_101",
)]


# ---------------------------------------------------------------------------
# 模型加载
# ---------------------------------------------------------------------------
def load_models():
    """加载 x416_ft_v2 与 x416_ft_crazing 两个权重, 并做一次预热。"""
    global LOADED
    if LOADED:
        return
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    for key in WEIGHT_KEYS:
        w = (ROOT / WEIGHT_FILES[key]).resolve()
        if not w.exists():
            raise FileNotFoundError(
                f"缺少权重: {w}\n请从 GitHub Release 下载 {w.name} 放到 {w.parent}")
        t0 = time.perf_counter()
        m = S.attempt_load(str(w), device=DEVICE, fuse=True)
        m.eval()
        MODELS[key] = m
        print(f"[model] {key}: {w.name} ({w.parent.parent.name}) -> {DEVICE}  {time.perf_counter()-t0:.1f}s",
              flush=True)
    # 预热: 各跑一次 dummy, 让首次点击不卡
    dummy = np.full((200, 200, 3), 128, np.uint8)
    x, _ = P.preprocess(dummy)
    x = x.to(DEVICE)
    with torch.no_grad():
        for key in WEIGHT_KEYS:
            MODELS[key](x)
            MODELS[key](torch.flip(x, dims=[3]))
    LOADED = True
    print(f"[model] 预热完成, device={DEVICE}", flush=True)


# ---------------------------------------------------------------------------
# 推理: 多路 NMS -> WBF 融合 -> 按类阈值 -> 原图坐标
# ---------------------------------------------------------------------------
@torch.no_grad()
def infer(im0, plan, conf_crazing=0.08, conf_other=0.13,
          conf_low=CONF_LOW, iou_pre=IOU_PRE, iou_fuse=IOU_FUSE):
    """im0: BGR 原图 ndarray。plan: [(权重键, 是否翻转), ...]。
    返回 dets [N,6] (x1,y1,x2,y2,conf,cls 原图像素坐标), 按 conf 降序。"""
    im_t, meta = P.preprocess(im0)          # L320
    im_t = im_t.to(DEVICE)
    W = im_t.shape[3]                        # 网络输入宽(352), 翻转路坐标映射用
    arrs = []
    for key, flip in plan:
        x = torch.flip(im_t, dims=[3]) if flip else im_t
        out = MODELS[key](x)
        raw = out[0] if isinstance(out, (tuple, list)) else out
        d = S.non_max_suppression(raw, conf_low, iou_pre, multi_label=False, max_det=300)[0]
        if d is not None and len(d):
            arr = d.detach().cpu().numpy().astype(np.float32)
            if flip:                         # x1' = W - x2, x2' = W - x1
                x1 = W - arr[:, 2].copy()
                x2 = W - arr[:, 0].copy()
                arr[:, 0], arr[:, 2] = x1, x2
        else:
            arr = np.zeros((0, 6), np.float32)
        arrs.append(arr)
    if len(arrs) == 1:
        dets = arrs[0]
    else:
        dets = E.fuse_wbf(arrs, iou_fuse, "mean")
    if len(dets) == 0:
        return np.zeros((0, 6), np.float32)
    thr = np.where(dets[:, 5].astype(int) == CRAZING, conf_crazing, conf_other)
    dets = dets[dets[:, 4] >= thr]
    if len(dets) == 0:
        return np.zeros((0, 6), np.float32)
    dets = dets[np.argsort(-dets[:, 4])]
    return P.net_to_orig(dets, meta)


# ---------------------------------------------------------------------------
# 画框 (PIL, 支持中文标签)
# ---------------------------------------------------------------------------
def _font(size):
    for fp in (r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\msyh.ttc",
               r"C:\Windows\Fonts\simhei.ttf", "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_dets(pil_img, dets):
    """在原图(必要时放大以清晰显示)上画框与中文标签, 返回 PIL RGB。
    先画全部框, 再按置信度从低到高画标签, 让高分标签压在最上层。"""
    img = pil_img.convert("RGB")
    w, h = img.size
    m = max(w, h)
    scale = 3 if m <= 260 else (2 if m <= 420 else 1)
    if scale != 1:
        img = img.resize((w * scale, h * scale), Image.BICUBIC)
    draw = ImageDraw.Draw(img)
    font = _font(max(12, 11 * scale))
    lw = max(2, 2 * scale)
    pad = max(2, 2 * scale)
    W, H = img.size

    # 第一遍: 所有框
    for x1, y1, x2, y2, conf, cls in dets:
        col = COLORS[int(cls) % len(COLORS)]
        draw.rectangle([x1 * scale, y1 * scale, x2 * scale, y2 * scale], outline=col, width=lw)

    # 第二遍: 标签 (置信度升序 -> 高分最后画, 位于最上层)
    for x1, y1, x2, y2, conf, cls in (dets[np.argsort(dets[:, 4])] if len(dets) else []):
        c = int(cls)
        col = COLORS[c % len(COLORS)]
        label = f"{CN[c]} {conf:.2f}"
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        tx = int(min(max(0, x1 * scale), max(0, W - tw - 2 * pad)))
        ty = int(y1 * scale - th - 2 * pad)
        if ty < 0:
            ty = int(y1 * scale)                 # 贴上边缘时标签放框内
        if ty + th + 2 * pad > H:
            ty = max(0, H - th - 2 * pad)
        draw.rectangle([tx, ty, tx + tw + 2 * pad, ty + th + 2 * pad], fill=col)
        draw.text((tx + pad - tb[0], ty + pad - tb[1]), label, fill=(255, 255, 255), font=font)
    return img


# ---------------------------------------------------------------------------
# 结果表
# ---------------------------------------------------------------------------
def _empty_stat():
    return pd.DataFrame(columns=STAT_HEADERS)


def _empty_detail():
    return pd.DataFrame(columns=DETAIL_HEADERS)


def build_tables(dets):
    stat_rows, detail_rows = [], []
    if len(dets):
        for i, (x1, y1, x2, y2, conf, cls) in enumerate(dets, 1):
            c = int(cls)
            detail_rows.append([i, f"{CN[c]}（{CLASS_NAMES[c]}）", f"{conf:.2f}",
                                int(round(float(x1))), int(round(float(y1))),
                                int(round(float(x2))), int(round(float(y2)))])
        for c in range(len(CLASS_NAMES)):
            m = dets[:, 5].astype(int) == c
            if m.any():
                sc = dets[m, 4]
                stat_rows.append([f"{CN[c]}（{CLASS_NAMES[c]}）", int(m.sum()),
                                  f"{sc.max():.2f}", f"{sc.mean():.2f}"])
    stat = pd.DataFrame(stat_rows, columns=STAT_HEADERS) if stat_rows else _empty_stat()
    detail = pd.DataFrame(detail_rows, columns=DETAIL_HEADERS) if detail_rows else _empty_detail()
    return stat, detail


# ---------------------------------------------------------------------------
# Gradio 回调
# ---------------------------------------------------------------------------
def detect(pil_img, mode_label, conf_crazing, conf_other):
    """接收 PIL 图像与参数, 返回 (画框图, 摘要 Markdown, 按类统计表, 明细表)。"""
    if pil_img is None:
        return None, EMPTY_SUMMARY, _empty_stat(), _empty_detail()
    if not LOADED:
        return None, LOADING_SUMMARY, _empty_stat(), _empty_detail()
    img = pil_img.convert("RGB")
    im0 = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    plan = MODE_PLANS[mode_label][1]
    t0 = time.perf_counter()
    dets = infer(im0, plan, float(conf_crazing), float(conf_other))
    ms = (time.perf_counter() - t0) * 1000
    vis = draw_dets(img, dets)
    stat, detail = build_tables(dets)

    w, h = img.size
    head = f"**{mode_label}** · 用时 {ms:.0f} ms · 原图 {w}×{h}"
    if len(dets) == 0:
        summary = (f"### 未检测到缺陷\n{head}\n\n"
                   f"（当前阈值：龟裂 {float(conf_crazing):.2f}、其余 {float(conf_other):.2f}；"
                   f"若担心漏检可适当下调阈值后重试）")
    else:
        parts = []
        for c in range(len(CLASS_NAMES)):
            n = int((dets[:, 5].astype(int) == c).sum())
            if n:
                parts.append(f"{CN[c]} {n}")
        summary = f"### 检测到 {len(dets)} 处缺陷\n{'、'.join(parts)}\n\n{head}"
    return vis, summary, stat, detail


def clear_all():
    return None, None, EMPTY_SUMMARY, _empty_stat(), _empty_detail()


# ---------------------------------------------------------------------------
# 界面
# ---------------------------------------------------------------------------
CSS = """
.gradio-container { max-width: 1360px !important; margin: 0 auto !important; }
#app-title h1 { font-size: 27px; margin: 0 0 4px 0; letter-spacing: 0.5px; }
#app-title p { color: #5B6470; margin: 0; font-size: 14px; }
#mode-box label { font-weight: 600; }
"""


def build_ui():
    theme = gr.themes.Soft(primary_hue="blue", neutral_hue="slate")
    with gr.Blocks(theme=theme, css=CSS, title="NEU-X811 钢材表面缺陷检测") as demo:
        gr.Markdown(
            "# NEU-X811 钢材表面缺陷检测\n"
            "上传一张钢材表面图片，自动定位并识别 6 类缺陷：龟裂、夹杂物、斑块、麻点表面、轧入氧化皮、划痕。",
            elem_id="app-title")

        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=360):
                img_in = gr.Image(label="上传待检测图片（支持拖拽 / 粘贴）", type="pil",
                                  sources=["upload", "clipboard"], height=330)
                mode = gr.Radio(choices=list(MODE_PLANS.keys()), value=DEFAULT_MODE,
                                label="检测配置", elem_id="mode-box")
                with gr.Row():
                    s_craz = gr.Slider(0.03, 0.30, value=0.08, step=0.01, label="龟裂阈值")
                    s_other = gr.Slider(0.05, 0.50, value=0.13, step=0.01, label="其余五类阈值")
                gr.Markdown(
                    "<span style='font-size:13px;color:#5B6470'>"
                    "默认阈值（龟裂 0.08 / 其余 0.13）为部署口径；龟裂调到 0.06 召回更高、误检会增多。"
                    "</span>")
                with gr.Row():
                    btn = gr.Button("开始检测", variant="primary", scale=2)
                    clr = gr.Button("清空", scale=1)

            with gr.Column(scale=6, min_width=420):
                img_out = gr.Image(label="检测结果", type="pil", height=330, interactive=False)
                summary = gr.Markdown(EMPTY_SUMMARY)
                stat_df = gr.Dataframe(headers=STAT_HEADERS, datatype=["str", "number", "str", "str"],
                                       col_count=(4, "fixed"), label="按类统计", interactive=False)

        detail_df = gr.Dataframe(headers=DETAIL_HEADERS,
                                 datatype=["number", "str", "str", "number", "number", "number", "number"],
                                 col_count=(7, "fixed"), label="检测框明细（原图像素坐标）", interactive=False)

        visible_examples = [[str(p)] for p in EXAMPLES if p.exists()]
        if visible_examples:
            gr.Examples(examples=visible_examples, inputs=[img_in],
                        label="示例图片（测试集，每种缺陷各一张）", examples_per_page=6, cache_examples=False)

        gr.Markdown(
            "<span style='font-size:12.5px;color:#7A828E'>"
            "口径：L320 输入（原图长边缩放到 320，四周补 16px 灰边后为 352×352）· 融合前 NMS IoU 0.60 · "
            "WBF 聚簇 IoU 0.55 · 测试集 mAP50 76.34 / mAP50-95 40.84（双模型融合，180 张 / 429 框）。"
            "首次加载需要几秒；CPU 也可运行（2 核容器内单张约 2.8–3 s，多核更快）。"
            "</span>")

        inputs = [img_in, mode, s_craz, s_other]
        outputs = [img_out, summary, stat_df, detail_df]
        img_in.change(fn=detect, inputs=inputs, outputs=outputs, show_progress="hidden")
        btn.click(fn=detect, inputs=inputs, outputs=outputs)
        clr.click(fn=clear_all, inputs=None, outputs=[img_in, img_out, summary, stat_df, detail_df])

    return demo


# ---------------------------------------------------------------------------
# 自检 / 启动
# ---------------------------------------------------------------------------
def selftest():
    load_models()
    for p in EXAMPLES:
        if not p.exists():
            print(f"[skip] 示例不存在: {p}")
            continue
        im0 = S.read_image(str(p))
        print(f"\n[{p.name}] {im0.shape[1]}x{im0.shape[0]}")
        for label, (_, plan) in MODE_PLANS.items():
            t0 = time.perf_counter()
            dets = infer(im0, plan, 0.08, 0.13)
            ms = (time.perf_counter() - t0) * 1000
            txt = ", ".join(f"{CN[int(c)]} {s:.2f}" for _, _, _, _, s, c in dets[:8])
            print(f"  {label:34s} {ms:6.1f} ms  {len(dets):2d} 框  {txt}")


def main():
    ap = argparse.ArgumentParser(description="NEU-X811 缺陷检测 Gradio 前端")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="生成公网分享链接(需网络)")
    ap.add_argument("--inbrowser", action="store_true", help="启动后自动打开浏览器")
    ap.add_argument("--selftest", action="store_true", help="只跑示例自检, 不启动服务")
    args = ap.parse_args()

    load_models()
    if args.selftest:
        selftest()
        return

    demo = build_ui()
    demo.queue(default_concurrency_limit=1)
    print(f"[ui] 打开 http://{args.host}:{args.port}", flush=True)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share,
                inbrowser=args.inbrowser, show_error=True,
                allowed_paths=[str(p) for p in (ROOT / "examples", ROOT / "datasets") if p.exists()])


if __name__ == "__main__":
    main()
