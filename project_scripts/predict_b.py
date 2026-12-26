"""
方案 B 部署推理脚本：x416_ft_v2 + 水平翻转 TTA + WBF 融合 + 按类阈值。

流程（与 results/ensemble_val、results/ensemble_test 的 x416+flip|wbf 口径完全一致）:
  1) L320 预处理: 200x200 原图放大到 320 内容, 四周补 16px 灰边 -> 352x352 输入;
  2) 同一张图前向两次: 原图 + 水平翻转, 各自 NMS(conf=0.001, IoU=0.60, multi_label=False, max_det=300);
  3) 翻转路检测框映射回原坐标: x1' = W - x2, x2' = W - x1;
  4) 两路按类别做 WBF(同类别、来自不同路、IoU>=0.55 聚簇, 坐标按 conf 加权平均, 得分取簇内均值), 融合后逐类再 NMS(IoU 0.55);
  5) 按类阈值过滤: 龟裂(crazing) 0.08, 其余五类 0.13;
  6) 坐标还原到原图像素并画框输出。

用法:
  # 单张图 / 文件夹推理, 结果写到 results/predict_b/
  D:/Aicbl/envs/CV_Project/python.exe project_scripts/predict_b.py --source datasets/NEU-DET/raw/NEU-DET/IMAGES/crazing_1.jpg
  D:/Aicbl/envs/CV_Project/python.exe project_scripts/predict_b.py --source 某文件夹 --out results/predict_b
  # 验证集复现评估(应输出 P≈58.9 R≈77.7 龟裂R≈67.6)
  D:/Aicbl/envs/CV_Project/python.exe project_scripts/predict_b.py --verify val --device 0
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sweep_infer as S          # noqa: E402  复用模型加载/NMS/数据口径
import ensemble_eval as E        # noqa: E402  复用 WBF 融合实现

ROOT = S.ROOT
CLASS_NAMES = S.CLASS_NAMES
CRAZING = 0
DEFAULT_WEIGHT = "weights/trained/x416_ft_v2.pt"
PALETTE = [(0, 0, 255), (0, 165, 255), (0, 255, 255), (0, 255, 0), (255, 128, 0), (255, 0, 255)]


# ---------------------------------------------------------------------------
# 预处理: 原图 -> 网络输入张量, 同时返回坐标换算所需的元信息
# ---------------------------------------------------------------------------
def preprocess(im0, imgsz=320, stride=32, pad=0.5):
    """L320 口径: 长边缩放到 imgsz 作为内容, 再 letterbox 补灰边到 ceil(imgsz/stride+pad)*stride。
    返回 (tensor [1,3,S,S] float/255, meta)。
    meta 含: rx, ry (原图->内容缩放), dw, dh (内容在 SxS 中的偏移), net, ow, oh, cw, ch。
    """
    oh, ow = im0.shape[:2]
    r = imgsz / max(oh, ow)
    if r != 1:
        interp = cv2.INTER_LINEAR if r > 1 else cv2.INTER_AREA
        content = cv2.resize(im0, (int(ow * r), int(oh * r)), interpolation=interp)
    else:
        content = im0
    ch, cw = content.shape[:2]
    net = int(np.ceil(imgsz / stride + pad) * stride)
    im, ratio, (dw, dh) = S.letterbox(content, (net, net), auto=False, scaleup=False)
    x = im[:, :, ::-1].transpose(2, 0, 1)
    t = torch.from_numpy(np.ascontiguousarray(x)).float()[None] / 255.0
    meta = dict(rx=cw / ow, ry=ch / oh, dw=float(dw), dh=float(dh), net=net,
                ow=ow, oh=oh, cw=cw, ch=ch)
    return t, meta


def net_to_orig(dets, meta):
    """网络输入坐标(x1,y1,x2,y2,conf,cls) -> 原图像素坐标, 并裁剪到图像范围。"""
    if dets is None or len(dets) == 0:
        return np.zeros((0, 6), np.float32)
    d = np.asarray(dets, dtype=np.float32).copy()
    d[:, [0, 2]] = (d[:, [0, 2]] - meta["dw"]) / meta["rx"]
    d[:, [1, 3]] = (d[:, [1, 3]] - meta["dh"]) / meta["ry"]
    d[:, [0, 2]] = np.clip(d[:, [0, 2]], 0, meta["ow"])
    d[:, [1, 3]] = np.clip(d[:, [1, 3]], 0, meta["oh"])
    return d


def orig_to_net(dets, meta):
    d = np.asarray(dets, dtype=np.float32).copy()
    d[:, [0, 2]] = d[:, [0, 2]] * meta["rx"] + meta["dw"]
    d[:, [1, 3]] = d[:, [1, 3]] * meta["ry"] + meta["dh"]
    return d


# ---------------------------------------------------------------------------
# 单图推理: x416 + hflip TTA + WBF + 按类阈值
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_one(model, im0, device, conf_crazing=0.08, conf_other=0.13,
                conf_low=0.001, iou_pre=0.60, iou_fuse=0.55, hflip=True):
    """返回 (dets_orig [N,6] x1y1x2y2/conf/cls, t_tta 次数)。"""
    im_t, meta = preprocess(im0)
    im_t = im_t.to(device)
    W = im_t.shape[3]
    arrs = []
    for flip in ([False, True] if hflip else [False]):
        x = torch.flip(im_t, dims=[3]) if flip else im_t
        out = model(x)
        raw = out[0] if isinstance(out, (tuple, list)) else out
        d = S.non_max_suppression(raw, conf_low, iou_pre, multi_label=False, max_det=300)[0]
        arr = d.detach().cpu().numpy().astype(np.float32) if d is not None and len(d) else np.zeros((0, 6), np.float32)
        if arr.shape[0] and flip:  # 翻转路框映射回原坐标
            x1 = W - arr[:, 2].copy()
            x2 = W - arr[:, 0].copy()
            arr[:, 0], arr[:, 2] = x1, x2
        arrs.append(arr)
    dets = E.fuse_wbf(arrs, iou_fuse, "mean") if len(arrs) > 1 else (arrs[0] if arrs else np.zeros((0, 6), np.float32))
    if len(dets) == 0:
        return np.zeros((0, 6), np.float32), len(arrs)
    # 按类阈值
    thr = np.where(dets[:, 5].astype(int) == CRAZING, conf_crazing, conf_other)
    dets = dets[dets[:, 4] >= thr]
    if len(dets) == 0:
        return np.zeros((0, 6), np.float32), len(arrs)
    dets = dets[np.argsort(-dets[:, 4])]
    return net_to_orig(dets, meta), len(arrs)


# ---------------------------------------------------------------------------
# 画框
# ---------------------------------------------------------------------------
def draw(im0, dets, scale=2):
    im = cv2.resize(im0, (im0.shape[1] * scale, im0.shape[0] * scale), interpolation=cv2.INTER_CUBIC) if scale != 1 else im0.copy()
    for x1, y1, x2, y2, conf, cls in dets:
        c = int(cls)
        col = PALETTE[c % len(PALETTE)]
        p1 = (int(round(x1 * scale)), int(round(y1 * scale)))
        p2 = (int(round(x2 * scale)), int(round(y2 * scale)))
        cv2.rectangle(im, p1, p2, col, 2)
        label = f"{CLASS_NAMES[c]} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        y_t = p1[1] - th - 4
        if y_t < 0:  # 贴近上边缘时标签画在框内, 避免被裁掉
            y_t = p1[1] + 2
        cv2.rectangle(im, (p1[0], y_t), (p1[0] + tw + 4, y_t + th + 4), col, -1)
        cv2.putText(im, label, (p1[0] + 2, y_t + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return im


# ---------------------------------------------------------------------------
# 验证集复现评估
# ---------------------------------------------------------------------------
def verify(model, device, args):
    items = S.load_items(ROOT / S.DEFAULT_SPLIT, ROOT / S.DEFAULT_IMAGES, ROOT / S.DEFAULT_LABELS, args.verify)
    iouv = torch.linspace(0.5, 0.95, 10, device=device)
    all_corr, all_conf, all_pcls, all_tcls = [], [], [], []
    t0 = time.perf_counter()
    for it in items:
        im0 = S.read_image(it["img_path"])
        dets, _ = predict_one(model, im0, device, conf_crazing=args.conf_crazing,
                              conf_other=args.conf_other, conf_low=args.conf_low,
                              iou_pre=args.iou_pre, iou_fuse=args.iou_fuse, hflip=not args.no_flip)
        oh, ow = im0.shape[:2]
        pred = torch.from_numpy(dets).to(device).float()
        if len(dets):
            pred[:, [0, 2]] /= ow
            pred[:, [1, 3]] /= oh
        xywhn = it["xywhn"]
        if len(xywhn):
            gt = np.stack([it["cls"], xywhn[:, 0] - xywhn[:, 2] / 2, xywhn[:, 1] - xywhn[:, 3] / 2,
                           xywhn[:, 0] + xywhn[:, 2] / 2, xywhn[:, 1] + xywhn[:, 3] / 2], 1).astype(np.float32)
            gt_t = torch.from_numpy(gt).to(device).float()
            corr = S.process_batch(pred, gt_t, iouv) if len(dets) else torch.zeros((0, 10), dtype=torch.bool, device=device)
        else:
            corr = torch.zeros((len(dets), 10), dtype=torch.bool, device=device)
        all_corr.append(corr.cpu().numpy())
        all_conf.append(dets[:, 4] if len(dets) else np.zeros((0,), np.float32))
        all_pcls.append(dets[:, 5] if len(dets) else np.zeros((0,), np.float32))
        all_tcls.append(it["cls"].astype(np.float32))
    corr = np.concatenate(all_corr, 0) if all_corr else np.zeros((0, 10), bool)
    conf = np.concatenate(all_conf, 0) if all_conf else np.zeros((0,), np.float32)
    pcls = np.concatenate(all_pcls, 0) if all_pcls else np.zeros((0,), np.float32)
    tcls = np.concatenate(all_tcls, 0) if all_tcls else np.zeros((0,), np.float32)
    dt = time.perf_counter() - t0

    tp = corr[:, 0].astype(bool)
    ngt = len(tcls)
    gt_cls = np.bincount(tcls.astype(int), minlength=len(CLASS_NAMES))
    npr = len(pcls)
    P = tp.sum() / npr if npr else 0.0
    R = tp.sum() / ngt if ngt else 0.0
    m = pcls.astype(int) == CRAZING
    cP = tp[m].sum() / m.sum() if m.sum() else 0.0
    cR = tp[m].sum() / gt_cls[CRAZING] if gt_cls[CRAZING] else 0.0
    print(f"[verify:{args.verify}] {len(items)} 张 / {ngt} 框, 阈值 龟裂{args.conf_crazing} 其余{args.conf_other}")
    print(f"  预测框 {npr}, TP {int(tp.sum())}")
    print(f"  整体 P {P*100:.1f}  R {R*100:.1f}")
    print(f"  龟裂 P {cP*100:.1f}  R {cR*100:.1f}")
    for c, cn in enumerate(CLASS_NAMES):
        mc = pcls.astype(int) == c
        pc = tp[mc].mean() if mc.any() else 0.0
        rc = tp[mc].sum() / gt_cls[c] if gt_cls[c] else 0.0
        print(f"  {cn:16} P {pc*100:5.1f}  R {rc*100:5.1f}  (GT {int(gt_cls[c])}, 预测 {int(mc.sum())}, TP {int(tp[mc].sum())})")
    print(f"  平均每张 {dt/len(items)*1000:.1f} ms (含 TTA 与融合, {device})")
    print("  对照 results/ensemble_val x416+flip|wbf 龟裂0.08: P 58.9 / R 77.7 / 龟裂R 67.6 / 龟裂P 27.6")


def main():
    ap = argparse.ArgumentParser(description="方案 B 推理: x416 + hflip TTA + WBF + 按类阈值")
    ap.add_argument("--weights", default=DEFAULT_WEIGHT)
    ap.add_argument("--source", default=None, help="图片文件或文件夹")
    ap.add_argument("--out", default="results/predict_b")
    ap.add_argument("--device", default="0")
    ap.add_argument("--conf-crazing", type=float, default=0.08, help="龟裂阈值(默认 0.08; 要更高召回改 0.06)")
    ap.add_argument("--conf-other", type=float, default=0.13, help="其余五类阈值")
    ap.add_argument("--conf-low", type=float, default=0.001, help="融合前候选框最低置信度")
    ap.add_argument("--iou-pre", type=float, default=0.60, help="融合前 NMS IoU")
    ap.add_argument("--iou-fuse", type=float, default=0.55, help="WBF 聚簇/融合后 NMS IoU")
    ap.add_argument("--no-flip", action="store_true", help="关闭水平翻转 TTA(只前向 1 次)")
    ap.add_argument("--scale", type=int, default=2, help="画框输出放大倍数")
    ap.add_argument("--no-save-img", action="store_true", help="只输出 csv 不存画框图")
    ap.add_argument("--max-images", type=int, default=0, help="最多处理多少张(0=全部)")
    ap.add_argument("--verify", default=None, choices=["val", "test"], help="在验证/测试集上复现评估")
    args = ap.parse_args()

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(f"cuda:{args.device}") if args.device != "cpu" and torch.cuda.is_available() else torch.device("cpu")
    wpath = str((ROOT / args.weights).resolve()) if not Path(args.weights).is_absolute() else args.weights
    model = S.attempt_load(wpath, device=device, fuse=True)
    model.eval()
    print(f"[model] {Path(wpath).name} device={device} hflip={not args.no_flip} "
          f"thr(crazing={args.conf_crazing}, other={args.conf_other}) iou_pre={args.iou_pre} iou_fuse={args.iou_fuse}", flush=True)

    if args.verify:
        verify(model, device, args)
        return

    src = Path(args.source) if args.source else (ROOT / "datasets/NEU-DET/raw/NEU-DET/IMAGES")
    if not src.is_absolute():
        src = (ROOT / src).resolve()
    if src.is_dir():
        files = sorted([p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")])
    else:
        files = [src]
    if args.max_images > 0:
        files = files[:args.max_images]
    if not files:
        print(f"[error] 没找到图片: {src}")
        return

    out_dir = (ROOT / args.out) if not Path(args.out).is_absolute() else Path(args.out)
    vis_dir = out_dir / "vis"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_save_img:
        vis_dir.mkdir(parents=True, exist_ok=True)

    rows, t0 = [], time.perf_counter()
    for p in files:
        im0 = S.read_image(str(p))
        if im0 is None:
            print(f"[skip] 读图失败: {p}")
            continue
        dets, _ = predict_one(model, im0, device, conf_crazing=args.conf_crazing,
                              conf_other=args.conf_other, conf_low=args.conf_low,
                              iou_pre=args.iou_pre, iou_fuse=args.iou_fuse, hflip=not args.no_flip)
        for x1, y1, x2, y2, conf, cls in dets:
            rows.append(dict(image=p.name, x1=round(float(x1), 1), y1=round(float(y1), 1),
                             x2=round(float(x2), 1), y2=round(float(y2), 1),
                             conf=round(float(conf), 4), cls=int(cls), name=CLASS_NAMES[int(cls)]))
        if not args.no_save_img:
            ok, buf = cv2.imencode(".jpg", draw(im0, dets, args.scale), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if ok:
                (vis_dir / p.name).write_bytes(buf.tobytes())
        print(f"  {p.name}: {len(dets)} 框" + ("" if len(dets) == 0 else "  " + ", ".join(
            f"{CLASS_NAMES[int(c)]} {s:.2f}" for s, c in dets[:, 4:6])), flush=True)

    with open(out_dir / "predictions.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "x1", "y1", "x2", "y2", "conf", "cls", "name"])
        w.writeheader()
        w.writerows(rows)
    n_img = len(files)
    print(f"[done] {n_img} 张, {len(rows)} 框, 平均 {(time.perf_counter()-t0)/max(1,n_img)*1000:.1f} ms/张 -> {out_dir}")
    print(f"       预测表: {out_dir/'predictions.csv'}" + ("" if args.no_save_img else f"；画框图: {vis_dir}"))


if __name__ == "__main__":
    main()
