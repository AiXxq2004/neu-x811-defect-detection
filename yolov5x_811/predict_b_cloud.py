"""
方案 B 魔搭(CPU)版推理/评估脚本：x416_ft_v2 + 水平翻转 TTA + WBF + 按类阈值（龟裂 0.08，其余 0.13）。

单文件、无本机脚本依赖。云端目录约定:
  /mnt/workspace/NEU_X811/
    yolov5/                                  (YOLOv5 代码)
    yolov5x_811/predict_b_cloud.py           (本脚本)
    runs/x416_ft_v2/weights/best.pt          (默认权重)
    datasets/neu_x811/{split.csv, images/{val,test}/*.png, labels/{val,test}/*.txt}

用法(在 /mnt/workspace/NEU_X811 下, 由 start_b.sh 调起):
  bash yolov5x_811/start_b.sh verify val                 # 验证集复现 P≈58.9 R≈77.7 龟裂R≈67.6
  bash yolov5x_811/start_b.sh verify test                # 测试集复现 P≈58.3 R≈76.9 龟裂R≈68.1
  bash yolov5x_811/start_b.sh predict --source datasets/neu_x811/images/test --out results/predict_b --zip
  bash yolov5x_811/start_b.sh verify val --max-images 20 # 冒烟(只跑前 20 张, 指标仅作通路检查)

参数: --weights(默认 runs/x416_ft_v2/weights/best.pt) --device cpu|0 --conf-crazing 0.08 --conf-other 0.13
      --conf-low 0.001 --iou-pre 0.60 --iou-fuse 0.55 --no-flip --max-images 0 --zip --out results/predict_b_cloud
"""
import argparse
import csv
import json
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/neu_x811"
sys.path.insert(0, str(ROOT / "yolov5"))

# 允许加载 YOLOv5 旧式 checkpoint (torch>=2.6 默认 weights_only=True)
_orig_torch_load = torch.load


def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)


torch.load = _patched_torch_load

from models.experimental import attempt_load  # noqa: E402
from utils.augmentations import letterbox  # noqa: E402
from utils.general import non_max_suppression  # noqa: E402
from utils.metrics import box_iou  # noqa: E402

CLASS_NAMES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
CRAZING = 0
DEFAULT_WEIGHT = "runs/x416_ft_v2/weights/best.pt"
PALETTE = [(0, 0, 255), (0, 165, 255), (0, 255, 255), (0, 255, 0), (255, 128, 0), (255, 0, 255)]


# ---------------------------------------------------------------------------
# 基础: 读图 / L320 预处理 / 坐标换算
# ---------------------------------------------------------------------------
def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def preprocess(im0, imgsz=320, stride=32, pad=0.5):
    """L320 口径: 长边缩放到 imgsz 作内容, 再 letterbox 补灰边到 ceil(imgsz/stride+pad)*stride (=352)。"""
    oh, ow = im0.shape[:2]
    r = imgsz / max(oh, ow)
    if r != 1:
        interp = cv2.INTER_LINEAR if r > 1 else cv2.INTER_AREA
        content = cv2.resize(im0, (int(ow * r), int(oh * r)), interpolation=interp)
    else:
        content = im0
    ch, cw = content.shape[:2]
    net = int(np.ceil(imgsz / stride + pad) * stride)
    im, _, (dw, dh) = letterbox(content, (net, net), auto=False, scaleup=False)
    x = im[:, :, ::-1].transpose(2, 0, 1)
    t = torch.from_numpy(np.ascontiguousarray(x)).float()[None] / 255.0
    meta = dict(rx=cw / ow, ry=ch / oh, dw=float(dw), dh=float(dh), net=net,
                ow=ow, oh=oh, cw=cw, ch=ch)
    return t, meta


def net_to_orig(dets, meta):
    if dets is None or len(dets) == 0:
        return np.zeros((0, 6), np.float32)
    d = np.asarray(dets, dtype=np.float32).copy()
    d[:, [0, 2]] = (d[:, [0, 2]] - meta["dw"]) / meta["rx"]
    d[:, [1, 3]] = (d[:, [1, 3]] - meta["dh"]) / meta["ry"]
    d[:, [0, 2]] = np.clip(d[:, [0, 2]], 0, meta["ow"])
    d[:, [1, 3]] = np.clip(d[:, [1, 3]], 0, meta["oh"])
    return d


# ---------------------------------------------------------------------------
# WBF: 同类别、不同来源、IoU>=thr 聚簇, 坐标按 conf 加权平均, 得分取簇内均值; 融合后逐类 NMS
# ---------------------------------------------------------------------------
def iou_xyxy(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def nms_classwise(boxes, scores, iou_thr):
    import torchvision
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.int64)
    b = torch.from_numpy(np.asarray(boxes, dtype=np.float32))
    s = torch.from_numpy(np.asarray(scores, dtype=np.float32))
    return torchvision.ops.nms(b, s, float(iou_thr)).numpy().astype(np.int64)


def fuse_wbf(arrs, iou_thr=0.55, score_mode="mean", max_det=300):
    arrs = [a for a in arrs if a is not None and len(a)]
    if not arrs:
        return np.zeros((0, 6), np.float32)
    out = []
    for c in range(len(CLASS_NAMES)):
        boxes, scores, srcs = [], [], []
        for si, a in enumerate(arrs):
            m = a[:, 5].astype(int) == c
            if m.any():
                boxes.append(a[m, :4].astype(np.float64))
                scores.append(a[m, 4].astype(np.float64))
                srcs.append(np.full(int(m.sum()), si, dtype=np.int64))
        if not boxes:
            continue
        B = np.concatenate(boxes, 0); Sc = np.concatenate(scores, 0); Sr = np.concatenate(srcs, 0)
        clusters = []
        for i in np.argsort(-Sc):
            b, s, src = B[i], Sc[i], int(Sr[i])
            best, best_iou = None, 0.0
            for cl in clusters:
                if src in cl["srcs"]:
                    continue
                v = iou_xyxy(b, cl["box"])
                if v > best_iou:
                    best_iou, best = v, cl
            if best is not None and best_iou >= iou_thr:
                w = best["wsum"] + s
                best["box"] = (best["box"] * best["wsum"] + b * s) / w
                best["wsum"] = w
                best["ssum"] += s
                best["srcs"].add(src)
                best["n"] += 1
            else:
                clusters.append(dict(box=b.copy(), wsum=float(s), ssum=float(s), srcs={src}, n=1))
        for cl in clusters:
            sc = cl["ssum"] / cl["n"] if score_mode == "mean" else cl["ssum"]
            out.append([*cl["box"], sc, c])
    if not out:
        return np.zeros((0, 6), np.float32)
    res = np.asarray(out, dtype=np.float32)
    final = []
    for c in range(len(CLASS_NAMES)):
        sub = res[res[:, 5].astype(int) == c]
        if len(sub):
            final.append(sub[nms_classwise(sub[:, :4], sub[:, 4], iou_thr)])
    res = np.concatenate(final, 0) if final else np.zeros((0, 6), np.float32)
    if len(res) > max_det:
        res = res[np.argsort(-res[:, 4])[:max_det]]
    return res.astype(np.float32)


# ---------------------------------------------------------------------------
# 单图推理: 原图 + 翻转 各一次前向 -> WBF -> 按类阈值 -> 原图坐标
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_one(model, im0, device, conf_crazing=0.08, conf_other=0.13,
                conf_low=0.001, iou_pre=0.60, iou_fuse=0.55, hflip=True):
    im_t, meta = preprocess(im0)
    im_t = im_t.to(device)
    W = im_t.shape[3]
    arrs = []
    for flip in ([False, True] if hflip else [False]):
        x = torch.flip(im_t, dims=[3]) if flip else im_t
        out = model(x)
        raw = out[0] if isinstance(out, (tuple, list)) else out
        d = non_max_suppression(raw, conf_low, iou_pre, multi_label=False, max_det=300)[0]
        arr = d.detach().cpu().numpy().astype(np.float32) if d is not None and len(d) else np.zeros((0, 6), np.float32)
        if arr.shape[0] and flip:
            x1 = W - arr[:, 2].copy()
            x2 = W - arr[:, 0].copy()
            arr[:, 0], arr[:, 2] = x1, x2
        arrs.append(arr)
    dets = fuse_wbf(arrs, iou_fuse, "mean") if len(arrs) > 1 else (arrs[0] if arrs else np.zeros((0, 6), np.float32))
    if len(dets) == 0:
        return np.zeros((0, 6), np.float32)
    thr = np.where(dets[:, 5].astype(int) == CRAZING, conf_crazing, conf_other)
    dets = dets[dets[:, 4] >= thr]
    if len(dets) == 0:
        return np.zeros((0, 6), np.float32)
    dets = dets[np.argsort(-dets[:, 4])]
    return net_to_orig(dets, meta)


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
        if y_t < 0:
            y_t = p1[1] + 2
        cv2.rectangle(im, (p1[0], y_t), (p1[0] + tw + 4, y_t + th + 4), col, -1)
        cv2.putText(im, label, (p1[0] + 2, y_t + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return im


# ---------------------------------------------------------------------------
# 验证/测试集复现评估: 与本地 ensemble_eval 同口径 (IoU>=0.5 判 TP, 预测已按类阈值过滤)
# ---------------------------------------------------------------------------
def process_batch(detections, labels, iou_thr=0.5):
    correct = np.zeros((detections.shape[0],), dtype=bool)
    if len(detections) == 0 or len(labels) == 0:
        return correct
    iou = box_iou(torch.from_numpy(labels[:, 1:]).float(), torch.from_numpy(detections[:, :4]).float()).numpy()
    same = labels[:, 0:1] == detections[:, 5]
    x = np.where((iou >= iou_thr) & same)
    if len(x[0]):
        m = np.stack([x[0], x[1], iou[x[0], x[1]]], 1)
        if len(m) > 1:
            m = m[m[:, 2].argsort()[::-1]]
            m = m[np.unique(m[:, 1], return_index=True)[1]]
            m = m[np.unique(m[:, 0], return_index=True)[1]]
        correct[m[:, 1].astype(int)] = True
    return correct


def run_verify(model, device, args):
    split = args.verify
    split_csv = DATA / "split.csv"
    img_dir = DATA / "images" / split
    lbl_dir = DATA / "labels" / split
    rows = [r for r in csv.DictReader(open(split_csv, encoding="utf-8-sig")) if r["subset"] == split]
    order = {c: i for i, c in enumerate(CLASS_NAMES)}
    rows.sort(key=lambda r: (order[r["filename_class"]], r["stem"]))
    if args.max_images > 0:
        rows = rows[:args.max_images]
    all_corr, all_pcls, all_tcls = [], [], []
    n_box = 0
    t0 = time.perf_counter()
    for k, r in enumerate(rows):
        stem = r["stem"]
        im_path = img_dir / f"{stem}.png"
        lb_path = lbl_dir / f"{stem}.txt"
        if not im_path.exists() or not lb_path.exists():
            raise FileNotFoundError(f"缺少文件: {im_path} / {lb_path}")
        im0 = read_image(im_path)
        dets = predict_one(model, im0, device, conf_crazing=args.conf_crazing, conf_other=args.conf_other,
                           conf_low=args.conf_low, iou_pre=args.iou_pre, iou_fuse=args.iou_fuse,
                           hflip=not args.no_flip)
        oh, ow = im0.shape[:2]
        d = dets.copy()
        if len(d):
            d[:, [0, 2]] /= ow
            d[:, [1, 3]] /= oh
        arr = np.loadtxt(lb_path, ndmin=2) if lb_path.stat().st_size > 0 else np.zeros((0, 5))
        if arr.size == 0:
            arr = np.zeros((0, 5))
        if len(arr):
            gt = np.stack([arr[:, 0], arr[:, 1] - arr[:, 3] / 2, arr[:, 2] - arr[:, 4] / 2,
                           arr[:, 1] + arr[:, 3] / 2, arr[:, 2] + arr[:, 4] / 2], 1).astype(np.float32)
            corr = process_batch(d, gt, 0.5)
        else:
            gt = np.zeros((0, 5), np.float32)
            corr = np.zeros((len(d),), dtype=bool)
        all_corr.append(corr)
        all_pcls.append(d[:, 5] if len(d) else np.zeros((0,), np.float32))
        all_tcls.append(gt[:, 0] if len(gt) else np.zeros((0,), np.float32))
        n_box += len(gt)
        if (k + 1) % 30 == 0 or k + 1 == len(rows):
            el = time.perf_counter() - t0
            print(f"  [{k+1}/{len(rows)}] {el:.0f}s ({el/(k+1):.2f}s/张)", flush=True)

    corr = np.concatenate(all_corr, 0) if all_corr else np.zeros((0,), bool)
    pcls = np.concatenate(all_pcls, 0) if all_pcls else np.zeros((0,), np.float32)
    tcls = np.concatenate(all_tcls, 0) if all_tcls else np.zeros((0,), np.float32)
    npr = len(pcls)
    tp = int(corr.sum())
    ngt = len(tcls)
    gt_cls = np.bincount(tcls.astype(int), minlength=len(CLASS_NAMES))
    P = tp / npr if npr else 0.0
    R = tp / ngt if ngt else 0.0
    rec = dict(split=split, n_img=len(rows), n_gt=int(ngt), n_pred=int(npr), tp=tp,
               P=round(P, 4), R=round(R, 4),
               conf_crazing=args.conf_crazing, conf_other=args.conf_other, hflip=not args.no_flip,
               per_class={})
    m = pcls.astype(int) == CRAZING
    cP = float(corr[m].mean()) if m.any() else 0.0
    cR = float(corr[m].sum() / gt_cls[CRAZING]) if gt_cls[CRAZING] else 0.0
    print(f"[verify:{split}] {len(rows)} 张 / {ngt} 框, 预测 {npr} 框, TP {tp}, 阈值 龟裂{args.conf_crazing} 其余{args.conf_other}")
    print(f"  整体 P {P*100:.1f}  R {R*100:.1f}   |  龟裂 P {cP*100:.1f}  R {cR*100:.1f}")
    for c, cn in enumerate(CLASS_NAMES):
        mc = pcls.astype(int) == c
        pc = float(corr[mc].mean()) if mc.any() else 0.0
        rc = float(corr[mc].sum() / gt_cls[c]) if gt_cls[c] else 0.0
        rec["per_class"][cn] = dict(P=round(pc, 4), R=round(rc, 4), n_gt=int(gt_cls[c]), n_pred=int(mc.sum()))
        print(f"    {cn:16} P {pc*100:5.1f}  R {rc*100:5.1f}  (GT {int(gt_cls[c])}, 预测 {int(mc.sum())})")
    rec["crazing_P"] = round(cP, 4)
    rec["crazing_R"] = round(cR, 4)
    rec["ms_per_img"] = round((time.perf_counter() - t0) / max(1, len(rows)) * 1000, 1)
    print(f"  平均 {rec['ms_per_img']:.0f} ms/张 (含 2 次前向 + WBF, {device})")
    ref = {"val": "P 58.9 / R 77.7 / 龟裂 R 67.6 (GPU 本地)", "test": "P 58.3 / R 76.9 / 龟裂 R 68.1 (GPU 本地)"}[split]
    if args.max_images == 0:
        print(f"  对照本地 GPU 结果: {ref}；CPU 与 GPU FP32 通常差 0.1~0.3 个点")
    else:
        print("  [注意] --max-images 只跑了子集, 指标仅供通路检查, 不要当全量结果")
    out_dir = (ROOT / args.out) if not Path(args.out).is_absolute() else Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.max_images == 0 else f"_first{args.max_images}"
    fp = out_dir / f"verify_{split}{suffix}.json"
    fp.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  已保存: {fp}")


# ---------------------------------------------------------------------------
# 图片/文件夹推理
# ---------------------------------------------------------------------------
def run_predict(model, device, args):
    src = Path(args.source) if args.source else (DATA / "images/test")
    if not src.is_absolute():
        src = (ROOT / src).resolve()
    files = sorted([p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]) if src.is_dir() else [src]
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
        im0 = read_image(p)
        if im0 is None:
            print(f"[skip] 读图失败: {p}")
            continue
        dets = predict_one(model, im0, device, conf_crazing=args.conf_crazing, conf_other=args.conf_other,
                           conf_low=args.conf_low, iou_pre=args.iou_pre, iou_fuse=args.iou_fuse,
                           hflip=not args.no_flip)
        for x1, y1, x2, y2, conf, cls in dets:
            rows.append(dict(image=p.name, x1=round(float(x1), 1), y1=round(float(y1), 1),
                             x2=round(float(x2), 1), y2=round(float(y2), 1),
                             conf=round(float(conf), 4), cls=int(cls), name=CLASS_NAMES[int(cls)]))
        if not args.no_save_img:
            ok, buf = cv2.imencode(".jpg", draw(im0, dets, args.scale), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if ok:
                (vis_dir / (p.stem + ".jpg")).write_bytes(buf.tobytes())
        print(f"  {p.name}: {len(dets)} 框" + ("" if len(dets) == 0 else "  " + ", ".join(
            f"{CLASS_NAMES[int(c)]} {s:.2f}" for s, c in dets[:, 4:6])), flush=True)
    with open(out_dir / "predictions.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "x1", "y1", "x2", "y2", "conf", "cls", "name"])
        w.writeheader()
        w.writerows(rows)
    el = time.perf_counter() - t0
    print(f"[done] {len(files)} 张, {len(rows)} 框, 平均 {el/max(1,len(files))*1000:.0f} ms/张 -> {out_dir}")
    print(f"       预测表: {out_dir/'predictions.csv'}" + ("" if args.no_save_img else f"；画框图: {vis_dir}"))
    if args.zip:
        zpath = out_dir.parent / (out_dir.name + ".zip")
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            for fp in sorted(out_dir.rglob("*")):
                if fp.is_file():
                    z.write(fp, fp.relative_to(out_dir.parent))
        print(f"       打包: {zpath} ({zpath.stat().st_size/1e6:.1f} MB) — 可直接下载")


def main():
    ap = argparse.ArgumentParser(description="方案 B 魔搭版: x416 + hflip TTA + WBF + 按类阈值")
    ap.add_argument("mode", nargs="?", default="predict", choices=["verify", "predict"])
    ap.add_argument("target", nargs="?", default=None, help="verify 模式: val|test；predict 模式: 可省略")
    ap.add_argument("--weights", default=DEFAULT_WEIGHT)
    ap.add_argument("--data-dir", default="datasets/neu_x811", help="云端数据集根目录(含 split.csv/images/labels)")
    ap.add_argument("--source", default=None, help="predict 模式: 图片文件或文件夹, 默认 datasets/neu_x811/images/test")
    ap.add_argument("--out", default="results/predict_b_cloud")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--conf-crazing", type=float, default=0.08)
    ap.add_argument("--conf-other", type=float, default=0.13)
    ap.add_argument("--conf-low", type=float, default=0.001)
    ap.add_argument("--iou-pre", type=float, default=0.60)
    ap.add_argument("--iou-fuse", type=float, default=0.55)
    ap.add_argument("--no-flip", action="store_true")
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--no-save-img", action="store_true")
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--zip", action="store_true", help="predict 模式结束后把输出目录打成 <out>.zip")
    args = ap.parse_args()
    global DATA
    DATA = Path(args.data_dir) if Path(args.data_dir).is_absolute() else (ROOT / args.data_dir)
    if args.mode == "verify":
        args.verify = args.target if args.target in ("val", "test") else "val"

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(f"cuda:{args.device}") if args.device != "cpu" and torch.cuda.is_available() else torch.device("cpu")
    wpath = Path(args.weights) if Path(args.weights).is_absolute() else (ROOT / args.weights)
    if not wpath.exists():
        raise FileNotFoundError(f"权重不存在: {wpath}")
    model = attempt_load(str(wpath), device=device, fuse=True)
    model.eval()
    print(f"[model] {wpath.name} device={device} hflip={not args.no_flip} "
          f"thr(crazing={args.conf_crazing}, other={args.conf_other}) iou_pre={args.iou_pre} iou_fuse={args.iou_fuse}", flush=True)
    if args.mode == "verify":
        run_verify(model, device, args)
    else:
        run_predict(model, device, args)


if __name__ == "__main__":
    main()
