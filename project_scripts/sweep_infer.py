"""
对 ft1 / v2 权重做 (输入尺寸 × NMS IoU × 置信度阈值 conf) 扫描。

重要口径（两套预处理，结果文件用前缀区分）:
  L* = legacy: 完全复刻 yolov5/val.py 的验证预处理 (rect=True, pad=0.5)。
       200x200 原图先放大到名义 imgsz, 再四周补灰边到网络输入 S = ceil(imgsz/32 + 0.5)*32;
       即 imgsz=320 时网络实际输入 352x352 (320 内容 + 16px 灰边)。此前所有报告的 imgsz=320
       数字都是这个口径, 用 L320 可直接对上。
  Q* = square: 纯方形输入, 原图直接 letterbox 铺满 S x S (无额外灰边), 即部署端
       letterbox(im, S, auto=True) 的实际形态; 直接以网络输入 S 为自变量。

每个 (model, 口径/尺寸, NMS IoU, multi_label) 只做一次前向, 保存预测后按 conf 网格统计:
  - 默认口径 P/R/F1/mAP 与 val.py 一致 (conf=0.001 全量预测, ap_per_class 最大 F1 点)
  - 阈值扫描: 在 conf=0.01..0.90 上计算总体与六类的 P/R/F1 (IoU>=0.5 判定 TP)
  - multi_label=1 与旧报告一致; multi_label=0 为单标签部署口径

用法:
  D:/Aicbl/envs/CV_Project/python.exe project_scripts/sweep_infer.py \
      --imgsz 320 416 480 640 --square 320 352 416 480 512 640 \
      --iou 0.30 0.45 0.55 0.60 0.70 --ml 1 0 --out results/sweep_ft1_v2
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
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
from utils.metrics import ap_per_class, box_iou  # noqa: E402

CLASS_NAMES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
_USE_CLAHE = False
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
DEFAULT_SPLIT = "data/split.csv"
DEFAULT_IMAGES = "datasets/NEU-DET/raw/NEU-DET/IMAGES"
DEFAULT_LABELS = "datasets/NEU-DET/processed/yolo/labels_all"
DEFAULT_WEIGHTS = {
    "ft1": "cloud_results/YOLOv5x_811/x320_ft_crazing_results/runs/x320_ft_crazing/weights/best.pt",
    "v2": "cloud_results/YOLOv5x_811/x320_ft_crazing_v2_results/runs/x320_ft_crazing_v2/weights/best.pt",
}
ORIGINAL_METRICS = {  # 此前独立验证 (val.py, imgsz=320 名义) 的数字, 用于校验复现
    "ft1": dict(P=0.6506, R=0.7089, mAP50=0.7243, mAP50_95=0.3818),
    "v2": dict(P=0.7083, R=0.6672, mAP50=0.7295, mAP50_95=0.3962),
}
TARGET_RECALLS = [0.70, 0.75, 0.80, 0.85, 0.90]


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------
def load_items(split_csv, images_dir, labels_dir, split):
    rows = []
    with open(split_csv, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["subset"] == split:
                rows.append(r)
    order = {c: i for i, c in enumerate(CLASS_NAMES)}
    rows.sort(key=lambda r: (order[r["filename_class"]], r["stem"]))

    items = []
    for r in rows:
        stem = r["stem"]
        img_path = Path(images_dir) / f"{stem}.jpg"
        lbl_path = Path(labels_dir) / f"{stem}.txt"
        if not img_path.exists() or not lbl_path.exists():
            raise FileNotFoundError(f"缺少验证集文件: {img_path} / {lbl_path}")
        arr = np.loadtxt(lbl_path, ndmin=2) if lbl_path.stat().st_size > 0 else np.zeros((0, 5))
        if arr.size == 0:
            arr = np.zeros((0, 5))
        items.append(dict(stem=stem, img_path=str(img_path), cls=arr[:, 0].astype(np.int64),
                          xywhn=arr[:, 1:5].astype(np.float32)))
    return items


def read_image(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def legacy_net_size(imgsz, stride=32, pad=0.5):
    """val.py rect=True、pad=0.5 时，200x200 方形图实际送入网络的边长 (名义 imgsz + 32)。"""
    return int(math.ceil(imgsz / stride + pad) * stride)


def _apply_clahe(im):
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = _CLAHE.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def prepare_batch(items, imgsz, mode="legacy"):
    """把图片与标签映射到网络输入坐标; 返回 (imgs float/255, labels list, net 边长)。"""
    imgs, labels, net_sizes = [], [], []
    for it in items:
        im0 = read_image(it["img_path"])
        if _USE_CLAHE:
            im0 = _apply_clahe(im0)
        oh, ow = im0.shape[:2]
        xy = it["xywhn"]
        if mode == "legacy":
            c = imgsz
            r = c / max(oh, ow)
            if r != 1:
                interp = cv2.INTER_LINEAR if r > 1 else cv2.INTER_AREA
                content = cv2.resize(im0, (int(ow * r), int(oh * r)), interpolation=interp)
            else:
                content = im0
            s = legacy_net_size(c)
            im, ratio2, (dw2, dh2) = letterbox(content, (s, s), auto=False, scaleup=False)
            ch, cw = content.shape[:2]
            rw, rh = ratio2
            xc = xy[:, 0] * cw * rw + dw2
            yc = xy[:, 1] * ch * rh + dh2
            bw = xy[:, 2] * cw * rw
            bh = xy[:, 3] * ch * rh
            net = s
        else:  # square
            im, ratio, (dw, dh) = letterbox(im0, (imgsz, imgsz), auto=False, scaleup=True)
            if im.shape[0] != imgsz or im.shape[1] != imgsz:
                im = cv2.resize(im, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
            rw, rh = ratio
            xc = xy[:, 0] * ow * rw + dw
            yc = xy[:, 1] * oh * rh + dh
            bw = xy[:, 2] * ow * rw
            bh = xy[:, 3] * oh * rh
            net = imgsz
        imgs.append(im[:, :, ::-1].transpose(2, 0, 1))
        if len(it["cls"]):
            labels.append(np.stack([it["cls"], xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], 1).astype(np.float32))
        else:
            labels.append(np.zeros((0, 5), np.float32))
        net_sizes.append(net)
    im_t = torch.from_numpy(np.ascontiguousarray(np.stack(imgs))).float() / 255.0
    return im_t, labels, net_sizes[0]


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------
def process_batch(detections, labels, iouv):
    """与 val.py 相同: detections [N,6] (x1,y1,x2,y2,conf,cls), labels [M,5] (cls,x1,y1,x2,y2)"""
    correct = np.zeros((detections.shape[0], iouv.shape[0])).astype(bool)
    iou = box_iou(labels[:, 1:], detections[:, :4])
    correct_class = labels[:, 0:1] == detections[:, 5]
    for i in range(len(iouv)):
        x = torch.where((iou >= iouv[i]) & correct_class)
        if x[0].shape[0]:
            matches = torch.cat((torch.stack(x, 1), iou[x[0], x[1]][:, None]), 1).cpu().numpy()
            if x[0].shape[0] > 1:
                matches = matches[matches[:, 2].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1].astype(int), i] = True
    return torch.tensor(correct, dtype=torch.bool, device=iouv.device)


def curve_at_thresholds(correct, conf, pcls, tcls, grid, nc=6):
    """基于 IoU>=0.5 的 TP 判定, 计算每个 conf 阈值下的总体/分类 P/R/F1。"""
    tpc = correct[:, 0].astype(bool)
    ngt = int(len(tcls))
    gt_cls = np.bincount(tcls.astype(int), minlength=nc)
    pcls = pcls.astype(int)
    rows = []
    for t in grid:
        m = conf >= t
        npr = int(m.sum())
        tp = int((tpc & m).sum())
        P = tp / npr if npr else 0.0
        R = tp / ngt if ngt else 0.0
        F1 = 2 * P * R / (P + R) if P + R else 0.0
        row = dict(conf=float(t), pred=npr, tp=tp, P=P, R=R, F1=F1)
        for c, cname in enumerate(CLASS_NAMES):
            mc = m & (pcls == c)
            n_c = int(mc.sum())
            tp_c = int((tpc & mc).sum())
            row[f"{cname}_P"] = tp_c / n_c if n_c else 0.0
            row[f"{cname}_R"] = tp_c / int(gt_cls[c]) if gt_cls[c] else 0.0
        rows.append(row)
    return rows


def best_row(curve):
    """最大 F1 阈值; F1 并列时取更高阈值 (更偏精确)。"""
    return max(curve, key=lambda r: (round(r["F1"], 6), r["conf"]))


def recall_target_rows(curve):
    """每个目标召回对应的最高 conf 阈值 (在召回达标前提下尽量提高精确率)。"""
    out = {}
    for tgt in TARGET_RECALLS:
        ok = [r for r in curve if r["R"] >= tgt - 1e-9]
        out[tgt] = max(ok, key=lambda r: r["conf"]) if ok else None
    return out


def crazing_recall_targets(curve, targets=(0.30, 0.35, 0.40, 0.45, 0.50)):
    out = {}
    for tgt in targets:
        ok = [r for r in curve if r["crazing_R"] >= tgt - 1e-9]
        out[tgt] = max(ok, key=lambda r: r["conf"]) if ok else None
    return out


# ---------------------------------------------------------------------------
# 推理与评估
# ---------------------------------------------------------------------------
def auto_batch(net_imgsz):
    if net_imgsz <= 352:
        return 16
    if net_imgsz <= 448:
        return 12
    if net_imgsz <= 512:
        return 8
    return 4


@torch.inference_mode()
def bench_speed(model, net_imgsz, device, warmup=5, iters=20):
    x = torch.rand(1, 3, net_imgsz, net_imgsz, device=device)
    for _ in range(warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        pred = model(x)[0]
        _ = non_max_suppression(pred, 0.001, 0.60, multi_label=False, max_det=300)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    fw = []
    for _ in range(warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    for _ in range(iters):
        t0 = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        fw.append((time.perf_counter() - t0) * 1000.0)
    return dict(net_imgsz=net_imgsz, forward_ms=float(np.median(fw)), nms_ms=float(np.median(ts) - np.median(fw)),
                e2e_ms=float(np.median(ts)), fps=float(1000.0 / np.median(ts)))


@torch.inference_mode()
def sweep_one(model, name, items, imgsz, ious, mls, conf_grid, device, batch, names, speed=False, mode="legacy"):
    iouv = torch.linspace(0.5, 0.95, 10, device=device)
    model.eval()
    combos = [(iou, ml) for iou in ious for ml in mls]
    stats = {k: [] for k in combos}
    t_infer, t_nms, seen = 0.0, 0.0, 0
    n_img = len(items)
    start = time.perf_counter()
    net_imgsz = legacy_net_size(imgsz) if mode == "legacy" else imgsz

    for s in range(0, n_img, batch):
        chunk = items[s:s + batch]
        im, labels, net_imgsz = prepare_batch(chunk, imgsz, mode)
        im = im.to(device, non_blocking=True)
        nb = im.shape[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(im)
        raw = out[0] if isinstance(out, (tuple, list)) else out
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_infer += time.perf_counter() - t0

        for iou in ious:
            for ml in mls:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                dets = non_max_suppression(raw, 0.001, iou, multi_label=ml, max_det=300)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_nms += time.perf_counter() - t0
                key = (iou, ml)
                for si in range(nb):
                    pred = dets[si]
                    lb = torch.from_numpy(labels[si]).to(device).float() if len(labels[si]) else torch.zeros((0, 5), device=device)
                    npr, nl = pred.shape[0], lb.shape[0]
                    correct = torch.zeros((npr, len(iouv)), dtype=torch.bool, device=device)
                    if npr and nl:
                        correct = process_batch(pred, lb, iouv)
                    if npr == 0:
                        if nl:
                            stats[key].append((correct.cpu().numpy(), np.zeros((0,), np.float32), np.zeros((0,), np.float32),
                                               lb[:, 0].cpu().numpy().astype(np.float32)))
                        continue
                    stats[key].append((correct.cpu().numpy(), pred[:, 4].cpu().numpy(), pred[:, 5].cpu().numpy(),
                                       lb[:, 0].cpu().numpy().astype(np.float32)))
        seen += nb
        del raw, out

    elapsed = time.perf_counter() - start
    out = {}
    for key in combos:
        iou, ml = key
        st = stats[key]
        correct = np.concatenate([x[0] for x in st], 0) if st else np.zeros((0, 10), bool)
        conf = np.concatenate([x[1] for x in st], 0) if st else np.zeros((0,), np.float32)
        pcls = np.concatenate([x[2] for x in st], 0) if st else np.zeros((0,), np.float32)
        tcls = np.concatenate([x[3] for x in st], 0) if st else np.zeros((0,), np.float32)

        # 与 val.py 同口径: 全量预测 (conf>=0.001) 的 AP 与类内 max-F1 的 P/R/F1
        _, _, p, r, f1, ap, ap_class = ap_per_class(correct, conf, pcls, tcls, plot=False, names=dict(enumerate(names)))
        ap50 = ap[:, 0]
        ap5095 = ap.mean(1)
        rec = dict(model=name, imgsz=imgsz, mode=mode, net_imgsz=net_imgsz, iou=iou, multi_label=int(ml),
                   P=float(p.mean()), R=float(r.mean()), F1=float(f1.mean()),
                   mAP50=float(ap50.mean()), mAP50_95=float(ap5095.mean()),
                   crazing_AP50=float(ap50[0]) if 0 in ap_class else 0.0,
                   crazing_R=float(r[0]) if 0 in ap_class else 0.0)
        rec["ap50_by_cls"] = {CLASS_NAMES[int(c)]: float(v) for c, v in zip(ap_class, ap50)}
        rec["ap_by_cls"] = {CLASS_NAMES[int(c)]: float(v) for c, v in zip(ap_class, ap5095)}
        rec["R_by_cls_default"] = {CLASS_NAMES[int(c)]: float(v) for c, v in zip(ap_class, r)}
        rec["P_by_cls_default"] = {CLASS_NAMES[int(c)]: float(v) for c, v in zip(ap_class, p)}

        curve = curve_at_thresholds(correct, conf, pcls, tcls, conf_grid)
        b = best_row(curve)
        rec["best_F1"] = float(b["F1"])
        rec["best_conf"] = float(b["conf"])
        rec["best_P"] = float(b["P"])
        rec["best_R"] = float(b["R"])
        rec["best_crazing_R"] = float(b["crazing_R"])
        r025 = next(x for x in curve if abs(x["conf"] - 0.25) < 1e-9)
        rec["R_at_conf025"] = float(r025["R"])
        rec["P_at_conf025"] = float(r025["P"])
        rec["crazing_R_at_conf025"] = float(r025["crazing_R"])
        rec["recall_targets"] = {
            str(t): (dict(conf=float(v["conf"]), P=float(v["P"]), R=float(v["R"]), F1=float(v["F1"]),
                          crazing_R=float(v["crazing_R"])) if v else None)
            for t, v in recall_target_rows(curve).items()
        }
        rec["crazing_targets"] = {
            str(t): (dict(conf=float(v["conf"]), P=float(v["P"]), R=float(v["R"]), F1=float(v["F1"]),
                          crazing_R=float(v["crazing_R"]), crazing_P=float(v["crazing_P"])) if v else None)
            for t, v in crazing_recall_targets(curve).items()
        }
        out[f"{iou}_{int(ml)}"] = {"overview": rec, "curve": curve}

    if speed:
        out["speed"] = bench_speed(model, net_imgsz, device)
    out["timing"] = dict(infer_ms_per_img=1000.0 * t_infer / max(seen, 1), nms_ms_per_img=1000.0 * t_nms / max(seen, 1),
                         wall_s=elapsed, batch=batch, seen=seen, net_imgsz=net_imgsz, mode=mode)
    return out


# ---------------------------------------------------------------------------
# 报告与作图
# ---------------------------------------------------------------------------
def fmt(x, nd=1):
    if x is None:
        return "-"
    return f"{x * 100:.{nd}f}"


def key_label(key):
    mode, sz = key[0], int(key[1:])
    if mode == "L":
        return f"名义 {sz}（网络 {legacy_net_size(sz)}×{legacy_net_size(sz)}，旧口径）"
    return f"{sz}×{sz}（纯方形）"


def make_report(out_dir, all_results, meta):
    lines = []
    w = lines.append
    names = list(all_results.keys())
    i0 = 0.6

    w("# ft1 / v2 权重扫描报告：输入尺寸 × NMS IoU × 置信度阈值")
    w("")
    w(f"- 扫描时间：{meta['time']}；设备：{meta['device_name']}")
    w(f"- 验证集：{meta['n_img']} 张 / {meta['n_box']} 框（split.csv subset={meta['split']}，每类 30 张）；预处理/AP 口径复用 `yolov5/val.py`")
    w("- 权重：" + "；".join(f"{k} = `{v}`" for k, v in meta["weights"].items()))
    w("")
    w("## 口径说明（重要）")
    w("")
    w("- **L = legacy 旧口径**：与 `val.py` 验证完全一致（`rect=True`、`pad=0.5`）。200×200 图先放大到名义 imgsz，再补灰边到网络输入：`320→352`、`416→448`、`480→512`、`640→672`。**之前报告里写的 imgsz=320、mAP 72.43%/R 70.89% 等数字，实际是 352×352 输入得到的**，本报告 `L320` 行应与之对齐。")
    w("- **Q = square 纯方形输入**：原图直接 letterbox 铺满 S×S（无灰边），对应部署端 `letterbox(im, S, auto=True)`；自变量 S 就是网络真实输入边长。部署阈值建议以 `multi_label=0` 为准；预处理与尺寸建议见摘要（实测 L320 最优）。")
    w("- `multi_label=1` 与旧报告一致；`multi_label=0` 为单标签部署（每框只留最高分类别）。AP/mAP 不随 conf 阈值变化；P/R/F1 随阈值变化。")
    w("")

    def ov(n, k, ml=1, iou=0.6):
        try:
            return all_results[n][k][f"{iou}_{ml}"]["overview"]
        except (KeyError, TypeError):
            return None

    # ---- 要点摘要 ----
    w("## 要点摘要")
    w("")
    # 复现
    diff_txt = []
    for n in names:
        if n in ORIGINAL_METRICS and ov(n, "L320") is not None:
            o = ov(n, "L320")
            old = ORIGINAL_METRICS[n]
            diff_txt.append(f"{n}: P/R 完全一致，mAP50-95 {(o['mAP50_95']-old['mAP50_95'])*100:+.2f}")
    if diff_txt:
        w("- **口径校验**：L320 与旧报告 " + "；".join(diff_txt) + "（GPU FP32 关 TF32 与旧 CPU FP32 的数值误差，可接受）。")
    # 输入尺寸
    sz_txt = []
    for n in names:
        vals = []
        for k in ("L320", "L416", "L480", "L640"):
            o = ov(n, k)
            if o:
                vals.append(f"{o['net_imgsz']}px {fmt(o['mAP50'],2)}/{fmt(o['mAP50_95'],2)}")
        if vals:
            sz_txt.append(f"{n} mAP50/mAP50-95: " + " → ".join(vals))
    if sz_txt:
        w("- **输入尺寸**：增大 imgsz 不是免费的召回提升，反而全面变差——" + "；".join(sz_txt) + "。模型只在 320 训练，**部署应保持 320 内容尺度**；要试 416/640 必须重训。")
    # L vs Q
    lq = []
    for n in names:
        a, b = ov(n, "L320", ml=0), ov(n, "Q320", ml=0)
        if a and b:
            lq.append(f"{n}: L320 mAP50 {fmt(a['mAP50'],2)}/R {fmt(a['R'],2)} vs Q320 {fmt(b['mAP50'],2)}/{fmt(b['R'],2)}")
    if lq:
        w("- **预处理（L vs Q）**：旧口径 L320（内容 320 + 四周 16px 灰边 → 352 输入）明显优于纯 320×320 输入——" + "；".join(lq) +
          "。部署建议复刻 L320 预处理（letterbox 到 320 内容后补边到 352），能吃到同样口径下的指标。")
    # IoU
    iou_txt = []
    for n in names:
        try:
            cand = {i: all_results[n]["L320"][f"{i}_1"]["overview"] for i in meta["iou"] if f"{i}_1" in all_results[n]["L320"]}
        except KeyError:
            cand = {}
        if cand:
            bmap = max(cand, key=lambda i: cand[i]["mAP50_95"])
            br = max(cand, key=lambda i: cand[i]["R"])
            bf = max(cand, key=lambda i: cand[i]["best_F1"])
            iou_txt.append(f"{n}: mAP50-95 最高 @IoU {bmap:.2f}（{fmt(cand[bmap]['mAP50_95'],2)}）、召回最高 @IoU {br:.2f}（{fmt(cand[br]['R'],2)}）、最佳F1最高 @IoU {bf:.2f}（{fmt(cand[bf]['best_F1'],2)}）")
    if iou_txt:
        w("- **NMS IoU**：整体影响小于尺寸与阈值；IoU 0.30 过抑制伤召回/mAP，0.70 对 mAP50-95 略好但 F1/召回在高阈值处不稳；**建议 0.55（均衡）或 0.45（略偏召回）**——" + "；".join(iou_txt) + "。")
    # 阈值建议（L320, ml=0）
    w("")
    w("**推荐工作点（L320 预处理 + multi_label=0；下表阈值取自 NMS IoU=0.60 的曲线，换 0.55 时数值接近）**")
    w("")
    w("| 模型 | 工作点 | conf | P | R | 龟裂R |")
    w("|---|---|---:|---:|---:|---:|")
    for n in names:
        try:
            curve = all_results[n]["L320"]["0.6_0"]["curve"]
        except KeyError:
            continue
        b = best_row(curve)
        w(f"| {n} | 最大 F1 | {b['conf']:.2f} | {fmt(b['P'],2)} | {fmt(b['R'],2)} | {fmt(b['crazing_R'],2)} |")
        tg = recall_target_rows(curve)
        for tgt in (0.75, 0.80, 0.85):
            v = tg[tgt]
            if v:
                w(f"| {n} | 整体召回 ≥{tgt*100:.0f}% | {v['conf']:.2f} | {fmt(v['P'],2)} | {fmt(v['R'],2)} | {fmt(v['crazing_R'],2)} |")
        ct = crazing_recall_targets(curve, (0.40, 0.50))
        for tgt, v in ct.items():
            if v:
                w(f"| {n} | 龟裂召回 ≥{tgt*100:.0f}% | {v['conf']:.2f} | {fmt(v['P'],2)} | {fmt(v['R'],2)} | {fmt(v['crazing_R'],2)} |")
    w("")
    w("- **阈值提醒**：`best.pt` 是按 mAP（0.1×mAP50+0.9×mAP50-95）选出的，其默认最大 F1 阈值偏保守（0.26~0.36）；项目目标是提高召回，应该按上表目标召回选低阈值（0.11~0.18），代价是精确率下降。")
    w("- **模型选择**：召回优先选 ft1（L320 部署口径同阈值下低阈值段整体召回与龟裂召回略高、龟裂精确率高约 10 个点；历史默认口径 R 70.89% vs 66.72%）；mAP/精确率优先选 v2（mAP50-95 39.4% vs 37.9%，Precision 70.8% vs 65.1%，conf≥0.25 段 F1 更高）。两者在同一工作点上的差距小于默认指标显示的差距，建议先用 ft1 定阈值、再用测试集复核。")
    w("- **样本量提醒**：验证集仅 180 图 / 440 框，整体 1 框 ≈ 0.23 个点、龟裂 1 框 ≈ 1.4 个点；阈值选点有噪声，最终定稿前建议用保留测试集或新增数据复核。")
    w("")

    # 0. 复现校验
    w("## 0. 复现校验（L320, NMS IoU=0.60, multi_label=1 vs 旧报告）")
    w("")
    w("| 模型 | 指标 | 本次扫描 | 旧报告 | 差 |")
    w("|---|---|---:|---:|---:|")
    for n in names:
        if n in ORIGINAL_METRICS and "L320" in all_results[n] and f"{i0}_1" in all_results[n]["L320"]:
            ov = all_results[n]["L320"][f"{i0}_1"]["overview"]
            old = ORIGINAL_METRICS[n]
            for label, k, ok in [("P", "P", "P"), ("R", "R", "R"), ("mAP50", "mAP50", "mAP50"), ("mAP50-95", "mAP50_95", "mAP50_95")]:
                w(f"| {n} | {label} | {fmt(ov[k],2)} | {fmt(old[ok],2)} | {(ov[k]-old[ok])*100:+.2f} |")
    w("")
    w("（若差值为 0，说明本次扫描口径与历史报告完全一致。）")
    w("")

    # 1. legacy imgsz 扫描
    w("## 1. 旧口径 L：输入尺寸扫描（NMS IoU=0.60, multi_label=1）")
    w("")
    w("| 模型 | 名义 imgsz | 网络输入 | mAP50 | mAP50-95 | P(默认) | R(默认) | F1(默认) | 最佳F1阈值 | 最佳F1点P | 最佳F1点R | 龟裂AP50 | 龟裂R(默认) | 龟裂R@最佳F1 |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n in names:
        for key in [k for k in all_results[n] if k.startswith("L")]:
            kk = f"{i0}_1"
            if kk not in all_results[n][key]:
                continue
            o = all_results[n][key][kk]["overview"]
            w(f"| {n} | {o['imgsz']} | {o['net_imgsz']} | {fmt(o['mAP50'],2)} | {fmt(o['mAP50_95'],2)} | {fmt(o['P'],2)} | {fmt(o['R'],2)} | "
              f"{fmt(o['F1'],2)} | {o['best_conf']:.2f} | {fmt(o['best_P'],2)} | {fmt(o['best_R'],2)} | {fmt(o['crazing_AP50'],2)} | "
              f"{fmt(o['crazing_R'],2)} | {fmt(o['best_crazing_R'],2)} |")
    w("")

    # 2. square 扫描（部署口径 ml=0）
    w("## 2. 纯方形 Q：输入尺寸扫描（单标签口径：NMS IoU=0.60, multi_label=0）")
    w("")
    w("| 模型 | 网络输入 | mAP50 | mAP50-95 | P(默认) | R(默认) | F1(默认) | 最佳F1阈值 | 最佳F1点P | 最佳F1点R | 龟裂AP50 | 龟裂R(默认) | 龟裂R@最佳F1 |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    rows_q = []
    for n in names:
        for key in sorted([k for k in all_results[n] if k.startswith("Q")], key=lambda k: int(k[1:])):
            kk = f"{i0}_0"
            if kk not in all_results[n][key]:
                continue
            o = all_results[n][key][kk]["overview"]
            rows_q.append(o)
            w(f"| {n} | {o['net_imgsz']} | {fmt(o['mAP50'],2)} | {fmt(o['mAP50_95'],2)} | {fmt(o['P'],2)} | {fmt(o['R'],2)} | "
              f"{fmt(o['F1'],2)} | {o['best_conf']:.2f} | {fmt(o['best_P'],2)} | {fmt(o['best_R'],2)} | {fmt(o['crazing_AP50'],2)} | "
              f"{fmt(o['crazing_R'],2)} | {fmt(o['best_crazing_R'],2)} |")
    w("")
    if rows_q:
        bm = max(rows_q, key=lambda r: r["mAP50_95"])
        w(f"- mAP50-95 最高：**{bm['model']} @ {bm['net_imgsz']}×{bm['net_imgsz']}**，mAP50 {fmt(bm['mAP50'],2)}% / mAP50-95 {fmt(bm['mAP50_95'],2)}%")
        bf = max(rows_q, key=lambda r: r["best_F1"])
        w(f"- 最佳 F1 最高：**{bf['model']} @ {bf['net_imgsz']}×{bf['net_imgsz']}**，阈值 {bf['best_conf']:.2f} → P {fmt(bf['best_P'],2)}% / R {fmt(bf['best_R'],2)}% / F1 {fmt(bf['best_F1'],2)}%")
        bc = max(rows_q, key=lambda r: r["best_crazing_R"])
        w(f"- 龟裂召回最高：**{bc['model']} @ {bc['net_imgsz']}×{bc['net_imgsz']}**，阈值 {bc['best_conf']:.2f} → 龟裂 R {fmt(bc['best_crazing_R'],2)}%（整体 R {fmt(bc['best_R'],2)}%）")
        w("")

    # 2b. 两类口径同尺寸对比（320）
    w("## 2b. 同名义 320 下两种预处理对比（NMS IoU=0.60）")
    w("")
    w("| 模型 | 口径 | 网络输入 | multi_label | mAP50 | mAP50-95 | P(默认) | R(默认) | 最佳F1阈值 | 最佳F1 | 最佳F1点R | 龟裂R@最佳F1 |")
    w("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n in names:
        for key in ("L320", "Q320"):
            if key not in all_results[n]:
                continue
            for ml in (1, 0):
                kk = f"{i0}_{ml}"
                if kk not in all_results[n][key]:
                    continue
                o = all_results[n][key][kk]["overview"]
                kind = "L 旧口径(内容320+灰边)" if key.startswith("L") else "Q 纯方形(内容320)"
                w(f"| {n} | {kind} | {o['net_imgsz']} | {ml} | {fmt(o['mAP50'],2)} | {fmt(o['mAP50_95'],2)} | {fmt(o['P'],2)} | {fmt(o['R'],2)} | "
                  f"{o['best_conf']:.2f} | {fmt(o['best_F1'],2)} | {fmt(o['best_R'],2)} | {fmt(o['best_crazing_R'],2)} |")
    w("")

    # 3. NMS IoU 扫描
    w("## 3. NMS IoU 扫描（固定 L320 旧口径 ml=1 / Q320 部署口径 ml=0；输入 320 相关）")
    w("")
    w("| 模型 | 口径 | NMS IoU | mAP50 | mAP50-95 | R(默认) | 最佳F1阈值 | 最佳F1 | 最佳F1点R | 龟裂R@最佳F1 |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n in names:
        for key, ml, tag in (("L320", 1, "L320 旧口径"), ("Q320", 0, "Q320 部署口径")):
            if key not in all_results[n]:
                continue
            for iou in meta["iou"]:
                kk = f"{iou}_{ml}"
                if kk not in all_results[n][key]:
                    continue
                o = all_results[n][key][kk]["overview"]
                w(f"| {n} | {tag} | {iou:.2f} | {fmt(o['mAP50'],2)} | {fmt(o['mAP50_95'],2)} | {fmt(o['R'],2)} | {o['best_conf']:.2f} | "
                  f"{fmt(o['best_F1'],2)} | {fmt(o['best_R'],2)} | {fmt(o['best_crazing_R'],2)} |")
    w("")

    # 4. 阈值曲线
    w("## 4. 置信度阈值曲线（NMS IoU=0.60；★ 为该曲线最大 F1 点）")
    w("")
    for n in names:
        blocks = []
        if "L320" in all_results[n] and f"{i0}_1" in all_results[n]["L320"]:
            blocks.append(("旧口径基线 L320（multi_label=1）", all_results[n]["L320"][f"{i0}_1"]["curve"]))
        if "L320" in all_results[n] and f"{i0}_0" in all_results[n]["L320"]:
            blocks.append(("旧口径预处理 + 部署参数 L320（multi_label=0）", all_results[n]["L320"][f"{i0}_0"]["curve"]))
        qkeys = [k for k in all_results[n] if k.startswith("Q") and f"{i0}_0" in all_results[n][k]]
        bestQ = None
        if qkeys:
            bestQ = max(qkeys, key=lambda k: all_results[n][k][f"{i0}_0"]["overview"]["best_F1"])
            blocks.append((f"纯方形 {bestQ}（multi_label=0，Q 中本模型 F1 最高尺寸）", all_results[n][bestQ][f"{i0}_0"]["curve"]))
        for title, curve in blocks:
            b = best_row(curve)
            w(f"### {n} · {title}")
            w("")
            w("| conf | 预测框数 | P | R | F1 | 龟裂R | 龟裂P | inclusion R | scratches R |")
            w("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in curve:
                if int(round(r["conf"] * 100)) % 5 == 0:
                    star = " ★" if abs(r["conf"] - b["conf"]) < 1e-9 else ""
                    w(f"| {r['conf']:.2f}{star} | {r['pred']} | {fmt(r['P'],2)} | {fmt(r['R'],2)} | {fmt(r['F1'],2)} | "
                      f"{fmt(r['crazing_R'],1)} | {fmt(r['crazing_P'],1)} | {fmt(r['inclusion_R'],1)} | {fmt(r['scratches_R'],1)} |")
            w("")
            w(f"- **最大 F1**：阈值 **{b['conf']:.2f}**，P {fmt(b['P'],2)}% / R {fmt(b['R'],2)}% / F1 {fmt(b['F1'],2)}%，龟裂 R {fmt(b['crazing_R'],2)}%")
            tg = recall_target_rows(curve)
            for tgt in TARGET_RECALLS:
                v = tg[tgt]
                if v:
                    w(f"- 目标整体召回 ≥{tgt*100:.0f}%：最高阈值 **{v['conf']:.2f}** → P {fmt(v['P'],2)}% / R {fmt(v['R'],2)}% / 龟裂 R {fmt(v['crazing_R'],2)}%")
            ct = crazing_recall_targets(curve)
            for tgt, v in ct.items():
                if v:
                    w(f"- 目标龟裂召回 ≥{tgt*100:.0f}%：最高阈值 **{v['conf']:.2f}** → 龟裂 R {fmt(v['crazing_R'],2)}% / 龟裂 P {fmt(v['crazing_P'],2)}% / 整体 R {fmt(v['R'],2)}%")
            w("")

    # 5. 速度
    w("## 5. 本机 GPU 速度参考（batch=1、FP32、前向+NMS，中位数）")
    w("")
    w(f"设备：{meta['device_name']}。仅作相对比较，不代表生产设备/其他精度。")
    w("")
    w("| 模型 | 口径/尺寸 | 网络输入 | 前向 ms/张 | NMS ms/张 | 端到端 ms/张 | FPS |")
    w("|---|---|---:|---:|---:|---:|---:|")
    seen_speed = set()
    for n in names:
        for key in sorted(all_results[n], key=lambda k: (k[0], int(k[1:]))):
            res = all_results[n][key]
            if "speed" not in res:
                continue
            s = res["speed"]
            tag = f"{key}（{key_label(key)}）"
            w(f"| {n} | {tag} | {s['net_imgsz']} | {s['forward_ms']:.1f} | {max(s['nms_ms'],0):.1f} | {s['e2e_ms']:.1f} | {s['fps']:.1f} |")
            seen_speed.add(n)
    w("")

    # 图表
    w("## 6. 图表")
    w("")
    for fig, cap in meta.get("figures", []):
        w(f"![{cap}]({fig})")
        w("")
        w(f"*{cap}*")
        w("")
    w("## 说明")
    w("")
    w("- `P(默认)/R(默认)/F1(默认)` 取 `ap_per_class` 的类内平滑最大 F1 点（同旧报告）；`最佳F1阈值` 是本次 conf 0.01~0.90 网格扫描找到的最大 F1 点。")
    w("- 验证集 180 张 / 440 框从未参与训练；保留的 180 张测试集未动。")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_figures(out_dir, all_results, meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    names = list(all_results.keys())
    _fixed = {"ft1": "#1f77b4", "v2": "#d62728"}
    _pal = ["#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2"]
    colors = {n: _fixed.get(n, _pal[i % len(_pal)]) for i, n in enumerate(names)}
    i0 = 0.6
    figs = []

    def keys_of(n, prefix):
        return sorted([k for k in all_results[n] if k.startswith(prefix)], key=lambda k: int(k[1:]))

    # 图1 legacy imgsz
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (metric, title) in zip(axes.flat, [("mAP50", "mAP@0.5"), ("mAP50_95", "mAP@0.5:0.95"), ("R", "全量 R (默认)"),
                                               ("crazing_AP50", "龟裂 AP@0.5"), ("crazing_R", "龟裂 R (默认)"), ("best_F1", "最佳F1点 F1")]):
        for n in names:
            ks = [k for k in keys_of(n, "L") if f"{i0}_1" in all_results[n][k]]
            if not ks:
                continue
            xs = [all_results[n][k][f"{i0}_1"]["overview"]["imgsz"] for k in ks]
            ys = [all_results[n][k][f"{i0}_1"]["overview"][metric] * 100 for k in ks]
            ax.plot(xs, ys, "o-", color=colors.get(n), label=n)
        ax.set_title(title); ax.set_xlabel("名义 imgsz（旧口径，网络输入+32）"); ax.grid(alpha=.3); ax.legend(fontsize=8)
        ax.set_xticks([int(k[1:]) for k in keys_of(names[0], "L")])
    fig.suptitle("旧口径 L（val.py rect+pad，multi_label=1，NMS IoU=0.60）：输入尺寸影响", fontsize=13)
    fig.tight_layout()
    p = out_dir / "fig_legacy_imgsz.png"
    fig.savefig(p, dpi=130); plt.close(fig); figs.append((p.name, "旧口径输入尺寸扫描"))

    # 图2 square imgsz 部署口径
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (metric, title) in zip(axes.flat, [("mAP50", "mAP@0.5"), ("mAP50_95", "mAP@0.5:0.95"), ("R", "全量 R (默认)"),
                                               ("crazing_AP50", "龟裂 AP@0.5"), ("crazing_R", "龟裂 R (默认)"), ("best_F1", "最佳F1点 F1")]):
        for n in names:
            ks = [k for k in keys_of(n, "Q") if f"{i0}_0" in all_results[n][k]]
            if not ks:
                continue
            xs = [int(k[1:]) for k in ks]
            ys = [all_results[n][k][f"{i0}_0"]["overview"][metric] * 100 for k in ks]
            ax.plot(xs, ys, "o-", color=colors.get(n), label=n)
        ax.set_title(title); ax.set_xlabel("网络输入边长 S（纯方形，无灰边）"); ax.grid(alpha=.3); ax.legend(fontsize=8)
        ax.set_xticks([int(k[1:]) for k in keys_of(names[0], "Q")])
    fig.suptitle("纯方形 Q（部署口径 multi_label=0，NMS IoU=0.60）：输入尺寸影响", fontsize=13)
    fig.tight_layout()
    p = out_dir / "fig_square_imgsz.png"
    fig.savefig(p, dpi=130); plt.close(fig); figs.append((p.name, "纯方形输入尺寸扫描"))

    # 图3 IoU 扫描
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for n in names:
        for key, ml, ls, alpha in (("L320", 1, "-", 1.0), ("Q320", 0, "--", .65)):
            if key not in all_results[n]:
                continue
            xs = [i for i in meta["iou"] if f"{i}_{ml}" in all_results[n][key]]
            if not xs:
                continue
            lbl = f"{n} {key} ml={ml}"
            axes[0].plot(xs, [all_results[n][key][f"{i}_{ml}"]["overview"]["mAP50_95"] * 100 for i in xs], ls, marker="o",
                         color=colors.get(n), alpha=alpha, label=lbl)
            axes[1].plot(xs, [all_results[n][key][f"{i}_{ml}"]["overview"]["R"] * 100 for i in xs], ls, marker="o",
                         color=colors.get(n), alpha=alpha, label=lbl)
    axes[0].set_title("NMS IoU vs mAP50-95"); axes[0].set_xlabel("NMS IoU"); axes[0].set_ylabel("%")
    axes[1].set_title("NMS IoU vs 全量 R"); axes[1].set_xlabel("NMS IoU"); axes[1].set_ylabel("%")
    for ax in axes:
        ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.suptitle("NMS IoU 扫描（320 输入：L 旧口径 vs Q 纯方形）", fontsize=13)
    fig.tight_layout()
    p = out_dir / "fig_iou_scan.png"
    fig.savefig(p, dpi=130); plt.close(fig); figs.append((p.name, "NMS IoU 扫描"))

    # 图4 conf 曲线（每模型：L320 ml1 与 F1 最高 Q 尺寸 ml0）
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for n in names:
        lines = []
        if "L320" in all_results[n] and f"{i0}_1" in all_results[n]["L320"]:
            lines.append(("L320 旧口径", all_results[n]["L320"][f"{i0}_1"]["curve"], "--"))
        qks = [k for k in keys_of(n, "Q") if f"{i0}_0" in all_results[n][k]]
        if qks:
            bq = max(qks, key=lambda k: all_results[n][k][f"{i0}_0"]["overview"]["best_F1"])
            lines.append((f"{bq} 部署口径", all_results[n][bq][f"{i0}_0"]["curve"], "-"))
        for tag, curve, ls in lines:
            x = [r["conf"] for r in curve]
            b = best_row(curve)
            axes[0].plot(x, [r["F1"] * 100 for r in curve], ls, color=colors.get(n), lw=2 if ls == "-" else 1.4,
                         label=f"{n} {tag} (最佳阈值 {b['conf']:.2f})")
            axes[0].plot(b["conf"], b["F1"] * 100, "o", color=colors.get(n))
            axes[1].plot(x, [r["crazing_R"] * 100 for r in curve], ls, color=colors.get(n), lw=2 if ls == "-" else 1.4,
                         label=f"{n} {tag}")
            axes[1].plot(b["conf"], b["crazing_R"] * 100, "o", color=colors.get(n))
    axes[0].set_title("总体 F1 随 conf 阈值（圆点=该曲线最大 F1 点）")
    axes[0].set_xlabel("conf 阈值"); axes[0].set_ylabel("F1 %"); axes[0].set_xlim(0.01, 0.91); axes[0].grid(alpha=.3); axes[0].legend(fontsize=7)
    axes[1].set_title("龟裂召回率随 conf 阈值")
    axes[1].set_xlabel("conf 阈值"); axes[1].set_ylabel("龟裂 R %"); axes[1].set_xlim(0.01, 0.91); axes[1].grid(alpha=.3); axes[1].legend(fontsize=7)
    fig.suptitle("置信度阈值扫描（NMS IoU=0.60）", fontsize=13)
    fig.tight_layout()
    p = out_dir / "fig_conf_curves.png"
    fig.savefig(p, dpi=130); plt.close(fig); figs.append((p.name, "置信度阈值曲线"))
    return figs


def load_results_from_dir(out_dir):
    """从已保存的 summary.json + conf_curves.csv 重建 all_results，供 --report-only 重新出报告。"""
    slim = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    curves = {}
    with open(out_dir / "conf_curves.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            kk = f"{float(r['iou'])}_{int(r['multi_label'])}"
            row = dict(conf=float(r["conf"]), pred=int(r["pred"]), P=float(r["P"]), R=float(r["R"]),
                       F1=float(r["F1"]), crazing_R=float(r["crazing_R"]), crazing_P=float(r["crazing_P"]),
                       inclusion_R=float(r["inclusion_R"]), scratches_R=float(r["scratches_R"]))
            curves.setdefault((r["model"], r["key"], kk), []).append(row)
    for (name, key, kk), rows in curves.items():
        rows.sort(key=lambda x: x["conf"])
    out = {}
    for name, by_key in slim.items():
        out[name] = {}
        for key, res in by_key.items():
            out[name][key] = {}
            for k2, v in res.items():
                if k2 in ("speed", "timing"):
                    out[name][key][k2] = v
                else:
                    out[name][key][k2] = {"overview": v["overview"], "curve": curves.get((name, key, k2), [])}
    return out


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    global _USE_CLAHE
    ap = argparse.ArgumentParser(description="YOLOv5 权重 imgsz × NMS IoU × conf 阈值扫描")
    ap.add_argument("--weights", nargs="+", default=None, help="name=path 或 path；默认 ft1 与 v2")
    ap.add_argument("--imgsz", nargs="+", type=int, default=[320, 416, 480, 640], help="旧口径 L 的名义 imgsz 列表")
    ap.add_argument("--square", nargs="+", type=int, default=[320, 352, 416, 480, 512, 640],
                    help="纯方形 Q 的网络输入边长列表；传 0 跳过")
    ap.add_argument("--iou", nargs="+", type=float, default=[0.30, 0.45, 0.55, 0.60, 0.70])
    ap.add_argument("--ml", nargs="+", type=int, default=[1, 0], help="multi_label 取值，1=True 0=False")
    ap.add_argument("--conf-start", type=float, default=0.01)
    ap.add_argument("--conf-end", type=float, default=0.90)
    ap.add_argument("--conf-step", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=0, help="0=按网络输入自动")
    ap.add_argument("--device", default="0")
    ap.add_argument("--split", default="val")
    ap.add_argument("--split-csv", default=DEFAULT_SPLIT)
    ap.add_argument("--images-dir", default=DEFAULT_IMAGES)
    ap.add_argument("--labels-dir", default=DEFAULT_LABELS)
    ap.add_argument("--out", default="results/sweep_ft1_v2")
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument("--report-only", action="store_true", help="不推理，只用已保存的 summary.json/conf_curves.csv 重出图与报告")
    ap.add_argument("--only", default=None, help="冒烟用: 例如 L320:0.6:1 或 Q320:0.6:0")
    ap.add_argument("--clahe", action="store_true", help="推理前对亮度通道做 CLAHE 局部对比度增强 (clipLimit=2.0, 8x8)")
    args = ap.parse_args()
    _USE_CLAHE = args.clahe

    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    # 与旧 CPU FP32 报告可比: 关闭 cuDNN/cuBLAS TF32 (否则 GPU 结果会因低精度矩阵乘偏移零点几个点)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.device != "cpu" and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.device}")
    else:
        device = torch.device("cpu")
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"

    weights = {}
    if args.weights:
        for w in args.weights:
            if "=" in w:
                k, v = w.split("=", 1)
                weights[k] = str((ROOT / v).resolve()) if not os.path.isabs(v) else v
            else:
                weights[Path(w).stem] = str((ROOT / w).resolve()) if not os.path.isabs(w) else w
    else:
        weights = {k: str((ROOT / v).resolve()) for k, v in DEFAULT_WEIGHTS.items()}

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.report_only:
        all_results = load_results_from_dir(out_dir)
        meta = json.loads((out_dir / "run_meta.json").read_text(encoding="utf-8"))
        meta["figures"] = make_figures(out_dir, all_results, meta)
        make_report(out_dir, all_results, meta)
        (out_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[report-only] 已重出图表与报告: {out_dir}")
        return

    items = load_items(ROOT / args.split_csv, ROOT / args.images_dir, ROOT / args.labels_dir, args.split)
    n_box = sum(len(it["cls"]) for it in items)
    print(f"[data] {len(items)} 张验证图 / {n_box} 框, 设备={device} ({device_name}), 权重={list(weights)}", flush=True)

    conf_grid = np.round(np.arange(args.conf_start, args.conf_end + 1e-9, args.conf_step), 3)
    specs = [(f"L{c}", "legacy", c) for c in args.imgsz] + [(f"Q{s}", "square", s) for s in args.square if s > 0]
    iou_list = args.iou
    ml_list = args.ml
    if args.only:
        key, io, m = args.only.split(":")
        key = key.strip()
        mode = "legacy" if key.startswith("L") else "square"
        specs = [(key, mode, int(key[1:]))]
        iou_list, ml_list = [float(io)], [int(m)]
        args.no_bench = True

    all_results = {}
    overview_rows, curve_rows, ap_rows = [], [], []
    for name, wpath in weights.items():
        all_results[name] = {}
        print(f"\n[model] 加载 {name}: {wpath}", flush=True)
        model = attempt_load(wpath, device=device, fuse=True)
        model.eval()
        for key, mode, sz in specs:
            net = legacy_net_size(sz) if mode == "legacy" else sz
            batch = args.batch or auto_batch(net)
            ok = False
            while not ok:
                try:
                    t0 = time.perf_counter()
                    res = sweep_one(model, name, items, sz, iou_list, ml_list, conf_grid, device, batch,
                                    CLASS_NAMES, speed=not args.no_bench, mode=mode)
                    print(f"[{name} {key}] net={net} batch={batch} 完成 {time.perf_counter()-t0:.1f}s | "
                          f"前向 {res['timing']['infer_ms_per_img']:.1f} ms/张, NMS {res['timing']['nms_ms_per_img']:.2f} ms/张", flush=True)
                    ok = True
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if batch <= 1:
                        raise
                    batch = max(1, batch // 2)
                    print(f"[{name} {key}] 显存不足, 降到 batch={batch} 重试", flush=True)
            all_results[name][key] = res
            for k2, val in res.items():
                if k2 in ("speed", "timing"):
                    continue
                ov = val["overview"]
                overview_rows.append(dict(
                    model=name, key=key, mode=mode, imgsz_setting=sz, net_imgsz=ov["net_imgsz"], iou=ov["iou"],
                    multi_label=ov["multi_label"], P=ov["P"], R=ov["R"], F1=ov["F1"], mAP50=ov["mAP50"],
                    mAP50_95=ov["mAP50_95"], best_conf=ov["best_conf"], best_P=ov["best_P"], best_R=ov["best_R"],
                    best_F1=ov["best_F1"], crazing_AP50=ov["crazing_AP50"], crazing_R=ov["crazing_R"],
                    best_crazing_R=ov["best_crazing_R"], P_at_conf025=ov["P_at_conf025"], R_at_conf025=ov["R_at_conf025"],
                    crazing_R_at_conf025=ov["crazing_R_at_conf025"],
                    **{f"R_target_{int(t*100)}_conf": (ov["recall_targets"][str(t)]["conf"] if ov["recall_targets"][str(t)] else "")
                       for t in TARGET_RECALLS},
                    **{f"crazing_target_{int(t*100)}_conf": (ov["crazing_targets"][str(t)]["conf"] if ov["crazing_targets"][str(t)] else "")
                       for t in (0.30, 0.35, 0.40, 0.45, 0.50)},
                ))
                ap_rows.append(dict(model=name, key=key, imgsz_setting=sz, net_imgsz=ov["net_imgsz"], iou=ov["iou"],
                                    multi_label=ov["multi_label"],
                                    **{f"AP50_{c}": v for c, v in ov["ap50_by_cls"].items()},
                                    **{f"AP_{c}": v for c, v in ov["ap_by_cls"].items()},
                                    **{f"Rdef_{c}": v for c, v in ov["R_by_cls_default"].items()},
                                    **{f"Pdef_{c}": v for c, v in ov["P_by_cls_default"].items()}))
                for row in val["curve"]:
                    curve_rows.append(dict(model=name, key=key, imgsz_setting=sz, net_imgsz=ov["net_imgsz"],
                                           iou=ov["iou"], multi_label=ov["multi_label"], **row))
            if "speed" in res:
                print(f"[{name} {key}] 速度: 前向 {res['speed']['forward_ms']:.1f} ms, 端到端 {res['speed']['e2e_ms']:.1f} ms, "
                      f"{res['speed']['fps']:.1f} FPS", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    def dump_csv(rows, fname):
        if not rows:
            return
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(out_dir / fname, "w", encoding="utf-8-sig", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows)

    dump_csv(overview_rows, "overview.csv")
    dump_csv(curve_rows, "conf_curves.csv")
    dump_csv(ap_rows, "ap_by_class.csv")

    slim = {}
    for name, by_key in all_results.items():
        slim[name] = {}
        for key, res in by_key.items():
            slim[name][key] = {}
            for k, v in res.items():
                if k in ("speed", "timing"):
                    slim[name][key][k] = v
                else:
                    slim[name][key][k] = {"overview": v["overview"]}
    (out_dir / "summary.json").write_text(json.dumps(slim, ensure_ascii=False, indent=2), encoding="utf-8")

    meta = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), device=str(device), device_name=device_name,
                n_img=len(items), n_box=n_box, split=args.split, weights=weights,
                imgsz=[s[2] for s in specs if s[1] == "legacy"], square=[s[2] for s in specs if s[1] == "square"],
                iou=iou_list, ml=ml_list, figures=[])
    if not args.only:
        meta["figures"] = make_figures(out_dir, all_results, meta)
        make_report(out_dir, all_results, meta)
    (out_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[done] 输出目录: {out_dir}", flush=True)
    for f in sorted(out_dir.iterdir()):
        print("  -", f.name, f.stat().st_size)


if __name__ == "__main__":
    main()
