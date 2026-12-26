"""
CR7-DET 跨数据集泛化测试（在 PyCharm 里直接 Run 或终端执行）

用 NEU-DET 上训练好的权重（e40 / ft1 / v2）去跑另一套冷轧钢板缺陷数据集 CR7-DET（400x400，7 类），
衡量"换产线、换成像条件、换类别体系"后模型还能发现多少缺陷。

为什么主指标是"类别无关（class-agnostic）"：
  CR7-DET 的 7 类（inclusion / dents / oil_spots / pits / punching / linear / macular）与 NEU-DET 的 6 类
  （crazing / inclusion / patches / pitted_surface / rolled-in_scale / scratches）不是同一套标注体系，
  类别编号不能直接对齐。因此主指标把"任意 CR7 缺陷框"与"任意模型预测框"都视为同一类"缺陷"，
  只要求 IoU>=0.5，不算类别对错。它回答：模型在域外还能不能把缺陷框找出来。

  在此之上再给两类细粒度信息（都只是参考）：
   - 语义映射（SEMANTIC_MAP）：inclusion→inclusion、pits→pitted_surface、linear→scratches、
     macular→patches 四对近似语义对应，统计"预测成对应类"的比例；dents / oil_spots / punching 无对应。
   - 交叉矩阵：每个 CR7 真实类别的框，被模型预测成了 NEU 的哪一类（含漏检），行归一化。

预处理与验证口径和之前所有报告一致：
  legacy：长边缩到 imgsz(默认 320)，再四周补灰边到 352x352 输入（复刻 yolov5/val.py 的验证预处理）
  square：直接 letterbox 铺满 imgsz x imgsz
  NMS conf_thres=0.001 用于 AP 计算，NMS iou=0.60，单标签 multi_label=0，max_det=300。

用法（在 D:/Aicbl/CV_Project 目录下，PyCharm 解释器选 D:/Aicbl/envs/CV_Project/python.exe）：
  # 完整测试：默认跑 e40 / ft1 / v2，imgsz=320，GPU 上约 5~10 分钟
  python project_scripts/cr7_generalize.py

  # 先快速冒烟（每类前 10 张，约 70 张）
  python project_scripts/cr7_generalize.py --limit 70 --out results/cr7_smoke

  # 只跑两个微调模型并扫描多个输入尺寸
  python project_scripts/cr7_generalize.py \
      --weights ft1=cloud_results/YOLOv5x_811/x320_ft_crazing_results/runs/x320_ft_crazing/weights/best.pt \
                v2=cloud_results/YOLOv5x_811/x320_ft_crazing_v2_results/runs/x320_ft_crazing_v2/weights/best.pt \
      --imgsz 320 416 512 640

输出（默认 results/cr7_generalize/）：
  report.md              中文报告（主表、逐类命中、交叉矩阵、尺寸分组、自动结论）
  summary.json           全部指标数值
  curves.csv             每个模型的类别无关 conf 阈值曲线（P/R/F1）
  per_class.csv          CR7 各缺陷类命中率
  confusion_{model}.csv  交叉矩阵（行=CR7 类，列=NEU 预测类 + 漏检）
  vis/{model}/           抽样可视化（绿框=CR7 标注，红框=模型预测 conf>=0.10）
  preds/{model}/         仅 --save-pred 时输出逐图预测（原图像素坐标）
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "yolov5"))

# torch>=2.6 默认 weights_only=True，YOLOv5 旧 checkpoint 需要关掉
_orig_torch_load = torch.load


def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)


torch.load = _patched_torch_load

from models.experimental import attempt_load  # noqa: E402
from utils.augmentations import letterbox  # noqa: E402
from utils.general import non_max_suppression  # noqa: E402
from utils.metrics import ap_per_class, box_iou  # noqa: E402

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
NEU_NAMES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
CR7_NAMES = ["inclusion", "dents", "oil_spots", "pits", "punching", "linear", "macular"]

# CR7 标注类别 -> NEU 类别（近似语义映射，仅作参考；未列出的类 = 无对应）
SEMANTIC_MAP = {
    0: 1,  # inclusion 夹杂物 -> inclusion
    3: 3,  # pits 凹坑/点蚀 -> pitted_surface 麻点
    5: 5,  # linear 线状划伤 -> scratches 划痕
    6: 2,  # macular 黄白色斑 -> patches 斑块
}

DEFAULT_WEIGHTS = {
    "e40": "cloud_results/YOLOv5x_811/x320_cpu_e40_results/runs/x320_cpu_e40/weights/best.pt",
    "ft1": "cloud_results/YOLOv5x_811/x320_ft_crazing_results/runs/x320_ft_crazing/weights/best.pt",
    "v2": "cloud_results/YOLOv5x_811/x320_ft_crazing_v2_results/runs/x320_ft_crazing_v2/weights/best.pt",
}
# NEU-DET 独立验证集（180 张 / 440 框，六类）数字，只用于对照，口径见 cloud_results/.../验证记录.md
NEU_VAL = {
    "e40": dict(P=0.6714, R=0.6563, mAP50=0.7095, mAP50_95=0.3909),
    "ft1": dict(P=0.6506, R=0.7089, mAP50=0.7243, mAP50_95=0.3818),
    "v2": dict(P=0.7083, R=0.6672, mAP50=0.7295, mAP50_95=0.3962),
}

CONF_GRID = [round(0.01 * i, 2) for i in range(1, 96)]  # 0.01..0.95, 用于 P/R/F1 曲线
WORK_THRESHOLDS = (0.25, 0.10)  # 逐类命中 / 交叉矩阵的两个阈值；第一个为主阈值
SIZE_BINS = [16, 32, 64]  # GT 短边(原图像素)分箱边界: <16 / 16-32 / 32-64 / >=64
SIZE_BIN_LABELS = ["<16px", "16-32px", "32-64px", ">=64px"]


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_image(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def load_cr7(data_dir: Path, dedup=True, limit=0, seed=42):
    """读取 CR7-DET；返回 (items, info)。items 中 cls/xywhn 来自 label/*.txt（归一化坐标）。"""
    img_dir, lbl_dir = data_dir / "image", data_dir / "label"
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        raise SystemExit(f"找不到 CR7-DET 的 image/label 目录: {data_dir}")
    all_stems = sorted(p.stem for p in img_dir.glob("*.jpg"))
    if not all_stems:
        raise SystemExit(f"{img_dir} 下没有 jpg 图片")

    def read_lbl(s):
        lp = lbl_dir / f"{s}.txt"
        arr = np.loadtxt(lp, ndmin=2) if lp.exists() and lp.stat().st_size > 0 else np.zeros((0, 5))
        arr = np.asarray(arr, dtype=np.float32).reshape(-1, 5)
        return arr

    n_all = len(all_stems)
    n_all_box = sum(len(read_lbl(s)) for s in all_stems)

    dups = []
    stems = all_stems
    if dedup:
        seen, keep = {}, []
        for s in stems:
            h = sha256_file(img_dir / f"{s}.jpg")
            if h in seen:
                dups.append((s, seen[h]))
            else:
                seen[h] = s
                keep.append(s)
        stems = keep

    items = []
    for s in stems:
        arr = read_lbl(s)
        if arr.size:
            cls = arr[:, 0].astype(np.int64)
            xywhn = arr[:, 1:5].copy()
            cls = np.clip(cls, 0, len(CR7_NAMES) - 1)
        else:
            cls = np.zeros((0,), np.int64)
            xywhn = np.zeros((0, 4), np.float32)
        items.append(dict(stem=s, img_path=str(img_dir / f"{s}.jpg"), cls=cls, xywhn=xywhn))

    sampled = False
    if limit and limit < len(items):
        # 按首框类别分层抽样，便于冒烟时覆盖 7 个类
        by = defaultdict(list)
        for it in items:
            c = int(it["cls"][0]) if len(it["cls"]) else 0
            by[c].append(it)
        k = max(1, limit // len(CR7_NAMES))
        sel = []
        for c in range(len(CR7_NAMES)):
            sel.extend(by[c][:k])
        items = sel
        sampled = True

    info = dict(n_all=n_all, n_all_box=n_all_box, n_dup=len(dups), dup_examples=dups[:5],
                n_img=len(items), n_gt=int(sum(len(it["cls"]) for it in items)), sampled=sampled)
    return items, info


def pick_vis_stems(items, per_class=2):
    """每个 CR7 类按顺序等距挑 per_class 张图。"""
    if per_class <= 0:
        return set()
    by = defaultdict(list)
    for it in items:
        c = int(it["cls"][0]) if len(it["cls"]) else 0
        by[c].append(it["stem"])
    sel = set()
    for c in range(len(CR7_NAMES)):
        lst = sorted(by[c])
        if not lst:
            continue
        for j in range(per_class):
            idx = min(len(lst) - 1, int((j + 0.5) * len(lst) / per_class))
            sel.add(lst[idx])
    return sel


# ---------------------------------------------------------------------------
# 预处理与坐标
# ---------------------------------------------------------------------------
def legacy_net_size(imgsz, stride=32, pad=0.5):
    """val.py rect=True、pad=0.5 时网络实际输入边长（320 -> 352）。"""
    return int(math.ceil(imgsz / stride + pad) * stride)


def prepare_batch(items, imgsz, mode="legacy"):
    """把原图与标签映射到网络输入坐标系，返回 (imgs[B,3,S,S], labels list[m,5], metas list)。"""
    imgs, labels, metas = [], [], []
    for it in items:
        im0 = read_image(it["img_path"])
        if im0 is None:
            raise RuntimeError(f"读图失败: {it['img_path']}")
        oh, ow = im0.shape[:2]
        xy = it["xywhn"]
        if mode == "legacy":
            c = imgsz
            r = c / max(oh, ow)
            if r != 1:
                interp = cv2.INTER_LINEAR if r > 1 else cv2.INTER_AREA
                size = (max(1, int(round(ow * r))), max(1, int(round(oh * r))))
                content = cv2.resize(im0, size, interpolation=interp)
            else:
                content = im0
            s = legacy_net_size(c)
            im, (rw, rh), (dw, dh) = letterbox(content, (s, s), auto=False, scaleup=False)
            if im.shape[0] != s or im.shape[1] != s:  # 理论上不会发生
                im = cv2.resize(im, (s, s), interpolation=cv2.INTER_LINEAR)
            ch, cw = content.shape[:2]
            xc = xy[:, 0] * cw * rw + dw
            yc = xy[:, 1] * ch * rh + dh
            bw = xy[:, 2] * cw * rw
            bh = xy[:, 3] * ch * rh
            net = s
        else:  # square
            im, (rw, rh), (dw, dh) = letterbox(im0, (imgsz, imgsz), auto=False, scaleup=True)
            if im.shape[0] != imgsz or im.shape[1] != imgsz:
                im = cv2.resize(im, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
            xc = xy[:, 0] * ow * rw + dw
            yc = xy[:, 1] * oh * rh + dh
            bw = xy[:, 2] * ow * rw
            bh = xy[:, 3] * oh * rh
            r = 1.0
            net = imgsz
        imgs.append(im[:, :, ::-1].transpose(2, 0, 1))  # BGR -> RGB, HWC -> CHW
        if len(it["cls"]):
            labels.append(np.stack([it["cls"], xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], 1).astype(np.float32))
        else:
            labels.append(np.zeros((0, 5), np.float32))
        # 网络坐标 -> 原图坐标: orig = (net - pad) / (rw * r)
        metas.append(dict(oh=oh, ow=ow, r=float(r), rw=float(rw), rh=float(rh),
                          dw=float(dw), dh=float(dh), net=int(net),
                          scale=float(rw * r)))
    im_t = torch.from_numpy(np.ascontiguousarray(np.stack(imgs))).float() / 255.0
    return im_t, labels, metas


# ---------------------------------------------------------------------------
# 指标工具
# ---------------------------------------------------------------------------
def process_batch(detections, labels, iouv):
    """与 yolov5/val.py 完全一致的一对一 TP 判定。
    detections [N,6] (x1,y1,x2,y2,conf,cls); labels [M,5] (cls,x1,y1,x2,y2); iouv 阈值张量。"""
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


def box_iou_np(a, b):
    """numpy 版 IoU，a [N,4] xyxy, b [M,4] xyxy。"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def greedy_match(iou, conf, t):
    """阈值 t 下按 IoU 从高到低做一对一匹配（IoU>=0.5 且 conf>=t）；返回每个 GT 匹配到的预测下标，-1=未命中。"""
    G, P = iou.shape
    assign = -np.ones(G, np.int64)
    if G == 0 or P == 0:
        return assign
    gi, pi = np.nonzero((iou >= 0.5) & (conf[None, :] >= t))
    if len(gi) == 0:
        return assign
    order = np.argsort(-iou[gi, pi], kind="stable")
    used_g = np.zeros(G, bool)
    used_p = np.zeros(P, bool)
    for o in order:
        g, p = gi[o], pi[o]
        if not used_g[g] and not used_p[p]:
            assign[g] = p
            used_g[g] = True
            used_p[p] = True
    return assign


def build_curve(correct, conf, n_gt, grid):
    """IoU>=0.5 的类别无关 TP，按 conf 网格给出 P/R/F1。"""
    tpc = correct[:, 0] if len(correct) else np.zeros((0,), bool)
    rows = []
    for t in grid:
        m = conf >= t
        npr = int(m.sum())
        tp = int((tpc & m).sum())
        P = tp / npr if npr else 0.0
        R = tp / n_gt if n_gt else 0.0
        F1 = 2 * P * R / (P + R) if (P + R) else 0.0
        rows.append(dict(conf=float(t), n_pred=npr, n_tp=tp, P=float(P), R=float(R), F1=float(F1)))
    return rows


def row_at(curve, t):
    for r in curve:
        if abs(r["conf"] - t) < 1e-6:
            return r
    return None


def auto_batch(net_imgsz):
    if net_imgsz <= 352:
        return 16
    if net_imgsz <= 448:
        return 12
    if net_imgsz <= 512:
        return 8
    return 4


# ---------------------------------------------------------------------------
# 可视化
# ---------------------------------------------------------------------------
def draw_vis(img_path, det_np, gt_np, meta, out_path, conf_show=0.10, up=2):
    im = read_image(img_path)
    oh, ow = im.shape[:2]
    canvas = cv2.resize(im, (ow * up, oh * up), interpolation=cv2.INTER_LINEAR)
    off = np.array([meta["dw"], meta["dh"], meta["dw"], meta["dh"]], np.float32)
    sc = max(meta["scale"], 1e-9)

    def to_px(xyxy):
        return (xyxy - off) / sc

    # GT: 绿框
    for g in gt_np:
        x1, y1, x2, y2 = to_px(g[1:5])
        p1 = (int(x1 * up), int(y1 * up))
        p2 = (int(x2 * up), int(y2 * up))
        c = int(g[0])
        cv2.rectangle(canvas, p1, p2, (80, 200, 80), 1)
        cv2.putText(canvas, f"GT:{CR7_NAMES[c][:6]}", (max(0, p1[0]), max(11, p1[1] - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 200, 80), 1, cv2.LINE_AA)
    # 预测: 红框（只画 conf>=conf_show）
    for p in det_np[det_np[:, 4] >= conf_show]:
        x1, y1, x2, y2 = to_px(p[:4])
        p1 = (int(x1 * up), int(y1 * up))
        p2 = (int(x2 * up), int(y2 * up))
        c = int(p[5])
        cv2.rectangle(canvas, p1, p2, (60, 60, 230), 1)
        cv2.putText(canvas, f"{NEU_NAMES[c][:5]} {p[4]:.2f}", (max(0, p1[0]), min(oh * up - 4, p2[1] + 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 230), 1, cv2.LINE_AA)
    cv2.imencode(".jpg", canvas)[1].tofile(str(out_path))


# ---------------------------------------------------------------------------
# 评估单个 (模型, 尺寸)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def eval_one(model, name, items, imgsz, mode="legacy", ml=0, nms_iou=0.6, conf_thres=0.001,
             device=torch.device("cpu"), batch=16, thresholds=WORK_THRESHOLDS,
             vis_stems=None, vis_dir=None, save_pred_dir=None):
    model.eval()
    iouv = torch.linspace(0.5, 0.95, 10, device=device)
    nc7, nc6 = len(CR7_NAMES), len(NEU_NAMES)
    ag_corr, ag_conf = [], []
    n_gt, n_pred = 0, 0
    gt_cls_all, gt_short_all = [], []
    per_t = {t: dict(n=np.zeros(nc7, np.int64), hit=np.zeros(nc7, np.int64), sem=np.zeros(nc7, np.int64),
                     cm=np.zeros((nc7, nc6 + 1), np.int64),
                     bin_n=np.zeros(len(SIZE_BIN_LABELS), np.int64),
                     bin_hit=np.zeros(len(SIZE_BIN_LABELS), np.int64)) for t in thresholds}
    vis_store = {}
    n_img = len(items)
    net = legacy_net_size(imgsz) if mode == "legacy" else imgsz
    t0 = time.perf_counter()

    for s in range(0, n_img, batch):
        chunk = items[s:s + batch]
        im, labels, metas = prepare_batch(chunk, imgsz, mode)
        im = im.to(device, non_blocking=True)
        out = model(im)
        raw = out[0] if isinstance(out, (tuple, list)) else out
        dets = non_max_suppression(raw, conf_thres, nms_iou, multi_label=(ml == 1), max_det=300)
        for i, it in enumerate(chunk):
            pred_d = dets[i]
            if pred_d is None or len(pred_d) == 0:
                pnp = np.zeros((0, 6), np.float32)
            else:
                pnp = pred_d.detach().float().cpu().numpy()
            npr = len(pnp)
            n_pred += npr
            gt = labels[i]
            ng = len(gt)

            # 类别无关 AP 的 TP 判定（把预测类与 GT 类都压成 0，其余与 val.py 相同）
            if npr and ng:
                det_ag = torch.from_numpy(pnp.copy()).to(device)
                det_ag[:, 5] = 0
                lb_ag = torch.from_numpy(gt.copy()).to(device)
                lb_ag[:, 0] = 0
                corr = process_batch(det_ag, lb_ag, iouv).cpu().numpy()
            else:
                corr = np.zeros((npr, 10), bool)
            ag_corr.append(corr)
            ag_conf.append(pnp[:, 4].astype(np.float32))

            if ng:
                n_gt += ng
                meta = metas[i]
                sc = max(meta["scale"], 1e-9)
                gt_short = np.minimum(gt[:, 3] - gt[:, 1], gt[:, 4] - gt[:, 2]) / sc  # 原图像素
                gt_cls_all.append(gt[:, 0].astype(int))
                gt_short_all.append(gt_short)
                iou = box_iou_np(gt[:, 1:5], pnp[:, :4])
                bins = np.digitize(gt_short, SIZE_BINS)
                for t in thresholds:
                    d = per_t[t]
                    assign = greedy_match(iou, pnp[:, 4], t)
                    for g in range(ng):
                        c = int(gt[g, 0])
                        d["n"][c] += 1
                        d["bin_n"][bins[g]] += 1
                        if assign[g] >= 0:
                            d["hit"][c] += 1
                            d["bin_hit"][bins[g]] += 1
                            pc = int(pnp[assign[g], 5])
                            d["cm"][c, pc] += 1
                            if SEMANTIC_MAP.get(c) == pc:
                                d["sem"][c] += 1
                        else:
                            d["cm"][c, nc6] += 1

            if vis_dir is not None and vis_stems and it["stem"] in vis_stems:
                vis_store[it["stem"]] = dict(pred=pnp.copy(), gt=gt.copy(), meta=metas[i])
            if save_pred_dir is not None and npr:
                meta = metas[i]
                off = np.array([meta["dw"], meta["dh"], meta["dw"], meta["dh"]], np.float32)
                xy = (pnp[:, :4] - off) / max(meta["scale"], 1e-9)
                lines = [f"{int(pnp[j, 5])} {pnp[j, 4]:.5f} {xy[j, 0]:.2f} {xy[j, 1]:.2f} {xy[j, 2]:.2f} {xy[j, 3]:.2f}"
                         for j in range(npr)]
                (save_pred_dir / f"{it['stem']}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

        if (s // batch) % 20 == 0:
            print(f"    [{name} @{imgsz}] {min(s + batch, n_img)}/{n_img} 图, {time.perf_counter() - t0:.0f}s", flush=True)

    elapsed = time.perf_counter() - t0

    # ---------- 类别无关 AP / 曲线 ----------
    correct = np.concatenate(ag_corr, 0).astype(bool) if ag_corr else np.zeros((0, 10), bool)
    conf = np.concatenate(ag_conf, 0) if ag_conf else np.zeros((0,), np.float32)
    if n_gt and len(conf):
        pcls = np.zeros(len(conf), np.float32)
        tcls = np.zeros(n_gt, np.float32)
        _, _, _, _, _, ap, _ = ap_per_class(correct, conf, pcls, tcls, plot=False, names={0: "defect"})
        ap50 = float(ap[0, 0])
        ap5095 = float(ap.mean(1)[0])
    else:
        ap50, ap5095 = 0.0, 0.0
    curve = build_curve(correct, conf, n_gt, CONF_GRID)
    best = max(curve, key=lambda x: (round(x["F1"], 6), x["conf"]))
    at = {f"{t:.2f}": row_at(curve, t) for t in thresholds}

    # ---------- 逐类命中 ----------
    gt_cls_all = np.concatenate(gt_cls_all) if gt_cls_all else np.zeros(0, int)
    gt_short_all = np.concatenate(gt_short_all) if gt_short_all else np.zeros(0, np.float32)
    per_class = []
    for c in range(nc7):
        sel = gt_cls_all == c
        row = dict(cls=CR7_NAMES[c], n_gt=int(per_t[thresholds[0]]["n"][c]),
                   med_short_px=float(np.median(gt_short_all[sel])) if sel.any() else None,
                   semantic_target=NEU_NAMES[SEMANTIC_MAP[c]] if c in SEMANTIC_MAP else None)
        for t in thresholds:
            d = per_t[t]
            n = int(d["n"][c])
            row[f"hit_{t:.2f}"] = float(d["hit"][c] / n) if n else 0.0
            row[f"sem_{t:.2f}"] = float(d["sem"][c] / n) if n else 0.0
        per_class.append(row)

    # ---------- 尺寸分组 / 交叉矩阵 ----------
    size_bins = []
    conf_mat = {}
    for t in thresholds:
        d = per_t[t]
        size_bins.append(dict(conf=float(t),
                              n=[int(x) for x in d["bin_n"]],
                              labels=SIZE_BIN_LABELS,
                              hit=[float(h / n) if n else 0.0 for h, n in zip(d["bin_hit"], d["bin_n"])]))
        cm = d["cm"].astype(float)
        tot = cm.sum(1, keepdims=True)
        tot[tot == 0] = 1
        conf_mat[f"{t:.2f}"] = dict(columns=NEU_NAMES + ["miss"],
                                    counts=[[int(v) for v in row] for row in d["cm"]],
                                    row_norm=[[float(v) for v in row] for row in cm / tot])

    # ---------- 可视化 ----------
    if vis_dir is not None and vis_store:
        vis_dir.mkdir(parents=True, exist_ok=True)
        stem2path = {it["stem"]: it["img_path"] for it in items if it["stem"] in vis_store}
        for stem, rec in vis_store.items():
            draw_vis(stem2path[stem], rec["pred"], rec["gt"], rec["meta"], vis_dir / f"{stem}.jpg")

    res = dict(model=name, imgsz=int(imgsz), mode=mode, net_imgsz=int(net), multi_label=int(ml),
               nms_iou=float(nms_iou), conf_ap=float(conf_thres), n_img=n_img, n_gt=int(n_gt), n_pred=int(n_pred),
               AP50=ap50, AP50_95=ap5095, best=dict(best), at=at, curve=curve,
               per_class=per_class, size_bins=size_bins, confusion=conf_mat,
               gt_med_short_px=float(np.median(gt_short_all)) if len(gt_short_all) else 0.0,
               gt_small_lt16=float(np.mean(gt_short_all < SIZE_BINS[0])) if len(gt_short_all) else 0.0,
               gt_small_lt32=float(np.mean(gt_short_all < SIZE_BINS[1])) if len(gt_short_all) else 0.0,
               timing=dict(wall_s=elapsed, ms_per_img=1000.0 * elapsed / max(n_img, 1)),
               vis_dir=str(vis_dir) if (vis_dir is not None and vis_store) else None)
    return res


# ---------------------------------------------------------------------------
# 输出：csv / 图 / 报告
# ---------------------------------------------------------------------------
def pct(x, nd=1):
    if x is None:
        return "-"
    return f"{x * 100:.{nd}f}"


def write_csvs(out_dir: Path, results, names, sz0):
    with open(out_dir / "curves.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["model", "imgsz", "conf", "n_pred", "n_tp", "P", "R", "F1", "n_gt"])
        for n in names:
            for sz in sorted({k[1] for k in results if k[0] == n}):
                r = results[(n, sz)]
                for row in r["curve"]:
                    w.writerow([n, sz, row["conf"], row["n_pred"], row["n_tp"],
                                f"{row['P']:.5f}", f"{row['R']:.5f}", f"{row['F1']:.5f}", r["n_gt"]])

    with open(out_dir / "per_class.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        t0, t1 = f"{WORK_THRESHOLDS[0]:.2f}", f"{WORK_THRESHOLDS[1]:.2f}"
        w.writerow(["model", "imgsz", "cr7_class", "semantic_target", "n_gt", "med_short_px",
                    f"hit_any@{t0}", f"hit_sem@{t0}", f"hit_any@{t1}", f"hit_sem@{t1}"])
        for n in names:
            r = results[(n, sz0)]
            for row in r["per_class"]:
                w.writerow([n, sz0, row["cls"], row["semantic_target"] or "", row["n_gt"],
                            "" if row["med_short_px"] is None else f"{row['med_short_px']:.1f}",
                            f"{row[f'hit_{t0}']:.5f}", f"{row[f'sem_{t0}']:.5f}",
                            f"{row[f'hit_{t1}']:.5f}", f"{row[f'sem_{t1}']:.5f}"])

    for n in names:
        r = results[(n, sz0)]
        for tkey, cm in r["confusion"].items():
            with open(out_dir / f"confusion_{n}_conf{tkey}.csv", "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["cr7_class"] + cm["columns"] + ["row_total"])
                for c, row in enumerate(cm["counts"]):
                    w.writerow([CR7_NAMES[c]] + row + [sum(row)])


def make_figures(out_dir: Path, results, names, sz0):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # matplotlib 缺失时不影响主流程
        print(f"[warn] 跳过作图: {e}")
        return []
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    figs = []
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]

    # 图 1：各 CR7 类命中率（@主阈值）
    t0s = f"{WORK_THRESHOLDS[0]:.2f}"
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=130)
    x = np.arange(len(CR7_NAMES))
    wdt = 0.8 / max(len(names), 1)
    for i, n in enumerate(names):
        vals = [results[(n, sz0)]["per_class"][c][f"hit_{t0s}"] * 100 for c in range(len(CR7_NAMES))]
        bars = ax.bar(x + (i - (len(names) - 1) / 2) * wdt, vals, wdt, label=n, color=colors[i % len(colors)])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(CR7_NAMES)
    ax.set_ylabel(f"命中率 %（conf>={t0s}, IoU>=0.5, 类别无关）")
    ax.set_title("CR7-DET 各类缺陷命中率（任意预测类别）")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    p = out_dir / "fig_hit_by_class.png"
    fig.savefig(p)
    plt.close(fig)
    figs.append(p)

    # 图 2：F1 / Recall 随 conf 变化
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=130)
    for i, n in enumerate(names):
        r = results[(n, sz0)]
        c = [row["conf"] for row in r["curve"]]
        axes[0].plot(c, [row["F1"] * 100 for row in r["curve"]], label=n, color=colors[i % len(colors)])
        axes[1].plot(c, [row["R"] * 100 for row in r["curve"]], label=n, color=colors[i % len(colors)])
    axes[0].set_title("类别无关 F1 vs conf")
    axes[0].set_xlabel("conf 阈值")
    axes[0].set_ylabel("F1 (%)")
    axes[1].set_title("类别无关 Recall vs conf")
    axes[1].set_xlabel("conf 阈值")
    axes[1].set_ylabel("Recall (%)")
    for ax in axes:
        ax.set_xlim(0, 0.95)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    p = out_dir / "fig_conf_curve.png"
    fig.savefig(p)
    plt.close(fig)
    figs.append(p)

    # 图 3：尺寸分组命中率（主阈值，各模型）
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=130)
    x = np.arange(len(SIZE_BIN_LABELS))
    for i, n in enumerate(names):
        r = results[(n, sz0)]
        sb = [b for b in r["size_bins"] if abs(b["conf"] - WORK_THRESHOLDS[0]) < 1e-6][0]
        vals = [v * 100 for v in sb["hit"]]
        bars = ax.bar(x + (i - (len(names) - 1) / 2) * wdt, vals, wdt, label=n, color=colors[i % len(colors)])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=7)
    n_txt = [str(v) for v in results[(names[0], sz0)]["size_bins"][0]["n"]]
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lab}\n(n={v})" for lab, v in zip(SIZE_BIN_LABELS, n_txt)])
    ax.set_ylabel(f"命中率 %（conf>={WORK_THRESHOLDS[0]:.2f}）")
    ax.set_title("按 GT 短边尺寸的命中率（CR7 原图 400px 尺度）")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    p = out_dir / "fig_size_bins.png"
    fig.savefig(p)
    plt.close(fig)
    figs.append(p)
    return figs


def make_report(out_dir: Path, results, names, meta, figs):
    L = []
    w = L.append
    sz0 = meta["main_imgsz"]
    tP, tS = WORK_THRESHOLDS[0], WORK_THRESHOLDS[1]
    tP_s, tS_s = f"{tP:.2f}", f"{tS:.2f}"

    def R(n, sz=None):
        return results[(n, sz if sz is not None else sz0)]

    w("# CR7-DET 跨数据集泛化测试报告")
    w("")
    w(f"- 运行时间：{meta['time']}；设备：{meta['device']}")
    w("- 权重：" + "；".join(f"{k} = `{v}`" for k, v in meta["weights"].items()))
    w(f"- 数据：CR7-DET 全集 {meta['n_all']} 张 / {meta['n_all_box']} 框"
      + (f"；按图片 SHA-256 去掉 {meta['n_dup']} 张重复图（{meta['n_dup']} 对完全相同）" if meta["dedup"] else "；未去重")
      + f"；本次评估 {meta['n_img']} 张 / {meta['n_gt']} 框"
      + (f"（`--limit {meta['limit']}` 每类分层抽样，仅冒烟用，数字不代表全集）" if meta["sampled"] else ""))
    w(f"- 数据说明：`datasets/CR7-DET/full/`（image + label，YOLO 格式，7 类，全部为 400×400 JPG）；来源 Zenodo CR7-DET v1，CC BY 4.0。")
    w(f"- 预处理：`{meta['style']}` 口径，名义 imgsz={sz0}，网络输入 {R(names[0])['net_imgsz']}×{R(names[0])['net_imgsz']}；"
      f"NMS IoU={meta['nms_iou']}，multi_label={meta['ml']}，AP 用 conf>={meta['conf_ap']} 的全量预测；"
      f"P/R 曲线在 conf 0.01~0.95 网格上扫描。")
    w("")
    w("## 口径说明")
    w("")
    w("- **主指标 = 类别无关（class-agnostic）**：CR7-DET 的 7 类与 NEU-DET 的 6 类不是同一套标注体系（编号也对不上），"
      "所以把任意 CR7 缺陷框与任意模型预测框都当作同一类“缺陷”，只要求 IoU≥0.5（AP50-95 用 0.5~0.95）。"
      "它衡量的是“模型在域外还能不能把缺陷框找出来”，不衡量缺陷类型判得对不对。")
    w("- **语义映射（仅参考，人为近似）**：" + "；".join(
        f"CR7 `{CR7_NAMES[c]}` → NEU `{NEU_NAMES[m]}`" for c, m in SEMANTIC_MAP.items())
      + "。其余 `dents` / `oil_spots` / `punching` 在 NEU-DET 中没有对应类，只统计“任意类别命中”。")
    w("- 逐类命中率是用贪心一对一匹配（IoU≥0.5、conf≥阈值）统计的：分母为该类 CR7 标注框数，命中 = 被任意 NEU 类别的预测框匹配；"
      f"`语义同类` = 匹配框的预测类别正好等于映射类。主阈值 conf={tP_s}（接近 val 默认），低阈值 conf={tS_s}（召回导向）。")
    w("")

    # ---------- 1. 主结果 ----------
    sec = 0
    sec += 1
    w(f"## {sec}. 主结果：类别无关（IoU≥0.5，输入 {sz0} 名义 / 网络 {R(names[0])['net_imgsz']}px）")
    w("")
    w("| 模型 | AP50 | AP50-95 | 最佳F1 conf | P@最佳 | R@最佳 | F1@最佳 | P@0.25 | R@0.25 | P@0.10 | R@0.10 |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n in names:
        r = R(n)
        b = r["best"]
        a25, a10 = r["at"][tP_s], r["at"][tS_s]
        w(f"| {n} | {pct(r['AP50'])} | {pct(r['AP50_95'])} | {b['conf']:.2f} | {pct(b['P'])} | {pct(b['R'])} | {pct(b['F1'])} | "
          f"{pct(a25['P'])} | {pct(a25['R'])} | {pct(a10['P'])} | {pct(a10['R'])} |")
    w("")
    w("> 以上单位均为 %。AP50 / AP50-95 与 conf 阈值无关；P/R/F1@xx 是固定阈值下的点。"
      "该验证集没有空图，Precision 只反映“预测框里命中任意缺陷框的比例”，背景误检也计入 FP。")
    w("")

    # ---------- 2. 逐类命中率 ----------
    sec += 1
    w(f"## {sec}. CR7 各类命中率（分母 = 该 CR7 类的标注框数）")
    for n in names:
        r = R(n)
        w("")
        w(f"**{n}**（@conf {tP_s} / {tS_s}）")
        w("")
        w("| CR7 类 | 映射到 NEU | GT 数 | 短边中位 px@400 | 命中@0.25 | 语义同类@0.25 | 命中@0.10 | 语义同类@0.10 |")
        w("|---|---|---:|---:|---:|---:|---:|---:|")
        for row in r["per_class"]:
            med = "-" if row["med_short_px"] is None else f"{row['med_short_px']:.1f}"
            sem_t = row["semantic_target"] or "无对应"
            w(f"| {row['cls']} | {sem_t} | {row['n_gt']} | {med} | {pct(row[f'hit_{tP_s}'])} | "
              f"{pct(row[f'sem_{tP_s}'])} | {pct(row[f'hit_{tS_s}'])} | {pct(row[f'sem_{tS_s}'])} |")
    w("")

    # ---------- 3. 交叉矩阵 ----------
    sec += 1
    w(f"## {sec}. 交叉矩阵（@conf {tP_s}，行=CR7 真实类，列=模型预测的 NEU 类别；%，每行合计 100%）")
    for n in names:
        r = R(n)
        cm = r["confusion"][tP_s]
        w("")
        w(f"**{n}**（括号内为框数）")
        w("")
        w("| CR7 类 \\ 预测 | " + " | ".join(x.replace("_", " ") for x in cm["columns"]) + " |")
        w("|---|" + "---:|" * len(cm["columns"]))
        for c, row in enumerate(cm["row_norm"]):
            cnt = cm["counts"][c]
            cells = [f"{v * 100:.1f} ({q})" for v, q in zip(row, cnt)]
            w(f"| {CR7_NAMES[c]} | " + " | ".join(cells) + " |")
    w("")
    w("> `miss` = 该 CR7 框在 conf 阈值以上没有任何 IoU≥0.5 的预测框（漏检）。"
      "每一行的分布告诉你：模型把这类域外缺陷“看成”了哪类 NEU 缺陷。")
    w("")

    # ---------- 4. 尺寸分组 ----------
    sec += 1
    w(f"## {sec}. 按目标尺寸的命中率（@conf {tP_s}，类别无关；GT 短边在原图 400px 尺度上分箱）")
    w("")
    sb0 = [b for b in R(names[0])["size_bins"] if abs(b["conf"] - tP) < 1e-6][0]
    w("| 模型 | " + " | ".join(f"{lab}（n={q}）" for lab, q in zip(SIZE_BIN_LABELS, sb0["n"])) + " |")
    w("|---|" + "---:|" * len(SIZE_BIN_LABELS))
    for n in names:
        r = R(n)
        sb = [b for b in r["size_bins"] if abs(b["conf"] - tP) < 1e-6][0]
        w(f"| {n} | " + " | ".join(pct(v) for v in sb["hit"]) + " |")
    w("")
    r0 = R(names[0])
    w(f"- CR7 框短边中位 {r0['gt_med_short_px']:.1f}px（原图 400px），短边 <16px 占 {pct(r0['gt_small_lt16'])}%，"
      f"<32px 占 {pct(r0['gt_small_lt32'])}%。")
    if meta.get("neu_short_frac") is not None:
        w(f"- 对照 NEU-DET：原图 200×200，框短边中位约图宽 {pct(meta['neu_short_frac'], 0)}%（≈{meta['neu_short_px']:.0f}px@200，按 3600 张标注统计）。"
          "CR7 的目标普遍小得多，跨域落差很可能与这一尺度差异有关（未单独做对照验证）。")
    w("")

    # ---------- 5. 多尺寸扫描 ----------
    szs = meta["imgsz_list"]
    if len(szs) > 1:
        sec += 1
        w(f"## {sec}. 输入尺寸扫描（类别无关）")
        w("")
        w("| 模型 | 名义 imgsz（网络边长） | AP50 | AP50-95 | R@0.25 | R@0.10 | 最佳 F1 conf | 最佳 F1 |")
        w("|---|---|---:|---:|---:|---:|---:|---:|")
        for n in names:
            for sz in szs:
                r = results[(n, sz)]
                w(f"| {n} | {sz}（{r['net_imgsz']}） | {pct(r['AP50'])} | {pct(r['AP50_95'])} | "
                  f"{pct(r['at'][tP_s]['R'])} | {pct(r['at'][tS_s]['R'])} | {r['best']['conf']:.2f} | {pct(r['best']['F1'])} |")
        w("")

    # ---------- 6. 与 NEU 验证集对照 ----------
    sec += 1
    w(f"## {sec}. 与 NEU-DET 独立验证集对照（参考，非同口径指标）")
    w("")
    w("| 模型 | NEU 验证 mAP50 | NEU 验证 mAP50-95 | NEU 验证 R | CR7 类别无关 AP50 | CR7 AP50-95 | CR7 R@最佳F1 |")
    w("|---|---:|---:|---:|---:|---:|---:|")
    for n in names:
        r = R(n)
        nv = NEU_VAL.get(n)
        if nv:
            w(f"| {n} | {pct(nv['mAP50'])} | {pct(nv['mAP50_95'])} | {pct(nv['R'])} | {pct(r['AP50'])} | "
              f"{pct(r['AP50_95'])} | {pct(r['best']['R'])} |")
        else:
            w(f"| {n} | - | - | - | {pct(r['AP50'])} | {pct(r['AP50_95'])} | {pct(r['best']['R'])} |")
    w("")
    w("> NEU 列是六类、同分布验证集（180 张 / 440 框）的成绩；CR7 列是单类、跨数据集（去重后 4,081 张 / 约 1.1 万框）的成绩。"
      "两者类别体系和场景都不同，不能直接相减当作“掉点”，只用来看量级。")
    w("")

    # ---------- 7. 自动结论 ----------
    sec += 1
    w(f"## {sec}. 结论（按本次数字自动生成）")
    w("")
    best_ap = max(names, key=lambda n: R(n)["AP50"])
    worst_ap = min(names, key=lambda n: R(n)["AP50"])
    rb = R(best_ap)
    others = [n for n in names if n != best_ap]
    head = (f"- **整体检出能力**：类别无关 AP50 最高的是 **{best_ap}**（{pct(rb['AP50'])}%，AP50-95 {pct(rb['AP50_95'])}%）"
            + ("；其余 " + "、".join(f"{n} {pct(R(n)['AP50'])}%" for n in others) if others else ""))
    w(head + f"。在 conf={tP_s} 的工作点上召回为 " + "、".join(f"{n} {pct(R(n)['at'][tP_s]['R'])}%" for n in names)
      + f"，在 conf={tS_s} 下为 " + "、".join(f"{n} {pct(R(n)['at'][tS_s]['R'])}%" for n in names) + "。")
    empty = [c for c in range(len(CR7_NAMES)) if rb["per_class"][c]["n_gt"] == 0]
    if not empty:
        pc = rb["per_class"]
        hi = max(pc, key=lambda x: x[f"hit_{tP_s}"])
        lo = min(pc, key=lambda x: x[f"hit_{tP_s}"])
        w(f"- **哪类域外缺陷最容易/最难检出**（{best_ap}，@conf {tP_s}）：最高 `{hi['cls']}` {pct(hi[f'hit_{tP_s}'])}%，"
          f"最低 `{lo['cls']}` {pct(lo[f'hit_{tP_s}'])}%；低阈值 {tS_s} 下最低的仍是 `{min(pc, key=lambda x: x[f'hit_{tS_s}'])['cls']}`"
          f"（{pct(min(pc, key=lambda x: x[f'hit_{tS_s}'])[f'hit_{tS_s}'])}%）。")
        # 四类语义映射的总体
        mapped = [C for C in SEMANTIC_MAP]
        n_map = sum(pc[c]["n_gt"] for c in mapped)
        if n_map:
            any10 = sum(pc[c][f"hit_{tS_s}"] * pc[c]["n_gt"] for c in mapped) / n_map
            sem10 = sum(pc[c][f"sem_{tS_s}"] * pc[c]["n_gt"] for c in mapped) / n_map
            w(f"- **类别语义**：有近似映射的 4 类（inclusion / pits / linear / macular）在 @conf {tS_s} 下被任意类命中 {pct(any10)}%，"
              f"其中预测成“对应语义类”的只有 {pct(sem10)}%——说明域外能发现框，但类别判读不可靠（交叉矩阵可见它们主要被归到哪些 NEU 类）。")
        # 无对应类别去向
        nomap = [c for c in range(len(CR7_NAMES)) if c not in SEMANTIC_MAP]
        cm = rb["confusion"][tP_s]
        parts = []
        for c in nomap:
            row = cm["row_norm"][c]
            top = int(np.argmax(row))
            parts.append(f"`{CR7_NAMES[c]}` 主要被记为 `{cm['columns'][top]}`（{row[top] * 100:.0f}%）")
        w("- **NEU 中无对应类的缺陷去向**（" + best_ap + f"，@conf {tP_s}）：" + "；".join(parts) + "。")
        sb = [b for b in rb["size_bins"] if abs(b["conf"] - tP) < 1e-6][0]
        w(f"- **尺度影响**：CR7 短边 <16px 的框占 {pct(rb['gt_small_lt16'])}%，这类小框命中率 {pct(sb['hit'][0])}%；"
          f"≥64px 命中率 {pct(sb['hit'][-1])}%（{best_ap} @conf {tP_s}）。CR7 目标比 NEU 小得多，跨域落差很可能与尺度差异有关（未单独做对照验证）。")
    w(f"- **与 NEU 验证集对照**：" + "；".join(
        f"{n}：NEU 六类 mAP50 {pct(NEU_VAL[n]['mAP50'])}% → CR7 类别无关 AP50 {pct(R(n)['AP50'])}%"
        for n in names if n in NEU_VAL) + "。跨域幅度巨大，说明当前权重**不适合直接部署到 CR7 这类产线/成像条件**；"
      "若要用于新产线，需要采集新线数据重训或至少做无监督域适配 + 少量标注微调。")
    w("")

    # ---------- 8. 限制 ----------
    sec += 1
    w(f"## {sec}. 结论的限制")
    w("")
    w("- 主指标类别无关，只回答“能不能找到框”，不回答“是什么缺陷”；类别级结论请看第 2、3 节，且语义映射是人为近似。")
    w("- CR7-DET 每张图都至少有一个缺陷框（无空图/好品图），**无法衡量产线上的“好品误报率”**；Precision 仅在含缺陷图上按框计算。")
    w("- CR7-DET 与 NEU-DET 来自不同企业/产线/成像条件，目标尺寸分布差异很大；这是“零样本域外”的下限式参考，不等于在 CR7 上训练的精度。")
    w("- 单数据集、单次评估、单一阈值网格，结论有不确定性；低阈值（0.10）段的精确率很低属正常现象，仅用于召回分析。")
    w("")

    # ---------- 9. 输出文件 ----------
    sec += 1
    w(f"## {sec}. 输出文件")
    w("")
    w("- `report.md`（本文件）、`summary.json`（全部指标）、`curves.csv`、`per_class.csv`、`confusion_*.csv`")
    for n in names:
        r = R(n)
        if r.get("vis_dir"):
            w(f"- 可视化（{n}@{sz0}）：`vis/{n}/`，绿框=CR7 标注，红框=模型预测（conf≥0.10，类别名为 NEU 类）")
    if figs:
        w("- 图：" + "、".join(f"`{fp.name}`" for fp in figs))
    w("")
    w("**重跑命令**（在 `D:/Aicbl/CV_Project` 下）：")
    w("")
    w("```bash")
    w("D:/Aicbl/envs/CV_Project/python.exe project_scripts/cr7_generalize.py" + meta["cmd_tail"])
    w("```")
    w("")
    w("> 详细指标与说明见 `summary.json`；正负样例/漏检原因可对照 `vis/` 中的图人工检查。")

    (out_dir / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def neu_short_stats(labels_dir: Path, img_side=200):
    """NEU-DET 全部标注框的短边中位（归一化比例与像素）。读不到返回 (None, None)。"""
    try:
        vals = []
        for p in sorted(labels_dir.glob("*.txt")):
            if p.stat().st_size == 0:
                continue
            a = np.loadtxt(p, ndmin=2)
            a = np.asarray(a, dtype=np.float32).reshape(-1, 5)
            vals.extend(np.minimum(a[:, 3], a[:, 4]).tolist())
        if not vals:
            return None, None
        frac = float(np.median(vals))
        return frac, frac * img_side
    except Exception:
        return None, None


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="CR7-DET 跨数据集泛化测试（类别无关 AP + 逐类命中 + 交叉矩阵）")
    ap.add_argument("--data", default="datasets/CR7-DET/full", help="CR7-DET full 目录（含 image/ 与 label/）")
    ap.add_argument("--weights", nargs="*", default=None,
                    help="覆盖默认权重，格式 name=path（多个用空格分开）；不传则测 e40/ft1/v2")
    ap.add_argument("--imgsz", type=int, nargs="+", default=[320], help="名义输入尺寸，可给多个做扫描")
    ap.add_argument("--style", choices=["legacy", "square"], default="legacy",
                    help="legacy=与 val.py 一致(320->352, 默认)；square=纯方形 letterbox")
    ap.add_argument("--iou", type=float, default=0.60, help="NMS IoU 阈值")
    ap.add_argument("--ml", type=int, default=0, choices=[0, 1], help="multi_label，0=单标签部署口径")
    ap.add_argument("--conf", type=float, default=0.001, help="AP 计算用的 NMS 低阈值（同 val.py）")
    ap.add_argument("--batch", type=int, default=0, help="0=按网络输入自动（352->16, 448->12, 512->8）")
    ap.add_argument("--device", default="", help="留空自动（cuda 可用则 0）；也可写 cpu")
    ap.add_argument("--limit", type=int, default=0, help="冒烟：每类只取 N/7 张（0=全量）")
    ap.add_argument("--no-dedup", action="store_true", help="不做重复图去重（CR7 有 59 对完全相同）")
    ap.add_argument("--vis", type=int, default=2, help="每类可视化张数（0=不画）")
    ap.add_argument("--save-pred", action="store_true", help="保存逐图预测 txt（原图像素坐标）")
    ap.add_argument("--out", default="results/cr7_generalize")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_dir = Path(args.data) if Path(args.data).is_absolute() else ROOT / args.data
    out_dir = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    # 权重
    weights = dict(DEFAULT_WEIGHTS)
    if args.weights:
        weights = {}
        for item in args.weights:
            if "=" in item:
                k, v = item.split("=", 1)
                k, v = k.strip(), v.strip()
            else:
                k, v = Path(item).stem, item
            weights[k] = v
    for k, v in list(weights.items()):
        p = Path(v) if Path(v).is_absolute() else ROOT / v
        if not p.exists():
            raise SystemExit(f"权重文件不存在: {k} -> {p}")
        weights[k] = str(p)
    names = list(weights.keys())

    # 设备
    if args.device:
        dev_str = args.device
    else:
        dev_str = "0" if torch.cuda.is_available() else "cpu"
    device = torch.device("cuda:0" if (dev_str == "0" and torch.cuda.is_available()) else ("cpu" if dev_str == "cpu" else dev_str))
    if dev_str == "0" and not torch.cuda.is_available():
        print("[warn] 未检测到 CUDA，退回 CPU")
        device = torch.device("cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else f"CPU ({os.cpu_count()} 线程)"
    print(f"设备: {device} | {dev_name}")

    # 数据
    print(f"读取 CR7-DET: {data_dir}")
    items, info = load_cr7(data_dir, dedup=not args.no_dedup, limit=args.limit, seed=args.seed)
    print(f"  全集 {info['n_all']} 张 / {info['n_all_box']} 框；去重 {info['n_dup']} 对后 {info['n_img']} 张 / {info['n_gt']} 框"
          + ("（已按 --limit 抽样，仅冒烟）" if info["sampled"] else ""))
    vis_stems = pick_vis_stems(items, args.vis) if args.vis > 0 else set()

    neu_frac, neu_px = neu_short_stats(ROOT / "datasets/NEU-DET/processed/yolo/labels_all")

    # 评估
    results = {}
    vis_primary = args.imgsz[0]
    for n in names:
        wpath = weights[n]
        print(f"\n加载权重 {n}: {wpath}")
        model = attempt_load(wpath, device=device)
        model.eval()
        for sz in args.imgsz:
            net = legacy_net_size(sz) if args.style == "legacy" else sz
            batch = args.batch or auto_batch(net)
            print(f"  评估 {n} @ imgsz={sz}（网络 {net}，batch {batch}，{len(items)} 张）")
            do_primary = (sz == vis_primary)
            vis_dir = (out_dir / "vis" / n) if (do_primary and args.vis > 0) else None
            pred_dir = None
            if args.save_pred and do_primary:
                pred_dir = out_dir / "preds" / n
                pred_dir.mkdir(parents=True, exist_ok=True)
            res = eval_one(model, n, items, sz, mode=args.style, ml=args.ml, nms_iou=args.iou,
                           conf_thres=args.conf, device=device, batch=batch,
                           vis_stems=vis_stems if do_primary else None, vis_dir=vis_dir, save_pred_dir=pred_dir)
            results[(n, sz)] = res
            a25, a10 = res["at"][f"{WORK_THRESHOLDS[0]:.2f}"], res["at"][f"{WORK_THRESHOLDS[1]:.2f}"]
            print(f"    -> 类别无关 AP50 {res['AP50']*100:.1f} | AP50-95 {res['AP50_95']*100:.1f} | "
                  f"R@0.25 {a25['R']*100:.1f} | R@0.10 {a10['R']*100:.1f} | 用时 {res['timing']['wall_s']:.0f}s")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 输出
    sz0 = vis_primary
    write_csvs(out_dir, results, names, sz0)
    figs = make_figures(out_dir, results, names, sz0)
    meta = dict(
        time=time.strftime("%Y-%m-%d %H:%M:%S"), device=dev_name, weights={k: str(Path(v)) for k, v in weights.items()},
        n_all=info["n_all"], n_all_box=info["n_all_box"], n_dup=info["n_dup"], dedup=not args.no_dedup,
        n_img=info["n_img"], n_gt=info["n_gt"], limit=args.limit, sampled=info["sampled"],
        main_imgsz=sz0, imgsz_list=args.imgsz, style=args.style, nms_iou=args.iou, ml=args.ml, conf_ap=args.conf,
        neu_short_frac=neu_frac, neu_short_px=neu_px,
        cmd_tail=" " + " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "",
    )
    make_report(out_dir, results, names, meta, figs)

    # summary.json（去掉大而重复的曲线？保留，方便后续分析）
    summary = dict(meta=meta, results=[{**res, "per_class": res["per_class"], "curve": res["curve"]}
                                       for res in results.values()])
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n完成：")
    for n in names:
        r = results[(n, sz0)]
        print(f"  {n:5s} 类别无关 AP50 {r['AP50']*100:5.1f}%  AP50-95 {r['AP50_95']*100:5.1f}%  "
              f"R@0.25 {r['at'][f'{WORK_THRESHOLDS[0]:.2f}']['R']*100:5.1f}%  R@0.10 {r['at'][f'{WORK_THRESHOLDS[1]:.2f}']['R']*100:5.1f}%")
    print(f"报告: {out_dir / 'report.md'}")
    print(f"数据: {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
