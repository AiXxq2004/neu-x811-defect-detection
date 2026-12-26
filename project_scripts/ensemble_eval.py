"""
不重训的推理端增益评估：按类阈值 / WBF 融合 / 水平翻转 TTA。

口径与 sweep_infer.py 完全一致：L320（200x200 放大到 320 内容 + 四周 16px 灰边 -> 352 输入）、
NMS IoU 0.6、multi_label=0；融合前每个模型先用 conf_low=0.001 收集候选框。

用法（本机 GPU；默认加载 weights/trained/ 下发布的两个 x416 模型）:
  python project_scripts/ensemble_eval.py --split val --device 0 --out results/ensemble_val
  python project_scripts/ensemble_eval.py --split test --device 0 --out results/ensemble_test
  自定义权重: --weights x416=weights/trained/x416_ft_v2.pt x416cr=weights/trained/x416_ft_crazing.pt
  前提: NEU-DET 图像与 YOLO 标签已按 README 放到 datasets/（见 sweep_infer.DEFAULT_IMAGES/DEFAULT_LABELS）
输出: results/ensemble_val/report.md、variants.csv、summary.json
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sweep_infer as S  # noqa: E402  复用数据加载、L320 预处理、TP 判定、AP 计算

ROOT = S.ROOT
CLASS_NAMES = S.CLASS_NAMES
CRAZING = 0

DEFAULT_WEIGHTS = {
    "x416": "weights/trained/x416_ft_v2.pt",
    "x416cr": "weights/trained/x416_ft_crazing.pt",
}


def iou_xyxy(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1); ih = max(0.0, y2 - y1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def nms_classwise(boxes, scores, iou_thr):
    """torchvision NMS（xyxy, 0..1 或像素坐标均可）。"""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.int64)
    b = torch.from_numpy(np.asarray(boxes, dtype=np.float32))
    s = torch.from_numpy(np.asarray(scores, dtype=np.float32))
    keep = torchvision.ops.nms(b, s, float(iou_thr)).numpy().astype(np.int64)
    return keep


def fuse_union(arrs, iou_thr=0.55, max_det=300):
    """多来源框拼接后逐类 NMS；score 取原置信度（保留最高分框）。"""
    arrs = [a for a in arrs if a is not None and len(a)]
    if not arrs:
        return np.zeros((0, 6), np.float32)
    allb = np.concatenate(arrs, 0)
    out = []
    for c in range(len(CLASS_NAMES)):
        m = allb[:, 5].astype(int) == c
        if not m.any():
            continue
        sub = allb[m]
        keep = nms_classwise(sub[:, :4], sub[:, 4], iou_thr)
        out.append(sub[keep])
    if not out:
        return np.zeros((0, 6), np.float32)
    res = np.concatenate(out, 0)
    if len(res) > max_det:
        res = res[np.argsort(-res[:, 4])[:max_det]]
    return res.astype(np.float32)


def fuse_wbf(arrs, iou_thr=0.55, score_mode="mean", max_det=300):
    """加权框融合：同类别、不同来源、IoU>=thr 的框聚为一簇，坐标按 conf 加权平均。
    score_mode: mean=簇内置信度均值(推荐, 阈值语义与单模型接近); wbf=sum/N(标准WBF, 需共识); sum=直接求和。
    """
    arrs = [a for a in arrs if a is not None and len(a)]
    if not arrs:
        return np.zeros((0, 6), np.float32)
    n_src = len(arrs)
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
        order = np.argsort(-Sc)
        clusters = []
        for i in order:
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
            if score_mode == "mean":
                sc = cl["ssum"] / cl["n"]
            elif score_mode == "sum":
                sc = cl["ssum"]
            else:
                sc = cl["ssum"] / n_src
            out.append([*cl["box"], sc, c])
    if not out:
        return np.zeros((0, 6), np.float32)
    res = np.asarray(out, dtype=np.float32)
    # 融合后逐类再做一次 NMS，避免同一来源的重复框
    final = []
    for c in range(len(CLASS_NAMES)):
        sub = res[res[:, 5].astype(int) == c]
        if len(sub):
            keep = nms_classwise(sub[:, :4], sub[:, 4], iou_thr)
            final.append(sub[keep])
    res = np.concatenate(final, 0) if final else np.zeros((0, 6), np.float32)
    if len(res) > max_det:
        res = res[np.argsort(-res[:, 4])[:max_det]]
    return res.astype(np.float32)


def run_model(model, im_t, device, conf_low, iou_pre, batch, hflip):
    """返回 [img][tta] = ndarray(N,6) x1y1x2y2,conf,cls（net 坐标）。"""
    model.eval()
    n = len(im_t)
    outs = [[None] * (2 if hflip else 1) for _ in range(n)]
    with torch.no_grad():
        for s in range(0, n, batch):
            im = im_t[s:s + batch].to(device, non_blocking=True)
            W = im.shape[3]
            for fi, flip in enumerate([False, True] if hflip else [False]):
                x = torch.flip(im, dims=[3]) if flip else im
                out = model(x)
                raw = out[0] if isinstance(out, (tuple, list)) else out
                dets = S.non_max_suppression(raw, conf_low, iou_pre, multi_label=False, max_det=300)
                for j, d in enumerate(dets):
                    arr = d.detach().cpu().numpy().astype(np.float32)
                    if arr.shape[0] and flip:
                        x1 = W - arr[:, 2].copy()
                        x2 = W - arr[:, 0].copy()
                        arr[:, 0], arr[:, 2] = x1, x2
                    outs[s + j][fi] = arr
    return outs


def evaluate(preds, labels_list, device):
    """与 sweep_infer 相同口径的 AP / 阈值曲线 / 按类阈值策略。"""
    iouv = torch.linspace(0.5, 0.95, 10, device=device)
    st = []
    for arr, lb in zip(preds, labels_list):
        pred = torch.from_numpy(arr).to(device).float() if len(arr) else torch.zeros((0, 6), device=device)
        lb_t = torch.from_numpy(lb).to(device).float() if len(lb) else torch.zeros((0, 5), device=device)
        npr, nl = pred.shape[0], lb_t.shape[0]
        correct = torch.zeros((npr, len(iouv)), dtype=torch.bool, device=device)
        if npr and nl:
            correct = S.process_batch(pred, lb_t, iouv)
        if npr == 0:
            st.append((np.zeros((0, len(iouv)), bool), np.zeros((0,), np.float32),
                       np.zeros((0,), np.float32), lb[:, 0].astype(np.float32)))
        else:
            st.append((correct.cpu().numpy(), pred[:, 4].cpu().numpy(),
                       pred[:, 5].cpu().numpy(), lb[:, 0].astype(np.float32)))
    correct = np.concatenate([x[0] for x in st], 0) if st else np.zeros((0, 10), bool)
    conf = np.concatenate([x[1] for x in st], 0) if st else np.zeros((0,), np.float32)
    pcls = np.concatenate([x[2] for x in st], 0) if st else np.zeros((0,), np.float32)
    tcls = np.concatenate([x[3] for x in st], 0) if st else np.zeros((0,), np.float32)

    _, _, p, r, f1, ap, ap_class = S.ap_per_class(correct, conf, pcls, tcls, plot=False,
                                                  names=dict(enumerate(CLASS_NAMES)))
    ap50 = ap[:, 0]; ap5095 = ap.mean(1)
    rec = dict(P=float(p.mean()), R=float(r.mean()), F1=float(f1.mean()),
               mAP50=float(ap50.mean()), mAP50_95=float(ap5095.mean()),
               AP50={CLASS_NAMES[int(c)]: float(v) for c, v in zip(ap_class, ap50)},
               AP={CLASS_NAMES[int(c)]: float(v) for c, v in zip(ap_class, ap5095)},
               Rdef={CLASS_NAMES[int(c)]: float(v) for c, v in zip(ap_class, r)},
               Pdef={CLASS_NAMES[int(c)]: float(v) for c, v in zip(ap_class, p)})

    grid = np.round(np.arange(0.01, 0.9001, 0.01), 3)
    curve = S.curve_at_thresholds(correct, conf, pcls, tcls, grid)
    b = S.best_row(curve)
    rec["best_F1"] = float(b["F1"]); rec["best_conf"] = float(b["conf"])
    rec["best_P"] = float(b["P"]); rec["best_R"] = float(b["R"])
    rec["best_crazing_R"] = float(b["crazing_R"])
    rec["curve_at"] = {f"{c:.2f}": {k: float(next(x for x in curve if abs(x["conf"] - c) < 1e-9)[k])
                                for k in ("P", "R", "F1", "crazing_P", "crazing_R")}
                       for c in (0.05, 0.06, 0.08, 0.10, 0.13, 0.15, 0.20, 0.25)}

    # 按类阈值策略：其余 5 类固定 0.13，只改龟裂阈值
    tpc = correct[:, 0].astype(bool)
    gt_cls = np.bincount(tcls.astype(int), minlength=len(CLASS_NAMES))
    ngt = int(len(tcls))
    pol = {}
    for tc in (0.05, 0.06, 0.08, 0.10, 0.13):
        keep = np.where(pcls.astype(int) == CRAZING, conf >= tc, conf >= 0.13)
        tp = int((tpc & keep).sum()); npr = int(keep.sum())
        kc = keep & (pcls.astype(int) == CRAZING)
        ctp = int((tpc & kc).sum()); cpr = int(kc.sum())
        pol[f"{tc:.2f}"] = dict(conf_crazing=tc, conf_other=0.13,
                            P=tp / npr if npr else 0.0, R=tp / ngt if ngt else 0.0,
                            crazing_P=ctp / cpr if cpr else 0.0,
                            crazing_R=ctp / int(gt_cls[CRAZING]) if gt_cls[CRAZING] else 0.0)
    rec["classwise_policy"] = pol
    return rec


def main():
    ap = argparse.ArgumentParser(description="不重训推理端增益：按类阈值 / WBF / hflip TTA")
    ap.add_argument("--weights", nargs="+", default=None, help="name=path；默认 x416 x416cr")
    ap.add_argument("--split", default="val")
    ap.add_argument("--device", default="0")
    ap.add_argument("--conf-low", type=float, default=0.001, help="融合前每模型收集候选框的最低置信度")
    ap.add_argument("--iou-pre", type=float, default=0.60, help="融合前每模型 NMS IoU")
    ap.add_argument("--iou-fuse", type=float, default=0.55, help="融合/融合后 NMS IoU")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--no-flip", action="store_true", help="不做水平翻转 TTA")
    ap.add_argument("--out", default="results/ensemble_val")
    args = ap.parse_args()

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(f"cuda:{args.device}") if args.device != "cpu" and torch.cuda.is_available() else torch.device("cpu")
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"

    if args.weights:
        weights = {}
        for w in args.weights:
            k, v = w.split("=", 1)
            weights[k] = str((ROOT / v).resolve()) if not Path(v).is_absolute() else v
    else:
        weights = {k: str((ROOT / v).resolve()) for k, v in DEFAULT_WEIGHTS.items() if k in ("x416", "x416cr")}

    items = S.load_items(ROOT / S.DEFAULT_SPLIT, ROOT / S.DEFAULT_IMAGES, ROOT / S.DEFAULT_LABELS, args.split)
    im_t, labels_list, net = S.prepare_batch(items, 320, "legacy")
    print(f"[data] {len(items)} 张 / {sum(len(x) for x in labels_list)} 框, net={net}, device={device} ({device_name})", flush=True)

    hflip = not args.no_flip
    raw = {}  # name -> list per image of arrays: [orig, flip?]
    t0 = time.perf_counter()
    for name, wpath in weights.items():
        t1 = time.perf_counter()
        model = S.attempt_load(wpath, device=device, fuse=True)
        outs = run_model(model, im_t, device, args.conf_low, args.iou_pre, args.batch, hflip)
        raw[name] = outs
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[model] {name}: {time.perf_counter() - t1:.1f}s (hflip={hflip})", flush=True)

    # 变体定义：(名称, [(model, tta_idx), ...])
    variants = [("x416", [("x416", 0)])]
    if hflip:
        variants.append(("x416+flip", [("x416", 0), ("x416", 1)]))
    if "mosaic02" in raw:   # 以下历史实验权重未随仓库分发，需用 --weights 显式传入
        variants.append(("x416+mosaic02", [("x416", 0), ("mosaic02", 0)]))
        if hflip:
            variants.append(("x416+mosaic02+flip", [("x416", 0), ("x416", 1), ("mosaic02", 0), ("mosaic02", 1)]))
        if "ft1" in raw:
            variants.append(("x416+mosaic02+ft1", [("x416", 0), ("mosaic02", 0), ("ft1", 0)]))
            if hflip:
                variants.append(("x416+mosaic02+ft1+flip",
                                 [("x416", 0), ("x416", 1), ("mosaic02", 0), ("mosaic02", 1), ("ft1", 0), ("ft1", 1)]))
        if "v2" in raw:
            variants.append(("x416+mosaic02+v2+flip",
                             [("x416", 0), ("x416", 1), ("mosaic02", 0), ("mosaic02", 1), ("v2", 0), ("v2", 1)]))
    if "x416cr" in raw:
        variants.append(("x416cr", [("x416cr", 0)]))
        variants.append(("x416+x416cr", [("x416", 0), ("x416cr", 0)]))
        if hflip:
            variants.append(("x416cr+flip", [("x416cr", 0), ("x416cr", 1)]))
            variants.append(("x416+x416cr+flip", [("x416", 0), ("x416", 1), ("x416cr", 0), ("x416cr", 1)]))
            if "mosaic02" in raw:
                variants.append(("x416+x416cr+mosaic02+flip",
                                 [("x416", 0), ("x416", 1), ("x416cr", 0), ("x416cr", 1), ("mosaic02", 0), ("mosaic02", 1)]))

    results = {}
    n_img = len(items)
    for vname, srcs in variants:
        fmodes = ("single",) if len(srcs) == 1 else ("union", "wbf")
        for fmode in fmodes:
            if fmode == "single":
                m0, tta0 = srcs[0]
                preds = [raw[m0][i][tta0] for i in range(n_img)]
            else:
                preds = []
                for i in range(n_img):
                    arrs = [raw[m][i][t] for m, t in srcs]
                    preds.append(fuse_union(arrs, args.iou_fuse) if fmode == "union"
                                 else fuse_wbf(arrs, args.iou_fuse, "mean"))
            rec = evaluate(preds, labels_list, device)
            key = vname if fmode == "single" else f"{vname}|{fmode}"
            results[key] = rec
            print(f"[{key:32}] mAP50 {rec['mAP50']*100:5.2f} mAP50-95 {rec['mAP50_95']*100:5.2f} "
                  f"| bestF1 P {rec['best_P']*100:5.1f} R {rec['best_R']*100:5.1f} crazR {rec['best_crazing_R']*100:5.1f} "
                  f"| conf0.13 R {rec['curve_at']['0.13']['R']*100:5.1f} crazR {rec['curve_at']['0.13']['crazing_R']*100:5.1f}", flush=True)

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), device=str(device), device_name=device_name,
                split=args.split, n_img=len(items), n_box=int(sum(len(x) for x in labels_list)),
                weights=weights, hflip=hflip, conf_low=args.conf_low, iou_pre=args.iou_pre, iou_fuse=args.iou_fuse)
    (out_dir / "summary.json").write_text(json.dumps(dict(meta=meta, results=results), ensure_ascii=False, indent=1), encoding="utf-8")

    # variants.csv
    fields = ["variant", "P", "R", "F1", "mAP50", "mAP50_95", "best_conf", "best_P", "best_R", "best_crazing_R",
              "crazing_AP50", "crazing_AP50_95"]
    with open(out_dir / "variants.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for k, r in results.items():
            w.writerow(dict(variant=k, **{x: round(r[x], 4) for x in ("P", "R", "F1", "mAP50", "mAP50_95",
                                                                      "best_conf", "best_P", "best_R", "best_crazing_R")},
                            crazing_AP50=round(r["AP50"]["crazing"], 4), crazing_AP50_95=round(r["AP"]["crazing"], 4)))

    # report.md
    L = []
    L.append(f"# 不重训推理端增益评估（{args.split}，L320，hflip={hflip}）\n")
    L.append(f"- 时间：{meta['time']}；设备：{device_name}；数据：{meta['n_img']} 张 / {meta['n_box']} 框")
    L.append(f"- 权重：" + "；".join(f"{k}=`{v}`" for k, v in weights.items()))
    L.append(f"- 口径：L320（352 输入）、融合前 conf≥{args.conf_low}、NMS IoU {args.iou_pre}；融合 IoU {args.iou_fuse}；WBF score=簇内均值\n")
    L.append("## 1. 各变体整体结果\n")
    L.append("| 变体 | P | R | mAP50 | mAP50-95 | 龟裂AP50 | 龟裂AP50-95 | 最佳F1 conf | 最佳F1 P/R | 最佳F1 龟裂R |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---:|")
    for k, r in results.items():
        L.append(f"| {k} | {r['P']*100:.2f} | {r['R']*100:.2f} | {r['mAP50']*100:.2f} | {r['mAP50_95']*100:.2f} | "
                 f"{r['AP50']['crazing']*100:.1f} | {r['AP']['crazing']*100:.1f} | {r['best_conf']:.2f} | "
                 f"{r['best_P']*100:.1f}/{r['best_R']*100:.1f} | {r['best_crazing_R']*100:.1f} |")
    L.append("\n## 2. 固定全局阈值下的表现（conf = 0.05 / 0.08 / 0.10 / 0.13 / 0.15）\n")
    L.append("| 变体 | " + " | ".join(f"c={c} P/R/龟裂R" for c in ("0.05", "0.08", "0.10", "0.13", "0.15")) + " |")
    L.append("|---|" + "---|" * 5)
    for k, r in results.items():
        cells = []
        for c in ("0.05", "0.08", "0.10", "0.13", "0.15"):
            x = r["curve_at"][c]
            cells.append(f"{x['P']*100:.1f}/{x['R']*100:.1f}/{x['crazing_R']*100:.1f}")
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    L.append("\n## 3. 按类阈值策略（其余 5 类固定 conf=0.13，只改龟裂阈值）\n")
    L.append("| 变体 | " + " | ".join(f"龟裂c={c}" for c in ("0.13", "0.10", "0.08", "0.06", "0.05")) + " |")
    L.append("|---|" + "---|" * 5)
    for k, r in results.items():
        cells = []
        for c in ("0.13", "0.10", "0.08", "0.06", "0.05"):
            x = r["classwise_policy"][c]
            cells.append(f"P{x['P']*100:.1f}/R{x['R']*100:.1f}/龟R{x['crazing_R']*100:.1f}/龟P{x['crazing_P']*100:.1f}")
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    L.append("\n## 4. 逐类 AP50（%）\n")
    L.append("| 变体 | " + " | ".join(CLASS_NAMES) + " |")
    L.append("|---|" + "---:|" * len(CLASS_NAMES))
    for k, r in results.items():
        L.append(f"| {k} | " + " | ".join(f"{r['AP50'][c]*100:.1f}" for c in CLASS_NAMES) + " |")
    (out_dir / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[done] {out_dir} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
