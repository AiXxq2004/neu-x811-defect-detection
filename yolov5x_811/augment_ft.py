"""训练期灰度光度增强（只作用于训练集、只改图像，不改标签）。

YOLOv5 自带的 augment_hsv 对 NEU-DET 这种灰度复制成 3 通道的图只有 vgain（亮度）有效。
本模块在 finetune.py 里通过替换 utils.dataloaders.augment_hsv 追加四种只改像素的增强：
  - 随机 gamma：整体明暗非线性变化（模拟曝光/对比度设置差异）
  - 随机对比度：围绕中灰线性缩放
  - 轻微高斯模糊：模拟对焦/运动模糊
  - 轻微高斯噪声：三通道共用同一噪声图，保持灰度（模拟传感器噪声）
强度与触发概率来自 hyp 中的 ga_* 键（见 hyp.neu_aug.yaml）；不配置时完全不生效。
"""

import random

import cv2
import numpy as np


_CFG = None
_INSTALLED = False

_KEYS = (
    "ga_gamma_p", "ga_gamma_r",
    "ga_contrast_p", "ga_contrast_r",
    "ga_blur_p", "ga_blur_sigma",
    "ga_noise_p", "ga_noise_std",
)


def _norm_cfg(cfg):
    if not cfg:
        return None
    out = {k: max(0.0, float(cfg.get(k, 0.0) or 0.0)) for k in _KEYS}
    if all(out[k] <= 0.0 for k in ("ga_gamma_p", "ga_contrast_p", "ga_blur_p", "ga_noise_p")):
        return None
    return out


def _gray_aug(im, cfg):
    """原地修改 BGR uint8 图像 im (H, W, 3)。标签不受影响。"""
    out = np.ascontiguousarray(im)
    if cfg["ga_gamma_p"] > 0 and random.random() < cfg["ga_gamma_p"]:
        gamma = random.uniform(1.0 - cfg["ga_gamma_r"], 1.0 + cfg["ga_gamma_r"])
        x = np.arange(256, dtype=np.float32) / 255.0
        lut = np.clip((x ** gamma) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        out = cv2.LUT(out, lut)

    if cfg["ga_contrast_p"] > 0 and random.random() < cfg["ga_contrast_p"]:
        alpha = random.uniform(1.0 - cfg["ga_contrast_r"], 1.0 + cfg["ga_contrast_r"])
        x = (np.arange(256, dtype=np.float32) - 128.0) * alpha + 128.0
        lut = np.clip(x + 0.5, 0, 255).astype(np.uint8)
        out = cv2.LUT(out, lut)

    if cfg["ga_blur_p"] > 0 and random.random() < cfg["ga_blur_p"]:
        sigma = random.uniform(0.2, max(0.2, cfg["ga_blur_sigma"]))
        out = cv2.GaussianBlur(out, (3, 3), sigmaX=sigma)

    if cfg["ga_noise_p"] > 0 and random.random() < cfg["ga_noise_p"]:
        h, w = out.shape[:2]
        noise = np.random.normal(0.0, cfg["ga_noise_std"], size=(h, w, 1)).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise + 0.5, 0, 255).astype(np.uint8)

    im[:] = out


def install(cfg):
    """用 cfg 安装增强；返回是否启用。须在 import train 之后、train.main 之前调用。"""
    global _CFG, _INSTALLED
    _CFG = _norm_cfg(cfg)
    if _CFG is None:
        return False
    if _INSTALLED:
        return True
    import utils.dataloaders as ud

    original = ud.augment_hsv

    def augment_hsv_plus(im, hgain=0.5, sgain=0.5, vgain=0.5):
        original(im, hgain=hgain, sgain=sgain, vgain=vgain)
        _gray_aug(im, _CFG)

    ud.augment_hsv = augment_hsv_plus
    try:
        import utils.augmentations as ua
        ua.augment_hsv = augment_hsv_plus
    except Exception:
        pass
    _INSTALLED = True
    return True
