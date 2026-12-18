"""
features.py — 图像预处理与特征提取
===================================
三类特征：
  encoder 视觉表征（冻结编码器）
  layout  行款签名（投影轮廓）
  paper   纸质特征（非墨迹区域统计）

预处理统一步骤：
  透明通道与白底合成 → 等比缩放居中置于方形画布 → 缩放至目标尺寸
"""
from pathlib import Path
import numpy as np
import cv2

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


# ---------------------------------------------------------------- 预处理

def read_rgb(fp):
    """读图，透明通道与白底合成，返回 RGB uint8"""
    raw = cv2.imread(str(fp), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None
    if raw.ndim == 3 and raw.shape[2] == 4:
        a = raw[:, :, 3:4].astype(np.float32) / 255.0
        bgr = raw[:, :, :3].astype(np.float32) * a + 255.0 * (1 - a)
        return cv2.cvtColor(bgr.astype(np.uint8), cv2.COLOR_BGR2RGB)
    if raw.ndim == 3:
        return cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    return cv2.cvtColor(raw, cv2.COLOR_GRAY2RGB)


def to_canvas(fp, size):
    """等比缩放居中置于白底方形画布，返回 RGB uint8"""
    rgb = read_rgb(fp)
    if rgb is None:
        return None
    h, w = rgb.shape[:2]
    sc = size / max(h, w)
    nh, nw = max(1, int(round(h * sc))), max(1, int(round(w * sc)))
    itp = cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC
    r = cv2.resize(rgb, (nw, nh), interpolation=itp)
    canvas = np.full((size, size, 3), 255, np.uint8)
    t, l = (size - nh) // 2, (size - nw) // 2
    canvas[t:t + nh, l:l + nw] = r
    return canvas


def to_tensor(fp, size):
    """预处理 + ImageNet 归一化，返回 [3,H,W] 张量"""
    import torch
    canvas = to_canvas(fp, size)
    if canvas is None:
        return None
    x = canvas.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x).permute(2, 0, 1)


# ---------------------------------------------------------------- 视觉编码器

# name -> (torchvision 构造函数, 权重枚举名, 输入尺寸)
TORCHVISION_ENCODERS = {
    'resnet18':    ('resnet18',    'ResNet18_Weights',    224),
    'resnet50':    ('resnet50',    'ResNet50_Weights',    224),
    'densenet121': ('densenet121', 'DenseNet121_Weights',  224),
    'efficientnet_b0': ('efficientnet_b0', 'EfficientNet_B0_Weights', 224),
    'swin_t':      ('swin_t',      'Swin_T_Weights',       224),
    'vit_b16':     ('vit_b_16',    'ViT_B_16_Weights',     224),
    'convnext_t':  ('convnext_tiny', 'ConvNeXt_Tiny_Weights', 224),
    'convnext_t512': ('convnext_tiny', 'ConvNeXt_Tiny_Weights', 512),
    'convnext_s':  ('convnext_small', 'ConvNeXt_Small_Weights', 224),
    'convnext_b':  ('convnext_base', 'ConvNeXt_Base_Weights', 224),
}


def build_encoder(name):
    """返回 (模型, 输入尺寸)。模型输出已去掉分类头。"""
    import torch.nn as nn
    from torchvision import models

    if name == 'dinov2':
        return None, 518                     # 由 extract_dinov2 单独处理

    if name not in TORCHVISION_ENCODERS:
        raise ValueError(f'未知编码器 {name}，可选：dinov2, {", ".join(TORCHVISION_ENCODERS)}')

    ctor_name, weights_name, size = TORCHVISION_ENCODERS[name]
    m = getattr(models, ctor_name)(weights=getattr(models, weights_name).DEFAULT)
    # 去掉分类头
    for attr in ('fc', 'heads', 'head', 'classifier'):
        if hasattr(m, attr):
            layer = getattr(m, attr)
            if isinstance(layer, nn.Sequential):
                layer[-1] = nn.Identity()
            else:
                setattr(m, attr, nn.Identity())
            break
    return m, size


def extract_encoder(name, paths, data_root, device, batch=32, dinov2_dir=None):
    """
    提取视觉表征。返回 [N, D] 的 L2 归一化特征。

    dinov2 分支同时返回 CLS（384 维）。
    """
    import torch
    import torch.nn.functional as F
    from tqdm import tqdm

    paths = list(paths)
    N = len(paths)

    if name == 'dinov2':
        return _extract_dinov2(paths, data_root, device, batch, dinov2_dir, tqdm)

    model, size = build_encoder(name)
    model = model.to(device).eval()

    out = None
    with torch.no_grad():
        for i in tqdm(range(0, N, batch), desc=name):
            chunk = paths[i:i + batch]
            imgs, idxs = [], []
            for k, rel in enumerate(chunk):
                t = to_tensor(Path(data_root) / rel, size)
                if t is not None:
                    imgs.append(t); idxs.append(i + k)
            if not imgs:
                continue
            f = model(torch.stack(imgs).to(device))
            f = F.normalize(f.float(), dim=-1).cpu().numpy()
            if out is None:
                out = np.zeros((N, f.shape[1]), np.float32)
            for k, idx in enumerate(idxs):
                out[idx] = f[k]

    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return out


def _extract_dinov2(paths, data_root, device, batch, model_dir, tqdm):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel

    model = AutoModel.from_pretrained(model_dir, local_files_only=True).to(device).eval()
    N = len(paths)
    out = np.zeros((N, 384), np.float32)
    with torch.no_grad():
        for i in tqdm(range(0, N, batch), desc='dinov2'):
            chunk = paths[i:i + batch]
            imgs, idxs = [], []
            for k, rel in enumerate(chunk):
                t = to_tensor(Path(data_root) / rel, 518)
                if t is not None:
                    imgs.append(t); idxs.append(i + k)
            if not imgs:
                continue
            h = model(pixel_values=torch.stack(imgs).to(device)).last_hidden_state
            c = F.normalize(h[:, 0].float(), dim=-1).cpu().numpy()
            for k, idx in enumerate(idxs):
                out[idx] = c[k]
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return out


def extract_patches(paths, data_root, device, model_dir, stride=2, batch=16):
    """DINOv2 图块特征（供 BoB 类方法使用）。返回 [N, M, 384] float16。"""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel
    from tqdm import tqdm

    model = AutoModel.from_pretrained(model_dir, local_files_only=True).to(device).eval()
    g = 518 // 14
    M = len(range(0, g, stride)) ** 2
    N = len(paths)
    out = np.zeros((N, M, 384), np.float16)

    with torch.no_grad():
        for i in tqdm(range(0, N, batch), desc='patches'):
            chunk = paths[i:i + batch]
            imgs, idxs = [], []
            for k, rel in enumerate(chunk):
                t = to_tensor(Path(data_root) / rel, 518)
                if t is not None:
                    imgs.append(t); idxs.append(i + k)
            if not imgs:
                continue
            h = model(pixel_values=torch.stack(imgs).to(device)).last_hidden_state
            off = 5 if h.shape[1] == g * g + 5 else 1
            p = h[:, off:].reshape(len(idxs), g, g, -1)[:, ::stride, ::stride, :]
            p = F.normalize(p.reshape(len(idxs), -1, h.shape[-1]), dim=-1).float().cpu().numpy()
            for k, idx in enumerate(idxs):
                out[idx] = p[k].astype(np.float16)

    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- 行款签名

def _segments(proj, ratio=0.3, min_len=10, max_ratio=1 / 3):
    thr = np.median(proj) * ratio
    on = (proj > thr).astype(np.int8)
    d = np.diff(np.concatenate(([0], on, [0])))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    total = len(proj)
    keep = [(s, e) for s, e in zip(starts, ends)
            if min_len < (e - s) < total * max_ratio]
    return keep, starts, ends


def layout_signature(fp):
    """
    行款签名（4 维）：列宽、列距、字高、字距，按边长归一化。
    返回 (签名, 有效段数)。有效段数是估计可靠性。
    """
    rgb = read_rgb(fp)
    if rgb is None:
        return np.zeros(4, np.float32), 0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    H, W = gray.shape
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    px = (bw > 0).sum(axis=0).astype(np.float32)
    py = (bw > 0).sum(axis=1).astype(np.float32)
    cols, sx, ex = _segments(px)
    rows, sy, ey = _segments(py)

    cw = [e - s for s, e in cols]
    rh = [e - s for s, e in rows]
    cg = [sx[i + 1] - ex[i] for i in range(len(sx) - 1) if sx[i + 1] - ex[i] > 2]
    rg = [sy[i + 1] - ey[i] for i in range(len(sy) - 1) if sy[i + 1] - ey[i] > 2]

    med = lambda v: float(np.median(v)) if len(v) else 0.0
    sig = np.array([med(cw) / W, med(cg) / W, med(rh) / H, med(rg) / H], np.float32)
    return sig, int(min(len(cols), len(rows)))


# ---------------------------------------------------------------- 纸质特征

def paper_features(fp, size=512):
    """
    纸质特征（23 维）：Lab 均值/标准差 + 明度直方图 16 档 + 纹理粗糙度。
    只统计非墨迹像素，避免墨色污染纸张统计。
    """
    rgb = to_canvas(fp, size)
    if rgb is None:
        return np.zeros(23, np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    paper = bw == 0
    if paper.sum() < 500:
        paper = np.ones_like(paper, bool)

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    px = lab[paper]
    mean, std = px.mean(0) / 255.0, px.std(0) / 255.0

    hist, _ = np.histogram(gray[paper], bins=16, range=(0, 256), density=True)
    hist = hist / (hist.sum() + 1e-8)

    lap = cv2.Laplacian(gray, cv2.CV_32F)
    tex = float(lap[paper].std() / 255.0)

    return np.concatenate([mean, std, hist, [tex]]).astype(np.float32)
