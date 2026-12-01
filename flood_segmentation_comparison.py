#!/usr/bin/env python3
"""
Sen1Floods11 (8-channel) flood SEGMENTATION benchmark
=====================================================
Models (compact from-scratch versions, identical data / loss / optimiser):
    U-Net++, DeepLabV3+, DANet, SegFormer, HRNet, VMamba

Dataset layout (as described on Kaggle):
    <root>/images/*.tif   8 channels: S1 VV, S1 VH, S2 Green, Red, NIR, SWIR, DEM, Precip(7-day)
    <root>/label/*        binary flood masks
    <root>/split/{train,val,test}.txt

Pipeline
    per-channel z-score (statistics from the TRAIN images only; NaN -> 0)
    -> non-overlapping TxT tiles (default 128x128; tiles with no valid label dropped)
    -> train with CE + Dice (invalid pixels ignored), flips / 90-degree rotations
    -> test on the official test split.

Metrics (flood = positive class, micro-averaged over all valid test pixels)
    Accuracy, Precision, Recall, F1 (%), AUC (histogram-based ROC AUC), IoU (%),
    Inference Time = mean ms per TxT tile at batch size 1 (after warm-up).

Install (Kaggle already has most of this):
    pip install tifffile imagecodecs scikit-learn matplotlib

Smoke test first (2 minutes), then the full run:
    python flood_segmentation_comparison.py --root /kaggle/input/<dataset> --epochs 1 --max_images 24
    python flood_segmentation_comparison.py --root /kaggle/input/<dataset>

NOTES
  * These are NOT the official pretrained models; each is a small architecture-faithful
    re-implementation sized for 128x128 tiles and trained from scratch.
  * VMamba uses a pure-PyTorch sequential selective scan (no CUDA kernel): portable but
    the slowest model by far, and its inference time does not reflect the official kernel.
  * The script prints the unique values found in the first masks. Check that
    --flood_values / --ignore_values interpret them correctly.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import tifffile
except ImportError:
    tifffile = None

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_EXT = {".tif", ".tiff", ".npy", ".npz", ".png"}
IGNORE = 255


# =============================================================================
# Data
# =============================================================================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_root(root: str) -> Path:
    root = Path(root)
    cands = [root] + [p for p in root.rglob("*") if p.is_dir()]
    for d in cands:
        if (d / "images").is_dir() and (d / "label").is_dir() and (d / "split").is_dir():
            return d
    raise FileNotFoundError(f"No folder containing images/, label/ and split/ under {root}")


def read_array(path: Path) -> np.ndarray:
    ext = path.suffix.lower()
    if ext == ".npy":
        return np.load(path)
    if ext == ".npz":
        z = np.load(path)
        return z[list(z.keys())[0]]
    a = None
    if tifffile is not None:
        try:
            a = tifffile.imread(str(path))
        except Exception:
            a = None
    if a is None:
        try:
            import rasterio
            with rasterio.open(path) as r:
                a = r.read()
        except Exception:
            a = None
    if a is None:
        a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise IOError(f"cannot read {path} (try: pip install tifffile imagecodecs)")
    return np.asarray(a)


def to_chw(a: np.ndarray, n_ch: int) -> np.ndarray:
    if a.ndim == 2:
        a = a[None]
    if a.shape[0] == n_ch:
        return a
    if a.shape[-1] == n_ch:
        return np.moveaxis(a, -1, 0)
    raise ValueError(f"expected {n_ch} channels, got array of shape {a.shape}")


def read_mask(path: Path) -> np.ndarray:
    a = read_array(path)
    if a.ndim == 3:
        a = a[0] if a.shape[0] <= 4 else a[..., 0]
    return a


def mask_to_labels(m: np.ndarray, flood_values, ignore_values) -> np.ndarray:
    m = np.nan_to_num(m.astype(np.float64), nan=-1)
    out = np.zeros(m.shape, np.uint8)
    out[np.isin(m, flood_values)] = 1
    out[np.isin(m, ignore_values)] = IGNORE
    return out


_SUFFIX = re.compile(r"[_-]?(s1hand|s2hand|labelhand|s1weak|s2weak|s1otsuweak|labelweak|"
                     r"8ch|8channel|image|img|label|mask|gt)$", re.I)


def norm_key(stem: str) -> str:
    prev = None
    while prev != stem:
        prev, stem = stem, _SUFFIX.sub("", stem)
    return stem


def index_dir(d: Path) -> Dict[str, Path]:
    return {p.stem: p for p in sorted(d.iterdir()) if p.suffix.lower() in IMG_EXT}


def read_split_ids(path: Path) -> List[str]:
    ids = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            ids.append(Path(line.split(",")[0].split()[0]).stem)
    return ids


def resolve_pairs(ids, img_idx, lab_idx):
    img_keys = {norm_key(s): s for s in img_idx}
    lab_keys = {norm_key(s): s for s in lab_idx}
    pairs, bad = [], 0
    for i in ids:
        istem = i if i in img_idx else img_keys.get(norm_key(i))
        if istem is None:
            cands = [s for s in img_idx if s.startswith(i) or i in s]
            istem = cands[0] if len(cands) == 1 else None
        lstem = None
        if istem is not None:
            lstem = (istem if istem in lab_idx else lab_keys.get(norm_key(istem)))
            if lstem is None:
                two = "_".join(istem.split("_")[:2])
                cands = [s for s in lab_idx if s.startswith(two)]
                lstem = cands[0] if len(cands) == 1 else None
        if istem is None or lstem is None:
            bad += 1
            continue
        pairs.append((img_idx[istem], lab_idx[lstem]))
    if bad:
        warnings.warn(f"{bad}/{len(ids)} split ids could not be matched to image+label files")
    if not pairs:
        raise RuntimeError("No (image, label) pairs found. Example image stems: "
                           f"{list(img_idx)[:3]} | label stems: {list(lab_idx)[:3]} | "
                           f"split ids: {ids[:3]}")
    return pairs


def channel_stats(paths, n_ch):
    s, ss, n = np.zeros(n_ch), np.zeros(n_ch), np.zeros(n_ch)
    for p in paths:
        a = to_chw(read_array(p), n_ch).astype(np.float64)
        a = np.where(np.isfinite(a), a, np.nan)
        s += np.nansum(a, (1, 2))
        ss += np.nansum(a ** 2, (1, 2))
        n += np.sum(~np.isnan(a), (1, 2))
    n = np.maximum(n, 1)
    mean = s / n
    std = np.sqrt(np.maximum(ss / n - mean ** 2, 1e-12))
    return mean.astype(np.float32), std.astype(np.float32)


def build_split(pairs, mean, std, tile, n_ch, flood_values, ignore_values, drop_empty, name):
    X, Y = [], []
    uniq_seen = set()
    for k, (ip, lp) in enumerate(pairs):
        x = to_chw(read_array(ip), n_ch).astype(np.float32)
        x = np.nan_to_num((x - mean[:, None, None]) / std[:, None, None], nan=0.0,
                          posinf=0.0, neginf=0.0)
        x = np.clip(x, -10, 10)
        raw = read_mask(lp)
        if k < 20:
            uniq_seen |= set(np.unique(np.nan_to_num(raw.astype(np.float64), nan=-1)).tolist())
        y = mask_to_labels(raw, flood_values, ignore_values)
        if y.shape != x.shape[1:]:
            raise ValueError(f"{ip.name}: image {x.shape[1:]} vs mask {y.shape}")
        H, W = y.shape
        if H < tile or W < tile:
            ph, pw = max(0, tile - H), max(0, tile - W)
            x = np.pad(x, ((0, 0), (0, ph), (0, pw)))
            y = np.pad(y, ((0, ph), (0, pw)), constant_values=IGNORE)
            H, W = y.shape
        for t in range(0, H - tile + 1, tile):
            for l in range(0, W - tile + 1, tile):
                yt = y[t:t + tile, l:l + tile]
                if drop_empty and (yt == IGNORE).all():
                    continue
                X.append(x[:, t:t + tile, l:l + tile].astype(np.float16))
                Y.append(yt)
    if not X:
        raise RuntimeError(f"{name}: no tiles produced")
    X, Y = np.stack(X), np.stack(Y)
    valid = Y != IGNORE
    frac = float((Y[valid] == 1).mean()) if valid.any() else float("nan")
    print(f"[{name}] images={len(pairs)} tiles={len(Y)} flood pixels={100 * frac:.2f}% "
          f"of valid | raw mask values (first 20 masks): {sorted(uniq_seen)[:10]}")
    return X, Y


# =============================================================================
# Building blocks
# =============================================================================
def cbr(i, o, k=3, s=1, d=1):
    return nn.Sequential(
        nn.Conv2d(i, o, k, s, padding=(k - 1) // 2 * d, dilation=d, bias=False),
        nn.BatchNorm2d(o), nn.ReLU(inplace=True))


def up_to(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class BasicBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = cbr(c, c)
        self.c2 = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.relu(x + self.c2(self.c1(x)))


# ---------------------------- U-Net++ ----------------------------------------
class UNetPP(nn.Module):
    def __init__(self, in_ch=8, n_cls=2, ch=(16, 32, 64, 128)):
        super().__init__()
        self.L = len(ch)
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.nodes = nn.ModuleDict()
        for j in range(self.L):
            for i in range(self.L - j):
                inc = (in_ch if i == 0 else ch[i - 1]) if j == 0 else ch[i] * j + ch[i + 1]
                self.nodes[f"{i}_{j}"] = nn.Sequential(cbr(inc, ch[i]), cbr(ch[i], ch[i]))
        self.out = nn.Conv2d(ch[0], n_cls, 1)

    def forward(self, x):
        X = {}
        for j in range(self.L):
            for i in range(self.L - j):
                if j == 0:
                    inp = x if i == 0 else self.pool(X[(i - 1, 0)])
                else:
                    inp = torch.cat([X[(i, k)] for k in range(j)]
                                    + [self.up(X[(i + 1, j - 1)])], dim=1)
                X[(i, j)] = self.nodes[f"{i}_{j}"](inp)
        return self.out(X[(0, self.L - 1)])


# ---------------------------- DeepLabV3+ -------------------------------------
class ASPP(nn.Module):
    def __init__(self, i, o, rates=(3, 6, 9)):
        super().__init__()
        self.b0 = cbr(i, o, 1)
        self.bs = nn.ModuleList([cbr(i, o, 3, d=r) for r in rates])
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                  nn.Conv2d(i, o, 1, bias=False), nn.ReLU(inplace=True))
        self.proj = nn.Sequential(nn.Conv2d(o * (len(rates) + 2), o, 1, bias=False),
                                  nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.Dropout(0.1))

    def forward(self, x):
        outs = [self.b0(x)] + [b(x) for b in self.bs]
        outs.append(self.pool(x).expand(-1, -1, x.shape[2], x.shape[3]))
        return self.proj(torch.cat(outs, 1))


class DeepLabV3Plus(nn.Module):
    def __init__(self, in_ch=8, n_cls=2):
        super().__init__()
        self.stem = cbr(in_ch, 32, 3, 2)                                   # 1/2
        self.l1 = nn.Sequential(cbr(32, 48, 3, 2), cbr(48, 48))            # 1/4 (low-level)
        self.l2 = nn.Sequential(cbr(48, 96, 3, 2), cbr(96, 96))            # 1/8
        self.l3 = nn.Sequential(cbr(96, 160, 3, 1, 2), cbr(160, 160, 3, 1, 2))
        self.aspp = ASPP(160, 64)
        self.low = cbr(48, 24, 1)
        self.dec = nn.Sequential(cbr(64 + 24, 64), cbr(64, 64))
        self.out = nn.Conv2d(64, n_cls, 1)

    def forward(self, x):
        size = x.shape[2:]
        low = self.l1(self.stem(x))
        h = up_to(self.aspp(self.l3(self.l2(low))), low.shape[2:])
        return up_to(self.out(self.dec(torch.cat([h, self.low(low)], 1))), size)


# ---------------------------- DANet ------------------------------------------
class PAM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.q, self.k = nn.Conv2d(c, c // 8, 1), nn.Conv2d(c, c // 8, 1)
        self.v = nn.Conv2d(c, c, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b, c, h, w = x.shape
        q = self.q(x).flatten(2).transpose(1, 2)
        k = self.k(x).flatten(2)
        attn = torch.softmax(q @ k, dim=-1)
        v = self.v(x).flatten(2)
        return self.gamma * (v @ attn.transpose(1, 2)).view(b, c, h, w) + x


class CAM(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b, c, h, w = x.shape
        f = x.flatten(2)
        e = f @ f.transpose(1, 2)
        e = e.max(-1, keepdim=True)[0].expand_as(e) - e
        return self.gamma * (torch.softmax(e, -1) @ f).view(b, c, h, w) + x


class DANet(nn.Module):
    def __init__(self, in_ch=8, n_cls=2):
        super().__init__()
        self.enc = nn.Sequential(cbr(in_ch, 32, 3, 2), cbr(32, 32),
                                 cbr(32, 64, 3, 2), cbr(64, 64),
                                 cbr(64, 128, 3, 2), cbr(128, 128))        # 1/8
        self.p_in, self.p_out = cbr(128, 64), cbr(64, 64)
        self.c_in, self.c_out = cbr(128, 64), cbr(64, 64)
        self.pam, self.cam = PAM(64), CAM()
        self.out = nn.Sequential(nn.Dropout2d(0.1), nn.Conv2d(64, n_cls, 1))

    def forward(self, x):
        f = self.enc(x)
        p = self.p_out(self.pam(self.p_in(f)))
        c = self.c_out(self.cam(self.c_in(f)))
        return up_to(self.out(p + c), x.shape[2:])


# ---------------------------- SegFormer --------------------------------------
class EffAttn(nn.Module):
    def __init__(self, dim, heads, sr):
        super().__init__()
        self.h, self.sr = heads, sr
        self.scale = (dim // heads) ** -0.5
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        if sr > 1:
            self.srconv = nn.Conv2d(dim, dim, sr, sr)
            self.srnorm = nn.LayerNorm(dim)

    def forward(self, x, h, w):
        b, n, c = x.shape
        q = self.q(x).reshape(b, n, self.h, c // self.h).permute(0, 2, 1, 3)
        if self.sr > 1:
            xr = x.transpose(1, 2).reshape(b, c, h, w)
            xr = self.srnorm(self.srconv(xr).reshape(b, c, -1).transpose(1, 2))
        else:
            xr = x
        kv = self.kv(xr).reshape(b, -1, 2, self.h, c // self.h).permute(2, 0, 3, 1, 4)
        a = ((q @ kv[0].transpose(-2, -1)) * self.scale).softmax(-1)
        return self.proj((a @ kv[1]).transpose(1, 2).reshape(b, n, c))


class MixFFN(nn.Module):
    def __init__(self, dim, ratio=4):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * ratio)
        self.dw = nn.Conv2d(dim * ratio, dim * ratio, 3, 1, 1, groups=dim * ratio)
        self.fc2 = nn.Linear(dim * ratio, dim)

    def forward(self, x, h, w):
        x = self.fc1(x)
        b, n, c = x.shape
        x = self.dw(x.transpose(1, 2).reshape(b, c, h, w)).flatten(2).transpose(1, 2)
        return self.fc2(F.gelu(x))


class MiTBlock(nn.Module):
    def __init__(self, dim, heads, sr):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn, self.ffn = EffAttn(dim, heads, sr), MixFFN(dim)

    def forward(self, x, h, w):
        x = x + self.attn(self.n1(x), h, w)
        return x + self.ffn(self.n2(x), h, w)


class SegFormer(nn.Module):
    """MiT-lite encoder (strides 4,2,2 => 1/4,1/8,1/16) + All-MLP decoder."""
    def __init__(self, in_ch=8, n_cls=2, dims=(32, 64, 128), depths=(1, 2, 2),
                 heads=(1, 2, 4), srs=(4, 2, 1), strides=(4, 2, 2), kernels=(7, 3, 3), dec=64):
        super().__init__()
        self.embeds, self.norms = nn.ModuleList(), nn.ModuleList()
        self.stages = nn.ModuleList()
        prev = in_ch
        for d, dep, hd, sr, st, k in zip(dims, depths, heads, srs, strides, kernels):
            self.embeds.append(nn.Conv2d(prev, d, k, st, k // 2))
            self.norms.append(nn.LayerNorm(d))
            self.stages.append(nn.ModuleList([MiTBlock(d, hd, sr) for _ in range(dep)]))
            prev = d
        self.mlps = nn.ModuleList([nn.Conv2d(d, dec, 1) for d in dims])
        self.fuse = cbr(dec * len(dims), dec, 1)
        self.out = nn.Sequential(nn.Dropout2d(0.1), nn.Conv2d(dec, n_cls, 1))

    def forward(self, x):
        size = x.shape[2:]
        feats = []
        for emb, nrm, blocks in zip(self.embeds, self.norms, self.stages):
            x = emb(x)
            b, c, h, w = x.shape
            t = nrm(x.flatten(2).transpose(1, 2))
            for blk in blocks:
                t = blk(t, h, w)
            x = t.transpose(1, 2).reshape(b, c, h, w)
            feats.append(x)
        s0 = feats[0].shape[2:]
        outs = [up_to(m(f), s0) for f, m in zip(feats, self.mlps)]
        return up_to(self.out(self.fuse(torch.cat(outs, 1))), size)


# ---------------------------- HRNet ------------------------------------------
class HRModule(nn.Module):
    def __init__(self, chs):
        super().__init__()
        n = len(chs)
        self.branches = nn.ModuleList(
            [nn.Sequential(BasicBlock(c), BasicBlock(c)) for c in chs])
        self.fuse = nn.ModuleList()
        for i in range(n):
            row = nn.ModuleList()
            for j in range(n):
                if j > i:
                    row.append(nn.Sequential(nn.Conv2d(chs[j], chs[i], 1, bias=False),
                                             nn.BatchNorm2d(chs[i])))
                elif j == i:
                    row.append(nn.Identity())
                else:
                    ops = []
                    for k in range(i - j):
                        last = k == i - j - 1
                        oc = chs[i] if last else chs[j]
                        ops += [nn.Conv2d(chs[j], oc, 3, 2, 1, bias=False), nn.BatchNorm2d(oc)]
                        if not last:
                            ops.append(nn.ReLU(inplace=True))
                    row.append(nn.Sequential(*ops))
            self.fuse.append(row)

    def forward(self, xs):
        xs = [b(x) for b, x in zip(self.branches, xs)]
        outs = []
        for i in range(len(xs)):
            y = 0
            for j in range(len(xs)):
                t = xs[j]
                if j > i:
                    t = up_to(self.fuse[i][j](t), xs[i].shape[2:])
                elif j < i:
                    t = self.fuse[i][j](t)
                y = y + t
            outs.append(F.relu(y))
        return outs


class HRNet(nn.Module):
    """HRNetV2-lite: stem to 1/4, three parallel branches (1/4, 1/8, 1/16)."""
    def __init__(self, in_ch=8, n_cls=2, chs=(24, 48, 96)):
        super().__init__()
        self.stem = nn.Sequential(cbr(in_ch, 16, 3, 2), cbr(16, chs[0], 3, 2))
        self.s1 = nn.Sequential(BasicBlock(chs[0]), BasicBlock(chs[0]))
        self.t1 = cbr(chs[0], chs[1], 3, 2)
        self.s2 = HRModule(chs[:2])
        self.t2 = cbr(chs[1], chs[2], 3, 2)
        self.s3a, self.s3b = HRModule(chs), HRModule(chs)
        self.cat = cbr(sum(chs), 64, 1)
        self.out = nn.Conv2d(64, n_cls, 1)

    def forward(self, x):
        size = x.shape[2:]
        x0 = self.s1(self.stem(x))
        xs = self.s2([x0, self.t1(x0)])
        xs = self.s3b(self.s3a(xs + [self.t2(xs[-1])]))
        s0 = xs[0].shape[2:]
        xs = [xs[0]] + [up_to(t, s0) for t in xs[1:]]
        return up_to(self.out(self.cat(torch.cat(xs, 1))), size)


# ---------------------------- VMamba (pure-PyTorch SS2D) ----------------------
class SS2D(nn.Module):
    def __init__(self, d_model, d_state=8, d_conv=3, expand=1):
        super().__init__()
        self.D_in, self.N, self.K = int(expand * d_model), d_state, 4
        self.R = math.ceil(d_model / 16)
        D, N, K, R = self.D_in, self.N, self.K, self.R
        self.in_proj = nn.Linear(d_model, D * 2, bias=False)
        self.conv = nn.Conv2d(D, D, d_conv, padding=(d_conv - 1) // 2, groups=D)
        self.x_proj_w = nn.Parameter(torch.randn(K, R + 2 * N, D) * D ** -0.5)
        self.dt_proj_w = nn.Parameter(torch.randn(K, D, R) * R ** -0.5)
        dt = torch.exp(torch.rand(K, D) * (math.log(0.1) - math.log(1e-3))
                       + math.log(1e-3)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.log(torch.arange(1, N + 1).float().repeat(K * D, 1)))
        self.Dskip = nn.Parameter(torch.ones(K * D))
        self.norm = nn.LayerNorm(D)
        self.out_proj = nn.Linear(D, d_model, bias=False)

    def scan(self, u, delta, Bs, Cs):
        b, K, D, L = u.shape
        A = -torch.exp(self.A_log).view(K, D, self.N)
        delta = F.softplus(delta + self.dt_bias.view(1, K, D, 1))
        dA = torch.exp(delta.unsqueeze(-1) * A.view(1, K, D, 1, self.N))
        dBu = (delta * u).unsqueeze(-1) * Bs.permute(0, 1, 3, 2).unsqueeze(2)
        h = u.new_zeros(b, K, D, self.N)
        ys = []
        for l in range(L):
            h = dA[:, :, :, l] * h + dBu[:, :, :, l]
            ys.append((h * Cs[:, :, :, l].unsqueeze(2)).sum(-1))
        return torch.stack(ys, -1) + u * self.Dskip.view(1, K, D, 1)

    def forward(self, x):                                   # x: b,h,w,c
        b, h, w, _ = x.shape
        L = h * w
        xin, z = self.in_proj(x).chunk(2, dim=-1)
        xin = F.silu(self.conv(xin.permute(0, 3, 1, 2)))
        x1 = xin.reshape(b, -1, L)
        x2 = xin.transpose(2, 3).reshape(b, -1, L)
        xs = torch.stack([x1, x2], 1)
        xs = torch.cat([xs, xs.flip(-1)], 1)
        dbl = torch.einsum("bkdl,kcd->bkcl", xs, self.x_proj_w)
        dts, Bs, Cs = torch.split(dbl, [self.R, self.N, self.N], dim=2)
        dts = torch.einsum("bkrl,kdr->bkdl", dts, self.dt_proj_w)
        ys = self.scan(xs, dts, Bs, Cs)
        y = (ys[:, 0] + ys[:, 2].flip(-1)
             + ys[:, 1].reshape(b, -1, w, h).transpose(2, 3).reshape(b, -1, L)
             + ys[:, 3].flip(-1).reshape(b, -1, w, h).transpose(2, 3).reshape(b, -1, L))
        y = self.norm(y.transpose(1, 2)).reshape(b, h, w, -1)
        return self.out_proj(y * F.silu(z))


class VSSBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.ss = SS2D(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x):
        x = x + self.ss(self.n1(x))
        return x + self.mlp(self.n2(x))


class VMamba(nn.Module):
    """Conv stem (1/4) -> VSS stage at 1/8 -> VSS stage at 1/16 -> light FPN decoder."""
    def __init__(self, in_ch=8, n_cls=2, dims=(32, 48, 96), depths=(2, 2), dec=64):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_ch, dims[0], 4, 4),
                                  nn.BatchNorm2d(dims[0]), nn.GELU())
        self.d1, self.n1 = nn.Conv2d(dims[0], dims[1], 3, 2, 1), nn.LayerNorm(dims[1])
        self.s1 = nn.Sequential(*[VSSBlock(dims[1]) for _ in range(depths[0])])
        self.d2, self.n2 = nn.Conv2d(dims[1], dims[2], 3, 2, 1), nn.LayerNorm(dims[2])
        self.s2 = nn.Sequential(*[VSSBlock(dims[2]) for _ in range(depths[1])])
        self.proj = nn.ModuleList([nn.Conv2d(d, dec, 1) for d in dims])
        self.fuse = cbr(dec * 3, dec, 1)
        self.out = nn.Conv2d(dec, n_cls, 1)

    def forward(self, x):
        size = x.shape[2:]
        f0 = self.stem(x)
        t = self.s1(self.n1(self.d1(f0).permute(0, 2, 3, 1)))
        f1 = t.permute(0, 3, 1, 2)
        t = self.s2(self.n2(self.d2(f1).permute(0, 2, 3, 1)))
        f2 = t.permute(0, 3, 1, 2)
        s0 = f0.shape[2:]
        outs = [up_to(p(f), s0) for p, f in zip(self.proj, (f0, f1, f2))]
        return up_to(self.out(self.fuse(torch.cat(outs, 1))), size)


MODELS = {"U-Net++": UNetPP, "DeepLabV3+": DeepLabV3Plus, "DANet": DANet,
          "SegFormer": SegFormer, "HRNet": HRNet, "VMamba": VMamba}


# =============================================================================
# Train / evaluate
# =============================================================================
def seg_loss(logits, y):
    ce = F.cross_entropy(logits, y.long(), ignore_index=IGNORE)
    valid = (y != IGNORE).float()
    p = torch.softmax(logits, 1)[:, 1] * valid
    t = (y == 1).float() * valid
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    return ce + dice


def batches(X, Y, idx, bs, shuffle, rng):
    idx = np.array(idx)
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        sel = np.sort(idx[i:i + bs])
        yield (torch.from_numpy(X[sel].astype(np.float32)),
               torch.from_numpy(Y[sel]))


def augment(x, y):
    if random.random() < 0.5:
        x, y = x.flip(-1), y.flip(-1)
    if random.random() < 0.5:
        x, y = x.flip(-2), y.flip(-2)
    k = random.randint(0, 3)
    if k:
        x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
    return x, y


@torch.no_grad()
def val_loss(model, X, Y, bs):
    model.eval()
    tot, n = 0.0, 0
    for xb, yb in batches(X, Y, range(len(Y)), bs, False, None):
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        if (yb != IGNORE).any():
            tot += seg_loss(model(xb), yb).item() * len(yb)
            n += len(yb)
    return tot / max(n, 1)


def train(model, data, args, tag, seed):
    Xtr, Ytr, Xva, Yva = data
    model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(seed)
    best, best_state, bad = float("inf"), None, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        run, n, t0 = 0.0, 0, time.time()
        for xb, yb in batches(Xtr, Ytr, range(len(Ytr)), args.batch_size, True, rng):
            if len(yb) < 2:
                continue
            xb, yb = augment(xb.to(DEVICE), yb.to(DEVICE))
            opt.zero_grad(set_to_none=True)
            loss = seg_loss(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += loss.item() * len(yb)
            n += len(yb)
        vl = val_loss(model, Xva, Yva, args.batch_size)
        print(f"  [{tag}] epoch {ep:02d}/{args.epochs} train={run / max(n, 1):.4f} "
              f"val={vl:.4f} ({time.time() - t0:.0f}s)")
        if vl < best:
            best, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print(f"  [{tag}] early stop")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


N_BINS = 4000


def auc_from_hist(pos, neg):
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    neg_below = np.cumsum(neg) - neg
    return float((pos * (neg_below + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))


def roc_from_hist(pos, neg):
    tp = np.cumsum(pos[::-1])
    fp = np.cumsum(neg[::-1])
    return np.r_[0, fp / max(fp[-1], 1)], np.r_[0, tp / max(tp[-1], 1)]


@torch.no_grad()
def evaluate(model, X, Y, bs):
    model.eval()
    tp = fp = fn = tn = 0
    pos_h, neg_h = np.zeros(N_BINS), np.zeros(N_BINS)
    for xb, yb in batches(X, Y, range(len(Y)), bs, False, None):
        prob = torch.softmax(model(xb.to(DEVICE)), 1)[:, 1].cpu().numpy()
        y = yb.numpy()
        valid = y != IGNORE
        pv, yv = prob[valid], y[valid]
        pred = pv >= 0.5
        tp += int((pred & (yv == 1)).sum())
        fp += int((pred & (yv == 0)).sum())
        fn += int((~pred & (yv == 1)).sum())
        tn += int((~pred & (yv == 0)).sum())
        bins = np.minimum((pv * N_BINS).astype(np.int64), N_BINS - 1)
        pos_h += np.bincount(bins[yv == 1], minlength=N_BINS)
        neg_h += np.bincount(bins[yv == 0], minlength=N_BINS)
    tot = tp + fp + fn + tn
    div = lambda a, b: 100.0 * a / b if b else 0.0
    return {"accuracy": div(tp + tn, tot), "precision": div(tp, tp + fp),
            "recall": div(tp, tp + fn), "f1": div(2 * tp, 2 * tp + fp + fn),
            "iou": div(tp, tp + fp + fn), "auc": auc_from_hist(pos_h, neg_h)}, (pos_h, neg_h)


@torch.no_grad()
def time_inference_ms(model, X, n=100, warmup=10):
    model.eval()
    xs = torch.from_numpy(X[:n].astype(np.float32))
    sync = torch.cuda.synchronize if DEVICE.type == "cuda" else (lambda: None)
    for i in range(min(warmup, len(xs))):
        model(xs[i:i + 1].to(DEVICE))
    sync()
    ts = []
    for i in range(len(xs)):
        t0 = time.perf_counter()
        model(xs[i:i + 1].to(DEVICE))
        sync()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(ts))


# =============================================================================
# Reporting
# =============================================================================
def summarise(rows, order):
    cols = [("accuracy", "Accuracy (%)", 2), ("precision", "Precision (%)", 2),
            ("recall", "Recall (%)", 2), ("f1", "F1-Score (%)", 2), ("auc", "AUC", 4),
            ("infer_ms", "Inference Time (ms)", 2), ("iou", "IoU (%)", 2)]
    lines = ["| Model | " + " | ".join(c[1] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for m in order:
        rs = [r for r in rows if r["model"] == m]
        if not rs:
            continue
        cells = []
        for key, _, dp in cols:
            v = np.array([r[key] for r in rs], float)
            cells.append(f"{v.mean():.{dp}f}" + (f" ± {v.std():.{dp}f}" if len(rs) > 1 else ""))
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def save_roc(hists, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 5.5))
    for name, (pos, neg) in hists.items():
        fpr, tpr = roc_from_hist(pos, neg)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc_from_hist(pos, neg):.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("Test-set pixel ROC")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="folder with (or above) images/, label/, split/")
    ap.add_argument("--output_dir", default="segmentation_results")
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--n_ch", type=int, default=8)
    ap.add_argument("--tile", type=int, default=128, help="tile size, multiple of 32")
    ap.add_argument("--flood_values", nargs="+", type=float, default=[1])
    ap.add_argument("--ignore_values", nargs="+", type=float, default=[-1])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--max_images", type=int, default=0, help="debug: images per split")
    args = ap.parse_args()
    if args.tile % 32:
        raise SystemExit("--tile must be a multiple of 32")

    root = find_root(args.root)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Device: {DEVICE} | dataset root: {root}")

    img_idx, lab_idx = index_dir(root / "images"), index_dir(root / "label")
    splits = {}
    for s in ("train", "val", "test"):
        pairs = resolve_pairs(read_split_ids(root / "split" / f"{s}.txt"), img_idx, lab_idx)
        splits[s] = pairs[:args.max_images] if args.max_images else pairs
    mean, std = channel_stats([p[0] for p in splits["train"]], args.n_ch)
    print("channel mean:", np.round(mean, 3), "\nchannel std :", np.round(std, 3))

    kw = dict(tile=args.tile, n_ch=args.n_ch, flood_values=args.flood_values,
              ignore_values=args.ignore_values)
    Xtr, Ytr = build_split(splits["train"], mean, std, drop_empty=True, name="train", **kw)
    Xva, Yva = build_split(splits["val"], mean, std, drop_empty=True, name="val", **kw)
    Xte, Yte = build_split(splits["test"], mean, std, drop_empty=True, name="test", **kw)

    rows, hists = [], {}
    for seed in args.seeds:
        for name in args.models:
            set_seed(seed)
            model = MODELS[name](in_ch=args.n_ch)
            n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"\n=== {name} | seed {seed} | {n_par / 1e6:.3f} M params ===")
            model = train(model, (Xtr, Ytr, Xva, Yva), args, name, seed)
            met, hist = evaluate(model, Xte, Yte, args.batch_size)
            met.update(model=name, seed=seed, params_M=n_par / 1e6,
                       infer_ms=time_inference_ms(model, Xte), device=str(DEVICE),
                       tile=args.tile)
            print("  ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in met.items()})
            rows.append(met)
            if seed == args.seeds[0]:
                hists[name] = hist

    with open(out / "segmentation_metrics.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    table = summarise(rows, args.models)
    (out / "segmentation_table.md").write_text(table + "\n", encoding="utf-8")
    save_roc(hists, out / "roc_comparison.png")
    json.dump({**vars(args), "device": str(DEVICE)}, open(out / "run_configuration.json", "w"),
              indent=2)
    print("\n" + table)
    print(f"\nInference time = mean ms per {args.tile}x{args.tile} tile, batch size 1, "
          f"device={DEVICE}\nSaved to {out.resolve()}")


if __name__ == "__main__":
    main()
