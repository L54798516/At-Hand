"""对比：领域经典方法（RootSIFT-VLAD、BoB-Chamfer、BoB-OT）。

python 5_compare_domain.py --piles benchmarks/piles.json --data_root /data \
    --cache benchmarks/cache --scales 50,100,200
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import cv2
import torch
from tqdm import tqdm

from dunhuang.evaluate import FeatureStore
from dunhuang.features import read_rgb, to_tensor, extract_patches
from dunhuang.metrics import summarize, ranks_from_scores
from dunhuang.piles import load


def rootsift(fp, sift, max_kp=64):
    rgb = read_rgb(fp)
    if rgb is None:
        return None
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    kp, des = sift.detectAndCompute(g, None)
    if des is None or len(des) == 0:
        return None
    if len(des) > max_kp:
        des = des[np.argsort([-k.response for k in kp])[:max_kp]]
    des = des.astype(np.float32)
    des = des / (des.sum(1, keepdims=True) + 1e-7)
    return np.sqrt(des)


def vlad_encode(des, centers):
    if des is None:
        return np.zeros(centers.size, np.float32)
    a = ((des[:, None, :] - centers[None]) ** 2).sum(-1).argmin(1)
    v = np.zeros_like(centers)
    for i in range(len(a)):
        v[a[i]] += des[i] - centers[a[i]]
    v = v.reshape(-1)
    v = np.sign(v) * np.sqrt(np.abs(v))
    return v / (np.linalg.norm(v) + 1e-8)


def chamfer(A, B):
    d = torch.cdist(A, B)
    return -0.5 * (d.min(1).values.mean() + d.min(0).values.mean())


def sinkhorn(A, B, eps=0.05, iters=20):
    d = torch.cdist(A, B)
    K = torch.exp(-d / eps)
    n, m = K.shape
    u = torch.full((n,), 1 / n, device=K.device)
    v = torch.full((m,), 1 / m, device=K.device)
    for _ in range(iters):
        v = 1 / (m * (K.t() @ u) + 1e-8)
        u = 1 / (n * (K @ v) + 1e-8)
    return -((u[:, None] * K * v[None, :]) * d).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--piles', required=True)
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--cache', default='benchmarks/cache')
    ap.add_argument('--scales', default='50,100,200')
    ap.add_argument('--vlad_k', type=int, default=64)
    ap.add_argument('--n_patch', type=int, default=64)
    ap.add_argument('--dinov2_dir', default=None)
    ap.add_argument('--methods', default='rootsift_vlad,bob_chamfer,bob_ot')
    args = ap.parse_args()

    piles = load(args.piles)
    cd = Path(args.cache)
    with open(cd / 'paths.json', encoding='utf-8') as f:
        paths = json.load(f)
    methods = [m.strip() for m in args.methods.split(',')]
    scales = [int(x) for x in args.scales.split(',')]

    # RootSIFT-VLAD
    if 'rootsift_vlad' in methods:
        cache_fp = cd / f'vlad_{args.vlad_k}.npy'
        if cache_fp.exists():
            feat = np.load(cache_fp)
        else:
            from sklearn.cluster import KMeans
            sift = cv2.SIFT_create()
            desc = {i: rootsift(Path(args.data_root) / r, sift)
                    for i, r in enumerate(tqdm(paths, desc='SIFT'))}
            all_d = np.concatenate([d for d in desc.values() if d is not None])
            if len(all_d) > 40000:
                all_d = all_d[np.random.default_rng(0).choice(len(all_d), 40000, replace=False)]
            centers = KMeans(n_clusters=args.vlad_k, random_state=0, n_init=3).fit(all_d).cluster_centers_
            feat = np.stack([vlad_encode(desc[i], centers) for i in sorted(desc)])
            feat /= (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-8)
            np.save(cache_fp, feat)
        store = _ArrayStore(paths, feat)
        for s in scales:
            print(f'RootSIFT-VLAD scale={s}', summarize(_run(piles, store, lambda q, C: C @ q, s)))

    # BoB
    dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    patch_fp = cd / 'patches.npy'
    if patch_fp.exists():
        patches = np.load(patch_fp)
    else:
        patches = extract_patches(paths, args.data_root, dev, args.dinov2_dir)
        np.save(patch_fp, patches)
    for key, fn, label in [('bob_chamfer', chamfer, 'BoB-Chamfer'),
                           ('bob_ot', sinkhorn, 'BoB-OT')]:
        if key not in methods:
            continue
        rng = np.random.default_rng(0)
        rs = {s: [] for s in scales}
        for pile in tqdm(piles, desc=label):
            cands = [pile['target']] + pile['distractors']
            qi = paths.index(pile['query'])
            ci = [paths.index(c) for c in cands]
            sel = np.sort(rng.choice(patches.shape[1], min(args.n_patch, patches.shape[1]), replace=False))
            A = torch.as_tensor(patches[qi][sel].astype(np.float32), device=dev)
            with torch.no_grad():
                sc = np.array([float(fn(A, torch.as_tensor(patches[c][sel].astype(np.float32), device=dev)))
                               for c in ci])
            for s in scales:
                ss = sc[:s - 1]
                rs[s].append(int(np.where(np.argsort(-ss) == 0)[0][0]) + 1)
        for s in scales:
            print(f'{label} scale={s}', summarize(rs[s]))


class _ArrayStore:
    def __init__(self, paths, X):
        self.paths, self.X = paths, X
        self.idx = {p: i for i, p in enumerate(paths)}
    def get(self, rel): return self.X[self.idx[rel]]
    def ids(self, rels): return [self.idx[r] for r in rels]


def _run(piles, store, fn, scale):
    from dunhuang.evaluate import evaluate
    return evaluate(piles, store, fn, scale=scale)


if __name__ == '__main__':
    main()
