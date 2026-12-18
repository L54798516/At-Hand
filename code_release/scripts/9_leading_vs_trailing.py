"""方向对照消融（Table 3 的两个 control 行）。

同一 k = ceil(frac * n)，比较：
  raw              不做适配
  centre           只做本堆中心化（k = 0）
  remove-leading   剔除前 k 个主方向（CPR）
  remove-trailing  剔除后 k 个主方向（保留前部）
  keep-leading-k   只保留前 k 个主方向做余弦

python 9_leading_vs_trailing.py --piles data/piles_s42_d1.json --cache benchmarks/cache \
    --feat_file feat_convnext_t512.npy --scales 50,100,200 --frac 0.05
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from dunhuang.evaluate import FeatureStore
from dunhuang.method import raw_score, center_score, removal_score
from dunhuang.metrics import summarize
from dunhuang.piles import load


def norm(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def s_trailing(q, C, frac=0.05):
    mu = C.mean(0)
    Xc, qc = C - mu, q - mu
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = max(1, min(int(np.ceil(C.shape[0] * frac)), Vt.shape[0] - 1))
    Vt_tail = Vt[Vt.shape[0] - k:]
    Xr = Xc - (Xc @ Vt_tail.T) @ Vt_tail
    qr = qc - (qc @ Vt_tail.T) @ Vt_tail
    return norm(Xr) @ norm(qr)


def s_keep_leading(q, C, frac=0.05):
    mu = C.mean(0)
    Xc, qc = C - mu, q - mu
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = max(1, min(int(np.ceil(C.shape[0] * frac)), Vt.shape[0] - 1))
    Vk = Vt[:k]
    Xr = (Xc @ Vk.T) @ Vk
    qr = (qc @ Vk.T) @ Vk
    return norm(Xr) @ norm(qr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--piles', required=True)
    ap.add_argument('--cache', default='benchmarks/cache')
    ap.add_argument('--feat_file', default='feat_convnext_t512.npy')
    ap.add_argument('--scales', default='50,100,200')
    ap.add_argument('--frac', type=float, default=0.05)
    args = ap.parse_args()

    piles = load(args.piles)
    store = FeatureStore(args.cache, args.feat_file)
    variants = [
        ('raw', raw_score),
        ('centre', center_score),
        ('remove-leading (CPR)', lambda q, C: removal_score(q, C, frac=args.frac)),
        ('remove-trailing', lambda q, C: s_trailing(q, C, frac=args.frac)),
        ('keep-leading-k', lambda q, C: s_keep_leading(q, C, frac=args.frac)),
    ]

    for s in [int(x) for x in args.scales.split(',')]:
        print(f'\n{"="*70}\n堆大小 {s}   n={s - 1}   k={max(1, int(np.ceil((s - 1) * args.frac)))}')
        print(f'{"variant":<24}{"Hits@1":>9}{"Hits@5":>9}{"Hits@10":>9}{"MRR":>9}')
        for name, fn in variants:
            ranks = []
            for pile in piles:
                cands = ([pile['target']] + pile['distractors'])[:s - 1]
                try:
                    q = store.get(pile['query'])
                    C = store.X[store.ids(cands)]
                except KeyError:
                    continue
                sc = fn(q, C)
                ranks.append(int(np.where(np.argsort(-sc) == 0)[0][0]) + 1)
            m = summarize(ranks)
            print(f'{name:<24}{m["hits@1"]:>9.4f}{m["hits@5"]:>9.4f}'
                  f'{m["hits@10"]:>9.4f}{m["mrr"]:>9.4f}')


if __name__ == '__main__':
    main()
