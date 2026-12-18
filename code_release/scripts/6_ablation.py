"""消融：不同堆内适配方式的对比。

python 6_ablation.py --piles benchmarks/piles.json --cache benchmarks/cache \
    --feat_file feat_convnext_t512.npy --scales 50,100,200
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dunhuang.evaluate import FeatureStore, evaluate
from dunhuang.method import raw_score, center_score, removal_score
from dunhuang.metrics import summarize
from dunhuang.piles import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--piles', required=True)
    ap.add_argument('--cache', default='benchmarks/cache')
    ap.add_argument('--feat_file', default='feat_convnext_t512.npy')
    ap.add_argument('--scales', default='50,100,200')
    ap.add_argument('--frac', type=float, default=0.05,
                    help='剔除的共有方向占比：k = ceil(n * frac)')
    args = ap.parse_args()

    piles = load(args.piles)
    store = FeatureStore(args.cache, args.feat_file)

    variants = [
        ('无适配（绝对坐标）', raw_score),
        ('+ 本堆中心化', center_score),
        ('+ 剔除共有方向（本文）', lambda q, C: removal_score(q, C, frac=args.frac)),
    ]

    for s in [int(x) for x in args.scales.split(',')]:
        print(f'\n{"="*70}\n堆大小 {s}')
        print(f'{"配置":<26}{"Hits@1":>9}{"Hits@5":>9}{"Hits@10":>9}{"MRR":>9}')
        print('-' * 70)
        for name, fn in variants:
            m = summarize(evaluate(piles, store, fn, scale=s))
            print(f'{name:<26}{m["hits@1"]:>9.4f}{m["hits@5"]:>9.4f}'
                  f'{m["hits@10"]:>9.4f}{m["mrr"]:>9.4f}')


if __name__ == '__main__':
    main()
