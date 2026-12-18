"""主方法：候选堆冗余方向剔除。扫描剔除比例，输出主结果表。

python 3_run_main.py --piles benchmarks/piles.json --cache benchmarks/cache \
    --feat_file feat_convnext_t512.npy --scales 50,100,200
"""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dunhuang.evaluate import FeatureStore, evaluate
from dunhuang.method import removal_score
from dunhuang.metrics import summarize, random_baseline
from dunhuang.piles import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--piles', required=True)
    ap.add_argument('--cache', default='benchmarks/cache')
    ap.add_argument('--feat_file', default='feat_convnext_t512.npy')
    ap.add_argument('--scales', default='50,100,200')
    ap.add_argument('--fracs', default='0.0,0.01,0.02,0.03,0.05,0.075,0.10,0.15')
    args = ap.parse_args()

    piles = load(args.piles)
    store = FeatureStore(args.cache, args.feat_file)
    scales = [int(s) for s in args.scales.split(',')]
    fracs = [float(t) for t in args.fracs.split(',')]

    print(f'堆数 {len(piles)}，特征 {args.feat_file}（{store.X.shape[1]} 维）')

    for s in scales:
        print(f'\n{"="*70}\n堆大小 {s}   随机基线 {random_baseline(s)}')
        print(f'{"剔除比例":<12}{"平均 k":>8}{"Hits@1":>9}{"Hits@5":>9}{"Hits@10":>9}{"MRR":>9}')
        print('-' * 70)
        for t in fracs:
            t0 = time.time()
            ranks = evaluate(piles, store, lambda q, C, t=t: removal_score(q, C, frac=t), scale=s)
            m = summarize(ranks)
            k = max(1, int(-(-(s - 1) * t // 1))) if t > 0 else 0
            print(f'{t:<12.3f}{k:>8d}{m["hits@1"]:>9.4f}{m["hits@5"]:>9.4f}'
                  f'{m["hits@10"]:>9.4f}{m["mrr"]:>9.4f}   ({time.time()-t0:.0f}s)')


if __name__ == '__main__':
    main()
