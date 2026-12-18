"""弃答能力：精确率-覆盖率曲线。

python 7_abstention.py --piles benchmarks/piles.json --cache benchmarks/cache \
    --feat_file feat_convnext_t512.npy --scales 50,100,200
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from dunhuang.evaluate import FeatureStore
from dunhuang.method import removal_score, score_margin
from dunhuang.metrics import precision_coverage, coverage_at_precision, ranks_from_scores
from dunhuang.piles import load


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

    for s in [int(x) for x in args.scales.split(',')]:
        conf, correct = [], []
        for pile in piles:
            cands = ([pile['target']] + pile['distractors'])[:s - 1]
            try:
                q = store.get(pile['query'])
                C = store.X[store.ids(cands)]
            except KeyError:
                continue
            sc = removal_score(q, C, frac=args.frac)
            conf.append(score_margin(sc))
            correct.append(int(np.argmax(sc) == 0))

        cov95, prec95 = coverage_at_precision(conf, correct, 0.95)
        print(f'\n堆大小 {s}   piles={len(correct)}')
        print(f'  达 95% 精确率时覆盖率 {cov95:.1%}（实际 {prec95:.4f}）')
        for lv, p in precision_coverage(conf, correct):
            print(f'  覆盖 {lv:.0%} 时精确率 {p:.4f}')


if __name__ == '__main__':
    main()
