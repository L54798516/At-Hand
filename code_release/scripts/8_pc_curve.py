"""弃答的完整精确率–覆盖率曲线（Fig. 5 / Table 5）。

对每个堆计算 CPR 分数、top-1 是否正确以及 margin = s_(1) - s_(2)，
按 margin 降序排列后给出每个覆盖率 k/N 的精确率。

python 8_pc_curve.py --piles data/piles_s42_d1.json --cache benchmarks/cache \
    --feat_file feat_convnext_t512.npy --scales 50,100,200 --frac 0.05 \
    --out pc_curves_s42.json
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from dunhuang.evaluate import FeatureStore
from dunhuang.method import removal_score, score_margin
from dunhuang.piles import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--piles', required=True)
    ap.add_argument('--cache', default='benchmarks/cache')
    ap.add_argument('--feat_file', default='feat_convnext_t512.npy')
    ap.add_argument('--scales', default='50,100,200')
    ap.add_argument('--frac', type=float, default=0.05)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    piles = load(args.piles)
    store = FeatureStore(args.cache, args.feat_file)
    out = {}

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

        conf = np.asarray(conf, float)
        correct = np.asarray(correct, int)
        order = np.argsort(-conf, kind='stable')
        c = correct[order]
        k = np.arange(1, len(c) + 1)
        precision = np.cumsum(c) / k
        coverage = k / len(c)

        def p_at(cov):
            kk = max(1, int(round(cov * len(c))))
            return float(c[:kk].mean())

        def cov_at(target):
            ok = np.where(precision >= target)[0]
            if len(ok) == 0:
                return 0.0, 0.0
            kk = int(ok[-1]) + 1
            return float(kk / len(c)), float(precision[kk - 1])

        print(f'\n堆大小 {s}   piles={len(c)}')
        print('  coverage 30/50/70/100% precision:',
              ' / '.join('%.4f' % p_at(x) for x in (0.3, 0.5, 0.7, 1.0)))
        for tgt in (0.95, 0.90):
            cov, prec = cov_at(tgt)
            print('  target precision %.0f%% -> coverage %.1f%% (observed %.4f)'
                  % (tgt * 100, cov * 100, prec))

        out[str(s)] = {
            'n_piles': int(len(c)),
            'coverage': coverage.tolist(),
            'precision': precision.tolist(),
            'margin_sorted': conf[order].tolist(),
            'correct_sorted': c.tolist(),
        }

    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(out, f, ensure_ascii=False)
        print('\nwrote', args.out)


if __name__ == '__main__':
    main()
