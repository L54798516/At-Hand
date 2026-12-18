"""对比：不同编码器，原始余弦 vs 本文方法（检验方法是否与编码器无关）。

python 4_compare_encoders.py --piles benchmarks/piles.json --cache benchmarks/cache \
    --encoders dinov2,resnet18,convnext_t512 --scales 50,100,200
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dunhuang.evaluate import FeatureStore, evaluate
from dunhuang.method import removal_score, raw_score
from dunhuang.metrics import summarize
from dunhuang.piles import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--piles', required=True)
    ap.add_argument('--cache', default='benchmarks/cache')
    ap.add_argument('--encoders', default='dinov2,resnet18,convnext_t,convnext_t512,swin_t,vit_b16,densenet121')
    ap.add_argument('--scales', default='50,100,200')
    ap.add_argument('--frac', type=float, default=0.05)
    args = ap.parse_args()

    piles = load(args.piles)
    scales = [int(x) for x in args.scales.split(',')]

    for name in [e.strip() for e in args.encoders.split(',')]:
        try:
            store = FeatureStore(args.cache, f'feat_{name}.npy')
        except FileNotFoundError:
            print(f'{name:<18}(特征缺失，跳过)')
            continue
        for s in scales:
            print(f'--- {name}  scale={s} ---')
            print(f'{"编码器":<18}{"方法":<12}{"Hits@1":>9}{"Hits@5":>9}{"Hits@10":>9}{"MRR":>9}')
            print('-' * 72)
            for label, fn in [('原始余弦', raw_score),
                              ('剔除(本文)', lambda q, C: removal_score(q, C, frac=args.frac))]:
                m = summarize(evaluate(piles, store, fn, scale=s))
                print(f'{name:<18}{label:<12}{m["hits@1"]:>9.4f}{m["hits@5"]:>9.4f}'
                      f'{m["hits@10"]:>9.4f}{m["mrr"]:>9.4f}')
            print()


if __name__ == '__main__':
    main()
