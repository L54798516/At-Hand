"""构建检索堆索引。

python 1_build_piles.py --pairs /data/pairs.csv --joined /data/joined \
    --isolated /data/isolated --out benchmarks/piles.json
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dunhuang.piles import read_pairs, build_piles, save, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', required=True, help='配对表 csv（含 id_A, id_B 列）')
    ap.add_argument('--joined', required=True, help='缀合碎片目录')
    ap.add_argument('--isolated', required=True, help='孤片目录')
    ap.add_argument('--n_distractors', type=int, default=198)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default='benchmarks/piles.json')
    args = ap.parse_args()

    pairs = read_pairs(args.pairs)
    print(f'配对表: {len(pairs)} 对')
    piles = build_piles(args.joined, args.isolated, pairs,
                        n_distractors=args.n_distractors, seed=args.seed)
    save(piles, args.out)
    s = stats(piles)
    print(f'生成 {s["piles"]} 个堆，涉及 {s["scrolls"]} 个卷，'
          f'每堆 {s["distractors_per_pile"]} 个干扰项')
    print(f'→ {args.out}')


if __name__ == '__main__':
    main()
