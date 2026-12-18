"""提取视觉特征并缓存。

python 2_extract_features.py --piles benchmarks/piles.json --data_root /data \
    --encoder convnext_t512 --cache benchmarks/cache
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from dunhuang.features import extract_encoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--piles', required=True)
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--encoder', default='convnext_t512')
    ap.add_argument('--cache', default='benchmarks/cache')
    ap.add_argument('--dinov2_dir', default=None, help='DINOv2 本地权重目录')
    ap.add_argument('--batch', type=int, default=32)
    args = ap.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    cd = Path(args.cache); cd.mkdir(parents=True, exist_ok=True)

    with open(args.piles, encoding='utf-8') as f:
        piles = json.load(f)
    paths = sorted({p for pl in piles
                    for p in [pl['query'], pl['target'], *pl['distractors']]})
    print(f'{len(piles)} 个堆，{len(paths)} 张唯一碎片，编码器 {args.encoder}')

    with open(cd / 'paths.json', 'w', encoding='utf-8') as f:
        json.dump(paths, f, ensure_ascii=False)

    feat = extract_encoder(args.encoder, paths, args.data_root, device,
                           batch=args.batch, dinov2_dir=args.dinov2_dir)
    out = cd / f'feat_{args.encoder}.npy'
    np.save(out, feat)
    print(f'特征维度 {feat.shape[1]} → {out}')


if __name__ == '__main__':
    main()
