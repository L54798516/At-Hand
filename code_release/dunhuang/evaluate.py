"""
evaluate.py — 评估流程
=======================
统一入口：给定堆列表与特征矩阵，按指定打分函数计算每个堆中正例的排名。
"""
import json
from pathlib import Path
import numpy as np

from .metrics import ranks_from_scores


class FeatureStore:
    """按相对路径索引的特征矩阵（自动 L2 归一化）"""

    def __init__(self, cache_dir, name='features'):
        cd = Path(cache_dir)
        with open(cd / 'paths.json', encoding='utf-8') as f:
            self.paths = json.load(f)
        self.idx = {p: i for i, p in enumerate(self.paths)}
        fp = cd / (name if name.endswith('.npy') else f'{name}.npy')
        X = np.load(fp).astype(np.float32)
        self.X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)

    def get(self, rel):
        return self.X[self.idx[rel]]

    def ids(self, rels):
        return [self.idx[r] for r in rels]


def evaluate(piles, store, score_fn, scale=200):
    """返回每个堆中正例的排名列表"""
    ranks = []
    for pile in piles:
        cands = ([pile['target']] + pile['distractors'])[:scale - 1]
        try:
            q = store.get(pile['query'])
            ids = store.ids(cands)
        except KeyError:
            continue
        r = ranks_from_scores(score_fn(q, store.X[ids]))
        ranks.append(int(r[0]))
    return ranks
