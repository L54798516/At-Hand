"""
metrics.py — 评价指标
======================
Hits@k   正例排名进入前 k 的堆占比
MRR      正例排名倒数的均值
精确率-覆盖率   弃答能力（覆盖多少堆时精确率多少）
"""
import numpy as np


def ranks_from_scores(scores):
    """按分数降序返回每个候选的排名（1 起）"""
    order = np.argsort(-scores)
    r = np.empty(len(scores), int)
    r[order] = np.arange(1, len(scores) + 1)
    return r


def hits_at_k(ranks, ks=(1, 5, 10)):
    r = np.asarray(ranks)
    return {f'hits@{k}': float((r <= k).mean()) for k in ks}


def mrr(ranks):
    return float((1.0 / np.asarray(ranks)).mean())


def summarize(ranks, ks=(1, 5, 10)):
    r = np.asarray(ranks)
    out = {'n': int(len(r)), 'mrr': mrr(r)}
    out.update(hits_at_k(r, ks))
    return out


def random_baseline(pile_size, ks=(1, 5, 10)):
    """随机猜测的期望命中率"""
    return {f'hits@{k}': min(k, pile_size - 1) / (pile_size - 1) for k in ks}


def precision_coverage(confidence, correct, levels=(0.3, 0.5, 0.7, 0.9, 1.0)):
    """
    按置信度降序，报告各覆盖率下的精确率。
    confidence : [N]  置信度（越大越可信）
    correct    : [N]  0/1 是否正确
    """
    order = np.argsort(-np.asarray(confidence))
    c = np.asarray(correct)[order]
    out = []
    for lv in levels:
        k = max(1, int(round(lv * len(c))))
        out.append((lv, float(c[:k].mean())))
    return out


def coverage_at_precision(confidence, correct, target=0.95):
    """达到目标精确率时的最大覆盖率"""
    order = np.argsort(-np.asarray(confidence))
    c = np.asarray(correct)[order]
    cum = np.cumsum(c) / np.arange(1, len(c) + 1)
    ok = np.where(cum >= target)[0]
    if len(ok) == 0:
        return 0.0, 0.0
    k = ok[-1] + 1
    return k / len(c), float(cum[k - 1])


def bootstrap_ci(values, groups=None, n_boot=10000, seed=42):
    """
    按组聚类 bootstrap 的 95% 置信区间。
    groups 为 None 时按样本独立重采样。
    """
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)

    if groups is None:
        idx = [np.arange(len(values))]
    else:
        uniq = {}
        for i, g in enumerate(groups):
            uniq.setdefault(g, []).append(i)
        idx = [np.array(v) for v in uniq.values()]

    means = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(idx), len(idx))
        sel = np.concatenate([idx[p] for p in pick])
        means.append(values[sel].mean())
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)
