"""
method.py — 检索方法
=====================
主方法：removal_score（候选堆冗余方向剔除）

核心思想
--------
冻结编码器给出的是绝对表征。检索需要相对表征：先把【当前候选堆】里
所有碎片共有的变化方向识别出来剔除，再在残余空间比较，
才是在比"谁和谁同源"而不是"这批碎片彼此有多不同"。

与常规 PCA 用法相反：常规做法保留主成分做降维，本文丢弃主成分。
理由：主成分编码的是这批材料的共有结构（纸色、扫描基调），
而非区分同源的判别结构。

在 n ≪ d（候选数远小于维度）时，按方差倒数缩放尾部方向会放大估计噪声；
硬剔除不缩放任何方向。这是不做方差缩放的机制解释。

剔除多少个方向
--------------
k = ceil(n * frac)，frac 默认 0.05，即剔除候选数的 5%。
在堆大小 50/100/200 上，对应的 k 为 3/5/10，检索精度在三个规模上一致。
比例在 0.01~0.075 之间都稳健，0.15 开始明显下降。
"""
import numpy as np

K_FRAC_DEFAULT = 0.05          # 剔除候选数的 5% 个方向


def _cosine(X, q):
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    qn = q / (np.linalg.norm(q) + 1e-8)
    return Xn @ qn


# ---------------------------------------------------------------- 主方法

def removal_score(q, C, frac=K_FRAC_DEFAULT, k=None, var_thresh=None):
    """
    剔除本堆共有主方向后在残差空间计算相似度。

    参数
    ----
    q          : [d]      查询特征
    C          : [n, d]   候选堆特征（不含查询）
    frac       : float    剔除的共有方向占比，k = ceil(n * frac)
                          默认 0.05（论文取值）
    k          : int      直接指定剔除方向个数，覆盖 frac
    var_thresh : float    改用累计方差阈值定 k（对照设置）

    返回
    ----
    scores : [n]，越大越相似
    """
    C = np.asarray(C, dtype=np.float32)
    q = np.asarray(q, dtype=np.float32)
    n = C.shape[0]

    mu = C.mean(axis=0)
    Xc, qc = C - mu, q - mu
    if k is None and var_thresh is None and frac <= 0:
        return _cosine(Xc, qc)

    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    if k is None:
        if var_thresh is not None:
            cum = np.cumsum(S ** 2) / ((S ** 2).sum() + 1e-12)
            k = int(np.searchsorted(cum, var_thresh) + 1)
        else:
            k = max(1, int(np.ceil(n * frac)))
    k = max(1, min(int(k), Vt.shape[0] - 1))
    Vk = Vt[:k]

    Xr = Xc - (Xc @ Vk.T) @ Vk
    qr = qc - (qc @ Vk.T) @ Vk
    return _cosine(Xr, qr)


# ---------------------------------------------------------------- 弃答

def score_margin(scores):
    """置信度：首位与次位的分数差"""
    scores = np.asarray(scores)
    if len(scores) < 2:
        return float('inf')
    top2 = np.partition(scores, -2)[-2:]
    return float(np.max(top2) - np.min(top2))


def should_answer(scores, threshold):
    """分数间隔达到阈值才给出推荐"""
    return score_margin(scores) >= threshold


# ---------------------------------------------------------------- 对照方法

def raw_score(q, C):
    """不做任何适配：绝对坐标余弦"""
    return _cosine(np.asarray(C, np.float32), np.asarray(q, np.float32))


def center_score(q, C):
    """只做本堆中心化（一阶统计）"""
    return removal_score(q, C, frac=0.0)


def diag_score(q, C):
    """本堆逐维标准化（二阶统计，对角）"""
    C = np.asarray(C, np.float32)
    q = np.asarray(q, np.float32)
    mu, sd = C.mean(0), C.std(0) + 1e-8
    return _cosine((C - mu) / sd, (q - mu) / sd)
