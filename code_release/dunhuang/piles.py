"""
piles.py — 检索堆构建
======================
每个堆 = 1 张查询 + 1 张已知同源 + N 张孤片干扰。

关键约束
--------
1. 正样本对来自配对表（人工确认的缀合关系）
2. 干扰项只从孤片池取，保证堆内没有第二个同源候选
3. 正样本所在【卷】的全部碎片都要排除：
   同一卷可能贡献多对，把同卷的其它碎片当干扰会造成假阴性
"""
import csv
import json
import re
from pathlib import Path
from collections import defaultdict


def scroll_of(filename: str) -> str:
    """从 'X_f1.png' 提取卷标识 'X'"""
    stem = Path(filename).stem
    m = re.match(r'^(.*)_f\d+$', stem)
    return m.group(1) if m else stem


def read_pairs(csv_path, id_a='id_A', id_b='id_B'):
    """读取配对表，返回 [(a, b), ...]"""
    pairs = []
    with open(csv_path, encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            a, b = row.get(id_a, '').strip(), row.get(id_b, '').strip()
            if a and b:
                pairs.append((a, b))
    return pairs


def build_piles(joined_dir, isolated_dir, pairs,
                n_distractors=198, seed=42, validate=True):
    """
    构建检索堆。

    参数
    ----
    joined_dir    : 缀合碎片目录
    isolated_dir  : 孤片目录
    pairs         : [(id_A, id_B), ...]，id 为不含扩展名的文件名
    n_distractors : 每堆干扰项数量（存全部，评估时按需截取）
    seed          : 随机种子

    返回
    ----
    piles : list of dict
    """
    import random
    rng = random.Random(seed)
    joined_dir, isolated_dir = Path(joined_dir), Path(isolated_dir)

    # 按卷分组
    scroll_groups = defaultdict(set)
    for f in joined_dir.glob('*.png'):
        scroll_groups[scroll_of(f.name)].add(f.name)

    isolated = sorted(f.name for f in isolated_dir.glob('*.png'))
    if n_distractors > len(isolated):
        raise ValueError(f'干扰项需求 {n_distractors} 超过孤片总数 {len(isolated)}')

    piles, missing = [], 0
    for idx, (a, b) in enumerate(pairs):
        fa, fb = joined_dir / f'{a}.png', joined_dir / f'{b}.png'
        if validate and (not fa.exists() or not fb.exists()):
            missing += 1
            continue

        sa = scroll_of(f'{a}.png')
        excluded = scroll_groups[sa]                      # 同卷全部碎片
        pool = [x for x in isolated if x not in excluded]

        distractors = rng.sample(pool, n_distractors)
        piles.append({
            'pile_id': idx,
            'query': f'joined/{a}.png',
            'target': f'joined/{b}.png',
            'distractors': [f'isolated/{x}' for x in distractors],
            'query_scroll': sa,
            'pair_key': f'{a}||{b}',
        })

    if missing:
        print(f'警告：{missing} 对文件缺失，已跳过')
    return piles


def save(piles, out_path):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(piles, f, ensure_ascii=False, indent=1)


def load(in_path):
    with open(in_path, encoding='utf-8') as f:
        return json.load(f)


def stats(piles):
    scrolls = {p.get('query_scroll', p.get('scroll')) for p in piles}
    return {'piles': len(piles), 'scrolls': len(scrolls),
            'distractors_per_pile': len(piles[0]['distractors']) if piles else 0}
