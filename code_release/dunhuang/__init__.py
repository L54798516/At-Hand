"""
Candidate-pile redundancy removal for Dunhuang fragment retrieval.

公共接口：
    piles     构建检索堆
    features  图像预处理与特征提取
    method    检索方法
    metrics   评价指标
"""
from .method import removal_score, score_margin, should_answer

__all__ = ['removal_score', 'score_margin', 'should_answer']
