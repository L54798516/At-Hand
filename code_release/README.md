# At Hand: Candidate-Pile Referencing for Same-Source Retrieval of Dunhuang Manuscript Fragments

敦煌写本残片同源检索的免训练方法。不训练、不微调，只改变检索时的比较方式。

## 方法

```
冻结编码器（ConvNeXt-T，512×512 输入，768 维）
    ↓
候选堆中心化
    ↓
主成分分解，剔除前 k 个方向（k = ⌈n × 0.05⌉，即候选数的 5%）
    ↓
残差空间余弦排序
    ↓
首位与次位分数间隔低于阈值时弃答
```

**为什么剔除而不是保留。** 常规 PCA 用于检索时保留主成分做降维。本文相反：主成分编码的是这批碎片**共有的**变化方向（纸色、扫描基调），而不是区分同源的判别结构，因此应当剔除。

**为什么不做方差缩放。** 候选数 n 远小于特征维度 d（典型 199 vs 768）时，样本协方差的尾部特征值是估计噪声。按 $1/\sqrt{\lambda}$ 对这些方向做缩放会放大噪声；硬剔除不缩放任何方向。

**剔除多少。** k = ⌈n × 0.05⌉。堆大小 49/99/199 时分别剔除 3/5/10 个方向，三档精度一致（Hits@1 ≈ 94.5）。比例在 0.01~0.075 之间都稳健，0.15 开始明显下降。

## 结果（200 档，300 个真实缀合对）

| 指标 | 本文 | 最强外部基线 | 提升 |
|---|---|---|---|
| Hits@1 | **94.67** | 76.00 | +18.67 |
| Hits@5 | **98.00** | 85.00 | +13.00 |
| Hits@10 | **99.33** | 86.33 | +13.00 |
| 覆盖 70% 时精确率 | **100%** | — | 标准检索无此能力 |

随机基线：Hits@1 = 0.50%，Hits@5 = 2.51%。

**方法普适性**：在 7 个冻结编码器、三档规模上，剔除带来的 Hits@5 增益为 +4.66 ~ +16.33，无一例外（下表为 200 设置下的数值）。

| 编码器 | 原始 Hits@5 | 剔除 Hits@5 | 增益 |
|---|---|---|---|
| ConvNeXt-T (512) | 85.00 | **98.00** | +13.00 |
| ConvNeXt-T (224) | 75.67 | 90.33 | +14.66 |
| DINOv2 ViT-S | 75.67 | 90.33 | +14.66 |
| Swin-T | 73.00 | 89.00 | +16.00 |
| ViT-B/16 | 76.33 | 88.00 | +11.67 |
| DenseNet-121 | 67.67 | 80.67 | +13.00 |
| ResNet-18 | 62.67 | 79.00 | +16.33 |

**消融（200 档，Hits@1 / Hits@5）**

| 配置 | Hits@1 | Hits@5 |
|---|---|---|
| 无适配（绝对坐标） | 76.00 | 85.00 |
| + 本堆中心化 | 79.00 | 88.00 |
| **+ 剔除共有方向（本文）** | **94.67** | **98.00** |

方向对照（同一 k，200 设置）：`remove-trailing` 的 Hits@1 为 79.00%（与只做中心化相同），`keep-leading-k` 仅为 54.33%，`remove-leading`（CPR）为 94.67%。三档完整结果见 `scripts/9_leading_vs_trailing.py`。

`6_ablation.py` 输出三档规模（50/100/200）下的消融结果。

## 目录结构

```
dunhuang/
  piles.py       检索堆构建（含同卷整体排除）
  features.py    图像预处理、视觉编码器、行款签名、纸质特征
  method.py      主方法与各对照方法
  metrics.py     Hits@k、MRR、精确率-覆盖率、聚类 bootstrap
  evaluate.py    评估流程

scripts/
  1_build_piles.py       建堆
  2_extract_features.py  特征提取与缓存
  3_run_main.py          主结果（剔除比例扫描）
  4_compare_encoders.py  编码器对比（主表 + 普适性表）
  5_compare_domain.py    领域方法对比（RootSIFT-VLAD、BoB）
  6_ablation.py          消融：无适配 → 中心化 → 剔除（三档规模）
  7_abstention.py        弃答能力（固定覆盖率/目标精确率）
  8_pc_curve.py          弃答完整精确率–覆盖率曲线（Fig. 5 / Table 5）
  9_leading_vs_trailing.py  方向对照：删前 k / 删后 k / 只保留前 k（Table 3 两个 control 行）

data/
  piles_s42_d1.json    300 个检索堆索引（随仓库提供）
  README.md            数据格式与影像获取说明
  joined/              缀合碎片影像（自行放置）
  isolated/            孤片影像（自行放置）
```

## 安装

```bash
pip install -r requirements.txt
```

## 数据准备

**已随仓库提供：`data/piles_s42_d1.json`** —— 本文的 300 个检索堆索引（seed=42）。
它只存相对路径，不含影像。

**影像需自行获取**（见 `data/README.md`），按以下结构放置：

```
data/pairs.csv      含 id_A, id_B 列
data/joined/        缀合碎片（命名 {卷标识}_f{N}.png）
data/isolated/      孤片
```

有了影像与 `data/piles_s42_d1.json` 可以直接进入「复现」第 2 步，跳过建堆。

## 复现

```bash
# 1. 建堆（300 堆，每堆 198 个干扰候选）
python scripts/1_build_piles.py \
    --pairs data/pairs.csv --joined data/joined --isolated data/isolated \
    --out benchmarks/piles.json

# 2. 提取特征（本文主配置）
python scripts/2_extract_features.py \
    --piles data/piles_s42_d1.json --data_root data \
    --encoder convnext_t512 --cache benchmarks/cache

# 3. 主结果：剔除比例扫描
python scripts/3_run_main.py \
    --piles data/piles_s42_d1.json --cache benchmarks/cache \
    --feat_file feat_convnext_t512.npy --scales 50,100,200

# 4. 编码器对比（需先为每个编码器跑一次第 2 步）
python scripts/4_compare_encoders.py \
    --piles data/piles_s42_d1.json --cache benchmarks/cache --scales 50,100,200

# 5. 领域方法对比（BoB 需 DINOv2 本地权重路径）
python scripts/5_compare_domain.py \
    --piles data/piles_s42_d1.json --data_root data --cache benchmarks/cache --scales 50,100,200 \
    --dinov2_dir /path/to/dinov2-small

# 6. 消融
python scripts/6_ablation.py \
    --piles data/piles_s42_d1.json --cache benchmarks/cache \
    --feat_file feat_convnext_t512.npy --scales 50,100,200

# 7. 弃答曲线
python scripts/7_abstention.py \
    --piles data/piles_s42_d1.json --cache benchmarks/cache \
    --feat_file feat_convnext_t512.npy --scales 50,100,200

# 8. 弃答完整曲线（输出每个 k/300 的 precision，可保存 JSON）
python scripts/8_pc_curve.py \
    --piles data/piles_s42_d1.json --cache benchmarks/cache \
    --feat_file feat_convnext_t512.npy --scales 50,100,200 \
    --out pc_curves_s42.json

# 9. 方向对照（Table 3 的 remove-trailing / keep-leading-k）
python scripts/9_leading_vs_trailing.py \
    --piles data/piles_s42_d1.json --cache benchmarks/cache \
    --feat_file feat_convnext_t512.npy --scales 50,100,200
```

以上第 2–9 步默认使用随仓库提供的 `data/piles_s42_d1.json`。若从第 1 步重建索引，请将后续命令中的 `--piles data/piles_s42_d1.json` 换为 `--piles benchmarks/piles.json`。DINOv2 的特征提取需在第 2 步额外传入 `--dinov2_dir /path/to/dinov2-small`。

## 评价协议

| 项 | 设定 |
|---|---|
| 查询 | 每个堆 1 张查询碎片 |
| 正例 | 1 张人工确认的同源碎片 |
| 干扰 | 198 张孤片，来自 198 个不同卷 |
| book-disjoint | 查询与正例所在卷的全部碎片一律不进干扰池 |
| 规模 | 50 / 100 / 200 三档（嵌套采样） |

**同卷整体排除**是协议的关键：同一卷可能贡献多对缀合，若把同卷其它碎片当作干扰，会产生假阴性。

## 引用

```
@article{li2026athand,
  author  = {Li, Xuelong and Liu, Zheng and Yang, Mingyu and Zeng, Xiangrong and Weng, Yu},
  title   = {At Hand: Candidate-Pile Referencing for Same-Source Retrieval of Dunhuang Manuscript Fragments},
  journal = {Expert Systems with Applications},
  year    = {2026}
}
```

## 许可

MIT（见 LICENSE）。碎片影像不随代码发布，其使用受各收藏机构条款约束。
