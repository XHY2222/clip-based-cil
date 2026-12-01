# 实验结果整理（2026-12-01）

本汇总只读取既有 JSON，不重新训练或评估，不改写原始结果和选择文件。原始目录结构保持不变。

## 当前主结果：final_v4，TAP b0，测试集第 4 轮

选择按已保存的验证集选择文件读取，并重新验证其等于验证集候选中的最大值；未按测试集重新挑选。

两个数据集统一使用：首任务 deep VPT（每层 5 tokens，3 epochs）后冻结；低位宽高秩 PCA 因子、6-bit 中心化均值、共享形状残差和文本融合。

下表 final / avg 单位均为百分比，Δ 为相对同协议 TAP 复现的最终准确率百分点。预算列为名义值，B/类为原始 JSON 报告值。

| 数据集 | 名义预算 | 报告 B/类 | final | avg | Δ TAP |
|---|---:|---:|---:|---:|---:|
| CIFAR-100 | 1 KiB | 1158.32 | 82.85 | 89.42 | -1.31 |
| CIFAR-100 | 1.5 KiB | 1546.94 | 83.43 | 89.74 | -0.73 |
| CIFAR-100 | 2 KiB | 2128.32 | 83.70 | 90.03 | -0.46 |
| CIFAR-100 | 4 KiB | 4261.58 | 84.16 | 90.19 | +0.00 |
| CIFAR-100 | 8 KiB | 8323.92 | 85.03 | 90.66 | +0.87 |
| CIFAR-100 | 16 KiB | 16316.02 | 85.22 | 90.70 | +1.06 |
| CIFAR-100 | 32 KiB | 32990.16 | 85.54 | 91.03 | +1.38 |
| CIFAR-100 | full | 527708.16 | 85.64 | 91.16 | +1.48 |
| ImageNet-R | 1 KiB | 1148.08 | 83.93 | 88.46 | +0.86 |
| ImageNet-R | 1.5 KiB | 1537.32 | 84.05 | 88.52 | +0.98 |
| ImageNet-R | 2 KiB | 2118.08 | 84.45 | 88.67 | +1.38 |
| ImageNet-R | 4 KiB | 4170.16 | 84.27 | 88.77 | +1.20 |
| ImageNet-R | 8 KiB | 8236.86 | 84.12 | 88.68 | +1.05 |
| ImageNet-R | 16 KiB | 16226.53 | 84.38 | 88.86 | +1.31 |
| ImageNet-R | 32 KiB | 32688.60 | 84.43 | 88.82 | +1.36 |
| ImageNet-R | full | 527534.08 | 84.48 | 88.92 | +1.41 |

原始来源：[冻结选择](../results/final_v4/selection_frozen_before_test.json)、[结果目录](../results/final_v4/)、[机器可读汇总](final_v4_selected.json)。

## 结果边界与已知问题

- 测试集累计使用 4 次，四轮结果均保留在 [TAP_COMPARISON.md](../TAP_COMPARISON.md)。本轮不是首次测试，也不能据此宣称完全独立的最终测试。
- final_v4 为单个训练种子；类别顺序 seed=1993，配置中的 torch_seed=1。此前 route 消融的训练 seed=1993/1994/1995，不能混用。
- `ours_tap.py` 更新共享协方差时仍保留 512×512 fp64 scatter（2,097,152 字节），未计入报告字节。因此表中存储量不代表完整实际开销。
- 多个小预算配置的报告字节已超过名义预算；上表按原始值展示，不将其称为严格预算内结果。
- 早期 REPORT.md 使用不同骨干、数据划分及训练协议；route 系列是冻结 laion 特征上的验证集消融，不能与 final_v4 直接合并排名。
- 单种子的微小差异不等于统计显著改进。

## 已完成的多种子验证集消融

以下每项均为 3 个训练种子 × 2 个验证划分，读取 beta1.0；只在各自相同协议内做差。

| 组件比较 | 数据集 | 预算 KiB | 平均 Δ final（百分点） | 正收益次数 |
|---|---|---:|---:|---:|
| 低位宽高秩 − fp16 PCA | cifar224 | 1 | +3.62 | 6/6 |
| 低位宽高秩 − fp16 PCA | cifar224 | 2 | +3.31 | 6/6 |
| 低位宽高秩 − fp16 PCA | cifar224 | 4 | +2.84 | 6/6 |
| 低位宽高秩 − fp16 PCA | cifar224 | 8 | +1.56 | 6/6 |
| 低位宽高秩 − fp16 PCA | imagenetr | 1 | +3.96 | 6/6 |
| 低位宽高秩 − fp16 PCA | imagenetr | 2 | +2.08 | 6/6 |
| 低位宽高秩 − fp16 PCA | imagenetr | 4 | +0.82 | 6/6 |
| 低位宽高秩 − fp16 PCA | imagenetr | 8 | +0.90 | 6/6 |
| 共享形状残差 − 各向同性残差 | cifar224 | 1 | +0.36 | 6/6 |
| 共享形状残差 − 各向同性残差 | cifar224 | 2 | -0.05 | 3/6 |
| 共享形状残差 − 各向同性残差 | imagenetr | 1 | +1.09 | 6/6 |
| 共享形状残差 − 各向同性残差 | imagenetr | 2 | +0.54 | 6/6 |

来源和全部六个差值见 [validation_ablations.json](validation_ablations.json)。跨类自适应分配和判别加权未显示稳定收益，机制证据见 [ROUTE_RESULTS.md](../ROUTE_RESULTS.md)。

## 全量实验索引

共扫描 1442 个结果 JSON，解析错误 0 个。选择、聚合和分析文件单独标记，不将每个 JSON 都计作一次独立实验。

[run_catalog.jsonl](run_catalog.jsonl) 每个 JSON 一条记录，包含来源哈希、阶段、数据集、划分、参数、种子和原始 summary 的变体数量。`canonical_metrics` 只摘取固定 beta1.0／text／TAP 项，不按测试集选最优。缺少显式 val 标志的早期记录标为 legacy_unspecified。

| 阶段目录 | JSON 数量 |
|---|---:|
| c100 | 66 |
| c100s | 46 |
| final_v4 | 9 |
| imr | 61 |
| ours_drd | 29 |
| ours_tap | 62 |
| ours_unified | 50 |
| prompt2_c100 | 26 |
| prompt2_imr | 26 |
| prompt_c100 | 20 |
| psmoke | 2 |
| root_analysis | 1 |
| route | 126 |
| route2 | 138 |
| route3 | 248 |
| smoke | 2 |
| tap | 4 |
| tap_val | 2 |
| tune | 18 |
| v2_c100 | 84 |
| v2_imr | 84 |
| v3_c100 | 169 |
| v3_imr | 169 |

## 阅读顺序

1. 本汇总及 final_v4_selected.json：当前结果和限制。
2. TAP_COMPARISON.md：四轮测试历史。
3. ROUTE_RESULTS.md：路线修正、多种子验证与机制分析。
4. REPORT.md：早期冻结／提示适配实验。
5. METHOD_SUMMARY.md、路线修正.md 和 proposal/：方法设计和研究过程。
6. results/、logs/ 和原始任务列表：完整实验输出和运行记录。
