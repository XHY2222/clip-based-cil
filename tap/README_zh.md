# TAP

9 个数据集 × 2 种协议，共 18 组评测。使用 Python 3.9。
数据集和 ViT-B/16 `laion400m_e32` 权重需另行准备，目录与数据划分见 `metadata/`。

```bash
cd code
python -m pip install -r requirements.txt

# 检查数据
python run.py --data-root /path/to/data --check-only

# 运行全部 18 组评测
python run.py --data-root /path/to/data \
  --checkpoint /path/to/vit_b_16-laion400m_e32-55e67d44.pt \
  --device cuda:0 --output results

# 运行单组评测
python run.py --data-root /path/to/data \
  --checkpoint /path/to/vit_b_16-laion400m_e32-55e67d44.pt \
  --dataset imagenetr --protocol b0 --device cuda:0 --output results
```

结果：`results/summary.csv`。协议：`b0`、`second`。
