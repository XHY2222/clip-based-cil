# TAP

Nine datasets × two protocols (18 evaluations). Python 3.9.
Provide the datasets and ViT-B/16 `laion400m_e32` checkpoint separately.
Dataset directories and exact splits are listed in `metadata/`.

```bash
cd code
python -m pip install -r requirements.txt

# Check data
python run.py --data-root /path/to/data --check-only

# Run all 18 evaluations
python run.py --data-root /path/to/data \
  --checkpoint /path/to/vit_b_16-laion400m_e32-55e67d44.pt \
  --device cuda:0 --output results

# Run one setting
python run.py --data-root /path/to/data \
  --checkpoint /path/to/vit_b_16-laion400m_e32-55e67d44.pt \
  --dataset imagenetr --protocol b0 --device cuda:0 --output results
```

Results: `results/summary.csv`. Protocols: `b0`, `second`.
