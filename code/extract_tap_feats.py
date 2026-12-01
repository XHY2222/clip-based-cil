"""Frozen laion400m_e32 ViT-B/16 features on the exact TAP splits (for the D-RD pseudo-feature-replay study).
Labels are TAP incremental ids (class order already applied), so downstream code uses identity order.
Text embeddings: TAP b0 templates, per-class mean of L2-normalised template embeddings, re-normalised.
Saved as features/{dataset}_laion_tap.pt in the same dict format as extract_features.py."""
import argparse, json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "tap_local")); sys.path.insert(1, str(ROOT / "tap"))
import torch, torch.nn.functional as F
import open_clip
import run_tap  # TAP test transform (numpy-free ToTensor) + CIFAR integrity patch
import data as tap_data

p = argparse.ArgumentParser(); p.add_argument("--dataset", required=True); p.add_argument("--workers", type=int, default=8)
a = p.parse_args()
dev = "cuda"
cfg = json.loads((ROOT / "tap/configs/b0" / f"{a.dataset}.json").read_text())
bench = tap_data.Benchmark(cfg["dataset"], str(ROOT / "data/tap"))
clip = open_clip.create_model("ViT-B-16", pretrained=str(ROOT / "models/laion400m_e32/open_clip_pytorch_model.bin")).to(dev).eval()
tok = open_clip.get_tokenizer("ViT-B-16")
C = len(bench.order)
out = {"names": bench.names}
with torch.no_grad():
    T = []
    for n in bench.names:
        e = F.normalize(clip.encode_text(tok([t.format(n) for t in cfg["templates"]]).to(dev)).float(), dim=-1).mean(0)
        T.append(F.normalize(e, dim=0))
    out["text"] = torch.stack(T).cpu()
    for split in ["train", "test"]:
        ds = bench.task_dataset(split, 0, C)
        dl = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=False, num_workers=a.workers)
        xs, ys = [], []
        for _, x, y in dl:
            xs.append(clip.encode_image(x.to(dev)).float().cpu()); ys.append(y)
        out[split] = {"x": torch.cat(xs), "y": torch.cat(ys).long()}
        print(split, out[split]["x"].shape, flush=True)
zs = (F.normalize(out["test"]["x"], dim=-1) @ out["text"].t()).argmax(1)
print("zero-shot acc", (zs == out["test"]["y"]).float().mean().item(), flush=True)
os.makedirs(ROOT / "features", exist_ok=True)
torch.save(out, ROOT / "features" / f"{a.dataset}_laion_tap.pt")
