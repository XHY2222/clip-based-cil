"""Run the released TAP code (tap/tap.py, tap/data.py, unchanged) on this cluster.

Environment adaptations only (no algorithmic change):
  1. open_clip is not installable (no PyPI) -> offline shim tap_local/open_clip
     (OpenAI-CLIP architecture with standard GELU == open_clip ViT-B-16; strict state-dict load).
  2. Checkpoint: timm/vit_base_patch16_clip_224.laion400m_e32 open_clip_pytorch_model.bin
     (same weights as vit_b_16-laion400m_e32-55e67d44.pt, different file -> sha256 check skipped).
  3. The system torch cannot convert numpy<->torch (ABI mismatch), so torchvision ToTensor is
     replaced by an exactly equivalent PIL->bytes->tensor conversion. Resize/CenterCrop/Normalize unchanged.
Everything else (seeds, configs, loaders with shuffle=False, fit_task, evaluate, metrics) follows tap/run.py.
"""
import argparse, json, random, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
TAP = HERE.parent / "tap"
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(TAP))
import torch
from torchvision import transforms
import open_clip  # shim
import data as tap_data
from tap import TAP as TAPModel, evaluate


class PILToTensor01:
    def __call__(self, pic):
        pic = pic.convert("RGB"); w, h = pic.size
        x = torch.frombuffer(bytearray(pic.tobytes()), dtype=torch.uint8).view(h, w, 3)
        return x.permute(2, 0, 1).contiguous().float().div(255)


def image_transform():
    return transforms.Compose([
        transforms.Resize((224, 224), transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop((224, 224)),
        PILToTensor01(),
        transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])


tap_data.image_transform = image_transform
# CIFAR-100 pickles were regenerated from the HF parquet copy (lossless PNG, original sample order),
# so torchvision's md5 check of the original tarball files cannot pass; skip it.
import torchvision.datasets.cifar as _tvc
_tvc.check_integrity = lambda *a, **k: True
_tvc.CIFAR100._check_integrity = lambda self: True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--protocol", default="b0")
    p.add_argument("--data-root", default=str(HERE.parent / "data/tap"))
    p.add_argument("--checkpoint", default=str(HERE.parent / "models/laion400m_e32/open_clip_pytorch_model.bin"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--output", default=str(HERE.parent / "results/tap"))
    p.add_argument("--val", type=int, default=0, help="hold out 10%% of each class's train images (seed 0) as the test set; identical split to code/ours_tap.py")
    a = p.parse_args()
    import numpy as np
    cfg = json.loads((TAP / "configs" / a.protocol / f"{a.dataset}.json").read_text())
    bench = tap_data.Benchmark(cfg["dataset"], a.data_root)
    if a.val:
        g = torch.Generator().manual_seed(0); tt = torch.as_tensor(list(map(int, bench.targets["train"])))
        tr_idx, va_idx = [], []
        for c in range(len(bench.order)):
            idx = (tt == c).nonzero().flatten(); idx = idx[torch.randperm(len(idx), generator=g)]
            k = max(1, int(round(0.1 * len(idx)))); va_idx += idx[:k].tolist(); tr_idx += idx[k:].tolist()
        tr_idx, va_idx = sorted(tr_idx), sorted(va_idx)  # keep TAP's original within-class order
        S, T = bench.samples["train"], bench.targets["train"]
        bench.samples["test"], bench.targets["test"] = S[va_idx], T[va_idx]
        bench.samples["train"], bench.targets["train"] = S[tr_idx], T[tr_idx]
        a.output = a.output + "_val"
    random.seed(cfg["class_order_seed"]); np.random.seed(cfg["class_order_seed"])
    torch.manual_seed(cfg["torch_seed"]); torch.cuda.manual_seed_all(cfg["torch_seed"])
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    dev = torch.device("cuda:0")
    clip_model = open_clip.create_model("ViT-B-16", pretrained=a.checkpoint, precision="fp32")
    tok = open_clip.get_tokenizer("ViT-B-16")
    model = TAPModel(clip_model, cfg).to(dev).eval()
    res = {"dataset": cfg["dataset"], "protocol": cfg["protocol"], "config": cfg, "stages": []}
    start = 0; t0 = time.time()
    DL = torch.utils.data.DataLoader
    for task, size in enumerate(cfg["increments"]):
        end = start + size
        train = DL(bench.task_dataset("train", start, end), batch_size=cfg["batch_size"], shuffle=False, num_workers=a.workers)
        test = DL(bench.task_dataset("test", 0, end), batch_size=cfg["batch_size"], shuffle=False, num_workers=a.workers)
        model.fit_task(train, bench.names[start:end], cfg["templates"], tok)
        s = evaluate(model, test)
        res["stages"].append({"task": task, "seen_classes": end, **s})
        print(f"Task {task + 1}/{len(cfg['increments'])} classes={end} top1={s['top1']:.2f} ({time.time()-t0:.0f}s)", flush=True)
        start = end
    curve = [s["top1"] for s in res["stages"]]
    res.update(complete=True, average_accuracy=sum(curve) / len(curve), final_accuracy=curve[-1])
    out = Path(a.output) / a.protocol; out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.dataset}.json").write_text(json.dumps(res, indent=1))
    print(f"Complete: average={res['average_accuracy']:.3f} final={curve[-1]:.2f}", flush=True)


if __name__ == "__main__":
    main()
