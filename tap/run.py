"""Run TAP on one setting or the full nine-dataset, two-protocol evaluation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def summarize(output):
    rows = []
    for path in sorted(output.glob("*/*.json")):
        result = json.loads(path.read_text())
        if not result.get("complete"):
            continue
        rows.append({key: result[key] for key in
                     ("protocol", "dataset", "average_accuracy", "final_accuracy")})
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["protocol", "dataset", "average_accuracy", "final_accuracy"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def run_one(path, args, data_paths):
    import numpy as np
    import torch
    import open_clip
    from torch.utils.data import DataLoader
    from data import Benchmark
    from tap import TAP, evaluate

    cfg = json.loads(path.read_text())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    implementation = hashlib.sha256(b"".join((ROOT / name).read_bytes() for name in
        ("tap.py", "data.py", "run.py", "metadata/datasets.json", "metadata/checkpoint.json"))).hexdigest()
    destination = Path(args.output) / cfg["protocol"] / (cfg["dataset"] + ".json")
    if destination.exists() and not args.check_only:
        previous = json.loads(destination.read_text())
        if (previous.get("complete") and previous.get("config_sha256") == digest
                and previous.get("implementation_sha256") == implementation
                and len(previous.get("stages", [])) == len(cfg["increments"])):
            print("Already complete:", destination, flush=True)
            return
        raise RuntimeError(f"Incomplete/different run exists at {destination}; use a new --output directory.")
    if sum(cfg["increments"]) != cfg["total_class_num"]:
        raise ValueError("Task increments disagree with total classes.")
    benchmark = Benchmark(cfg["dataset"], args.data_root, data_paths)
    if len(benchmark.order) != cfg["total_class_num"]:
        raise ValueError("Dataset class order and configuration disagree.")
    counts = benchmark.validate_files()
    print(f"{cfg['protocol']}/{cfg['dataset']}: {len(cfg['increments'])} tasks, {counts}", flush=True)
    if args.check_only:
        return

    random.seed(cfg["class_order_seed"])
    np.random.seed(cfg["class_order_seed"])
    torch.manual_seed(cfg["torch_seed"])
    torch.cuda.manual_seed_all(cfg["torch_seed"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Use a CUDA PyTorch build or --device cpu.")
        torch.cuda.set_device(device)
    checkpoint = json.loads((ROOT / "metadata/checkpoint.json").read_text())
    if args.checkpoint:
        pretrained = str(Path(args.checkpoint).resolve())
    else:
        from open_clip.pretrained import download_pretrained, get_pretrained_cfg
        pretrained = download_pretrained(get_pretrained_cfg(checkpoint["model"], checkpoint["pretrained"]))
    if not Path(pretrained).is_file():
        raise FileNotFoundError(pretrained)
    checksum = hashlib.sha256()
    with open(pretrained, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    if checksum.hexdigest() != checkpoint["sha256"]:
        raise ValueError("Checkpoint differs from the paper's ViT-B-16 laion400m_e32 weights.")
    # Same architecture, checkpoint and FP32 execution as the paper.
    clip_model = open_clip.create_model("ViT-B-16", pretrained=pretrained, precision="fp32")
    tokenizer = open_clip.get_tokenizer("ViT-B-16")
    model = TAP(clip_model, cfg).to(device).eval()
    result = {"complete": False, "dataset": cfg["dataset"], "protocol": cfg["protocol"],
              "config": cfg, "config_sha256": digest, "implementation_sha256": implementation,
              "checkpoint_sha256": checksum.hexdigest(), "class_order": benchmark.order,
              "environment": {"python": platform.python_version(), "torch": torch.__version__,
                              "numpy": np.__version__, "device": str(device),
                              "checkpoint": pretrained}, "stages": []}
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, result)
    start = 0
    for task, size in enumerate(cfg["increments"]):
        end = start + size
        train = DataLoader(benchmark.task_dataset("train", start, end),
                           batch_size=cfg["batch_size"], shuffle=False, num_workers=args.workers)
        test = DataLoader(benchmark.task_dataset("test", 0, end),
                          batch_size=cfg["batch_size"], shuffle=False, num_workers=args.workers)
        model.fit_task(train, benchmark.names[start:end], cfg["templates"], tokenizer)
        score = evaluate(model, test)
        result["stages"].append({"task": task, "seen_classes": end, **score})
        write_json(destination, result)
        print(f"  Task {task + 1}/{len(cfg['increments'])}: classes={end}, top1={score['top1']:.2f}", flush=True)
        del train, test  # No previous training images/features enter later fitting.
        start = end
    curve = [stage["top1"] for stage in result["stages"]]
    result.update(complete=True, average_accuracy=sum(curve) / len(curve), final_accuracy=curve[-1])
    write_json(destination, result)
    print(f"Complete: average={result['average_accuracy']:.6f}, final={curve[-1]:.2f}", flush=True)
    del model, clip_model, benchmark
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main():
    datasets = list(json.loads((ROOT / "metadata/datasets.json").read_text()))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", *datasets], default="all")
    parser.add_argument("--protocol", choices=["all", "b0", "second"], default="all")
    parser.add_argument("--data-root", required=True, help="Parent of the nine prepared dataset directories.")
    parser.add_argument("--data-paths", help="Optional JSON mapping dataset IDs to individual dataset roots.")
    parser.add_argument("--checkpoint", help="Local ViT-B-16 laion400m_e32 .pt; otherwise OpenCLIP downloads/caches it.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", default=str(ROOT / "results"))
    parser.add_argument("--check-only", action="store_true", help="Validate all selected files/configurations without loading CLIP or training.")
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be nonnegative.")
    data_paths = json.loads(Path(args.data_paths).read_text()) if args.data_paths else {}
    selected = datasets if args.dataset == "all" else [args.dataset]
    protocols = ["b0", "second"] if args.protocol == "all" else [args.protocol]
    for protocol in protocols:
        for dataset in selected:
            run_one(ROOT / "configs" / protocol / (dataset + ".json"), args, data_paths)
    if not args.check_only:
        rows = summarize(Path(args.output))
        print(f"Saved {len(rows)} complete results to {Path(args.output) / 'summary.csv'}")


if __name__ == "__main__":
    main()
