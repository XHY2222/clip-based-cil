"""Extract frozen CLIP ViT-B/16 image features (pre-projection-normalised 512-d image_embeds)
and text embeddings for CIFAR-100 / ImageNet-R. Saves torch .pt files to FEAT_DIR.

ImageNet-R (HF axiong/imagenet-r) has only a single 'test' split (30k imgs, 200 cls);
we use the standard 80/20 per-class split (seed 1993) as in L2P/CODA/C3Box.
"""
import argparse, os, sys, time, glob
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import pyarrow.parquet as pq
from transformers import CLIPModel, CLIPTokenizer
from concurrent.futures import ThreadPoolExecutor

TEMPLATES = ["a photo of a {}.", "a bad photo of a {}.", "a photo of the large {}.",
             "a photo of the small {}.", "a rendering of a {}.", "a cropped photo of a {}.",
             "a bright photo of a {}.", "a photo of a cool {}.", "art of the {}.", "a drawing of a {}."]


def load_cifar():
    d = f"{ROOT}/data/cifar100/cifar100"
    out = {}
    for split in ["train", "test"]:
        t = pq.read_table(f"{d}/{split}-00000-of-00001.parquet").to_pydict()
        out[split] = ([x["bytes"] for x in t["img"]], t["fine_label"])
    import json
    meta = json.loads(pq.read_schema(f"{d}/train-00000-of-00001.parquet").metadata[b"huggingface"])
    names = meta["info"]["features"]["fine_label"]["names"]
    names = [n.replace("_", " ") for n in names]
    return out, names


def load_imr():
    files = sorted(glob.glob(f"{ROOT}/data/imagenet-r/test/*.parquet"))
    imgs, wn, cn = [], [], []
    for f in files:
        t = pq.read_table(f).to_pydict()
        imgs += [x["bytes"] for x in t["image"]]; wn += t["wnid"]; cn += t["class_name"]
    wnids = sorted(set(wn))
    name_of = {w: c for w, c in zip(wn, cn)}
    names = [name_of[w].replace("_", " ") for w in wnids]
    lab = [wnids.index(w) for w in wn]
    g = torch.Generator().manual_seed(1993)
    labs = torch.tensor(lab)
    tr, te = [], []
    for c in range(len(wnids)):
        idx = (labs == c).nonzero().flatten()
        idx = idx[torch.randperm(len(idx), generator=g)]
        n_tr = int(round(0.8 * len(idx)))
        tr += idx[:n_tr].tolist(); te += idx[n_tr:].tolist()
    out = {"train": ([imgs[i] for i in tr], [lab[i] for i in tr]),
           "test": ([imgs[i] for i in te], [lab[i] for i in te])}
    return out, names


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["cifar100", "imagenet-r"])
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(FEAT_DIR, exist_ok=True)
    data, names = load_cifar() if a.dataset == "cifar100" else load_imr()
    m = CLIPModel.from_pretrained(CLIP_PATH).to(dev).eval()
    dt = torch.float16 if dev == "cuda" else torch.bfloat16
    m = m.to(dt)
    tok = CLIPTokenizer.from_pretrained(CLIP_PATH)
    # text embeddings: template-ensembled, normalised
    T = []
    for n in names:
        t = tok([tp.format(n) for tp in TEMPLATES], padding=True, return_tensors="pt").to(dev)
        e = F.normalize(m.get_text_features(**t).float(), dim=-1).mean(0)
        T.append(F.normalize(e, dim=0))
    T = torch.stack(T).cpu()
    res = {"names": names, "text": T}
    pool = ThreadPoolExecutor(a.workers)
    if a.nshard > 1:
        data = {k: (v[0][a.shard::a.nshard], v[1][a.shard::a.nshard]) for k, v in data.items()}
    for split, (imgs, labs) in data.items():
        feats = []; t0 = time.time()
        for i in range(0, len(imgs), a.bs):
            x = torch.stack(list(pool.map(lambda b: pil_to_clip_tensor(decode(b)), imgs[i:i + a.bs])))
            x = x.to(dev)
            x = x.to(dt)
            feats.append(m.get_image_features(pixel_values=x).float().cpu())
            if (i // a.bs) % 20 == 0:
                print(f"{split} {i}/{len(imgs)} {time.time()-t0:.0f}s", flush=True)
        res[split] = {"x": torch.cat(feats), "y": torch.tensor(labs)}
    suf = f".shard{a.shard}of{a.nshard}" if a.nshard > 1 else ""
    torch.save(res, f"{FEAT_DIR}/{a.dataset}_clip_vitb16.pt{suf}")
    zs = (F.normalize(res["test"]["x"], dim=-1) @ T.t()).argmax(1)
    print("zero-shot acc", (zs == res["test"]["y"]).float().mean().item(), "n_cls", len(names))


if __name__ == "__main__":
    main()
