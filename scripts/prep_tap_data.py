"""Rebuild TAP's expected on-disk datasets from the HF parquet copies.
CIFAR-100 -> <root>/cifar-100-python/{train,test,meta} (torchvision pickle format; PNG decode is lossless)
ImageNet-R -> <root>/imagenet-r/{train,test}/<wnid>/<file> per TAP manifest (original JPEG bytes)."""
import gzip, io, json, os, pickle, sys, glob
import pyarrow.parquet as pq
from PIL import Image
P = "/user/xiaohuiyu/clip-based-cil"
OUT = f"{P}/data/tap"
TAP = f"{P}/tap"
which = sys.argv[1]
if which == "cifar":
    d = f"{OUT}/cifar-100-python"; os.makedirs(d, exist_ok=True)
    meta = json.loads(pq.read_schema(f"{P}/data/cifar100/cifar100/train-00000-of-00001.parquet").metadata[b"huggingface"])
    fine = meta["info"]["features"]["fine_label"]["names"]; coarse = meta["info"]["features"]["coarse_label"]["names"]
    for split in ["train", "test"]:
        t = pq.read_table(f"{P}/data/cifar100/cifar100/{split}-00000-of-00001.parquet").to_pydict()
        rows = bytearray()
        for x in t["img"]:
            im = Image.open(io.BytesIO(x["bytes"])).convert("RGB")
            r, g, b = im.split(); rows += r.tobytes() + g.tobytes() + b.tobytes()
        import numpy as np
        data = np.frombuffer(bytes(rows), dtype=np.uint8).reshape(-1, 3072)
        pickle.dump({b"filenames": [f"{i}.png".encode() for i in range(len(data))], b"batch_label": split.encode(),
                     "fine_labels": list(t["fine_label"]), "coarse_labels": list(t["coarse_label"]), "data": data},
                    open(f"{d}/{split}", "wb"))
        print(split, data.shape, flush=True)
    pickle.dump({"fine_label_names": fine, "coarse_label_names": coarse}, open(f"{d}/meta", "wb"))
else:
    files = sorted(glob.glob(f"{P}/data/imagenet-r/test/*.parquet"))
    have = {}
    for f in files:
        t = pq.read_table(f).to_pydict()
        for im, w in zip(t["image"], t["wnid"]):
            have[(w, os.path.basename(im["path"]))] = im["bytes"]
    print("parquet images", len(have), flush=True)
    miss = 0; n = 0
    for split in ["train", "test"]:
        for line in gzip.decompress(open(f"{TAP}/metadata/splits/imagenetr_{split}.tsv.gz", "rb").read()).decode().splitlines():
            _, rel = line.split("\t", 1); sp, wnid, fn = rel.split("/")
            b = have.get((wnid, fn))
            if b is None: miss += 1; continue
            dst = f"{OUT}/imagenet-r/{rel}"; os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not os.path.exists(dst): open(dst, "wb").write(b)
            n += 1
    print("written", n, "missing", miss)
