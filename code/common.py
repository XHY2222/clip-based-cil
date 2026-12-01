"""Shared utilities. NOTE: system torch is ABI-incompatible with numpy 2.x on the dev box,
so we never bridge torch<->numpy; images go PIL -> bytes -> torch.frombuffer."""
import io, os, warnings, random
warnings.filterwarnings("ignore")
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = "/user/xiaohuiyu/clip-based-cil"
CLIP_PATH = f"{ROOT}/models/clip-vit-base-patch16"
FEAT_DIR = f"{ROOT}/features"
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)


def pil_to_clip_tensor(img: Image.Image, size=224):
    img = img.convert("RGB")
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = img.size
    l, t = (w - size) // 2, (h - size) // 2
    img = img.crop((l, t, l + size, t + size))
    x = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).view(size, size, 3)
    x = x.permute(2, 0, 1).float() / 255.0
    return (x - MEAN) / STD


def decode(b):
    return Image.open(io.BytesIO(b))


def set_seed(s):
    random.seed(s); torch.manual_seed(s)
