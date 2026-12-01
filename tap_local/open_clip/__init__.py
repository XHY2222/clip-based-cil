"""Minimal offline stand-in for open_clip 2.17.1 (ViT-B-16, laion400m_e32 only).
open_clip is not installable on this cluster (no PyPI access). The ViT-B-16 open_clip
architecture is identical to OpenAI CLIP except standard GELU (not QuickGELU); weights
come from timm/vit_base_patch16_clip_224.laion400m_e32 (open_clip_pytorch_model.bin)."""
import torch
from .model import build_model
from .simple_tokenizer import SimpleTokenizer

_tok = None


def create_model(name, pretrained=None, precision="fp32", **kw):
    assert name == "ViT-B-16" and pretrained is not None
    sd = torch.load(pretrained, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd: sd = sd["state_dict"]
    model = build_model(sd).float().eval()  # build_model asserts strict key match via load_state_dict
    return model


class _Tokenizer:
    def __init__(self, context_length=77):
        global _tok
        _tok = _tok or SimpleTokenizer()
        self.t, self.cl = _tok, context_length
        self.sot, self.eot = _tok.encoder["<|startoftext|>"], _tok.encoder["<|endoftext|>"]

    def __call__(self, texts):
        if isinstance(texts, str): texts = [texts]
        out = torch.zeros(len(texts), self.cl, dtype=torch.long)
        for i, s in enumerate(texts):
            ids = [self.sot] + self.t.encode(s) + [self.eot]
            if len(ids) > self.cl:
                ids = ids[:self.cl]; ids[-1] = self.eot
            out[i, :len(ids)] = torch.tensor(ids)
        return out


def get_tokenizer(name):
    return _Tokenizer()
