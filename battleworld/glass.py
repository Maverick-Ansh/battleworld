"""The glass engine.

Runs an open model one token at a time with nothing hidden. For every token it
keeps what the model said, how sure it was, what it nearly said instead, and
what its middle layers were holding while it chose (Anthropic's Jacobian lens).

A served model usually throws all of this away. Here it is the product.

    Cache    what the layers read and write: keys/values plus the recurrent
             state of the Gated DeltaNet layers. Several conversations can be
             joined into one batch and split again.
    Lens     J-lens: residual at layer l  ->  J_l h  ->  words.
    Glass    one model: prefill, step, dream, deep read.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .lean import Lean

LENS_REPO = "neuronpedia/jacobian-lens"

def half() -> torch.dtype:
    """bfloat16 where the chip really has it. A T4 only pretends to, slowly."""
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


KERNEL = 4  # width of the short convolution in front of every DeltaNet layer


# ------------------------------------------------------------------ cache


class Cache:
    """B conversations, each with its own length, behind the interface that
    transformers' Qwen3.5 layers expect."""

    def __init__(self, B: int = 1, cap: int = 1024):
        self.B, self.cap = B, cap
        self.k: dict[int, torch.Tensor] = {}
        self.v: dict[int, torch.Tensor] = {}
        self.conv: dict[int, torch.Tensor] = {}
        self.rec: dict[int, torch.Tensor] = {}
        self.n = [0] * B
        self.rows = self.at = None  # index tensors, set for each batched step

    # -- recurrent layers
    def get_conv_state(self, layer, state_idx=0):
        return self.conv.get(layer)

    def get_recurrent_state(self, layer, state_idx=0):
        return self.rec.get(layer)

    def is_recording_past(self, layer):
        return False

    def update_conv_state(self, x, layer, state_idx=0, conv_kernel_size=KERNEL, **_):
        old = self.conv.get(layer)
        full = x if old is None else torch.cat([old, x], dim=-1)
        keep = full[..., -conv_kernel_size:]
        if keep.shape[-1] < conv_kernel_size:
            keep = F.pad(keep, (conv_kernel_size - keep.shape[-1], 0))
        self.conv[layer] = keep.clone()
        return full

    def update_recurrent_state(self, s, layer, state_idx=0, **_):
        old = self.rec.get(layer)
        if old is None:
            self.rec[layer] = s.clone()
        elif old is not s:
            old.copy_(s)
        return self.rec[layer]

    # -- attention layers
    def update(self, k, v, layer, *_, **__):
        if layer not in self.k:
            shape = (self.B, k.shape[1], self.cap, k.shape[3])
            self.k[layer] = torch.zeros(shape, dtype=k.dtype, device=k.device)
            self.v[layer] = torch.zeros(shape, dtype=v.dtype, device=v.device)
        K, V = self.k[layer], self.v[layer]
        if self.B == 1:
            a, b = self.n[0], self.n[0] + k.shape[2]
            K[:, :, a:b], V[:, :, a:b] = k, v
            return K[:, :, :b], V[:, :, :b]
        K[self.rows, :, self.at] = k[:, :, 0]
        V[self.rows, :, self.at] = v[:, :, 0]
        m = max(self.n) + 1
        return K[:, :, :m], V[:, :, :m]

    def room(self, T: int):
        """Make sure T more tokens fit."""
        need = max(self.n) + T
        if need <= self.cap:
            return
        cap = max(need, int(self.cap * 1.5)) + 256
        for d in (self.k, self.v):
            for layer, t in d.items():
                new = torch.zeros((*t.shape[:2], cap, t.shape[3]), dtype=t.dtype, device=t.device)
                new[:, :, : self.cap] = t
                d[layer] = new
        self.cap = cap

    # -- moments in time: attention keys can simply be forgotten past n, the
    #    recurrent state cannot be rolled back, so it is copied
    def snap(self):
        assert self.B == 1
        return {"n": self.n[0],
                "conv": {i: t.clone() for i, t in self.conv.items()},
                "rec": {i: t.clone() for i, t in self.rec.items()}}

    def restore(self, s):
        self.n = [s["n"]]
        self.conv = {i: t.clone() for i, t in s["conv"].items()}
        self.rec = {i: t.clone() for i, t in s["rec"].items()}

    # -- several conversations in one forward pass
    @staticmethod
    def join(caches: list["Cache"], room: int = 384) -> "Cache":
        out = Cache(len(caches), max(c.n[0] for c in caches) + room)
        out.n = [c.n[0] for c in caches]
        first = caches[0]
        for name in ("k", "v"):
            for layer, t in getattr(first, name).items():
                big = torch.zeros((out.B, t.shape[1], out.cap, t.shape[3]), dtype=t.dtype, device=t.device)
                for b, c in enumerate(caches):
                    big[b, :, : c.n[0]] = getattr(c, name)[layer][0, :, : c.n[0]]
                getattr(out, name)[layer] = big
        for name in ("conv", "rec"):
            for layer in getattr(first, name):
                getattr(out, name)[layer] = torch.cat([getattr(c, name)[layer] for c in caches])
        return out

    def split(self, caches: list["Cache"]):
        for b, c in enumerate(caches):
            a, e = c.n[0], self.n[b]
            c.room(e - a)
            for name in ("k", "v"):
                for layer, t in getattr(self, name).items():
                    getattr(c, name)[layer][0, :, a:e] = t[b, :, a:e]
            for name in ("conv", "rec"):
                setattr(c, name, {layer: t[b : b + 1].clone() for layer, t in getattr(self, name).items()})
            c.n = [e]


# ------------------------------------------------------------------- lens


class Lens:
    """Anthropic's Jacobian lens (Gurnee et al., 2026), J++ fit when there is one.

    J_l is the average effect of layer l's residual on the final layer. So
    unembed(J_l h) reads which words the model is holding ready at layer l,
    long before (or without ever) saying them."""

    def __init__(self, path: str, layers: list[int], device, kind: str):
        ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        have = sorted(ck["J"])
        self.layers = [i for i in layers if i in ck["J"]] or have
        self.kind = kind
        self.J = torch.stack([ck["J"][i].to(torch.float16) for i in self.layers]).to(device)

    def carry(self, h: torch.Tensor) -> torch.Tensor:
        """[L, N, d] residuals -> [L, N, d] in the final layer's basis. The final
        norm ignores scale, so h is normalised first to stay inside fp16."""
        h = h.float()
        h = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-6) * math.sqrt(h.shape[-1])
        return torch.bmm(h.to(torch.float16), self.J.transpose(1, 2))


# ------------------------------------------------------------------ model


class Glass:
    def __init__(self, name: str, device="cuda", quant: str | None = None, lens_path: str | None = None,
                 lens_kind: str = "", tap_layers: list[int] | None = None, lens_k: int = 6):
        from transformers import AutoTokenizer, Qwen3_5ForCausalLM
        self.name, self.device, self.quant = name, torch.device(device), quant
        self.tok = AutoTokenizer.from_pretrained(name)
        kw, self.dt = {}, half()
        if quant == "nf4":
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=self.dt,
                llm_int8_skip_modules=["lm_head"])
        t0 = time.time()
        self.hf = Qwen3_5ForCausalLM.from_pretrained(
            name, dtype=self.dt, device_map={"": device}, attn_implementation="sdpa", **kw).eval()
        for p in self.hf.parameters():
            p.requires_grad_(False)
        m = self.hf.model
        self.cfg = m.config
        self.embed, self.layers, self.norm, self.rotary = m.embed_tokens, m.layers, m.norm, m.rotary_emb
        self.head = self.hf.lm_head
        self.full = [t == "full_attention" for t in self.cfg.layer_types]
        self.L = len(self.layers)
        self.d = self.cfg.hidden_size
        self.load_s = time.time() - t0
        # the middle of the network, where the paper finds the "workspace"
        self.taps = tap_layers or list(range(max(2, int(self.L * 0.3)), self.L - 1, 2))
        self.lens = Lens(lens_path, self.taps, device, lens_kind) if lens_path else None
        if self.lens:
            self.taps = self.lens.layers
        self.tapset = set(self.taps)
        self.lens_k = lens_k
        t = self.tok
        self.im_start = t.convert_tokens_to_ids("<|im_start|>")
        self.im_end = t.convert_tokens_to_ids("<|im_end|>")
        self.think_end = t.convert_tokens_to_ids("</think>")
        self.stops = {self.im_end, t.convert_tokens_to_ids("<|endoftext|>")}
        self.lean = Lean(self)

    # -- one forward pass, by hand, so every layer's output passes through here
    @torch.inference_mode()
    def run(self, ids, cache: Cache, embeds=None, inject=None):
        """ids [B, T]. Returns (last residual [B, T, d], taps [L, B, T, d])."""
        x = self.embed(ids) if embeds is None else embeds
        B, T = x.shape[:2]
        cache.room(T)
        dev = x.device
        if B == 1:
            n = cache.n[0]
            pos = torch.arange(n, n + T, device=dev)[None]
            mask = None
            if T > 1:
                mask = torch.ones(T, n + T, dtype=torch.bool, device=dev).tril(n)[None, None]
        else:
            assert T == 1
            at = torch.tensor(cache.n, device=dev)
            cache.rows, cache.at = torch.arange(B, device=dev), at
            pos = at[:, None]
            mask = (torch.arange(max(cache.n) + 1, device=dev)[None] <= at[:, None])[:, None, None]
        pe = self.rotary(x, pos[None].expand(3, B, T))
        kept = []
        for i, layer in enumerate(self.layers):
            x = layer(x, position_embeddings=pe, attention_mask=mask if self.full[i] else None,
                      cache=cache, use_cache=True)
            if inject is not None and i == inject[0]:
                x = inject[1](x)
            if i in self.tapset:
                kept.append(x)
        cache.n = [n + T for n in cache.n]
        return x, (torch.stack(kept) if kept else None)

    @torch.inference_mode()
    def logits(self, x):
        return self.head(self.norm(x)).float()

    @torch.inference_mode()
    def read(self, taps):
        """taps [L, N, d] -> word ids [N, L, k] and their probability in percent.
        Every word of the vocabulary for every layer is a lot of memory, so a few places at a time."""
        if taps.shape[1] > 12:
            got = [self.read(taps[:, i : i + 12]) for i in range(0, taps.shape[1], 12)]
            return torch.cat([w for w, _ in got]), torch.cat([p for _, p in got])
        if self.lens is None:
            z = taps
        else:
            z = self.lens.carry(taps)
        z = self.norm(z.to(self.head.weight.dtype if self.head.weight.is_floating_point() else self.dt))
        lg = self.head(z).float()
        lp = lg.sub_(lg.logsumexp(-1, keepdim=True))
        v, i = lp.topk(self.lens_k, dim=-1)
        return i.transpose(0, 1), (v.exp() * 100).round().to(torch.int16).transpose(0, 1)

    # -- text
    def render(self, messages, tools=None, thinking=True) -> str:
        return self.tok.apply_chat_template(messages, tools=tools or None, tokenize=False,
                                            add_generation_prompt=True, enable_thinking=thinking)

    def encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False).input_ids


def find_lens(model: str, root: str | None = None):
    """The best published lens for a model: J++ first, then the original J-lens."""
    from huggingface_hub import HfApi, hf_hub_download
    slug = model.split("/")[-1].lower()
    files = [f for f in HfApi().list_repo_files(LENS_REPO) if f.startswith(slug + "/") and f.endswith(".pt")]
    for kind, name in (("/jpp/", "J++ lens"), ("/jlens/", "J-lens"), ("/rlens/", "R-lens")):
        hit = sorted(f for f in files if kind in f)
        if hit:
            return hf_hub_download(LENS_REPO, hit[0]), name
    return None, "logit lens"


def load_gloss(path: str | Path) -> dict[int, str]:
    """English for the Chinese words Qwen thinks in (from Anthropic's jacobian-lens repo)."""
    import gzip
    p = Path(path)
    if not p.exists():
        return {}
    return {int(k): v for k, v in json.load(gzip.open(p)).items()}
