"""Deep reads: one residual vector -> words a person can read.

Two published readers, each a LoRA on the very model being watched, so reading
costs an adapter and not a second model:

    NLA      natural language autoencoder (Fraser-Taliente et al., 2026). Trained
             so that its text alone lets another network rebuild the vector.
             Community fit for Qwen3.5-9B, layer 21.
    Oracle   the concept list from the J-lens paper's appendix. Neuronpedia's
             fit for Qwen3.5-2B and 0.8B.

The adapter is switched on only while a read is being written: module.forward is
swapped and then put back, so normal generation pays nothing for it.
"""

from __future__ import annotations

import json
import math
import re

import torch

from .glass import Cache, Glass

READERS = {
    "Qwen/Qwen3.5-9B": dict(kind="nla", repo="therem/qwen3.5-9b-nla-L21-av-rl", sub="lora/iter_0000400",
                            meta="nla_meta.yaml", layers=[21], label="NLA, layer 21"),
    "Qwen/Qwen3.5-2B": dict(kind="oracle", repo="neuronpedia/jacobian-lens", sub="qwen3.5-2b/oracle",
                            layers=list(range(8, 23, 2)), label="oracle lens"),
}

ORACLE_PROMPT = ("An activation vector from layer {layer} of a language model is enclosed in activation tags: "
                 "<activation>{mark}</activation>. Produce distinct concepts that encode this activation, "
                 "each as a '- ' bullet on its own line.")


class Reader:
    def __init__(self, g: Glass, spec: dict):
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        self.g, self.kind, self.label = g, spec["kind"], spec["label"]
        get = lambda f: hf_hub_download(spec["repo"], f)
        cfg = json.load(open(get(f"{spec['sub']}/adapter_config.json")))
        r, alpha = cfg["r"], cfg["lora_alpha"]
        self.scale = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r
        w = load_file(get(f"{spec['sub']}/adapter_model.safetensors"))
        self.mods = []
        for key in w:
            if ".lora_A." not in key:
                continue
            path = re.sub(r"^(base_model\.model\.)", "", key).split(".lora_A.")[0]
            path = path.replace("model.language_model.", "model.")
            mod = g.hf.get_submodule(path)
            A = w[key].to(g.device, torch.bfloat16)
            B = w[key.replace(".lora_A.", ".lora_B.")].to(g.device, torch.bfloat16)
            self.mods.append((mod, self._patched(mod, A, B)))
        self.layers = [i for i in spec["layers"] if i in g.taps]
        if self.kind == "nla":
            import yaml
            meta = yaml.safe_load(open(get(spec["meta"]), encoding="utf-8"))
            self.mark = meta["tokens"]["injection_token_id"]
            prompt = meta["prompt_templates"]["actor"].format(injection_char=meta["tokens"]["injection_char"])
            self.max_new = 220
            self.stop_text = "</explanation>"
        else:
            run = json.load(open(get(f"{spec['sub']}/run.json")))
            self.alpha = float(run["config"]["alpha"])
            mark = "㈎"
            self.mark = g.tok.encode(mark, add_special_tokens=False)[0]
            prompt = ORACLE_PROMPT.replace("{mark}", mark)
            self.max_new = 72
            self.stop_text = None
        self.prompt = prompt

    def _patched(self, mod, A, B):
        base, s = type(mod).forward, self.scale

        def forward(x, *a, **k):
            return base(mod, x, *a, **k) + ((x.to(A.dtype) @ A.T) @ B.T) * s
        return forward

    def on(self):
        for mod, f in self.mods:
            mod.forward = f

    def off(self):
        for mod, _ in self.mods:
            mod.__dict__.pop("forward", None)

    # ---- a batch of vectors is read together, one step() per token
    @torch.inference_mode()
    def begin(self, vectors: list[tuple[int, torch.Tensor]]):
        """vectors: [(layer, h[d])]. Returns the state that step() advances."""
        g = self.g
        self.on()
        try:
            caches, xs = [], []
            for layer, h in vectors:
                h = h.to(g.device).float()
                h = h / h.norm().clamp_min(1e-6)
                text = self.prompt.replace("{layer}", str(layer))
                ids = g.encode(g.render([{"role": "user", "content": text}], thinking=False))
                t = torch.tensor([ids], device=g.device)
                at = ids.index(self.mark)
                c = Cache(1, len(ids) + self.max_new + 8)
                if self.kind == "nla":  # add, at the output of block 1, matched to the norm already there
                    def add(x, at=at, h=h):
                        x = x.clone()
                        p = x[0, at].float()
                        x[0, at] = (p + p.norm() * h).to(x.dtype)
                        return x
                    x, _ = g.run(t, c, inject=(1, add))
                else:  # replace the marker's embedding
                    e = g.embed(t).clone()
                    e[0, at] = (self.alpha * h).to(e.dtype)
                    x, _ = g.run(t, c, embeds=e)
                caches.append(c)
                xs.append(x[:, -1])
            batch = caches[0] if len(caches) == 1 else Cache.join(caches, room=self.max_new + 8)
            nxt = g.logits(torch.cat(xs)).argmax(-1)
        finally:
            self.off()
        return {"cache": batch, "next": nxt, "out": [[t] for t in nxt.tolist()], "done": [False] * len(vectors), "n": 1}

    @torch.inference_mode()
    def step(self, s) -> bool:
        """One token for every read in the batch. True when all are finished."""
        self.on()
        try:
            x, _ = self.g.run(s["next"][:, None], s["cache"])
            s["next"] = self.g.logits(x[:, -1]).argmax(-1)
        finally:
            self.off()
        for b, t in enumerate(s["next"].tolist()):
            if s["done"][b]:
                continue
            s["out"][b].append(t)
            if t in self.g.stops or t == self.mark:
                s["done"][b] = True
        s["n"] += 1
        if self.stop_text and s["n"] % 8 == 0:
            for b, o in enumerate(s["out"]):
                if not s["done"][b] and self.stop_text in self.g.tok.decode(o[-24:]):
                    s["done"][b] = True
        return all(s["done"]) or s["n"] >= self.max_new

    def texts(self, s) -> list[str]:
        return [self.clean(self.g.tok.decode(o, skip_special_tokens=True)) for o in s["out"]]

    def clean(self, t: str) -> str:
        if self.kind == "nla":
            m = re.search(r"<explanation>\s*(.*?)\s*(?:</explanation>|$)", t, re.S)
            t = m.group(1) if m else t
            return re.sub(r"\n\s*\n+", "\n", t).strip()
        seen, out = set(), []
        for line in t.splitlines():
            w = line.lstrip("- ").strip()
            if w and w.lower() not in seen:
                seen.add(w.lower())
                out.append(w)
        return "\n".join(out[:10])


def load_reader(g: Glass):
    spec = READERS.get(g.name)
    if not spec:
        return None
    r = Reader(g, spec)
    return r if r.layers else None
