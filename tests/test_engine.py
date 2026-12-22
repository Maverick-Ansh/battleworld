"""Run on a GPU machine: python tests/test_engine.py [model[:nf4]]

The lean step must agree with the original layers, alone and in a batch, and a
rewound conversation must continue exactly like one that was never interrupted."""

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from battleworld.engine import Seq, Shelf  # noqa: E402
from battleworld.glass import Cache, Glass, find_lens  # noqa: E402

name, _, quant = (sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3.5-2B").partition(":")
path, kind = find_lens(name)
g = Glass(name, quant=quant or None, lens_path=path, lens_kind=kind)
T = lambda ids: torch.tensor([ids], device="cuda")
texts = ["Write a haiku about a lighthouse that has forgotten the sea.", "List three prime numbers.",
         "Why does bread rise? Explain it to a child, slowly, with a story about tiny animals."]
prompts = [g.encode(g.render([{"role": "user", "content": t}])) for t in texts]


def fill(ids):
    c = Cache(1, 512)
    x, _ = g.run(T(ids), c)
    return c, g.logits(x[:, -1])


def cos(a, b):
    return torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


with torch.inference_mode():
    # 1. lean == original, step by step on the same tokens
    c1, lg = fill(prompts[0])
    c2 = Cache(1, 512); c2.restore(c1.snap()); c2.k = {i: t.clone() for i, t in c1.k.items()}; c2.v = {i: t.clone() for i, t in c1.v.items()}
    tok, same, worst = lg.argmax(-1), 0, 1.0
    for _ in range(40):
        a, ta = g.run(tok[:, None], c1)
        b, tb = g.lean.step(tok, c2)
        worst = min(worst, cos(ta, tb))
        la, lb = g.logits(a[:, -1]), g.logits(b[:, -1])
        same += int(la.argmax() == lb.argmax())
        tok = la.argmax(-1)
    print(f"lean vs original: {same}/40 same choice, worst cosine {worst:.5f}")
    assert same >= 38 and worst > 0.995

    # 2. a batch of three == each alone
    alone = []
    for p in prompts:
        c, lg = fill(p); t = lg.argmax(-1); out = [t.item()]
        for _ in range(24):
            x, _ = g.lean.step(t, c); t = g.logits(x[:, -1]).argmax(-1); out.append(t.item())
        alone.append(out)
    cs = [fill(p) for p in prompts]
    t = torch.cat([lg.argmax(-1) for _, lg in cs]); caches = [c for c, _ in cs]
    big, out = Cache.join(caches), [[i] for i in t.tolist()]
    for s in range(24):
        x, _ = g.lean.step(t, big); t = g.logits(x[:, -1]).argmax(-1)
        [o.append(i) for o, i in zip(out, t.tolist())]
        if s == 11:  # leave the batch and come back
            big.split(caches); big = Cache.join(caches)
    agree = [next((i for i, (a, b) in enumerate(zip(o, a_)) if a != b), 25) for o, a_ in zip(out, alone)]
    print("batch vs alone, tokens until they differ (25 = never):", agree)
    assert min(agree) >= 8

    # 3. rewind
    s = Seq(); ids = prompts[2]
    s.rewind(ids); x, _ = g.run(T(ids), s.cache); s.ids = list(ids); s.save()
    want = g.logits(x[:, -1]).argmax().item()
    t = torch.tensor([want], device="cuda")
    for _ in range(9):
        x, _ = g.lean.step(t, s.cache); s.ids.append(t.item()); t = g.logits(x[:, -1]).argmax(-1)
    same, keep = s.rewind(ids + [want, 11])
    print(f"rewind: {same} tokens in common, {keep} reused")
    assert keep == len(ids)
    x1, _ = g.run(T([want, 11]), s.cache)
    c, _ = fill(ids + [want, 11])
    x2, _ = g.run(T([11]), c); x1, _ = g.run(T([11]), s.cache)
    assert cos(x1, x2) > 0.995, cos(x1, x2)

    # 3b. an opening taken from the shelf == the same opening read again
    long = g.encode(g.render([{"role": "system", "content": "You are careful. " + "Rule: check your work twice. " * 260}, {"role": "user", "content": texts[1]}]))
    other = g.encode(g.render([{"role": "system", "content": "You are careful. " + "Rule: check your work twice. " * 260}, {"role": "user", "content": texts[0]}]))
    shelf = Shelf(); cut = shelf.cuts(long, g.im_start)[0]
    c = Cache(1, 512); g.run(T(long[:cut]), c); shelf.put(c, long, cut, [], None)
    assert shelf.take(prompts[0], g.device) is None
    c1, book = shelf.take(other, g.device)
    t0 = time.time(); x1, _ = g.run(T(other[cut:]), c1); torch.cuda.synchronize(); fast = time.time() - t0
    t0 = time.time(); c2, l2 = fill(other); torch.cuda.synchronize(); slow = time.time() - t0
    t1 = t2 = l2.argmax(-1); l1 = g.logits(x1[:, -1]); near, alike = cos(l1, l2), int(l1.argmax() == l2.argmax())
    for _ in range(20):
        a, _ = g.lean.step(t1, c1); b, _ = g.lean.step(t2, c2); t1, t2 = g.logits(a[:, -1]).argmax(-1), g.logits(b[:, -1]).argmax(-1)
        alike += int(t1 == t2)
        t1 = t2
    print(f"shelf: {cut} of {len(other)} tokens remembered, cosine {near:.5f}, {alike}/21 same choice, {fast:.2f} s instead of {slow:.2f} s")
    assert near > 0.995 and alike >= 20

    mid = [g.render([{"role": "system", "content": "Rule: check your work twice.\n" * 260 + f"\nFolder: /home/x/{r}/a\nBe kind."}, {"role": "user", "content": "hi"}]) for r in ("run-one", "run-two")]
    c = [shelf.cuts(g.encode(t), g.im_start, t, r, g.encode) for t, r in zip(mid, ("run-one", "run-two"))]
    first, second = (g.encode(t) for t in mid)
    print("cut before the run's own name:", c[0], "of", len(first))
    assert len(c[0]) == 1 and c[0] == c[1] and first[: c[0][0] + 1] == second[: c[0][0] + 1] and len(first) - c[0][0] < 60

    # 4. speed
    for B in (1, 3):
        c = Cache.join([fill(prompts[0])[0] for _ in range(B)]) if B > 1 else fill(prompts[0])[0]
        t = torch.full((B,), 11, device="cuda"); torch.cuda.synchronize(); t0 = time.time()
        for _ in range(60):
            x, tp = g.lean.step(t, c); lg = g.logits(x[:, -1]); g.read(tp[:, :, -1]); t = lg.argmax(-1); t.tolist()
        dt = (time.time() - t0) / 60
        print(f"lean with lens, {B} at once: {dt * 1000:.1f} ms = {B / dt:.1f} tok/s")
print("ok")
