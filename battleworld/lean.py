"""One token, fast.

transformers' layers are written to be general. For a single token most of the
time goes into Python deciding what to do, not into the GPU doing it. This is
the same arithmetic for Qwen3.5 with the deciding taken out: weights are looked
up once, norms are single calls, and the recurrent state is updated in place.

tests/test_engine.py checks it against the original layers."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def lin(mod):
    if type(mod) is torch.nn.Linear:
        w = mod.weight
        return lambda x: F.linear(x, w)
    if type(mod).__name__ == "Linear4bit":
        import bitsandbytes.functional as B
        w = mod.weight
        q = w.quant_state
        return lambda x: F.linear(x, B.dequantize_4bit(w.data, q).to(x.dtype).t())
    return mod


class Lean:
    def __init__(self, g):
        self.g, self.parts = g, []
        for i, lay in enumerate(g.layers):
            p = {"n1": 1.0 + lay.input_layernorm.weight.float(), "n2": 1.0 + lay.post_attention_layernorm.weight.float(),
                 "gate": lin(lay.mlp.gate_proj), "up": lin(lay.mlp.up_proj), "down": lin(lay.mlp.down_proj), "eps": lay.input_layernorm.eps}
            if g.full[i]:
                a = lay.self_attn
                p.update(q=lin(a.q_proj), k=lin(a.k_proj), v=lin(a.v_proj), o=lin(a.o_proj), D=a.head_dim,
                         qn=1.0 + a.q_norm.weight.float(), kn=1.0 + a.k_norm.weight.float(), rep=a.num_key_value_groups)
            else:
                a = lay.linear_attn
                p.update(qkv=lin(a.in_proj_qkv), z=lin(a.in_proj_z), b=lin(a.in_proj_b), a=lin(a.in_proj_a), o=lin(a.out_proj),
                         conv=a.conv1d.weight.squeeze(1), rate=-a.A_log.float().exp(), dt=a.dt_bias.float(), nw=a.norm.weight.float(),
                         ne=a.norm.variance_epsilon, split=(a.key_dim, a.key_dim, a.value_dim), Hk=a.num_k_heads, H=a.num_v_heads,
                         K=a.head_k_dim, V=a.head_v_dim)
            self.parts.append(p)

    def step(self, ids, cache):
        """ids [B]. Same contract as Glass.run for T = 1, without the time axis."""
        g = self.g
        B = ids.shape[0]
        cache.room(1)
        x = g.embed(ids)
        dev, dt = x.device, x.dtype
        one = B == 1
        if one:
            n = cache.n[0]
            pos, mask = torch.full((1, 1), n, device=dev), None
        else:
            at = torch.tensor(cache.n, device=dev)
            rows = torch.arange(B, device=dev)
            m = max(cache.n) + 1
            pos = at[:, None]
            mask = (torch.arange(m, device=dev)[None] <= at[:, None])[:, None, None]
        cos, sin = g.rotary(x, pos[None].expand(3, B, 1))
        cos, sin = cos[:, None], sin[:, None]  # [B, 1, 1, R]
        R = cos.shape[-1]
        taps = []
        d = (x.shape[-1],)
        for i, p in enumerate(self.parts):
            h = F.rms_norm(x.float(), d, p["n1"], p["eps"]).to(dt)
            if g.full[i]:
                D = p["D"]
                q, gate = p["q"](h).view(B, -1, 2 * D).split(D, -1)
                q = F.rms_norm(q.float(), (D,), p["qn"], p["eps"]).to(dt)[:, :, None]
                k = F.rms_norm(p["k"](h).view(B, -1, D).float(), (D,), p["kn"], p["eps"]).to(dt)[:, :, None]
                v = p["v"](h).view(B, -1, D)
                q, k = _turn(q, cos, sin, R), _turn(k, cos, sin, R)
                K, V = cache.k[i], cache.v[i]
                if one:
                    K[:, :, n], V[:, :, n] = k[:, :, 0], v
                    K, V = K[:, :, : n + 1], V[:, :, : n + 1]
                else:
                    K[rows, :, at], V[rows, :, at] = k[:, :, 0], v
                    K, V = K[:, :, :m], V[:, :, :m]
                if p["rep"] > 1:
                    K, V = _repeat(K, p["rep"]), _repeat(V, p["rep"])
                y = F.scaled_dot_product_attention(q, K, V, attn_mask=mask)[:, :, 0]
                y = p["o"]((y * gate.sigmoid()).reshape(B, -1))
            else:
                H, Kd, Vd = p["H"], p["K"], p["V"]
                c = cache.conv[i]
                c = torch.cat([c[:, :, 1:], p["qkv"](h)[:, :, None]], -1)
                cache.conv[i] = c
                mix = F.silu((c * p["conv"]).sum(-1))
                q, k, v = mix.split(p["split"], -1)
                q, k, v = q.view(B, -1, Kd).float(), k.view(B, -1, Kd).float(), v.view(B * H, 1, Vd).float()
                q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * Kd ** -0.5
                k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
                if p["Hk"] != H:
                    q, k = q.repeat_interleave(H // p["Hk"], 1), k.repeat_interleave(H // p["Hk"], 1)
                q, k = q.reshape(B * H, 1, Kd), k.reshape(B * H, Kd, 1)
                decay = (p["rate"] * F.softplus(p["a"](h).float() + p["dt"])).exp().view(B * H, 1, 1)
                beta = p["b"](h).sigmoid().float().view(B * H, 1, 1)
                S = cache.rec[i].view(B * H, Kd, Vd)
                S.mul_(decay)
                delta = (v - torch.bmm(k.transpose(1, 2), S)) * beta
                S.baddbmm_(k, delta)
                y = torch.bmm(q, S).view(B * H, Vd).to(dt)
                y = y.float()
                y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + p["ne"])
                y = (p["nw"] * y.to(dt)) * F.silu(p["z"](h).view(B * H, Vd).float())
                y = p["o"](y.to(dt).view(B, -1))
            x = x + y
            h = F.rms_norm(x.float(), d, p["n2"], p["eps"]).to(dt)
            x = x + p["down"](F.silu(p["gate"](h)) * p["up"](h))
            if i in g.tapset:
                taps.append(x)
        cache.n = [n + 1 for n in cache.n]
        return x[:, None], torch.stack(taps)[:, :, None]


def _turn(q, cos, sin, R):
    a, rest = q[..., :R], q[..., R:]
    x1, x2 = a.chunk(2, -1)
    a = a * cos + torch.cat([-x2, x1], -1) * sin
    return torch.cat([a, rest], -1) if rest.shape[-1] else a


def _repeat(t, r):
    B, H, T, D = t.shape
    return t[:, :, None].expand(B, H, r, T, D).reshape(B, H * r, T, D)
