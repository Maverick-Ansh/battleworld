"""A world model you can watch think.

A ball bounces in a box. A small recurrent network sees one frame at a time and
predicts the next, learning as it goes. Nobody tells it about balls, walls or
speed. Every step it posts to BattleWorld:

    expect   what it predicts it will see, before it sees it
    see      what really came
    bits     how surprised it was by every cell
    mind     what small probes can read out of its hidden state, in words
    dream    now and then: ten steps with its eyes closed

Any world model can do the same. The whole contract is World below: open a run,
post steps, close it. A step is text, so a frame can be a grid, a table of
sensor values, or a sentence.

    BW_KEY=... python examples/ball.py --url http://127.0.0.1:8800"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import urllib.request

import torch
from torch import nn

W, H = 22, 9
MARK = " .:o@"


class World:
    """The door for any world model."""

    def __init__(self, url, key, title, model, task):
        self.url, self.key = url.rstrip("/"), key
        got = self._post("/api/runs", {"mode": "world", "title": title, "model": model, "task": task})
        self.id, self.token = got["id"], got["token"]

    def step(self, **step):
        """expect, see: text. bits: one number per character of see. mind: [[words, 0..1]]. note: a line of text."""
        return self._post(f"/api/runs/{self.id}/world", {"token": self.token, **step})

    def close(self):
        return self.step(end=True)

    def _post(self, path, body):
        q = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"x-key": self.key, "content-type": "application/json"})
        return json.load(urllib.request.urlopen(q, timeout=30))


class Ball:
    def __init__(self):
        self.x, self.y = random.uniform(3, W - 4), random.uniform(2, H - 3)
        a = random.uniform(0.35, 0.8) * random.choice((1, -1))
        self.vx, self.vy = 1.0 * random.choice((1, -1)), a

    def step(self):
        self.x += self.vx
        self.y += self.vy
        if self.x < 0 or self.x > W - 1:
            self.vx *= -1
            self.x += 2 * self.vx
        if self.y < 0 or self.y > H - 1:
            self.vy *= -1
            self.y += 2 * self.vy

    def frame(self):
        g = torch.zeros(H, W)
        g[min(H - 1, max(0, round(self.y))), min(W - 1, max(0, round(self.x)))] = 1
        return g


class Net(nn.Module):
    def __init__(self, d=160):
        super().__init__()
        self.see = nn.Sequential(nn.Linear(W * H, d), nn.GELU())
        self.core = nn.GRUCell(d, d)
        self.guess = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, W * H))
        self.probe = nn.Linear(d, 4)  # reads place and speed; its gradient never reaches the model

    def forward(self, frame, h):
        h = self.core(self.see(frame), h)
        return self.guess(h), h


def picture(p):
    """Probabilities as ink: how sure it is that the ball will be in each cell."""
    return "\n".join("".join(MARK[min(4, int(v ** 0.5 * 4.999))] for v in row).ljust(W) for row in p.view(H, W).tolist())


def words(m, v):
    """The probe's numbers, said in words, each with how clear the reading is."""
    x, y, vx, vy = v
    out = [("moving right" if vx > 0 else "moving left", min(1, abs(vx))),
           ("moving down" if vy > 0 else "moving up", min(1, abs(vy) * 1.6)),
           (f"ball near column {round((x + 1) / 2 * (W - 1)) + 1}, row {round((y + 1) / 2 * (H - 1)) + 1}", 0.8)]
    ahead = (1 - x) if vx > 0 else (x + 1)
    if ahead < 0.3:
        out.append(("wall ahead", 1 - ahead / 0.3 * 0.6))
    up = (1 - y) if vy > 0 else (y + 1)
    if up < 0.35:
        out.append(("floor coming" if vy > 0 else "ceiling coming", 1 - up / 0.35 * 0.6))
    return sorted(([w, round(float(s), 2)] for w, s in out), key=lambda q: -q[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8800")
    ap.add_argument("--steps", type=int, default=260)
    ap.add_argument("--pace", type=float, default=0.12)
    a = ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(1)
    random.seed(1)
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), 3e-3)
    world = World(a.url, os.environ.get("BW_KEY", ""), "A ball in a box", "GRU, 160 units", "Watch a ball. Predict where it will be next.")

    def learn(rounds):
        """Practise on many balls at once between the steps we watch."""
        for _ in range(rounds):
            balls = [Ball() for _ in range(48)]
            h, loss = torch.zeros(48, 160), 0
            f = torch.stack([b.frame().flatten() for b in balls])
            for t in range(14):
                lg, h = net(f, h)
                state = torch.tensor([[b.x / (W - 1) * 2 - 1, b.y / (H - 1) * 2 - 1, b.vx, b.vy] for b in balls])
                for b in balls:
                    b.step()
                f = torch.stack([b.frame().flatten() for b in balls])
                loss = loss + nn.functional.cross_entropy(lg, f.argmax(-1))
                if t > 1:
                    loss = loss + nn.functional.mse_loss(net.probe(h.detach()), state)
            opt.zero_grad()
            (loss / 14).backward()
            opt.step()

    ball, h, practised = Ball(), torch.zeros(1, 160), 0
    f = ball.frame()
    for n in range(a.steps):
        with torch.no_grad():
            lg, h = net(f.flatten()[None], h)
            p = lg.softmax(-1)[0]
            mind = words(net, net.probe(h)[0].tolist())
        ball.step()
        f = ball.frame()
        hit = int(f.argmax())
        # surprise of a cell: the ball was here and it did not think so, or it was sure and nothing came
        bits = [-math.log2(max(1e-4, float(p[i]))) if i == hit else -math.log2(max(1e-4, 1 - float(p[i]))) for i in range(W * H)]
        flat = [round(v, 1) for r in range(H) for v in [*bits[r * W : (r + 1) * W], 0]][:-1]
        world.step(expect=picture(p), see=picture(f), bits=flat, mind=mind, score=round(-math.log2(max(1e-4, float(p[hit]))), 2),
                   note=f"practised on {practised} other balls" if n % 20 == 0 and n <= 200 else None)
        if n and n % 65 == 0:  # eyes closed: feed it its own guesses, while the real ball goes on unseen
            g, hh, ghost, off = f, h, Ball(), []
            ghost.x, ghost.y, ghost.vx, ghost.vy = ball.x, ball.y, ball.vx, ball.vy
            for k in range(10):
                with torch.no_grad():
                    lg, hh = net(g.flatten()[None], hh)
                q = lg.softmax(-1)[0]
                g = torch.zeros(W * H)
                g[q.argmax()] = 1
                g = g.view(H, W)
                ghost.step()
                world.step(expect=picture(q), dream=k + 1)
                r = ghost.frame()
                off.append(abs(int(q.argmax()) % W - int(r.argmax()) % W) + abs(int(q.argmax()) // W - int(r.argmax()) // W))
                time.sleep(a.pace)
            world.step(note=f"opens its eyes. After 10 steps in the dark its ball was {off[-1]} cell{'s' * (off[-1] != 1)} from the real one")
        if n < 200:
            learn(3)
            practised += 144
        time.sleep(a.pace)
    world.close()


if __name__ == "__main__":
    main()
