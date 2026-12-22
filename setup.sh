#!/usr/bin/env bash
# Everything BattleWorld needs on a fresh Colab or Kaggle machine. About a minute.
set -u
BIN=/opt/bw/bin; mkdir -p "$BIN" /opt/node; chmod 755 /opt/bw "$BIN"
say() { printf '  %s\n' "$*"; }

# exact: BattleWorld reads the layers from inside, and those insides change between versions
pip install -q "transformers==5.24.1" flash-linear-attention bitsandbytes aiohttp pyyaml gradio 2>&1 | grep -iE '^error' | grep -v 'dependency resolver' && say "pip had a problem"

if [ ! -x "$BIN/cloudflared" ]; then
  curl -fsSL -o "$BIN/cloudflared" https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod 755 "$BIN/cloudflared"
fi

# DeepSeek Harness needs Node 24.9 or newer
if [ ! -x /opt/node/bin/node ]; then
  V=$(curl -fsSL https://nodejs.org/dist/latest-v24.x/SHASUMS256.txt | grep -o 'node-v24[0-9.]*-linux-x64.tar.xz' | head -1)
  curl -fsSL "https://nodejs.org/dist/latest-v24.x/$V" | tar -xJ -C /opt/node --strip-components=1
fi
if [ ! -x /opt/node/bin/dsh ]; then
  PATH=/opt/node/bin:$PATH /opt/node/bin/npm i -g --silent @deepseek-ai/dsh@0.2.1-rc.5 >/tmp/dsh.log 2>&1 || say "DeepSeek Harness did not install, see /tmp/dsh.log"
fi

# Sakana Code: the official installer checks its own checksum
if [ ! -x "$BIN/sakana" ]; then
  export HOME=/opt/bw/sakana-home; mkdir -p "$HOME"
  curl -fsSL https://dl.code.sakana.ai/cli/install.sh -o /tmp/sakana-install.sh && sh /tmp/sakana-install.sh >/tmp/sakana.log 2>&1
  S=$(find "$HOME" -name sakana \( -type f -o -type l \) 2>/dev/null | head -1)
  if [ -n "$S" ]; then ln -sf "$(readlink -f "$S")" "$BIN/sakana"; chmod -R a+rX /opt/bw; else say "Sakana Code did not install, see /tmp/sakana.log"; fi
  export HOME=/root
fi

# ask: how a lead talks to its team, from any shell
cat > "$BIN/ask" <<'PY'
#!/usr/bin/python3
import json, os, sys, urllib.request
to = sys.argv[1] if len(sys.argv) > 1 else ""
text = " ".join(sys.argv[2:]) or ("" if sys.stdin.isatty() else sys.stdin.read())
req = urllib.request.Request(os.environ["BW_URL"] + "/agent/ask", json.dumps({"to": to, "text": text}).encode(),
                             {"authorization": "Bearer " + os.environ["BW_KEY"], "content-type": "application/json"})
print(urllib.request.urlopen(req, timeout=3600).read().decode())
PY
chmod 755 "$BIN/ask"
chmod -R a+rX /opt/node /opt/bw
say "node $(/opt/node/bin/node -v 2>/dev/null)  dsh $(PATH=/opt/node/bin:$PATH dsh --version 2>/dev/null | head -1)  sakana $($BIN/sakana --version 2>/dev/null | head -1)"
