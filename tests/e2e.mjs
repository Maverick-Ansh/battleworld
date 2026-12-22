// Drives the real page in Chrome like a person would: node tests/e2e.mjs "<link>" chat|ready|battle|duel|team|world|phone|old|nine|quick|talkers
// It deletes only the runs it began itself. Screenshots land in the folder you run it from.
// node e2e.mjs <link> <scenario> [keep] : one scenario in its own real browser
import { spawn } from "node:child_process"; import fs from "node:fs"; import os from "node:os"; import path from "node:path";
const [, , LINK, NAME, KEEP] = process.argv;
const dir = fs.mkdtempSync(path.join(os.tmpdir(), "bwe2e-"));
const ch = spawn(process.env.CHROME || "C:/Program Files/Google/Chrome/Application/chrome.exe", ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${dir}`, "--hide-scrollbars", "--no-first-run", "about:blank"]);
const ws = await new Promise(ok => { let b = ""; ch.stderr.on("data", d => { b += d; const m = b.match(/ws:\/\/\S+/); if (m) ok(m[0]); }); });
const tab = (await (await fetch(`http://127.0.0.1:${new URL(ws).port}/json`)).json()).find(t => t.type === "page");
const s = new WebSocket(tab.webSocketDebuggerUrl); await new Promise(z => { s.onopen = z; });
let id = 0, bad = 0; const wait = {}, mine = new Set(), t0 = Date.now();
const say = (...a) => console.log(`${NAME.padEnd(7)} ${((Date.now() - t0) / 1000).toFixed(0).padStart(3)}s `, ...a);
const ok = (c, what, extra = "") => { if (!c) bad++; say(c ? "ok  " : "BUG ", what, c && !extra ? "" : extra); return c; };
s.onmessage = e => { const m = JSON.parse(e.data); if (m.id) wait[m.id]?.(m); else if (m.method === "Runtime.exceptionThrown") ok(false, "page error", m.params.exceptionDetails.exception?.description?.slice(0, 300)); };
const cdp = (method, params = {}) => new Promise(z => { wait[++id] = z; s.send(JSON.stringify({ id, method, params })); });
const js = async x => { const r = await cdp("Runtime.evaluate", { expression: x, awaitPromise: true, returnByValue: true }); if (r.result?.exceptionDetails) { ok(false, "js", x.slice(0, 80) + " -> " + r.result.exceptionDetails.exception?.description?.slice(0, 200)); return; } return r.result?.result?.value; };
const nap = ms => new Promise(z => setTimeout(z, ms));
const until = async (x, ms = 60000, every = 250) => { const e = Date.now() + ms; while (Date.now() < e) { if (await js(x)) return true; await nap(every); } return false; };
const click = async (sel, n = 1) => { // a real mouse click in the middle of it
  const p = await js(`(()=>{const e=typeof ${JSON.stringify(sel)}==="string"&&(${sel.startsWith("text=") ? `[...document.querySelectorAll("button,a")].find(b=>b.offsetParent&&b.textContent.trim()===${JSON.stringify(sel.slice(5))})` : `document.querySelector(${JSON.stringify(sel)})`});if(!e)return null;e.scrollIntoView({block:"nearest"});const r=e.getBoundingClientRect();return r.width?[r.x+r.width/2,r.y+r.height/2]:null})()`);
  if (!p) { ok(false, "nothing to click", sel); return false; }
  await cdp("Input.dispatchMouseEvent", { type: "mouseMoved", x: p[0], y: p[1] });
  for (let i = 1; i <= n; i++) for (const type of ["mousePressed", "mouseReleased"]) await cdp("Input.dispatchMouseEvent", { type, x: p[0], y: p[1], button: "left", clickCount: i });
  return true;
};
const type = text => cdp("Input.insertText", { text });
const key = async (k, mod = 0) => { for (const type of ["keyDown", "keyUp"]) await cdp("Input.dispatchKeyEvent", { type, key: k, code: k === " " ? "Space" : k, modifiers: mod, ...(k === "Enter" && type === "keyDown" ? { text: "\r" } : {}), windowsVirtualKeyCode: { Enter: 13, " ": 32, ArrowLeft: 37, ArrowRight: 39, Home: 36, End: 35, Escape: 27 }[k] }); };
const shot = async f => fs.writeFileSync(f, Buffer.from((await cdp("Page.captureScreenshot", { format: "png" })).result.data, "base64"));
const size = (w, h, mobile = false) => cdp("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile });
const st = (n = 0) => js(`(()=>{const f=BW.film,A=f?.order[${n}];if(!A)return "";const x=f.status(A);return Array.isArray(x)?x.map(q=>q.textContent??q).join(""):x})()`);
const cur = async () => (await js("location.hash.slice(1).split('@')[0]")) || "";
const known = new Set(); // every run that was there before this scenario began: never touched
const started = async (before, ms = 15000) => { const o = await until(`location.hash.length>5 && location.hash.slice(1).split('@')[0]!==${JSON.stringify(before)} && !!BW.film?.meta`, ms, 50); const i = await cur();
  if (o && /^\d{6}-/.test(i) && !known.has(i)) mine.add(i); return o && i; }; // only what this scenario itself began
const over = ms => until("BW.film && !BW.open && BW.film.ticks.at(-1)?.k!=='begin' && BW.film.turns.at(-1)?.said!==true && BW.film.cur===BW.film.ticks.length-1", ms, 400);
const pick = (row, what, val) => js(`(()=>{const x=document.querySelectorAll('#roster .row')[${row}].querySelectorAll('select')[${what}];x.value=${JSON.stringify(val)};x.dispatchEvent(new Event('change'));return x.value===${JSON.stringify(val)}})()`);
const home = async () => { await js("location.hash=''"); await until("!document.querySelector('#ask').hidden", 5000); };
const task = async text => { await click("#task"); await type(text); };
const shown = (sel, n = 0) => js(`[...BW.film.order[${n}].scroll.querySelectorAll(${JSON.stringify(sel)})].filter(e=>e.offsetParent&&!e.classList.contains('x')).map(e=>e.querySelector('.t').innerText.trim())`);
const M4 = "Qwen/Qwen3.5-4B", M9 = "Qwen/Qwen3.5-9B";

const SCENES = {
  async chat() {
    ok(await js("document.querySelector('#roster select').selectedOptions[0].textContent") === "Qwen3.5-4B", "the quick model is suggested first");
    ok(/tokens a second/.test(await js("document.querySelector('#roster .pace')?.textContent||''")), "its speed is shown", await js("document.querySelector('#roster .pace')?.textContent"));
    await click("text=Begin"); ok(await js("/task first/.test(document.querySelector('#err').textContent)"), "an empty task is explained");
    await task("what do u think"); await key("Enter");
    const t = Date.now(), i = await started(""); ok(i, "Enter starts a run");
    ok(await until("[...BW.film.order[0].scroll.querySelectorAll('.you')].some(e=>e.offsetParent)", 2500, 40), "my words appear at once", `${Date.now() - t} ms`);
    ok(await until("BW.film.order[0].said.length>0", 20000, 60), "first word", `${((Date.now() - t) / 1000).toFixed(1)} s`);
    ok((await shown(".you")).length === 1, "my words are there once, not twice", JSON.stringify(await shown(".you")));
    ok(await over(90000), "it finishes"); const says = await shown(".says"), runs = await shown(".runs");
    ok(says.length && says.at(-1).length > 10, "it answers in words", JSON.stringify(says.at(-1)?.slice(0, 160))); ok(!runs.length, "without being forced to run a command", JSON.stringify(runs).slice(0, 200));
    ok(await until("!document.querySelector('#say').hidden", 4000), "I can say more"); await shot("E-chat.png");
    await click("#saytext"); await type("Name one animal. Just the word."); await key("Enter");
    ok(await until("BW.open", 5000, 50), "the follow-up starts"); ok(await until("[...BW.film.order[0].scroll.querySelectorAll('.you')].filter(e=>e.offsetParent).length===2", 3000, 50), "my second message appears"); say("     status while it works:", await st());
    ok(await over(60000), "the follow-up finishes"); say("     it said:", JSON.stringify((await shown(".says")).at(-1)), "status", await st());
    // stop in the middle, then carry on
    await click("#saytext"); await type("Write a 300 word story about a lighthouse."); await key("Enter"); await until("BW.open", 5000, 50);
    const n = await js("BW.film.order[0].said.length"); await until(`BW.film.order[0].said.length>${n + 15}`, 30000); await click("#stop");
    ok(await until("!BW.open", 8000, 60), "Stop stops it"); await nap(500); ok(await st() === "stopped", "and says so", await st());
    ok(await until("!document.querySelector('#say').hidden && !document.querySelector('#stop').offsetParent", 4000), "after a stop I can say more");
    await click("#saytext"); await type("Never mind. Say the word done."); await key("Enter"); await until("BW.open", 5000, 50);
    ok(await over(60000), "it carries on after a stop", JSON.stringify((await shown(".says")).at(-1)?.slice(0, 80))); ok(await st() === "finished", "status is finished", await st());
  },
  async ready() {
    const n = await js("BW.state.runs.length");
    await js("[...document.querySelectorAll('#ready button')].find(b=>/file that lies/i.test(b.textContent)).setAttribute('id','lies')"); await click("#lies", 2);
    const i = await started(""); ok(i, "a ready task starts with a double click"); await nap(2500);
    const made = await js(`BW.state.runs.filter(r=>r.title==='The file that lies'&&r.id>=${JSON.stringify(i.slice(0, 13))}).length`); ok(made === 1, "one run, not two", made);
    ok(await until("BW.film.order[0].ticks.some(t=>t.k==='run'&&!t.ev.start)", 60000), "it runs a command");
    ok(await js("!!document.querySelector('#runs a.on') && /running/.test((document.querySelector('#runs a.on small')||{}).textContent)"), "the sidebar says it is running");
    for (const v of ["context", "wire", "files"]) { await click(`[data-v=${v}]`); await nap(400); const x = await js("document.querySelector('#sheet').innerText.length"); ok(x > 60, `${v} opens while it runs`, x + " characters"); }
    await click("[data-v=story]"); ok(await over(150000), "it ends"); ok(await until("/passed|failed/.test((document.querySelector('#runs a.on small')||{}).textContent||'')", 9000), "the sidebar knows the result", await js("(document.querySelector('#runs a.on small')||{}).textContent"));
    say("     verdict", await st(), "| total.txt", JSON.stringify(await js("BW.film.order[0].files.filter(f=>f.path==='total.txt').at(-1)?.text")));
    // time travel
    await key("Home"); await nap(150); ok(await js("BW.film.cur") === 0, "Home goes to the start"); await key(" "); await nap(2500); const a = await js("BW.film.cur"); ok(a > 3, "space plays", a); await key(" "); await nap(100); const b = await js("BW.film.cur"); await nap(500); ok(await js("BW.film.cur") === b, "space pauses");
    await key("ArrowRight"); await nap(80); const c = await js("BW.film.cur"); ok(c > b, "right arrow steps", `${b} to ${c}`); await key("ArrowLeft"); await nap(80); ok(await js("BW.film.cur") <= b, "left arrow steps back");
    await click("#speed"); ok(await js("document.querySelector('#speed').textContent") === "2x", "speed changes"); await key(" "); await nap(300); ok(await js("BW.playing"), "space still plays after clicking a button"); await key(" ");
    await key("End"); await nap(200); ok(await js("BW.film.cur===BW.film.ticks.length-1"), "End goes to the end");
    const r = await js("(()=>{const r=document.querySelector('#reel').getBoundingClientRect();return [r.x+r.width*.4,r.y+r.height/2]})()"); for (const type of ["mousePressed", "mouseReleased"]) await cdp("Input.dispatchMouseEvent", { type, x: r[0], y: r[1], button: "left", clickCount: 1 }); await nap(250);
    const f = await js("BW.film.ticks[BW.film.cur].rt/BW.film.rt"); ok(Math.abs(f - .4) < .06, "clicking the strip goes there", f?.toFixed(2)); ok(await js("(()=>{const e=BW.film.order[0].tail?.getBoundingClientRect();return e&&e.bottom>60&&e.top<innerHeight-60})()"), "and the story follows");
    await js("(()=>{const e=[...document.querySelectorAll('#cols span[data-k]')].find(e=>e.rec?.said&&e.textContent.trim()&&e.offsetParent&&e.getBoundingClientRect().top>150&&e.getBoundingClientRect().top<700);e&&(e.id='w1')})()"); await click("#w1"); await nap(250); ok(await js("/@\\d+/.test(location.hash) && document.querySelectorAll('#words li').length>0 && document.querySelectorAll('#layers div').length>3 && document.querySelectorAll('#alts div').length>1"), "clicking a word shows the mind behind it", await js("location.hash"));
  },
  async battle() {
    await click("[data-m=battle]"); ok(await js("document.querySelectorAll('#roster .row').length") === 2, "battle has two rows");
    await pick(0, 0, M4); await pick(0, 1, "deepseek"); await pick(1, 0, M4); await pick(1, 1, "sakana");
    await task("Write the numbers 1 to 5 into five.txt, one per line. Then say done."); await click("#hascheck"); await type("test $(wc -l < five.txt) -ge 4 && grep -q 5 five.txt"); await click("text=Begin");
    ok(await started(""), "DeepSeek against Sakana starts"); ok(await until("BW.film.order.every(A=>A.said.length>0)", 60000), "both talk");
    ok(await over(150000), "both finish"); await nap(1200); say("    ", await js("(document.querySelector('#runs a.on small')||{}).textContent"), "|", await st(0), "|", await st(1));
    ok(await st(0) === "passed" && await st(1) === "passed", "both pass a check I wrote"); await click(".col:nth-child(2) header b"); await nap(200); ok(await js("BW.focus===BW.film.order[1] && /Birch/.test(document.querySelector('#mindtitle').textContent)"), "clicking a name shows that mind");
    await click("text=pick as winner"); ok(await until("BW.film.crown==='a'", 4000), "the crown works"); ok(await js("/all of them/.test(document.querySelector('#saytext').placeholder)"), "the box says who hears it"); await shot("E-battle.png");
    await click("#saytext"); await type("What did you just do? One short sentence."); await key("Enter"); ok(await until("BW.open", 6000, 50), "a follow-up to both starts"); say("     status", await st(0), "|", await st(1));
    ok(await over(150000), "and finishes"); say("     DeepSeek:", JSON.stringify((await shown(".says", 0)).at(-1)?.slice(0, 120)), "Sakana:", JSON.stringify((await shown(".says", 1)).at(-1)?.slice(0, 120)));
  },
  async team() {
    await click("[data-m=team]"); await click("text=Add another"); ok(await js("document.querySelectorAll('#roster .row').length") === 3, "a third agent can be added"); for (let i = 0; i < 3; i++) await pick(i, 0, M4);
    await task("Ask Birch for the capital of France and ask Cedar for the capital of Japan, both at once. Then write both answers into answers.txt."); await click("#hascheck"); await type("grep -qi paris answers.txt && grep -qi tokyo answers.txt"); await click("text=Begin");
    ok(await started(""), "a team of three starts"); ok(await until("BW.film.ticks.filter(t=>t.k==='ask').length>=2", 90000), "the lead asks both"); ok(await over(200000), "the team finishes"); await nap(800);
    say("    ", await st(0), "|", await st(1), "|", await st(2), "| asks", await js("BW.film.ticks.filter(t=>t.k==='ask').length")); ok(await st(0) === "passed", "the work passes its check"); ok(await st(1) === "finished" && await st(2) === "finished", "the helpers say finished"); await shot("E-team.png");
    ok(await js("/to Ash/.test(document.querySelector('#saytext').placeholder)"), "the box says the lead hears it"); await click("[data-v=files]"); await nap(300); ok(await js("/answers.txt/.test(document.querySelector('#sheet').innerText)"), "files are shared");
  },
  async world() {
    await js("[...document.querySelectorAll('#ready button')].find(b=>/ball in a box/i.test(b.textContent)).setAttribute('id','ball')"); await click("#ball", 2); ok(await started("", 40000), "the ball starts"); const n = await js("BW.state.runs.filter(r=>r.mode==='world'&&r.status==='running').length");
    ok(await until("BW.film.page(BW.film.order[0])?.ev.n>8", 20000), "it moves"); ok(n <= 1, "one ball, not two", n); await shot("E-world.png"); ok(await js("document.querySelector('#say').offsetParent===null"), "no chat box for a ball"); await click("#stop"); ok(await until("!BW.open", 8000), "Stop stops the ball");
    const a = await js("BW.film.ticks.length"); await nap(1500); ok(await js("BW.film.ticks.length") === a, "and it stays stopped"); await key("Home"); await key(" "); await nap(900); ok(await js("BW.film.cur") > 1, "it replays"); await key(" ");
  },
  async phone() {
    await size(390, 844, true); await nap(400); const wide = () => js("document.documentElement.scrollWidth<=390 && document.body.scrollWidth<=390"); ok(await wide(), "nothing spills sideways on the start page"); await shot("E-phone0.png");
    ok(await js("(()=>{const e=document.querySelector('#menu, #menu2');return !!e?.offsetParent})()"), "past runs can be reached from the start page on a phone");
    await task("Say hello in French. One line."); await click("text=Begin"); ok(await started(""), "a run starts on a phone"); ok(await over(60000), "and finishes"); await nap(600); ok(await wide(), "nothing spills sideways in a run"); await shot("E-phone1.png");
    ok(await js("(()=>{const a=document.querySelector('#say').getBoundingClientRect(),b=document.querySelector('#time').getBoundingClientRect(),m=document.querySelector('#mind').getBoundingClientRect();return a.bottom<=m.top+1&&m.bottom<=b.top+1&&b.bottom<=844})()"), "say box, mind and time do not overlap");
    await click("#menu"); await nap(400); ok(await js("document.querySelector('#side').getBoundingClientRect().left===0"), "the runs open"); await shot("E-phone2.png"); await click("#runs a:nth-of-type(2)"); await nap(1500); ok(await js("document.querySelector('#side').getBoundingClientRect().right<=0"), "picking one closes them");
    for (const v of ["context", "wire", "files", "story"]) { await click(`[data-v=${v}]`); await nap(250); ok(await wide(), `${v} fits`); }
  },
  async old() { // every kept run opens, and every moment of it can be reached
    const [part, of] = (process.env.PART || "0/1").split("/").map(Number), ids = (await js("BW.state.runs.filter(r=>r.status!=='running').map(r=>r.id)")).filter((_, i) => i % of === part); say("    ", ids.length, "kept runs");
    for (const i of ids) {
      await js(`location.hash=${JSON.stringify(i)}`); const o = await until(`BW.id===${JSON.stringify(i)} && BW.film?.ticks.length>1 && BW.film.ticks.at(-1).k!=='x' && BW.next>0 && !BW.open`, 20000, 100); if (!o) { ok(false, "opens", i); continue; } await nap(250);
      const r = await js(`(()=>{const f=BW.film,n=f.ticks.length,seen=new Set();for(let i=-1;i<n;i+=Math.max(1,n>>9)){f.seek(i);for(const A of f.order){const s=f.status(A);seen.add(Array.isArray(s)?s[0].textContent:s)}}for(let i=n-1;i>=0;i-=Math.max(1,n>>7))f.seek(i);const left=[...document.querySelectorAll('#cols .b')].filter(e=>!e.classList.contains('x')&&e.offsetParent).length;f.seek(n-1);const no=[...document.querySelectorAll('#cols .b .t')].filter(t=>!t.textContent.trim()&&t.parentElement.offsetParent).length;const ud=(document.querySelector('#stage').innerText.match(/undefined|NaN|\\[object/)||[])[0];return {n,seen:[...seen],left,no,ud}})()`);
      if (r) { const fine = !r.ud && !r.no; ok(fine, `replay ${i} ${r.n} moments`, fine ? "" : JSON.stringify(r)); }
      for (const v of ["context", "wire", "files", "story"]) { await js(`document.querySelector('[data-v=${v}]').click()`); await nap(110); const u = await js("(document.querySelector('#stage').innerText.match(/undefined|NaN|\\[object/)||[])[0]"); if (u) ok(false, `${v} of ${i} shows ${u}`); }
    }
  },
  async nine() { // the slow model, its sentence reader, and a chat with it
    await pick(0, 0, M9); await task("In one short sentence: why is the sky blue?"); await js("document.querySelector('#thinking').click()"); await click("text=Begin"); ok(await started(""), "a chat with the 9B starts"); const t = Date.now(); ok(await over(90000), "it answers", `${((Date.now() - t) / 1000).toFixed(0)} s`); say("     it said", JSON.stringify((await shown(".says")).at(-1)));
    await js("(()=>{const e=[...document.querySelectorAll('.says span[data-k]')].filter(e=>e.offsetParent&&e.textContent.trim().length>2)[4];e.id='w9'})()"); await click("#w9"); await nap(300); const n = await js("(BW.film.order[0].deep||[]).length"); ok(await until("!document.querySelector('#deepgo').disabled && document.querySelector('#deepgo').offsetParent", 3000), "Read this moment is there");
    const pos = await js("BW.moment.pos"); await click("#deepgo"); await nap(400); ok(await js("/Being read/.test(document.querySelector('#deep').textContent)"), "it says it is reading", await js("document.querySelector('#deep').textContent.slice(0,80)"));
    const u = Date.now(); ok(await until(`(BW.film.order[0].deep||[]).some(d=>d.pos===${pos})`, 150000, 500), "the reading arrives", `${((Date.now() - u) / 1000).toFixed(0)} s`); await nap(400); say("     it reads:", JSON.stringify(await js("document.querySelector('#deep').textContent.slice(0,260)"))); await shot("E-nine.png");
  },
  async quick() { // the second run on a harness must not read its opening again
    for (const kind of ["deepseek", "sakana"]) for (let i = 0; i < 2; i++) { await home(); await pick(0, 0, M4); await pick(0, 1, kind); const b = await cur(); await task(i ? "Say the word pear." : "Say the word apple."); await click("text=Begin"); const o = await started(b); if (!ok(o, `${kind} run ${i + 1} starts`)) continue; await until("BW.film.order[0].said.length>0", 60000, 60); const r = await js("(()=>{const A=BW.film.order[0],c=A.ticks.find(t=>t.k==='ctx'),k=A.ticks.find(t=>t.rec);return {asked:c.t/1000,word:k.t/1000,kept:c.ev.kept,of:c.ev.n,bits:Object.keys(A.calls[c.ev.c].bits).length}})()"); say(`     ${kind} run ${i + 1}: asked at ${r.asked}s, first word at ${r.word}s, ${r.kept} of ${r.of} remembered, ${r.bits} words with their surprise`); if (i) ok(r.kept > 3000 && r.word - r.asked < 3.5, "the second time is quick"); ok(r.bits >= r.of - 1, "and nothing is missing from the record", r.bits); ok(await over(60000), "it finishes", JSON.stringify((await shown(".says")).at(-1)?.slice(0, 60))); }
  },
  async duel() { // two different models, one on each GPU, then every paper and every view
    await click("[data-m=battle]"); await pick(0, 0, M9); await pick(0, 1, "bare"); await pick(1, 0, M4); await pick(1, 1, "bare");
    await task("Write the first five prime numbers into primes.txt, one per line."); await click("#hascheck"); await type('test "$(tr -s "\\n " "  " < primes.txt | xargs)" = "2 3 5 7 11"'); await click("text=Begin");
    ok(await started(""), "9B against 4B starts"); ok(await until("BW.film.order.every(A=>A.said.length>0)", 40000), "both talk at the same time"); ok(await over(170000), "both finish"); await nap(900);
    say("    ", await st(0), "|", await st(1)); ok(await st(0) === "passed" && await st(1) === "passed", "both pass");
    for (const c of ["black", "white", "sepia"]) { await js(`document.querySelector('[data-p=${c}]').click()`); await nap(250); const k = await js("(()=>{const l=c=>{const v=c.match(/[\\d.]+/g).slice(0,3).map(x=>{x/=255;return x<=.03928?x/12.92:((x+.055)/1.055)**2.4});return .2126*v[0]+.7152*v[1]+.0722*v[2]},b=l(getComputedStyle(document.body).backgroundColor),t=l(getComputedStyle(document.querySelector('#runs a.on span')).color);return (Math.max(b,t)+.05)/(Math.min(b,t)+.05)})()"); ok(k > 7, `${c} paper is readable`, `contrast ${k?.toFixed(1)}`); await shot(`E-${c}.png`); }
    await js("document.querySelector('[data-p=black]').click()"); for (const v of ["context", "wire", "files", "story"]) { await click(`[data-v=${v}]`); await nap(300); ok(await js("document.querySelector('#stage').innerText.trim().length>80"), `${v} has something to show`); if (v !== "story") await shot(`E-v-${v}.png`); }
  },
  async talkers() { // things that broke before
    const go = async (text, set) => { await home(); await js("(()=>{const m=document.querySelector('[data-m=alone]');m.click();const h=document.querySelector('#hascheck');if(h.checked)h.click()})()"); await set?.(); const b = await cur(); await task(text); await click("text=Begin"); return started(b); };
    ok(await go("Start a web server with python3 -m http.server 8123 in the background, then fetch http://127.0.0.1:8123 with curl and tell me the status code."), "server task starts"); const t = Date.now(); ok(await over(100000), "a background server does not hang it", `${((Date.now() - t) / 1000).toFixed(0)} s`); say("     it said", JSON.stringify((await shown(".says")).at(-1)?.slice(0, 140)));
    ok(await go('Write README.md for a tool called zed. It must contain a fenced ```bash code block showing "zed run", then a line saying MIT License.', () => js("document.querySelector('#thinking').click()")), "fence task starts, without thinking"); ok(await over(90000), "it ends"); const rd = await js("BW.film.order[0].files.filter(f=>f.path==='README.md').at(-1)?.text"); ok(/MIT License/.test(rd || "") && /zed run/.test(rd || ""), "a file with a code block in it survives", JSON.stringify(rd?.slice(0, 160))); ok(!(await shown(".thinks")).length, "no thinking when it is switched off");
    ok(await go("Run the command date and tell me the year.", () => js("document.querySelector('#dream').click()")), "date task starts, without imagining"); ok(await over(60000), "it ends"); ok(!(await shown(".expects")).length && (await shown(".runs")).length > 0, "it ran a command and imagined nothing");
  },
};
process.on("exit", () => ch.kill());
const stop = setTimeout(() => { ok(false, "ran out of time"); process.exit(1); }, 280000);
await cdp("Runtime.enable"); await cdp("Page.enable"); await size(1440, 900); await cdp("Page.navigate", { url: LINK });
if (ok(await until("typeof BW!=='undefined' && BW.state?.models?.length>0", 25000), "the page opens")) { for (const i of await js('BW.state.runs.map(r=>r.id)')) known.add(i); await nap(200); try { await SCENES[NAME](); } catch (e) { ok(false, "test itself", e.stack?.slice(0, 300)); } }
if (!KEEP && NAME !== "old") for (const i of mine) await js(`fetch('/api/runs/${i}/delete',{method:'POST',headers:{'content-type':'application/json'},body:'{}'}).then(r=>r.status)`);
say(bad ? `${bad} BUGS` : "all fine", "| made and removed", [...mine].join(" ")); clearTimeout(stop); ch.kill(); process.exit(bad ? 1 : 0);
