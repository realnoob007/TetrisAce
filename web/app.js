"use strict";

const $ = id => document.getElementById(id);
const canvas = $("game");
const ctx = canvas.getContext("2d");
const color = {
  I:"#54d9fc", J:"#688afe", L:"#ff995f", O:"#ffda63",
  S:"#61e3a2", T:"#bd8bff", Z:"#ff707e", G:"#798ca8"
};
const patterns = {
  I:["IIII"], J:["J..","JJJ"], L:["..L","LLL"], O:["OO","OO"],
  S:[".SS","SS."], T:[".T.","TTT"], Z:["ZZ.",".ZZ"]
};
const defaults = {sprint:620000, duel:640016};
const FLEX_URL = "https://raw.githubusercontent.com/realnoob007/TetrisAce/live/endpoint.json";
const localHost = ["localhost","127.0.0.1"].includes(location.hostname);
const hasFlex = location.origin === "https://realnoob007.github.io" ||
  (localHost && new URLSearchParams(location.search).get("flexDev")==="1");
const keys = {
  ArrowLeft:1, ArrowRight:2, ArrowDown:4, ArrowUp:8,
  KeyX:8, KeyZ:16, Space:32, KeyC:64, ShiftLeft:64, KeyA:128
};
const results = {
  complete:"40 lines cleared", topout:"Topped out", timeout:"Time limit",
  win:"You win", loss:"AI wins", draw:"Draw"
};

let mode = "sprint", phase = "loading", worker, state, id = 0, busy = false;
let width, height, lastTime = 0, credit = 0, taps = 0;
let connection, localLevel = "normal";
const held = new Map();
const solo = () => mode === "sprint";
const flex = () => mode === "flex";
const seedMode = () => solo() ? "sprint" : "duel";

function box(x,y,w,h,r,fill,stroke) {
  ctx.beginPath();
  ctx.roundRect(x,y,w,h,r);
  ctx.fillStyle = fill;
  ctx.fill();
  if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.stroke();
  }
}

function tile(x,y,s,k,ghost=false) {
  const c = color[k];
  const r = s > 16 ? 3 : 1;
  if (ghost) {
    box(x+1.5,y+1.5,s-3,s-3,r,c+"22",c+"ac");
    return;
  }
  box(x+.5,y+.5,s-1,s-1,r,c);
  ctx.fillStyle = "#ffffff55";
  ctx.fillRect(x+2,y+1,s-4,Math.max(1,s*.08));
  ctx.fillStyle = "#0b102632";
  ctx.fillRect(x+2,y+s*.8,s-4,s*.15);
}

function label(text,x,y,size,c="#afbed5",align="center") {
  ctx.textAlign = align;
  ctx.font = "600 "+size+"px 'Segoe UI',sans-serif";
  ctx.fillStyle = c;
  ctx.fillText(text,x,y);
}

function preview(kind,cx,cy,s) {
  if (!kind) return;
  const rows = patterns[kind];
  rows.forEach((row,j) => [...row].forEach((cell,i) => {
    if (cell !== ".") tile(cx+(i-row.length/2)*s,cy+(j-rows.length/2)*s,s,cell);
  }));
}

function well(p,x,y,s,seat) {
  const w = 10*s, h = 20*s, size = Math.max(11,Math.min(15,s*.7));
  const human = seat === 0 && !solo();
  ctx.save();
  ctx.translate(x,y);
  box(-3,-3,w+6,h+6,5,"#090e18","#42516a");
  ctx.beginPath();
  for (let i=1; i<20; i++) {
    ctx.moveTo(0,i*s+.5); ctx.lineTo(w,i*s+.5);
    if (i<10) { ctx.moveTo(i*s+.5,0); ctx.lineTo(i*s+.5,h); }
  }
  ctx.strokeStyle = "#192231";
  ctx.stroke();
  if (p) {
    p.board.forEach((row,j) => [...row].forEach((cell,i) => {
      if (cell !== ".") tile(i*s,j*s,s,cell);
    }));
    for (const [i,j] of p.ghost) tile(i*s,j*s,s,p.kind,true);
    for (const [i,j] of p.active) tile(i*s,j*s,s,p.kind);
    if (!solo()) {
      const bar = Math.min(20,p.pending)*s;
      ctx.fillStyle = "#ff707e";
      ctx.fillRect(-10,h-bar,5,bar);
    }
  }
  if (solo()) {
    const side = 3.2*s, ps = .81*s;
    const cx = w+side;
    label("Next",cx,size,size);
    box(cx-2.15*s,1.6*s,4.3*s,8.6*s,8,"#0f1623","#303e53");
    p?.next.forEach((k,i) => preview(k,cx,(3.1+i*2.75)*s,ps));
    label("Piece",-side,size,size);
    box(-side-2.15*s,1.6*s,4.3*s,3.2*s,8,"#0f1623","#303e53");
    if(p) preview(p.kind,-side,3.2*s,ps);
  } else {
    const name = human ? "You" : flex() ? "Flex" : "AI";
    label(name+"  ·  "+(p?.lines ?? 0)+" lines",w/2,-11,size,human?"#65eed1":flex()?"#ffb677":"#bfd0ff");
    const cx = human ? -2.45*s : w+2.45*s;
    const ps = Math.max(6,.68*s);
    label("Next",cx,size,size);
    p?.next.slice(0,5).forEach((k,i) => preview(k,cx,(3.2+i*2.5)*s,ps));
    const holdY = (flex()?16:11)*s;
    label("Hold",cx,holdY,size);
    ctx.globalAlpha = p?.canHold ? 1 : .5;
    if(p?.hold) preview(p.hold,cx,holdY+1.8*s,ps);
    else label("–",cx,holdY+2*s,size);
    ctx.globalAlpha = 1;
    label("Attack  "+(p?.attack ?? 0),w/2,h+22,size);
  }
  ctx.restore();
}

function draw() {
  ctx.clearRect(0,0,width,height);
  const space = solo() ? 62 : 101;
  const s = Math.floor(Math.min(width/(solo()?22:31), (height-space)/20));
  if (s < 5) return;
  const y = Math.floor((height-s*20)/2) + (solo()? 9 : 15);
  const cx = Math.floor(width/2);
  if(solo()) well(state?.players[0],cx-5*s,y,s,0);
  else {
    const gap = Math.max(12,s*.82);
    well(state?.players[0],cx-10*s-gap,y,s,0);
    well(state?.players[1],cx+gap,y,s,1);
  }
}

new ResizeObserver(() => {
  width = canvas.clientWidth;
  height = canvas.clientHeight;
  const scale = Math.min(3,window.devicePixelRatio || 1);
  canvas.width = Math.round(width*scale);
  canvas.height = Math.round(height*scale);
  ctx.setTransform(scale,0,0,scale,0,0);
  draw();
}).observe(canvas);

function stats() {
  const time = (state?.tick ?? 0)/30;
  const player = state?.players[0];
  const ms = Math.round(time*1000);
  const pad = x => String(x).padStart(2,"0");
  $("seconds").textContent = pad(Math.floor(ms/60000))+":"+pad(Math.floor(ms/1000)%60);
  $("ms").textContent = "."+String(ms%1000).padStart(3,"0");
  const lines = player?.lines || 0, pieces = player?.pieces || 0;
  $("progress").firstElementChild.style.width = Math.min(100,2.5*lines)+"%";
  $("progress").setAttribute("aria-valuenow",Math.min(lines,40));
  const values = [lines,pieces,time?(pieces/time).toFixed(2):"0.00"];
  if(flex()) values.push(time?(state.players[1].pieces/time).toFixed(2):"0.00");
  $("stats").querySelectorAll("b").forEach((el,i) => {
    el.firstChild.data = String(values[i]);
  });
}

function clearKeys() {
  held.clear();
  taps = 0;
}

// Flex owns the simulation clock. Only the game controls and match settings go upstream.
function disconnect() {
  const current = connection;
  connection = null;
  if (!current) return;
  clearTimeout(current.timer);
  current.abort.abort();
  current.socket?.close();
}

function send(message) {
  const ws = connection?.socket;
  if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify(message));
}

function failDuel(message) {
  disconnect();
  change("error");
  $("hint").textContent = message+" Retry or choose Play vs AI for a local game.";
}

async function connect() {
  change("connecting");
  const current = connection = {abort:new AbortController()};
  const fail = () => {
    if (connection === current) failDuel("Flex is offline or the connection was lost.");
  };
  current.watch = (delay=8000) => {
    clearTimeout(current.timer);
    current.timer = setTimeout(fail,delay);
  };
  current.watch(10000);
  try {
    let url = "ws://127.0.0.1:17832/duel";
    if (!localHost) {
      const response = await fetch(FLEX_URL+"?t="+Math.floor(Date.now()/1000),{
        signal:current.abort.signal, cache:"no-store", credentials:"omit", referrerPolicy:"no-referrer"
      });
      if (!response.ok) return fail();
      url = (await response.json()).url;
      if (typeof url !== "string" || !/^wss:\/\/[a-z0-9-]+\.trycloudflare\.com\/duel$/.test(url)) return fail();
    }
    if (connection !== current) return;
    const ws = current.socket = new WebSocket(url);
    ws.onopen = () => {
      if (connection === current) send({type:"start",seed:defaults.duel,pps:$("pps").valueAsNumber});
    };
    ws.onerror = ws.onclose = fail;
    ws.onmessage = event => {
      if (connection !== current) return;
      try {
        const frame = JSON.parse(event.data);
        if (frame.type === "error") return failDuel(frame.message || "Flex is unavailable.");
        if (frame.type !== "state" || frame.players?.length !== 2 ||
            !["playing","win","loss","draw"].includes(frame.status)) return fail();
        state = frame;
        clearTimeout(current.timer);
        if (state.status !== "playing") {
          disconnect();
          change("finished");
        } else {
          if (phase === "connecting") change(state.paused?"paused":"running");
          if (phase === "running") current.watch();
        }
        stats();
        draw();
      } catch {
        fail();
      }
    };
  } catch {
    fail();
  }
}

function change(next) {
  phase = next;
  clearKeys();
  const live = phase === "running";
  const error = phase === "error";
  const wait = phase === "loading" || phase === "resetting";
  const connecting = phase === "connecting";
  const over = phase === "finished";
  const done = over && results[state.status];
  $("stage").classList.toggle("live",live);
  $("status").textContent = done || ({
    running:solo()?"AI running":"In play",loading:"Loading engine",error:flex()?"Disconnected":"Could not load",
    paused:"Paused",ready:"Ready",resetting:"Preparing",connecting:"Connecting"
  })[phase];
  $("toast").hidden = !over && phase !== "paused";
  $("toast").textContent = done || "Paused";
  $("action").querySelector("use").setAttribute("href",live?"#i-pause":"#i-play");
  $("action").querySelector("span").textContent =
    live?"Pause":error?"Retry":connecting?"Connecting…":wait?"Loading…":over?"Run again":phase==="paused"?"Resume":solo()?"Start sprint":"Start duel";
  $("action").disabled = wait || connecting;
  $("stop").hidden = !flex() || !(live || connecting || phase==="paused");
  $("reset").hidden = flex() && (connecting || error || phase==="ready");
  $("pps").disabled = connecting;
  for (const name of ["reset","seed","shuffle"]) $(name).disabled = connecting || wait || (error&&!flex());
  $("level").disabled = wait || (error&&!flex());
  for (const name of ["sprint","duel"]) $(name).disabled = wait || (error&&!flex());
  $("hint").textContent = error ? "The engine could not start. Check your connection and retry." :
    phase==="loading" ? "Loading Python and NumPy on this device…" :
    solo() ? "Time follows the 30 Hz simulation. Change the seed to try a new piece sequence." :
    flex() ? "Your controls, seed and AI speed go to the Flex server. It streams both boards back." :
    "Play on the left. Clear lines to send garbage. Press P to pause.";
  if(live) {
    credit = 0;
    lastTime = performance.now();
  }
}

function reset(start=false) {
  disconnect();
  clearKeys();
  state = null;
  draw();
  stats();
  if (flex()) {
    if (start) connect();
    else change("ready");
    return;
  }
  change("resetting");
  busy = true;
  autoStart = start;
  worker.postMessage({id:++id,mode,seed:defaults[mode],level:$("level").value});
}

const touchLayout = matchMedia("(pointer: coarse), (max-width: 820px)");
function updateTouch() {
  $("touch").hidden = solo() || !touchLayout.matches;
}
touchLayout.addEventListener("change",updateTouch);

function switchMode(name,start=false) {
  mode = name;
  document.body.classList.toggle("duel",!solo());
  document.body.classList.toggle("flex",flex());
  for (const tab of ["sprint","duel","flex"]) $(tab).setAttribute("aria-pressed",String(tab===name));
  $("level").value = flex()?"flex":localLevel;
  $("title").textContent = solo()?"40-line sprint":flex()?"Challenge Flex":"Play vs AI";
  $("caption").textContent = solo()?"Watch the AI place each piece using the current shape and two previews.":
    flex()?"Play on the left and adjust the AI’s speed at any time. Flex is available when its host is online.":
    "Same piece sequence. Stay alive longer than the AI to win.";
  $("seed").value = defaults[seedMode()];
  $("seed").setCustomValidity("");
  $("keys").hidden = solo();
  $("padHint").hidden = true;
  updateTouch();
  $("progress").hidden = !solo();
  for(const el of $("option").children) el.hidden = (el.htmlFor || el.id)===(solo()?"level":"speed");
  $("pace").hidden = !flex();
  const labels = solo()?["Lines","Pieces","PPS"]:["Your lines","Pieces","Your PPS"];
  if(flex()) labels.push("AI PPS");
  $("stats").innerHTML = labels
    .map((k,i)=>"<div>"+k+"<b>0"+(solo()&&!i?"<span> / 40</span>":"")+"</b></div>").join("");
  if (flex()) {
    $("stats").lastElementChild.lastElementChild.id = "aiPps";
    $("aiPps").title = "Average pieces per second since the start of this duel";
    worker?.terminate();
    worker = null;
  }
  if (!flex() && !worker) {
    disconnect();
    state = null;
    stats();
    draw();
    autoStart = start;
    boot();
  } else reset(start);
}

let autoStart = false;
function boot() {
  change("loading");
  worker?.terminate();
  const source = worker = new Worker("worker.js");
  worker.onerror = () => { if (worker === source) change("error"); };
  worker.onmessage = ({data}) => {
    if (worker !== source) return;
    if (data.type === "error") { change("error"); return; }
    if (data.type === "ready") { reset(autoStart); return; }
    if (data.id !== id) return;
    busy = false;
    state = data.state;
    if (state.status !== "playing") change("finished");
    else if (phase === "resetting") change(autoStart&&!document.hidden?"running":"ready");
    stats();
    draw();
  };
}

function step(now) {
  if(!solo()) gamepad();
  if(!flex() && phase==="running") {
    const scale = solo()?Number($("speed").value):1;
    // Bound render backlog. A slow device stretches wall time, never skips input ticks.
    credit = Math.min(3,credit + Math.max(0,now-lastTime)*.03*scale);
    lastTime = now;
    if (!busy && credit >= 1) {
      credit -= 1;
      busy = true;
      const mask = taps | heldMask();
      taps = 0;
      worker.postMessage({id,keys:mask});
    }
  }
  requestAnimationFrame(step);
}

function toggle() {
  if (flex()) {
    if (phase==="running") pause();
    else if (phase==="paused") {
      send({type:"pause",paused:false});
      connection.watch();
      change("running");
    } else if (phase!=="connecting") reset(true);
    return;
  }
  if(phase==="running") change("paused");
  else if(phase==="ready" || phase==="paused") change("running");
  else if(phase==="finished") reset(true);
  else if(phase==="error") boot();
}

function pause() {
  if(flex() && phase==="connecting") return reset();
  if(flex() && phase==="running") {
    if (held.size) send({type:"keys",mask:0});
    send({type:"pause",paused:true});
    clearTimeout(connection.timer);
  }
  if(phase==="running") change("paused");
  if(phase==="resetting" || phase==="loading") autoStart = false;
  clearKeys();
}

$("action").onclick = toggle;
$("reset").onclick = () => reset(true);
$("stop").onclick = () => reset();
$("sprint").onclick = () => { if (!solo()) switchMode("sprint"); };
$("duel").onclick = () => { if (mode!=="duel") switchMode("duel"); };
if (hasFlex) {
  $("flex").hidden = false;
  $("flex").onclick = () => { if (!flex()) switchMode("flex"); };
  $("level").add(new Option("Flex (online)","flex"));
}
$("level").onchange = () => {
  if ($("level").value==="flex") switchMode("flex");
  else {
    localLevel = $("level").value;
    switchMode("duel");
  }
};
$("pps").oninput = () => {
  const pps = $("pps").valueAsNumber;
  $("ppsValue").value = pps.toFixed(1)+" PPS";
  if (flex()) send({type:"speed",pps});
};
$("pps").onpointerup = () => $("pps").blur();
$("seed").onfocus = pause;
$("seed").oninput = () => $("seed").setCustomValidity("");
$("seed").onchange = () => {
  const seed = $("seed").value;
  if (!/^\d+$/.test(seed) || Number(seed)>4294967295) {
    $("seed").value = defaults[seedMode()];
    $("seed").setCustomValidity("Enter an integer from 0 to 4294967295.");
    $("seed").reportValidity();
    return;
  }
  defaults[seedMode()] = Number(seed);
  reset();
};
$("seed").onkeydown = e => { if(e.code==="Enter") $("seed").blur(); };
$("shuffle").onclick = () => {
  $("seed").value = defaults[seedMode()] = crypto.getRandomValues(new Uint32Array(1))[0]%1000000;
  $("seed").setCustomValidity("");
  reset();
};
window.addEventListener("blur",pause);
window.addEventListener("pagehide",()=>{ if(connection) reset(); });
document.addEventListener("visibilitychange",()=>{ if(document.hidden) pause(); });

function heldMask() {
  let mask = 0;
  for (const key of held.values()) mask |= key;
  return mask;
}

function control(source,bits) {
  if (phase!=="running" || (held.get(source)||0)===bits) return;
  const before = heldMask();
  if (bits) held.set(source,bits);
  else held.delete(source);
  const mask = heldMask();
  if (!flex()) taps |= mask & ~before;
  else if (before!==mask) send({type:"keys",mask});
}

let padStart = false, padSupported = typeof navigator.getGamepads === "function";
function gamepad() {
  if (!padSupported || !document.hasFocus()) return;
  let pad;
  try {
    pad = [...navigator.getGamepads()].find(p=>p?.mapping==="standard");
  } catch {
    padSupported = false;
    return;
  }
  if ($("padHint").hidden !== !pad) $("padHint").hidden = !pad;
  const down = index => pad?.buttons[index]?.pressed;
  const start = Boolean(down(9));
  if (start && !padStart && !document.activeElement.matches("input,select")) toggle();
  padStart = start;
  const bits = (down(14)?1:0) | (down(15)?2:0) | (down(13)?4:0) | (down(0)?8:0) |
    (down(1)?16:0) | (down(12)||down(2)?32:0) | (down(4)?64:0) | (down(3)?128:0);
  control("gamepad",bits);
}

document.addEventListener("keydown",event => {
  if(event.altKey||event.ctrlKey||event.metaKey||event.target.matches("input,select")) return;
  if(event.code==="KeyP"||event.code==="Escape") {
    if(!event.repeat && (phase==="running" || phase==="paused")) toggle();
    return;
  }
  if(solo() || phase!=="running" || !keys[event.code]) return;
  event.preventDefault();
  if(!event.repeat) control(event.code,keys[event.code]);
});
document.addEventListener("keyup",event => control(event.code,0));
for(const button of $("touch").children) {
  button.onpointerdown = event => {
    if(phase!=="running") return;
    event.preventDefault();
    button.setPointerCapture(event.pointerId);
    control(event.pointerId,Number(button.dataset.key));
  };
  button.onlostpointercapture = event => control(event.pointerId,0);
  button.oncontextmenu = event => event.preventDefault();
}

const params = new URLSearchParams(location.search);
if (params.get("mode")==="duel") {
  switchMode(hasFlex && params.get("level")==="flex"?"flex":"duel");
} else {
  switchMode("sprint",location.hash!=="#research" && !matchMedia("(prefers-reduced-motion: reduce)").matches);
}
requestAnimationFrame(step);

document.querySelectorAll('a[href="paper.pdf"]').forEach(link => link.addEventListener("click",pause));
fetch("comparisons.json").then(response => {
  if (!response.ok) throw new Error("Study summary unavailable");
  return response.json();
}).then(pairs => {
  for (const [name, label] of [
    ["d3-d1", "Two previews vs none"],
    ["parallel-d3", "Parallel vs serial movement"],
    ["batch-d3", "Batched drop vs serial movement"]
  ]) {
    const {delta, interval} = pairs[name];
    const row = document.createElement("div");
    row.className = "comparison";
    const bounds = interval.map(n => (-n).toFixed(3)).reverse().join(", ");
    row.innerHTML = "<span>"+label+"</span><b>"+(-delta).toFixed(3)+" s <small>["+bounds+"]</small></b>"+
      '<div class="track"><div></div></div>';
    row.querySelector(".track div").style.width = (-delta*25)+"%";
    $("plot").append(row);
  }
}).catch(() => { $("plot").textContent = "Open the paper to view the comparison table."; });
