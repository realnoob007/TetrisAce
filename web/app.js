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
const held = new Map();
const solo = () => mode === "sprint";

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
    const name = human ? "You" : "AI";
    label(name+"  ·  "+(p?.lines ?? 0)+" lines",w/2,-11,size,human?"#65eed1":"#bfd0ff");
    const cx = human ? -2.45*s : w+2.45*s;
    const ps = Math.max(6,.68*s);
    label("Next",cx,size,size);
    p?.next.forEach((k,i) => preview(k,cx,(3.2+i*2.5)*s,ps));
    if(human) {
      label("Hold",cx,11*s,size);
      ctx.globalAlpha = p?.canHold ? 1 : .5;
      if(p?.hold) preview(p.hold,cx,12.8*s,ps);
      else label("–",cx,13*s,size);
    }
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
  $("stats").querySelectorAll("b").forEach((el,i) => {
    el.firstChild.data = String(values[i]);
  });
}

function clearKeys() {
  held.clear();
  taps = 0;
}

function change(next) {
  phase = next;
  clearKeys();
  const live = phase === "running";
  const error = phase === "error";
  const wait = phase === "loading" || phase === "resetting";
  const over = phase === "finished";
  const done = over && results[state.status];
  $("stage").classList.toggle("live",live);
  $("status").textContent = done || ({
    running:solo()?"AI running":"In play",loading:"Loading engine",error:"Could not load",
    paused:"Paused",ready:"Ready",resetting:"Preparing"
  })[phase];
  $("toast").hidden = !over && phase !== "paused";
  $("toast").textContent = done || "Paused";
  $("action").querySelector("use").setAttribute("href",live?"#i-pause":"#i-play");
  $("action").querySelector("span").textContent =
    live?"Pause":error?"Retry":wait?"Loading…":over?"Run again":phase==="paused"?"Resume":solo()?"Start sprint":"Start duel";
  $("action").disabled = wait;
  for (const name of ["reset","seed","shuffle","level","sprint","duel"]) $(name).disabled = wait||error;
  $("hint").textContent = error ? "The engine could not start. Check your connection and retry." :
    phase==="loading" ? "Loading Python and NumPy on this device…" :
    solo() ? "Time follows the 30 Hz simulation. Change the seed to try a new piece sequence." :
    "Play on the left. Clear lines to send garbage. Press P to pause.";
  if(live) {
    credit = 0;
    lastTime = performance.now();
  }
}

function reset(start=false) {
  clearKeys();
  state = null;
  draw();
  stats();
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

function switchMode(name) {
  mode = name;
  document.body.classList.toggle("duel",!solo());
  $("duel").setAttribute("aria-pressed",String(!solo()));
  $("sprint").setAttribute("aria-pressed",String(solo()));
  $("title").textContent = solo()?"40-line sprint":"Play vs AI";
  $("caption").textContent = solo()?"Watch the AI place each piece using the current shape and two previews.":
    "Same piece sequence. Stay alive longer than the AI to win.";
  $("seed").value = defaults[mode];
  $("seed").setCustomValidity("");
  $("keys").hidden = solo();
  updateTouch();
  $("progress").hidden = !solo();
  for(const el of $("option").children) el.hidden = (el.htmlFor || el.id)===(solo()?"level":"speed");
  $("stats").innerHTML = (solo()?["Lines","Pieces","PPS"]:["Your lines","Pieces","Your PPS"])
    .map((k,i)=>"<div>"+k+"<b>0"+(solo()&&!i?"<span> / 40</span>":"")+"</b></div>").join("");
  stats();
  if (worker) reset();
}

let autoStart = !matchMedia("(prefers-reduced-motion: reduce)").matches;
function boot() {
  change("loading");
  worker?.terminate();
  worker = new Worker("worker.js");
  worker.onerror = () => change("error");
  worker.onmessage = ({data}) => {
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
  if(phase==="running") {
    const scale = solo()?Number($("speed").value):1;
    // Bound render backlog. A slow device stretches wall time, never skips input ticks.
    credit = Math.min(3,credit + Math.max(0,now-lastTime)*.03*scale);
    lastTime = now;
    if (!busy && credit >= 1) {
      credit -= 1;
      busy = true;
      let mask = taps;
      for (const k of held.values()) mask |= k;
      taps = 0;
      worker.postMessage({id,keys:mask});
    }
  }
  requestAnimationFrame(step);
}

function toggle() {
  if(phase==="running") change("paused");
  else if(phase==="ready" || phase==="paused") change("running");
  else if(phase==="finished") reset(true);
  else if(phase==="error") boot();
}

function pause() {
  if(phase==="running") change("paused");
  if(phase==="resetting" || phase==="loading") autoStart = false;
  clearKeys();
}

$("action").onclick = toggle;
$("reset").onclick = () => reset(true);
$("sprint").onclick = () => { if (!solo()) switchMode("sprint"); };
$("duel").onclick = () => { if (solo()) switchMode("duel"); };
$("level").onchange = () => reset();
$("seed").onfocus = pause;
$("seed").oninput = () => $("seed").setCustomValidity("");
$("seed").onchange = () => {
  const seed = $("seed").value;
  if (!/^\d+$/.test(seed) || Number(seed)>4294967295) {
    $("seed").value = defaults[mode];
    $("seed").setCustomValidity("Enter an integer from 0 to 4294967295.");
    $("seed").reportValidity();
    return;
  }
  defaults[mode] = Number(seed);
  reset();
};
$("seed").onkeydown = e => { if(e.code==="Enter") $("seed").blur(); };
$("shuffle").onclick = () => {
  $("seed").value = defaults[mode] = crypto.getRandomValues(new Uint32Array(1))[0]%1000000;
  $("seed").setCustomValidity("");
  reset();
};
window.addEventListener("blur",pause);
document.addEventListener("visibilitychange",()=>{ if(document.hidden) pause(); });
document.addEventListener("keydown",event => {
  if(event.altKey||event.ctrlKey||event.metaKey||event.target.matches("input,select")) return;
  if(event.code==="KeyP"||event.code==="Escape") {
    if(!event.repeat && (phase==="running" || phase==="paused")) toggle();
    return;
  }
  if(solo() || phase!=="running" || !keys[event.code]) return;
  event.preventDefault();
  if(!event.repeat) {
    taps |= keys[event.code];
    held.set(event.code,keys[event.code]);
  }
});
document.addEventListener("keyup",event => held.delete(event.code));
for(const button of $("touch").children) {
  button.onpointerdown = event => {
    if(phase!=="running") return;
    event.preventDefault();
    button.setPointerCapture(event.pointerId);
    const mask = Number(button.dataset.key);
    held.set(event.pointerId,mask);
    taps |= mask;
  };
  button.onlostpointercapture = event => held.delete(event.pointerId);
  button.oncontextmenu = event => event.preventDefault();
}

switchMode(new URLSearchParams(location.search).get("mode")==="duel"?"duel":"sprint");
if (!solo() || location.hash === "#research") autoStart = false;
boot();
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
