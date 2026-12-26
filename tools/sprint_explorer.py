"""Build the offline paired-trial explorer using only the source CSVs and Python."""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "docs/benchmarks/40l"
FIELDS = "ticks pieces lines presses shifts turns combined lost_shifts blackouts errors".split()


def dataset():
    trials = {}
    paths = {}
    for group in ("depth", "scoring", "motion", "holdout", "practice"):
        arms = trials[group] = {}
        with (ROOT / f"{group}.csv").open(encoding="utf8", newline="") as stream:
            for row in csv.DictReader(stream):
                seed = int(row["seed"])
                arm = arms.setdefault(row["condition"], {})
                if seed in arm or row["outcome"] not in ("finish", "topout", "timeout"):
                    raise ValueError(f"Bad trial in {group} at {seed}")
                path_id = paths.setdefault(row["trajectory"], len(paths))
                arm[seed] = [row["outcome"], path_id, *(int(row[k]) for k in FIELDS)]
        if group in ("scoring", "motion"):
            arms["d3"] = trials["depth"]["d3"]
        if any(rows.keys() != arms["d3"].keys() for rows in arms.values()) or not arms["d3"]:
            raise ValueError(f"Missing seed pairs in {group}")
    return json.dumps(trials, separators=(",", ":")).replace("<", r"\u003c")


PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>TetrisAce · 40L paired trials</title>
<meta name="author" content="realnoob007">
<meta name="description" content="Compare TetrisAce search depth, scoring models and input schedules on paired 40-line trials. Inspect completion times and placement errors for each seed.">
<style>
*{box-sizing:border-box}
body{margin:0;background:#f3f6f7;color:#142d3d;font:15px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1180px,95%);margin:auto;padding:3% 0}
header{border-top:4px solid #142d3d;padding-top:16px}
small,footer,p,label{color:#496172}
small{letter-spacing:.15em;font-weight:700}
h1{margin:4px 0;font-size:clamp(24px,4vw,38px);letter-spacing:-.03em}
p{margin:5px 0 10px}
section,article,aside{background:white;padding:20px;border:1px solid #d7e1e6;border-radius:12px}
section{margin:18px 0 12px}
.filters,.metrics,.layout,.tools{display:grid;gap:12px}
.filters{grid-template-columns:repeat(3,minmax(0,1fr))}
.tools{grid-template-columns:auto minmax(0,1fr) auto;align-items:center}
.metrics{grid-template-columns:repeat(4,1fr);margin:18px 0 10px}
.metrics div{border-left:3px solid #d7e1e6;padding:0 10px;color:#496172;font-size:13px}
.metrics b{display:block;font-size:clamp(19px,2.3vw,26px);color:#142d3d}
.layout{grid-template-columns:minmax(0,1.9fr) minmax(300px,1fr)}
select,button{font:inherit;color:#142d3d;padding:7px;background:#fbfcfd;border:1px solid #a2b7c2;border-radius:6px;cursor:pointer}
button{padding-inline:12px}
select{width:100%;margin-top:3px}
button:hover,select:hover{background:#e6f6f3}
:focus-visible{outline:3px solid #3379b6;outline-offset:2px}
h2{font-size:18px;margin:0 0 6px}
svg{width:100%;display:block;height:310px;cursor:crosshair}
table{width:100%;border-collapse:collapse;text-align:right;font-size:14px}
th,td{padding:4px;border-bottom:1px solid #e7ecf0}
th:first-child{text-align:left}
#alerts button{margin:3px 6px 3px 0;font-size:13px}
#priv{padding:8px 14px;background:#fff2d7;color:#794216;border-radius:4px}
.fast{color:#006d62}.slow{color:#a23f1f}
footer{font-size:13px;margin:18px 0}
@media(max-width:810px){.layout,.filters{grid-template-columns:1fr}.metrics{grid-template-columns:1fr 1fr}section,article,aside{padding:12px}}
</style>
<main>
<header>
<small>TetrisAce &nbsp; / &nbsp; 40L paired trials &nbsp; · &nbsp; realnoob007</small>
<h1>Which strategy clears 40 lines faster?</h1>
<p>Each seed gives both strategies the same piece sequence. The simulator runs at 30 ticks per second. Times exclude computation and desktop input latency.</p>
</header>
<noscript>Enable JavaScript to explore the embedded trial data offline.</noscript>
<section>
<div class="filters">
<label>Dataset<select id="group">
<option value="depth">Search depth</option><option value="scoring">Scoring model</option>
<option value="motion">Input scheduling and faults</option><option value="holdout">Held-out sequences</option>
<option value="practice">Prefilled boards</option>
</select></label>
<label>Baseline A<select id="a"></select></label>
<label>Comparison B<select id="b"></select></label>
</div>
<p id="context"></p>
<div id="priv" hidden><strong>Privileged information.</strong> Exact search reads the simulator’s future queue and random state to measure the value of knowing upcoming pieces. The screen controller cannot access this information.</div>
<div class="metrics" aria-live="polite">
<div>Median paired difference<b id="median"></b></div>
<div>B faster / tied / slower<b id="counts"></b></div>
<div>Both finished / total pairs<b id="finished"></b></div>
<div>Failed checks A / B<b id="errors"></b></div>
</div>
</section>
<div class="layout">
<article>
<h2>Completion time difference B − A (seconds)</h2>
<p>Each bar represents a seed where both strategies finished. <strong class="fast">Negative values favor B.</strong> <strong class="slow">Positive values favor A.</strong></p>
<svg id="plot" role="img" aria-label="Paired time differences in ascending order. Use the left and right arrow keys to inspect each pair." tabindex="0"></svg>
<p>Hover over a bar or click it to inspect a pair. With the chart in focus, use ← and → to move between bars, or Home and End to jump to the extremes.</p>
<div id="alerts"></div>
</article>
<aside>
<h2>Trial details</h2>
<div class="tools">
<button id="prev" aria-label="Previous pair">←</button>
<select id="seed" aria-label="Seeds sorted by time difference"></select>
<button id="next" aria-label="Next pair">→</button>
</div>
<p id="detail" aria-live="polite"></p>
<table>
<thead><tr><th>Metric</th><th>A</th><th>B</th></tr></thead>
<tbody id="values"></tbody>
</table>
</aside>
</div>
<footer>
<p>Incomplete pairs appear last in the seed list and are excluded from timing comparisons. A check fails if a piece locks without a plan or the visible board occupancy differs from the prediction. Counts include unfinished trials. Trajectories are compared using SHA-256 hashes of the board sequence after each lock.</p>
<p id="source"></p>
</footer>
</main>
<script>
"use strict";
const data=__DATA__;
const $=id=>document.getElementById(id);
const names={
  d1:"Current piece",d3:"Current piece + 2 previews",exact5:"Exact 5",exact7:"Exact 7",exact14:"Exact 14",
  sample5:"Sampled 5",sample7:"Sampled 7",sample14:"Sampled 14",
  ols:"Linear regression",net:"Neural network",mix:"Equal blend",parallel:"Parallel",batch:"Batched drop",
  "noisy-d3":"Both faults · serial","noisy-parallel":"Both faults · parallel","noisy-batch":"Both faults · batched",
  "blind-batch":"Blackouts · batched","loss-batch":"Shift loss · batched"
};
const descriptions={
  depth:"Depth includes the current piece. Sampled search uses observed pieces and two previews to generate one possible continuation.",
  scoring:"All strategies search three pieces. OLS and the neural network learn from the same teacher. The blend averages neural and original linear scores.",
  motion:"Blackouts hide every 37th frame. Shift loss drops every 31st horizontal command. Combined trials inject both faults. The d3 baseline uses serial inputs without faults.",
  holdout:"These trials start on empty boards with fresh seeds. Some comparisons change both the scoring model and the input schedule.",
  practice:"Each trial starts with one to three partially filled rows and a central gap. Standard 40L trials start on empty boards."
};
const defaults={depth:["d1","d3"],scoring:["ols","net"],motion:["d3","batch"],holdout:["d1","d3"],practice:["d3","batch"]};
const labels=["Ticks","Pieces","Lines cleared","Key presses","Shifts","Rotations","Multi-key ticks","Lost shifts","Blackouts","Failed checks"];
const statusText={finish:"Finished",topout:"Top-out",timeout:"Timeout"};
const seconds=t=>((t>0?"+":"")+(t/30).toFixed(3)+" s");
let pairs=[], n=0, index=0, width=0;
function reset(){
  const g=$("group").value;
  $("context").textContent=descriptions[g];
  $("source").textContent="Source · "+g+".csv"+(["motion","scoring"].includes(g)?" with the d3 baseline from depth.csv":"")+". All data are embedded for offline use.";
  for(const [i,id] of ["a","b"].entries()){
    $(id).replaceChildren(...Object.keys(data[g]).map(k=>new Option(names[k]+" · "+k,k)));
    $(id).value=defaults[g][i];
  }
  compare();
}
function compare(){
  const a=$("a").value,b=$("b").value,group=data[$("group").value];
  $("priv").hidden=![a,b].some(k=>k.startsWith("exact"));
  pairs=Object.keys(group[a]).map(seed=>{
    const x=group[a][seed], y=group[b][seed];
    return {seed,x,y,d:x[0]==="finish"&&y[0]==="finish"?y[2]-x[2]:null};
  }).sort((p,q)=>(p.d??Infinity)-(q.d??Infinity)||p.seed-q.seed);
  n=pairs.filter(p=>p.d!==null).length;
  const valid=pairs.slice(0,n);
  $("median").textContent=n?seconds((valid[Math.floor((n-1)/2)].d+valid[Math.floor(n/2)].d)/2):"—";
  $("counts").textContent=[-1,0,1].map(s=>valid.filter(p=>Math.sign(p.d)===s).length).join(" / ");
  $("finished").textContent=n+" / "+pairs.length;
  $("errors").textContent=["x","y"].map(k=>pairs.reduce((s,p)=>s+p[k].at(-1),0)).join(" / ");
  $("seed").replaceChildren(...pairs.map((p,i)=>new Option(p.seed+" · "+(p.d===null?"Incomplete":seconds(p.d)),i)));
  $("alerts").replaceChildren();
  for(const [name,test] of [["incomplete pair",p=>p.d===null],["failed check",p=>p.x.at(-1)||p.y.at(-1)],["different trajectory",p=>p.x[1]!==p.y[1]]]){
    const hits=pairs.flatMap((p,i)=>test(p)?[i]:[]);
    if(!hits.length) continue;
    const el=document.createElement("button");
    el.textContent="Next "+name+" ("+hits.length+")";
    el.onclick=()=>select(hits.find(i=>i>index)??hits[0]);
    $("alerts").append(el);
  }
  index=Math.floor(n/2);
  draw();
}
function draw(){
  const svg=$("plot");
  width=Math.max(1,svg.clientWidth-55);
  const scale=Math.max(1,Math.ceil(Math.max(...pairs.map(p=>Math.abs(p.d)))/30));
  let html="";
  for(const i of [-1,-0.5,0,0.5,1]){
    const y=155-i*130;
    html+='<line x1="46" x2="'+(width+46)+'" y1="'+y+'" y2="'+y+'" stroke="'+(i?"#d8e4e7":"#78919d")+'"/>';
    html+='<text x="39" y="'+(y+4)+'" text-anchor="end" fill="#496172" font-size="12">'+(i*scale)+'</text>';
  }
  for(let i=0;i<n;i++){
    const v=pairs[i].d/30*130/scale,x=46+(i+0.5)*width/n;
    html+='<line x1="'+x+'" x2="'+x+'" y1="155" y2="'+(155-(v||1))+'" stroke-width="'+width/n*0.82+'" stroke="'+(v===0?"#78919d":v<0?"#008878":"#c75022")+'"/>';
  }
  svg.innerHTML=html+'<line id="cursor" y1="10" y2="300" stroke="#172333" stroke-width="2"/>';
  select(index);
}
function select(i){
  index=Math.max(0,Math.min(pairs.length-1,i));
  const {x,y,d}=pairs[index];
  $("seed").value=String(index);
  $("prev").disabled=index===0;
  $("next").disabled=index===pairs.length-1;
  $("cursor").style.display=d===null?"none":"";
  for(const attr of ["x1","x2"]) $("cursor").setAttribute(attr,46+(index+0.5)*width/Math.max(1,n));
  $("detail").textContent=(d===null?"Excluded from timing":seconds(d))+" · "+(x[1]===y[1]?"Identical trajectories":"Different trajectories");
  const fmt=r=>r[0]==="finish"?(r[2]/30).toFixed(3)+" s":statusText[r[0]];
  const rows=[["Finish time",fmt(x),fmt(y)],...labels.map((k,j)=>[k,x[j+2],y[j+2]])];
  $("values").innerHTML=rows.map(([k,l,r])=>"<tr><th>"+k+"</th><td>"+l+"</td><td>"+r+"</td></tr>").join("");
}
$("group").onchange=reset;
$("a").onchange=$("b").onchange=compare;
$("seed").onchange=()=>select(Number($("seed").value));
$("prev").onclick=()=>select(index-1);
$("next").onclick=()=>select(index+1);
$("plot").onpointermove=$("plot").onclick=e=>{
  if(n)select(Math.min(n-1,Math.floor((e.clientX-$("plot").getBoundingClientRect().left-46)*n/width)));
};
$("plot").onkeydown=e=>{
  const pos={Home:0,End:n-1,ArrowLeft:index-1,ArrowRight:Math.min(n-1,index+1)}[e.key];
  if(pos!==undefined){ e.preventDefault(); select(pos); }
};
window.addEventListener("resize",draw);
reset();
</script>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = ROOT / "explorer.html"
    contents = PAGE.replace("__DATA__", dataset()).encode()
    if args.check:
        # Git may check out HTML as CRLF on Windows.
        if path.read_bytes().replace(b"\r\n", b"\n") != contents:
            raise SystemExit("Explorer is stale. Run python tools/sprint_explorer.py")
    else:
        path.write_bytes(contents)
    print(f"{path.name} matches the five CSVs ({len(contents):,} bytes)")


if __name__ == "__main__":
    main()
