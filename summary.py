"""Generate an offline results viewer from locked summaries, not manually transcribed bars."""
import json
from pathlib import Path

from sources import BASE, PROJECT

MODES = {
    "equal": "语义＋词项", "affine": "轻量学习排序", "pin_affine": "轻量排序＋保位",
    "retention": "稀疏保护网络", "fixed": "固定数量修正", "adaptive": "多候选神经",
    "balanced": "来源均衡神经", "bm25": "普通词项", "initial": "仅初始问法"
}
RATES = ("first", "four", "singleton", "single4", "seed0")
PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>回想 M4 · 实验速览</title>
<style>
*{box-sizing:border-box}body{background:#f5f6f2;color:#172f29;font:15px/1.7 "Segoe UI","Microsoft YaHei",sans-serif;margin:0}
main{max-width:1060px;padding:44px 28px 60px;margin:auto}h1{font-size:clamp(28px,4.3vw,43px);line-height:1.35;margin:18px 0 12px;letter-spacing:-1px}
h2{font-size:21px;margin:0}p{margin:8px 0}a{color:#145846;text-underline-offset:4px}
.kicker{font-size:13px;letter-spacing:2px;color:#396956;font-weight:600}
.numbers{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:28px 0}
article,section{background:#fff;border-radius:15px;padding:22px;border:1px solid #dbe2db}
article strong{display:block;font-size:34px;font-weight:620;line-height:1.5;font-variant-numeric:tabular-nums}
article p,header p,#note,footer,#population{font-size:14px;color:#53675f}
article:nth-child(2){background:#154e3f;color:white}article:nth-child(2) p{color:#dbebe3}
.controls{margin:16px 0;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
select{font:inherit;border:1px solid #b5c8bc;background:#fff;color:#164e40;border-radius:8px;padding:7px 12px}
.table{overflow-x:auto;margin:14px 0}table{width:100%;min-width:606px;text-align:right;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:10px;border-bottom:1px solid #ecf0eb;white-space:nowrap}th:first-child,td:first-child{text-align:left}
th{color:#53675f;font-size:13px;font-weight:500}td{width:14%}td:first-child{width:21%;font-weight:550}
td b{display:inline-block;min-width:3em;text-align:right;font-weight:550}
td i{display:inline-block;height:7px;border-radius:4px;margin-right:8px;width:44%;background:linear-gradient(to right,#429476 var(--amount),#eaf0ea var(--amount))}
td:nth-child(4) i,td:nth-child(5) i{background:linear-gradient(to right,#d9a057 var(--amount),#f5efe6 var(--amount))}
tr.chosen{background:#f0f6ef}td.best{color:#126545;font-weight:bold}td.best b{font-weight:750}
.box{padding:15px 18px;background:#fbf1df;color:#6c4b1c;border-radius:10px;font-size:14px;margin-top:12px}
.explain{margin:24px 0 16px}.explain p{max-width:75ch}footer{margin-top:24px}
@media(max-width:730px){main{padding:24px 14px}.numbers{grid-template-columns:1fr;gap:9px;margin:20px 0}
article,section{padding:16px}article strong{font-size:27px}.controls{gap:10px}select{max-width:100%}}
</style></head>
<body><main><header><div class="kicker">回想 &nbsp; / &nbsp; M4 &nbsp; · &nbsp; 来源定位实验</div>
<h1>常用经验更容易找到，<br>冷门经验会被挤掉吗？</h1>
<p>两套多轮任务，7,182 道新会话问题。只考正确来源排在什么位置，不考回答或执行是否正确。</p></header>
<div class="numbers">
<article><div>语义＋词项 · 首位</div><strong id="basic"></strong><p>不增加训练的强对照。</p></article>
<article><div>轻量学习排序 · 首位</div><strong id="learned"></strong><p id="cost"></p></article>
<article><div>轻量排序＋保位 · 首位</div><strong id="fixed"></strong><p>给原本可见的单键入口留住原位。</p></article>
</div>
<section><h2>同样四个位置，换一种排序</h2>
<div class="controls">
<select id="dataset" aria-label="会话库"><option value="both">两库等权平均</option><option value="multi">MultiWOZ · 英文</option><option value="risa">RiSAWOZ · 中文</option></select>
<select id="scenario" aria-label="写入条件"><option value="four">四轮模拟纠正</option><option value="noise">20% 反馈挂错来源</option><option value="all">所有历史均写入</option></select></div>
<div id="population"></div>
<div class="table"><table><thead><tr><th>检索方式</th><th>首位 %</th><th>前四 %</th><th>单键首位 %</th><th>单键前四 %</th><th>部署首位 %</th></tr></thead><tbody id="rows"></tbody></table></div>
<div id="note">“单键”指目标来源只有初始问法，而非真实低频用户。前四表示正确来源排进前四。前四列为三次建库平均；部署列固定第一种子。每列加粗是本表最高点值，不代表统计显著。</div>
<div class="box" id="finding"></div></section>
<div class="explain"><h2>怎么用这些结果</h2>
<p>个人库先用语义＋词项。经常重复的工作可试轻量学习排序；如果旧规范不能轻易消失，试轻量排序＋保位。后者只是保留等权前四中单键入口的位置，不保护所有旧选择。</p>
<p>专门训练的稀疏保护网络没有同时通过整体和逐库判据。复杂网络不是默认选择。自测使用本人已确认过的问法，不能代替真实线上验证。</p></div>
<footer><a href="../continuity-control/m4/RESULTS.md">研究报告</a>　<a href="../continuity-control/m4/audit/measures.csv">四轮完整表格</a>　<a href="../continuity-control/m4/README.md">启动与复算</a>
<p>本页完全离线。试用请在同一目录双击 M4-回想.cmd。以上效应仅指相同历史库中的留出会话，未接入生产 DSH。</p></footer></main>
<script>
const experiment=__SUMMARY__;
const element=id=>document.getElementById(id);
const percent=value=>(value*100).toFixed(2);
const delta=value=>(value>=0?"+":"")+percent(value);
function render(){
 const domain=element("dataset").value,phase=element("scenario").value;
 const methods=experiment.results[domain][phase], basic=methods.equal,learned=methods.affine;
 element("basic").textContent=percent(basic.first)+"%";
 element("learned").textContent=percent(learned.first)+"%";
 element("fixed").textContent=percent(methods.pin_affine.first)+"%";
 element("cost").textContent="单键首位相对等权 "+delta(learned.singleton-basic.singleton)+" 个百分点。";
 element("population").textContent=experiment.size[domain][phase];
 const table=element("rows");table.replaceChildren();
 for(const [name,title] of Object.entries(experiment.names)){
   const line=document.createElement("tr");
   if(name==="pin_affine") line.className="chosen";
   const head=document.createElement("td");head.textContent=title;line.append(head);
   for(const key of experiment.rates){
      const cell=document.createElement("td"), value=methods[name][key];
      if(value===Math.max(...Object.values(methods).map(row=>row[key])))cell.className="best";
      if(key!=="seed0"){const bar=document.createElement("i");bar.style.setProperty("--amount",percent(value)+"%");cell.append(bar);}
      const count=document.createElement("b");count.textContent=percent(value);cell.append(count);
      line.append(cell);
   }
   table.append(line);
 }
 element("finding").textContent="轻量排序相对等权，首位 "+delta(learned.first-basic.first)+" 点，前四 "+delta(learned.four-basic.four)+" 点。加保位后，相对等权的首位差为 "+delta(methods.pin_affine.first-basic.first)+" 点，前四差为 "+delta(methods.pin_affine.four-basic.four)+" 点。";
}
element("dataset").onchange=element("scenario").onchange=render;render();
</script></body></html>"""


def render():
    report = json.loads((BASE/"retention/evaluation/metrics.json").read_bytes())
    results, size = {}, {}
    for name in ("both", "multi", "risa"):
        panels = list(report["domains"].values()) if name == "both" else [report["domains"][name]]
        study = report["aggregate"] if name == "both" else panels[0]["stages"]
        results[name] = {}
        size[name] = {}
        for phase, rows in study.items():
            results[name][phase] = {arm: {rate: rows[arm][rate] for rate in RATES} for arm in MODES}
            count = sum(domain["questions"] for domain in panels)
            singles = sum(sum(domain["support"][phase]["single"]) for domain in panels)
            sessions = sum(domain["sessions"] for domain in panels)
            size[name][phase] = f"{count:,} 题，{sessions:,} 个会话。三次建库合计 {singles} 个单键题次，不是独立人数。"
    info = dict(names=MODES, results=results, rates=RATES, size=size)
    return PAGE.replace("__SUMMARY__", json.dumps(info, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    with (PROJECT/"output/M4-实验速览.html").open("x", encoding="utf8") as out:
        out.write(render())
