import json
B="/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline/baselines"
OUT="/tmp/claude-1017/-home-cs26mtech02007-Rohit-data-modeling-2/34e95e6b-da16-4cd1-9ef3-a03b8c94f775/scratchpad/baselines_2iface.html"
topos=["cu1_du2","cu0_du0du1","cu2_du3du4du5"]; NM={"cu1_du2":"1CU1DU","cu0_du0du1":"1CU2DU","cu2_du3du4du5":"1CU3DU"}
spec={"TranAD":("tranad_native_2iface_{t}_results.json",lambda v:v["pa"]),
      "GDN":("gdn_native_2iface_{t}_results.json",lambda v:v["best_oracle"]),
      "MAD-GAN":("madgan_native_2iface_{t}_results.json",lambda v:v["val"]),
      "VAE-LSTM":("vaelstm_native_2iface_{t}_results.json",lambda v:v),
      "SpotLight":("spotlight_mrpi_{t}_results.json",lambda v:v["jvgan_mrpi"])}
D={};pool={}
for m,(fn,g) in spec.items():
    D[m]={};pool[m]={}
    for t in topos:
        r=json.load(open(f"{B}/"+fn.format(t=t))); D[m][t]={}; tp=fp=fn_=0
        fl=json.load(open(f"{B}/"+fn.format(t=t).replace("_native_2iface_","_native_2iface_flap_").replace("spotlight_mrpi_","spotlight_mrpi_flap_")))
        r.update(fl)
        for s,ents in r.items():
            D[m][t][s]={e:{"v":g(v)["f1"]} for e,v in ents.items()}
            c=g(ents["cu"]); tp+=c["tp"]; fp+=c["fp"]; fn_+=c["fn"]
        pool[m][t]=2*tp/(2*tp+fp+fn_) if tp else 0.0
rows="".join(f"<tr><td>{m}</td>"+"".join(f"<td>{pool[m][t]:.2f}</td>" for t in topos)+f"<td>{sum(pool[m].values())/3:.2f}</td></tr>" for m in spec)
T={"TranAD":"TranAD (POT threshold, point-adjusted F1)","GDN":"GDN (best-F1 oracle on test labels, point-wise F1)","MAD-GAN":"MAD-GAN (held-out-max threshold, point-wise F1)","VAE-LSTM":"VAE-LSTM (held-out-max threshold, point-wise F1)","SpotLight":"SpotLight JVGAN + MRPI (point-wise F1)"}
panels=lambda kind:"["+",".join('{title:%s,D:D[%s],kind:"%s"}'%(json.dumps(T[m]),json.dumps(m),kind) for m in spec)+"]"
html='''<!doctype html><title>Baseline Heatmaps Constant Traffic</title><meta name="claude:viewport-fit-sides" content="cover">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600;800&family=IBM+Plex+Mono:wght@500;600&display=swap" rel="stylesheet">
<style>:root{--s0:#f7f8f7;--s1:#fff;--b:#dcdfdc;--t:#14171a;--t2:#565d5e;--t3:#8a908f;--ac:#1c6e5e}
@media(prefers-color-scheme:dark){:root:not([data-theme=light]){color-scheme:dark;--s0:#101312;--s1:#171b19;--b:#2c332f;--t:#f1f3f0;--t2:#a9b0ab;--t3:#737b76;--ac:#4fd3ae}}
:root[data-theme=dark]{color-scheme:dark;--s0:#101312;--s1:#171b19;--b:#2c332f;--t:#f1f3f0;--t2:#a9b0ab;--t3:#737b76;--ac:#4fd3ae}
*{box-sizing:border-box}body{margin:0;background:var(--s0);color:var(--t);font-family:"IBM Plex Sans",system-ui,sans-serif;padding-block:28px 60px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
.wrap{max-width:1180px;margin:0 auto}.eyebrow{font:500 11.5px "IBM Plex Mono",monospace;letter-spacing:.08em;text-transform:uppercase;color:var(--ac)}h1{font-size:26px;margin:6px 0}
.sub{color:var(--t2);font-size:13.5px;line-height:1.5;max-width:90ch}.big{margin:42px 0 0;font-size:22px;font-weight:800;padding-bottom:8px;border-bottom:2px solid var(--ac)}
.side{display:flex;gap:32px;flex-wrap:wrap;justify-content:center;align-items:flex-start;margin-top:18px}.side>div{min-width:0;max-width:100%}
.st{text-align:center;font-weight:700;font-size:12.5px;color:var(--t2);margin-bottom:8px}.hw{background:var(--s1);border:1px solid var(--b);border-radius:14px;padding:22px;overflow-x:auto}
.g{display:grid;gap:5px;min-width:440px}.c{display:flex;align-items:center;justify-content:center;border-radius:8px;padding:14px 8px;font:600 16px "IBM Plex Mono",monospace;min-height:48px}
.rl{display:flex;align-items:center;justify-content:flex-end;padding-right:12px;font-size:14px;font-weight:600;text-align:right}.cl{text-align:center;font:12.5px "IBM Plex Mono",monospace;text-transform:uppercase;color:var(--t3)}
table{border-collapse:collapse;margin:10px 0;font-size:14px}th,td{padding:6px 14px;border-bottom:1px solid var(--b);text-align:center}th:first-child,td:first-child{text-align:left}footer{margin-top:26px;font-size:12px;color:var(--t3);line-height:1.6;max-width:100ch}</style>
<div class=wrap><div class=eyebrow>TranAD, GDN, MAD-GAN, VAE-LSTM, SpotLight &middot; saved native models &middot; own-topology train and test &middot; constant traffic</div>
<h1>Baseline Heatmaps Constant Traffic</h1>
<p class=sub>Same saved baseline models as the varying-traffic page (no retraining), tested on <b>test_csv_dl_udp_2iface</b>, the constant-traffic downlink-UDP folder that matches their training data (CU_DL_UDP_STRESS). Topologies 1CU1DU, 1CU2DU, 1CU3DU, each model on its own topology. Cells are F1 per stress type (CPU, MEM, NET from that folder; FLAP from test_csv_portflap_11gb_marked, constant traffic, flap windows labeled in the CSV). Each baseline uses its own threshold rule, as on the varying-traffic page. First 64 rows skipped, RECOVERY rows excluded. Rows are CU, then DUs.</p>
<div class=big>1. CU Detection</div><div id=cu></div><div class=big>2. DU Detection</div><div id=du></div>
<div class=big>Combined CU F1 (CPU + MEM + NET + FLAP pooled)</div><table><tr><th>Model</th><th>1CU1DU</th><th>1CU2DU</th><th>1CU3DU</th><th>Mean</th></tr>ROWS</table>
<footer>Thresholds: TranAD POT on training scores, point-adjusted F1; GDN best F1 over 400 thresholds on test labels (upper bound; its label-free validation-max rule scores 0.00 in all CU cells here); MAD-GAN and VAE-LSTM maximum held-out normal score; SpotLight JVGAN per-feature held-out maximum with MRPI (CSDI) confirmation. TranAD, GDN, MAD-GAN and VAE-LSTM were re-evaluated now with the saved checkpoints (baselines/eval_baselines_2iface.py, eval_baselines_2iface_flap.py). SpotLight cells come from the earlier saved evaluation of its checkpoints (spotlight_mrpi_*_results.json and spotlight_mrpi_flap_*_results.json), not re-run. Ports are PyTorch reimplementations, not verified against the originals on public data.</footer></div>
<script>var D=DATA,NM={cu1_du2:"1CU-1DU",cu0_du0du1:"1CU-2DU",cu2_du3du4du5:"1CU-3DU"},ST=["CPU","MEM","NET","FLAP"];
function dark(){var r=document.documentElement,a=r.getAttribute("data-theme");return a?a==="dark":matchMedia("(prefers-color-scheme: dark)").matches}
function col(f,d){var t=Math.max(0,Math.min(1,(f-.4)/.6)),L=[205,226,251],H=[13,54,107],a=d?H:L,b=d?L:H,r=a.map(function(x,i){return Math.round(x+(b[i]-x)*t)});return{rgb:"rgb("+r+")",lum:(.299*r[0]+.587*r[1]+.114*r[2])/255}}
function rows(Dm,kind){var o=[];Object.keys(Dm).forEach(function(t){Object.keys(Dm[t].CPU).filter(function(k){return kind==="cu"?k==="cu":k!=="cu"}).forEach(function(e){var d={};ST.forEach(function(s){d[s]=Dm[t][s][e].v});o.push({l:kind==="cu"?NM[t]:NM[t]+" &middot; "+e.toUpperCase(),d:d})})});return o}
function panel(p,d,w){var h='<div class=st>'+p.title+'</div><div class=hw><div class=g style="grid-template-columns:'+w+'px repeat(4,1fr)"><div></div>'+ST.map(function(s){return'<div class=cl>'+s+'</div>'}).join("");
rows(p.D,p.kind).forEach(function(r){h+='<div class=rl>'+r.l+'</div>';ST.forEach(function(s){var x=r.d[s],c=col(x,d);h+='<div class=c style="background:'+c.rgb+';color:'+(c.lum>.55?"#14171a":"#fff")+'" title="'+x.toFixed(3)+'">'+x.toFixed(2)+'</div>'})});return h+'</div></div>'}
function go(){var d=dark();[["cu",PCU,110],["du",PDU,150]].forEach(function(z){document.getElementById(z[0]).innerHTML='<div class=side>'+z[1].map(function(p){return'<div>'+panel(p,d,z[2])+'</div>'}).join("")+'</div>'})}
var PCU=PCUX,PDU=PDUX;go();matchMedia("(prefers-color-scheme: dark)").addEventListener("change",go)</script>'''
html=html.replace("ROWS",rows).replace("DATA",json.dumps(D)).replace("PCUX",panels("cu")).replace("PDUX",panels("du"))
open(OUT,"w").write(html); print(OUT)
for m in spec: print(m,{NM[t]:round(pool[m][t],2) for t in topos})
