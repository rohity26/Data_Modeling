"""Builds one heatmap page: TranAD (official POT, point-adjusted F1) and GDN (official val-max threshold, point-wise F1), side by side."""
import json, re
B="/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline/baselines"
SP="/tmp/claude-1017/-home-cs26mtech02007-Rohit-data-modeling-2/34e95e6b-da16-4cd1-9ef3-a03b8c94f775/scratchpad"
topos=["cu1_du2","cu0_du0du1","cu2_du3du4du5"]
T={};G={}
for t in topos:
    r=json.load(open(f"{B}/tranad_native2_{t}_results.json"))
    T[t]={s:{k:{"v":v["f1_pointadjusted"]} for k,v in d.items()} for s,d in r.items()}
    r=json.load(open(f"{B}/gdn_native_{t}_results.json"))
    G[t]={s:{k:{"v":v["f1_best_oracle"]} for k,v in d.items()} for s,d in r.items()}
h=open(f"{SP}/tranad_native_heatmaps.html").read()
h=h.replace("<title>TranAD Native Heatmaps</title>","<title>Baseline Native Heatmaps</title>")
h=h.replace("TranAD &middot; official recipe &middot; own-topology train and test","TranAD and GDN &middot; official recipes &middot; own-topology train and test")
h=h.replace("<h1>TranAD Native Heatmaps</h1>","<h1>Baseline Native Heatmaps</h1>")
h=re.sub(r'<p class="sub">TranAD trained.*?</p>','<p class="sub">Each baseline is trained on each topology\'s normal data with its own repo recipe and thresholded without test labels. TranAD: min-max, POT threshold on training scores, point-adjusted F1 (the repo metric). GDN: min-max, threshold = max validation normal score (paper rule), point-wise F1 (the repo metric). Test files: test_csv_dl_udp_2iface. Rows are CU, then DUs.</p>',h,count=1,flags=re.S)
h=re.sub(r'<footer class="note">.*?</footer>','<footer class="note">TranAD: 5 epochs AdamW 1e-4, POT q=1e-4 level 0.999 from training scores; cell = point-adjusted F1. GDN: slide_win 15, dim 64, topk 20, Adam 1e-3, early stop on 10% validation block; per-sensor median/IQR error normalisation, 4-step smoothing, max over sensors; cell = point-wise F1 at the validation-max threshold, no point-adjust. First 64 rows skipped, RECOVERY excluded. GDN scores near 0 because its validation-max threshold lies above almost all test scores; the repo default also reports an oracle test-label threshold, not shown here. Sources: baselines/train_eval_gdn_native.py.</footer>',h,count=1,flags=re.S)
h=re.sub(r'var D=\{.*?\};\n','var DT='+json.dumps(T)+';\nvar DG='+json.dumps(G)+';\n',h,count=1,flags=re.S)
h=h.replace("function rowsFor(kind,metric){var rows=[];","function rowsFor(D,kind){var rows=[];")
h=h.replace("data[s]=D[t][s][e][metric]","data[s]=D[t][s][e].v")
h=re.sub(r'render\("hm-cu".*?\n','render("hm-cu",[{title:"TranAD (POT threshold, point-adjusted F1)",rows:rowsFor(DT,"cu")},{title:"GDN (best-F1 oracle on test labels, point-wise F1)",rows:rowsFor(DG,"cu")}],110);\n',h,count=1)
h=re.sub(r'render\("hm-du".*?\n','render("hm-du",[{title:"TranAD (POT threshold, point-adjusted F1)",rows:rowsFor(DT,"du")},{title:"GDN (best-F1 oracle on test labels, point-wise F1)",rows:rowsFor(DG,"du")}],150);\n',h,count=1)
open(f"{SP}/combined_native_heatmaps.html","w").write(h); print("ok")
