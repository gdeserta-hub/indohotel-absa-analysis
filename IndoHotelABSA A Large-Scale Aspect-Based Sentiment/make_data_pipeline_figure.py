# -*- coding: utf-8 -*-
"""Diagram arsitektur PENGEMBANGAN DATASET (khusus tahap data, untuk DiB).
Collection -> Preprocessing -> Sampling -> Silver -> Verification -> Adjudication
-> Split & Release. Vertikal, cocok kolom tunggal. -> fig_data_pipeline.pdf"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

NAVY="#1f4e79"; ORANGE="#b5561a"; GREEN="#1e7a3c"
FILL={"c":"#e8f0f8","a":"#fbeadb","r":"#e4f2e9"}
EDGE={"c":NAVY,"a":ORANGE,"r":GREEN}
ARR="#7a7a7a"

# (title, detail, phase, side-annotation)
stages=[
 ("1. Data Collection","Google Places API, 55 cities, 6 regions","c","raw reviews"),
 ("2. Preprocessing","dedup (normalised) + length filter (20-2,000 chars)\n+ PII removal","c","14,988 unique reviews"),
 ("3. Balanced Sampling","stratified by rating group, round-robin over cities","c","3,000 reviews\n(1,200- / 600 o / 1,200+)"),
 ("4. Silver Pre-annotation","LLM drafts: 7 aspects x 3 polarities (unverified)","a","silver labels"),
 ("5. Human Verification","3 independent native-speaker annotators","a","per-annotator labels"),
 ("6. Adjudication","per-cell majority vote (no 3-way ties)","a","Fleiss kappa = 0.894\n1,506 gold aspects"),
 ("7. Split & Release","silver train / gold val / gold test, CC BY 4.0","r","2,480 / 100 / 400"),
]

n=len(stages)
fig,ax=plt.subplots(figsize=(6.6,9.2))
ax.set_xlim(0,100); ax.set_ylim(0,100); ax.axis("off")
BW,BH=52,9.5
cx=34                      # pusat-x kotak
top=95; gap=(top-BH-4)/(n-1)
ys=[top-BH-i*gap for i in range(n)]

for (title,det,ph,side),y in zip(stages,ys):
    ax.add_patch(FancyBboxPatch((cx-BW/2,y),BW,BH,
        boxstyle="round,pad=0.4,rounding_size=1.4",
        linewidth=1.7,edgecolor=EDGE[ph],facecolor=FILL[ph]))
    ax.text(cx,y+BH-3.0,title,ha="center",va="center",fontsize=9.6,
            fontweight="bold",color=EDGE[ph])
    ax.text(cx,y+3.1,det,ha="center",va="center",fontsize=7.5,color="#333")
    # anotasi samping (output)
    ax.text(cx+BW/2+3,y+BH/2,side,ha="left",va="center",fontsize=7.3,
            color="#555",style="italic")

for i in range(n-1):
    x=cx; y1=ys[i]; y2=ys[i+1]+BH
    ax.add_patch(FancyArrowPatch((x,y1),(x,y2),arrowstyle="-|>",
        mutation_scale=15,linewidth=1.7,color=ARR,shrinkA=0,shrinkB=0))

# legenda fase
import matplotlib.patches as mp
h=[mp.Patch(facecolor=FILL[k],edgecolor=EDGE[k],label=l) for k,l in
   [("c","Construction"),("a","Annotation"),("r","Release")]]
ax.legend(handles=h,loc="lower center",ncol=3,fontsize=8.4,frameon=False,
          bbox_to_anchor=(0.5,-0.01))
plt.tight_layout()
plt.savefig("fig_data_pipeline.pdf",bbox_inches="tight",pad_inches=0.05)
print("fig_data_pipeline.pdf ditulis.")
