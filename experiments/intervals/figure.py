"""Plot the coverage and paired retention counts from public aggregates."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    here = Path(__file__).resolve().parent
    archive = json.loads((here/"results/lifetime.json").read_bytes())
    terms = [archive["totals"][key] for key in ("cite","A")]
    joint = archive["shared"]["A"]
    navy,light,teal,red = "#193246","#DCE5E9","#08776E","#AC4625"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":navy,
                         "axes.labelcolor":navy,"xtick.color":navy,"ytick.color":navy})
    fig,(left,right) = plt.subplots(1,2, figsize=(11.8,3.95), gridspec_kw={"width_ratios":[1,1.12]})
    fig.subplots_adjust(left=.135,right=.975,bottom=.21,top=.76,wspace=.44)
    for ax in (left,right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#e1e7e9")
    left.set_title("A   More questions ever covered",loc="left",pad=33,fontsize=13,weight="bold")
    x = np.array([row["status"]["complete"] for row in terms])
    y = np.array([row["lost_read"] for row in terms])
    left.barh([1,0],x,.49,color=navy,label="Complete at end")
    left.barh([1,0],y,.49,left=x,color=light,label="Lost by end")
    for i,(a,b) in enumerate(zip(x,y)):
        left.text(a/2,1-i,str(a),ha="center",va="center",weight="bold",color="white",fontsize=12)
        left.text(a+b/2,1-i,str(b),ha="center",va="center",weight="bold",fontsize=12)
        left.text(a+b+12,1-i,str(a+b),ha="left",va="center",weight="bold",fontsize=11)
    left.set(yticks=[1,0],yticklabels=["Citation count","Writer A"],ylim=(-.50,1.50),
             xticks=[0,150,300,450,600],xlim=(0,664),xlabel="Questions covered at least once")
    right.set_title("B   No net gain after joint success",loc="left",pad=33,fontsize=13,weight="bold")
    labels = []
    for j,(lag,row) in enumerate(joint.items()):
        labels.append(f"≥ {lag}    (n = {row['n']})")
        pos = 3-j
        a,b = row["gain"],row["loss"]
        right.barh(pos+.16,a,.28,color=teal,label="Gained" if j==0 else None)
        right.barh(pos-.16,b,.28,color=red,label="Lost" if j==0 else None)
        right.text(a+.5,pos+.16,str(a),va="center",weight="bold",color=teal)
        right.text(b+.5,pos-.16,str(b),va="center",weight="bold",color=red)
    right.set(yticks=[3,2,1,0],yticklabels=labels,ylim=(-.57,3.57),xticks=[0,5,10,15,20,25],
              xlim=(0,28),xlabel="Final changes for A vs. citation count")
    for ax in (left,right):
        ax.legend(ncol=2,frameon=False,loc="lower left",bbox_to_anchor=(-.03,1.01),
                  borderaxespad=0,handlelength=1.2,columnspacing=1.4)
    fig.savefig(here.parents[1]/"docs/research/intervals/checkpoints.png",dpi=165)


if __name__=="__main__":
    main()
