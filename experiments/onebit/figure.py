"""Recreate the results figure from aggregate tables."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def results(name):
    return json.loads((HERE/"results"/(name+".json")).read_bytes())


def main():
    primary = results("primary")["locomo"]["methods"]
    matched = results("rebase")["primary"]["methods"]
    simulations = results("controlled")["rows"]
    navy,gray,teal,orange = "#18324a","#607384","#007871","#bc521d"
    plt.rcParams.update({"text.color":navy,"axes.labelcolor":navy,"xtick.color":gray,
                         "ytick.color":navy,"font.size":10,"font.family":"DejaVu Sans"})
    fig,(left,right) = plt.subplots(1,2,figsize=(11.8,4.15),gridspec_kw={"width_ratios":[1.14,1]})
    fig.subplots_adjust(left=.145,right=.978,wspace=.38,top=.77,bottom=.20)
    for ax in (left,right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
        ax.set_axisbelow(True)
    left.grid(axis="x", color="#e1e7e9")
    left.set_title("A   What the ranker sees",loc="left",pad=35,weight="bold",fontsize=13)
    for label,j,c in (("Original turn",0,gray),("Speaker + turn",1,teal)):
        left.scatter([],[],s=35,label=label,color=c)
    left.legend(loc="lower left",bbox_to_anchor=(-.04,1.005),fontsize=9,ncol=2,frameon=False,
                handletextpad=.15,columnspacing=1.4,borderaxespad=0)
    for y,key in enumerate(["point","B","A","speaker","cross"]):
        a,b = (100*d[key]["macro"] for d in (primary,matched))
        left.plot([a,b],[y,y],lw=2,color="#c8d3d9")
        left.scatter([a,b],[y,y],c=[gray,teal],s=44,zorder=3)
        left.text(a-.6,y,f"{a:.2f}",va="center",ha="right",fontsize=9,color=gray)
        left.text(b+.6,y,f"{b:.2f}",va="center",ha="left",fontsize=9,color=teal)
    left.set(yticks=range(5),yticklabels=["Single support","B   Latent set","A   Inverse","Speaker rule",
                                            "Cross-encoder"],xlim=(36.4,64),ylim=(-.5,4.5),
             xticks=[40,45,50,55,60],xlabel="LoCoMo macro recall at five (%)")
    right.set_title("B   Two records at test time",loc="left",pad=35,weight="bold",fontsize=13)
    right.grid(axis="y",color="#e1e7e9")
    for cost,label,c in (("both","Five only",orange),("records","Three, four or five",teal)):
        rows = [r for r in simulations if r["fit"]==2 and r["degree"]==2 and r["cost"]==cost]
        x = [r["records"] for r in rows]
        y = [r["mean"][1]*100 for r in rows]
        err = [r["se"][1]*196 for r in rows]
        right.errorbar(x,y,yerr=err,fmt="o-",lw=2,color=c,label=label,capsize=3,ms=6)
    right.set(xscale="log",xlabel="Records shown in training",ylabel="Regret (percentage points)",
              ylim=(-.24,5.36),xlim=(800,1800000))
    right.set_xticks(x,labels=["1.2k","12k","120k","1.2M"])
    right.minorticks_off()
    right.legend(loc="lower left",bbox_to_anchor=(-.04,1.005),fontsize=9,ncol=2,frameon=False,
                 handletextpad=.6,columnspacing=1.3,borderaxespad=0)
    fig.savefig(HERE.parents[1]/"docs/research/onebit/credit.png",dpi=160)


if __name__=="__main__":
    main()
