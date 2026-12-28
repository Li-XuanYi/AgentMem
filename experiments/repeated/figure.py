"""Draw the independent audit and paired repair outcomes."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
INK, MUTED, GOOD, HARM, GRID = "#132f40", "#496176", "#00756d", "#bf4d21", "#d3dfe5"


def draw():
    raw = json.loads((HERE/"results/search.json").read_text("utf8"))
    with (HERE/"results/audit.csv").open(encoding="utf8") as f:
        data = list(csv.DictReader(f))
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11, "text.color":INK,
                         "axes.labelcolor":MUTED,"xtick.color":MUTED,"ytick.color":MUTED})
    fig = plt.figure(figsize=(12,5.35))
    fig.text(.045,.91,"A   What the next handoff costs",weight="bold",fontsize=15)
    fig.text(.045,.845,"102 wins protected, original first grouping frozen",color=MUTED)
    ax = fig.add_axes([.091,.198,.348,.53])
    subset = sorted((r for r in raw if r["prefix"]=="optimum" and "projected" in r),
                    key=lambda r:r["depth"])
    for i,r in enumerate(subset):
        a,b=r["first"],r["next_low"]
        assert b==r["next_high"]
        ax.plot([i,i],[a,b],c=GRID,lw=4,zorder=0)
        for n,c,dy in [(a,GOOD,-1.25),(b,HARM,.77)]:
            ax.scatter(i,n,s=90,color=c,zorder=3)
            ax.text(i,n+dy,str(n),color=c,ha="center",weight="bold")
    ax.set(xticks=range(4),xticklabels=range(7,11),xlim=(-.4,3.4),
           ylim=(4,16),yticks=(4,8,12,16))
    ax.set_xlabel("First handoff after action",labelpad=6)
    ax.set_ylabel("Distinct messages")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="y",color=GRID,lw=.6)
    ax.axhline(8,c=MUTED,ls="--",lw=1)
    fig.text(.045,.042,"●  First handoff",color=GOOD,weight="bold")
    fig.text(.226,.042,"●  Next handoff",color=HARM,weight="bold")
    fig.add_artist(Line2D([.487,.487],[.05,.95],color=GRID,lw=1))
    fig.text(.519,.91,"B   Gains and losses on the same boards",weight="bold",fontsize=15)
    fig.text(.519,.845,"Eight codes at every step after action 7",color=MUTED)
    ax = fig.add_axes([.64,.123,.286,.65])
    ax.set(xlim=(-15,29),ylim=(-.8,7.35),yticks=[],xticks=[])
    ax.spines[:].set_visible(False)
    for label,y,tag in [("optimum",5.7,"Optimal prefix"),("registered",1.85,"Greedy prefix")]:
        ax.vlines(0,y-2.45,y+.45,colors=INK,lw=1)
        masks = {r["method"]:int(r["mask"],16) for r in data
                 if r["prefix"]==label and r["start"]=="7"}
        old = masks["fixed"]
        ax.text(-33.5,y+.91,f"{tag}   /   exact replay wins {old.bit_count()}",weight="bold")
        for j,(key,desc) in enumerate([("protect","Protect all"),("count","Keep count"),
                                        ("construct","Reorder")]):
            new = masks[key]
            added,lost=(new & ~old).bit_count(),(old & ~new).bit_count()
            ax.text(-33.5,y-j,desc,va="center",color=MUTED)
            ax.barh(y-j,-lost,color=HARM,height=.43)
            ax.barh(y-j,added,color=GOOD,height=.43)
            ax.text(-lost-.8,y-j,str(-lost),color=HARM,va="center",ha="right",fontsize=10)
            ax.text(added+.8,y-j,"+"+str(added),color=GOOD,va="center",fontsize=10)
            ax.text(34,y-j,str(new.bit_count()),ha="right",weight="bold",va="center")
    ax.text(34,6.61,"Wins",ha="right",color=MUTED)
    fig.text(.519,.042,"■  Lost wins",color=HARM,weight="bold")
    fig.text(.682,.042,"■  New wins",color=GOOD,weight="bold")
    fig.savefig(HERE.parents[1]/"docs/research/repeated/boundaries.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    draw()
