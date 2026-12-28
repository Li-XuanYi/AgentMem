"""A scientific schematic of the matched prefixes, for the Chinese report."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle, Polygon, FancyArrowPatch

from .run import HERE, OUT

base = json.loads((OUT/"pairs.json").read_bytes())["pairs"]["standard"][0]
control = json.loads((OUT/"control.json").read_bytes())["standard"]
assert base["seed"]==466044 and base["steps"]==89 and base["observations"]==85
assert base["with_b"][2:4]=="LR" and base["without_b"][2:4]=="RL"
assert base["position"]==[8,19] and base["direction"]==3
assert base["certification"]["yes"]["solutions"]==["L"]
assert base["certification"]["no"]["solutions"]==["RFLLF"]
assert control["certification"]["yes"]["first"]==control["certification"]["no"]["first"]==["F"]
font = next(f for f in ("Microsoft YaHei","Noto Sans CJK SC","Source Han Sans SC",
                        "PingFang SC","SimHei") if f in fm.get_font_names())
fig = plt.figure(figsize=(14,6.55),facecolor="white")
ax = fig.add_axes([0,0,1,1],xlim=(0,1400),ylim=(655,0))
ax.axis("off")
navy = "#142b44"
gray = "#475e73"
teal = "#006b62"
orange = "#a7411c"
line = "#cddae0"


def text(x,y,s,size,color=navy,bold=False,ha="left"):
    ax.text(x,y,s,va="center",ha=ha,fontsize=size,color=color,fontfamily=font,
            weight="bold" if bold else "normal")


def box(x,y,w,h,fill,edge="none",r=12):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",
                                ec=edge,fc=fill,lw=1.0))


def arrow(a,b,color,arc=0,lw=2):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=15,lw=lw,
                                color=color,connectionstyle=f"arc3,rad={arc}"))


text(42,47,"最近 85 步完全相同，最优下一步却相反",24,navy,True)
text(1352,47,"BabyAI   /   GoToSeq    ·    466044",11,gray,False,"right")
text(44,98,"任务要求先分别面对球和箱子，顺序不限，然后面对门。只看见物体不算完成。",14,gray)
ax.plot([44,1350],[133,133],color=line,lw=1)
text(44,174,"第 3–4 步",14,navy,True)
text(388,174,"第 5–89 步",14,navy,True)
text(937,174,"第 90 步",14,navy,True)
text(44,210,"两次转向的顺序不同",12,gray)
text(388,210,"动作与观测相同，最终都面朝球",12,gray)
text(937,210,"七种首动作中，只有一种最优",12,gray)
for y,c,t,a,b in [(245,teal,"已经面对过蓝箱子","左转，再右转","先左转"),
                    (385,orange,"没有面对过箱子","右转，再左转","先右转")]:
    bg = "#e7f5f1" if c==teal else "#fff0e7"
    box(43,y,288,113,bg)
    text(62,y+33,a,13,c,True)
    text(62,y+77,t,13,navy)
    box(934,y,417,113,bg)
    text(953,y+34,b,15,c,True)
    text(1327,y+34,"1 步完成" if c==teal else "5 步完成",13,c,True,"right")
    text(953,y+77,"转身面对门，任务结束" if c==teal else "右转、前进、左转、左转、前进",12,navy)
    arrow((332,y+56),(395,y+56),c,0,1.7)
    arrow((840,y+56),(928,y+56),c,0,1.7)
# Local patch of the true world, columns 7--9, rows 18--20.
ox,oy,u = 476,239,88
for i in range(3):
    for j in range(3):
        fill = "#ced8de" if i==0 and j!=1 else "#f5f8fa"
        ax.add_patch(Rectangle((ox+i*u,oy+j*u),u,u,fc=fill,ec="white",lw=2))
ax.add_patch(Circle((608,283),17,color="#8658b6"))
box(678,265,36,36,"#48825a",r=4)
box(502,348,36,47,"#296789",r=3)
ax.add_patch(Circle((530,372),2.7,color="white"))
ax.add_patch(Polygon([(608,350),(590,390),(608,384),(626,390)],closed=True,fc=navy))
arrow((590,367),(548,369),teal,-.45,2.5)
arrow((626,367),(669,369),orange,.45,2.5)
text(752,282,"绿箱子",11,gray)
text(460,371,"门",11,gray,False,"right")
text(460,282,"球",11,gray,False,"right")
text(609,525,"第 89 步的局部地图，三角形为角色",10,gray,False,"center")
ax.plot([44,1350],[551,551],color=line,lw=1)
text(44,587,"同图对照",13,navy,True)
text(175,587,"再共同走 5 步，两边的最优第一步都变为前进，剩余最短路仍分别是 2 步和 4 步。",13,navy)
text(44,627,"这是一对离线构造的合法历史。最短路径由原环境穷举核验，图中箭头表示转向。",10,gray)
dest = HERE.parents[1]/"docs"/"research"/"errands"/"turns.png"
fig.savefig(dest,dpi=160)
if (HERE.parents[1]/".aris"/"grid43").exists():
    fig.savefig(HERE.parents[1]/".aris"/"grid43"/"preview.png",dpi=90)
