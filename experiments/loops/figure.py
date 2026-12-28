"""Reconstruct a measured two-history contrast for the research note."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon

from .collect import OUT
from .world import SMALL, setup

case = next(c for c in json.loads((OUT / "train_audit.json").read_text())["cases"]
            if c["seed"] == 550813)
proof = next(c for c in json.loads((OUT / "train_optimal.json").read_text())["trials"]
             if c["seed"] == case["seed"])
assert case["strict"] and proof["disjoint"] and case["gap"] == 17
assert proof["active"]["first"] == [0, 1] and proof["sham"]["first"] == [5]
assert [proof[x]["optimal_remaining"] for x in ("active", "sham")] == [5, 9]
assert [len(case["actions"][k]) for k in ("active_skip", "active_keep",
                                          "sham_skip", "sham_keep")] == [25, 31, 400, 31]
env = setup(SMALL)
env.reset(seed=case["seed"])
for a in proof["active"]["prefix"]:
    env.step(int(a))
w = env.unwrapped
assert tuple(w.agent_pos) == (2, 1) and w.agent_dir == 2
assert w.grid.get(1, 1).type == "box" and w.grid.get(1, 2).type == "key"
assert w.grid.get(4, 1).type == "door"
font = next(name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei")
            if name in font_manager.get_font_names())
fig = plt.figure(figsize=(14, 6.35), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1400), ylim=(635, 0))
ax.axis("off")
ink, gray, line = "#142d45", "#425e76", "#d7e1e8"
teal, clay = "#006d63", "#9c411f"


def text(x, y, s, size=13, color=ink, bold=False, align="left"):
    ax.text(x, y, s, color=color, fontsize=size, fontfamily=font,
            weight="bold" if bold else "normal", ha=align, va="center")


def rect(x, y, width, height, color, radius=0):
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle=f"round,pad=0,rounding_size={radius}",
                                facecolor=color, edgecolor="none"))


text(42, 48, "物品放回原处，为什么仍要记住拿过它？", 24, bold=True)
text(1356, 48, "BabyAI   /   MiniBossLevel    ·    550813", 12, gray, align="right")
text(44, 102, "任务要求先把灰盒放到红钥匙旁，并拿起红钥匙，顺序不限。随后打开一扇蓝门。", 14, gray)
rect(44, 134, 1310, 1, line)
text(46, 174, "第 20 步后的同一局面", 15, bold=True)
for x in range(5):
    for y in range(5):
        px, py = 46 + x*63, 209 + y*63
        o = w.grid.get(x, y)
        rect(px, py, 61, 61, "#cbd7e0" if o and o.type == "wall" else "#f0f5f8")
        if o and o.type == "key":
            ax.add_patch(Circle((px+21, py+30), 9, fill=False, ec="#bc303c", lw=4))
            rect(px+28, py+27, 22, 6, "#bc303c")
            rect(px+43, py+29, 5, 11, "#bc303c")
        if o and o.type == "box":
            rect(px+11, py+11, 39, 39, "#6c7886", 4)
            rect(px+14, py+19, 33, 3, "white")
        if o and o.type == "door":
            ax.add_patch(Rectangle((px+14, py+9), 32, 44, fill=False, ec="#1e64a5", lw=4))
            ax.add_patch(Circle((px+37, py+33), 3, color="#1e64a5"))
        if (x, y) == tuple(w.agent_pos):
            ax.add_patch(Polygon([(px+9, py+30), (px+48, py+12), (px+48, py+48)], color=ink))
text(47, 551, "三角形为助手，此刻正面对灰盒。", 12, gray)
text(47, 585, "局部地图仅用于事后核验。", 12, gray)

text(432, 174, "第 2–3 步的不同经历", 15, bold=True)
text(432, 217, "之后 17 步动作与观测逐步相同，地图、方向、背包和时钟均一致。", 13, gray)
for x, s in ((451, "早期动作"), (746, "跳过拾取"), (947, "按计划拾取"), (1141, "最短解的首动作")):
    text(x, 277, s, 12, gray, True)
for y, bg, color, h, skip, next_action in (
        (302, "#e6f4f0", teal, "拿起红钥匙再放回", "25 步成功", "左转或右转"),
        (397, "#fff0e7", clay, "原地等待两步", "400 步超时", "打开灰盒")):
    rect(432, y, 920, 84, bg, 9)
    for x, s in ((451, h), (746, skip), (947, "31 步成功"), (1141, next_action)):
        text(x, y+42, s, 13, color, True)
text(432, 527, "中间两列为执行专家方案的总步数。最右列另用全部七种动作搜索。", 12, gray)
text(432, 567, "拿过钥匙的分支还需 5 步，未拿过的分支需 9 步，最优首动作没有交集。", 12, ink, True)
env.close()
path = Path("docs/research/loops/contrast.png")
fig.savefig(path, dpi=150)
print(path)
