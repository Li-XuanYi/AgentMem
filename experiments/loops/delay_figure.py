"""Plot the 174-step certified lower bound from native observations."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import FancyBboxPatch

P = Path(__file__).parent / "results"
data = json.loads((P / "boss_bounds.json").read_text(encoding="utf8"))
assert data["same_transitions"] == 174 and data["seed"] == 560088
costs = [data["results"][name]["lower_bounds"] for name in ("active", "sham")]
assert costs == [[24, 24, 22, 23, 23, 23, 23], [24, 26, 28, 25, 25, 25, 25]]
font = next(s for s in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei")
            if s in font_manager.get_font_names())
fig = plt.figure(figsize=(14, 6.1), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1400), ylim=(610, 0))
ax.axis("off")
navy, gray, teal, copper = "#132f49", "#47627a", "#00695c", "#a3441d"


def label(x, y, t, size=13, color=navy, bold=False, ha="left"):
    ax.text(x, y, t, fontfamily=font, fontsize=size, color=color,
            weight="bold" if bold else "normal", ha=ha, va="center")


def panel(x, y, w, h, c, r=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, facecolor=c, edgecolor="none",
                                boxstyle=f"round,pad=0,rounding_size={r}"))


label(40, 47, "最近 174 步完全相同，下一步却必须做不同的选择", 23, bold=True)
label(1350, 48, "BabyAI   /   BossLevel    ·    560088", 12, gray, ha="right")
label(41, 101, "先拿起灰钥匙并面向红球，两者顺序不限。然后面向黄门。两段历史只在第 98–99 步不同。", 14, gray)
panel(42, 132, 1310, 1, "#ccd9e3", 0)
for x, h, note in ((45, "第 98–99 步", "右转面向红球再转回，或等两步"),
                   (481, "第 100–231 步", "执行相同的 132 步专家动作"),
                   (924, "第 232–273 步", "两边的最短路线还可重合 42 步")):
    label(x, 176, h, 14, bold=True)
    label(x, 217, note, 12, gray)
for x in (395, 843):
    ax.annotate("", xy=(x+48, 193), xytext=(x, 193),
                arrowprops=dict(arrowstyle="-|>", lw=1.7, color="#8199aa"))
panel(42, 260, 1312, 265, "#f3f7fa", 12)
label(64, 300, "第 274 步", 14, bold=True)
label(286, 300, "从每种首动作出发，完成任务至少还需多少步", 13, gray)
for j, s in enumerate(("左转", "右转", "前进", "拾取", "放下", "开关", "等待")):
    label(331+j*112, 353, s, 12, gray, ha="center")
label(1189, 353, "唯一最优动作", 12, gray, ha="center")
for row, y, txt, hue, opt in ((0, 408, "已面向过红球", teal, "前进"),
                               (1, 477, "尚未面向红球", copper, "左转")):
    label(66, y, txt, 14, hue, True)
    for j, v in enumerate(costs[row]):
        x = 331+j*112
        highlight = v == min(costs[row])
        panel(x-46, y-25, 92, 50, hue if highlight else "white", 6)
        label(x, y, str(v), 15, "white" if highlight else navy, highlight, "center")
    label(1189, y, opt, 15, hue, True, "center")
label(44, 566, "下界允许穿过非墙障碍。原生环境中分别找到了 22 步和 24 步的成功路线，恰好达到各行最小值。", 12, gray)
fig.savefig("docs/research/loops/delay.png", dpi=140)
