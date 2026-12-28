"""Render sorted per-file contrasts from the two public result tables."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
INK, SUB, RULE = '#142c40', '#455c70', '#d5e0e5'
GREEN, ORANGE, GREY = '#007767', '#ac4520', '#8498ab'


def differences(filename, left, right, scale):
    with (ROOT/'results'/filename).open(encoding='ascii') as f:
        return sorted((int(r[left])-int(r[right]))/scale for r in csv.DictReader(f))


def main():
    plt.rcParams['font.family'] = font_manager.FontProperties(family=[
        'Microsoft YaHei', 'Noto Sans CJK SC', 'Source Han Sans SC', 'SimHei'
    ]).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    a = differences('count.csv', 'b7_construct_correct', 'teacher_correct', 51/2)
    b = differences('seven.csv', 'floor_ticks', 'teacher_ticks', 104)
    assert len(a) == len(b) == 3000
    fig = plt.figure(figsize=(12, 6.6))
    def label(x, y, s, size, color=INK, bold=False):
        fig.text(x, y, s, fontsize=size, color=color, va='center',
                 weight='bold' if bold else 'normal')
    label(.045,.929,'同一批教师记录，哪些优势可以逐局确认？',21,INK,True)
    label(.045,.861,'POPGym  ·  每项任务 3,000 局  ·  纵轴为策略回报减去 PPO-GRU 示范回报，各图按差值独立排序',11.5,SUB)
    panels = [
        ('A    计数任务   /   CountRecallEasy','7 位 M3 逐局重放，回报差为实测值',a,
         '1,851 局胜    148 局平    1,001 局负', '平均高出 0.0945，95% 区间为 [0.0852, 0.1040]'),
        ('B    配对任务   /   ConcentrationHard','24 位 F1，纵轴仅为所有兼容牌面的差值下界',b,
         '2,737 局必胜    94 局不差    169 局未定','平均至少高出 0.2396，未使用随机补全结果')]
    for j,(title,subtitle,y,footer,extra) in enumerate(panels):
        x0 = .045+j*.495
        label(x0,.766,title,13,INK,True)
        label(x0,.71,subtitle,10.5,SUB)
        ax=fig.add_axes([x0+.036,.302,.388,.34])
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.set(xlim=(0,len(y)),ylim=(-.82,.82),yticks=[-.8,-.4,0,.4,.8],xticks=[1,1000,2000,3000])
        ax.tick_params(labelsize=9,colors=SUB,length=0,pad=6)
        ax.grid(axis='y',color=RULE,lw=.8)
        ax.axhline(0,color=INK,lw=1)
        for positive, col in [(False,GREY if j else ORANGE),(True,GREEN)]:
            data = [(i+1,v) for i,v in enumerate(y) if (v>0 if positive else v<0)]
            xx,yy=zip(*data)
            ax.fill_between(xx,yy,0,color=col,alpha=.21,step='post')
            ax.plot(xx,yy,color=col,lw=2,drawstyle='steps-post')
        ax.set_xlabel('按差值排序的局次',color=SUB,fontsize=9,labelpad=4)
        label(x0,.167,footer,12,INK,True)
        label(x0,.115,extra,10,SUB)
    fig.add_artist(Line2D([.51,.51],[.095,.79],transform=fig.transFigure,color=RULE))
    label(.045,.045,'右图采用事后加强到间距 7 的证明。灰色部分的下界小于零，实际回报仍可能超过教师。',9.5,SUB)
    dest=ROOT.parents[1]/'docs'/'research'/'teachers'
    dest.mkdir(exist_ok=True)
    fig.savefig(dest/'paired.png',dpi=125,facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
