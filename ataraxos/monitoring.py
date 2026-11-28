"""One Dark plots from the persisted metric streams."""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager

from .artifacts import atomic, rows
from .evaluation import wilson

COLORS = ("#61afef", "#98c379", "#e5c07b", "#e06c75", "#c678dd", "#56b6c2", "#d19a66")


def style():
    installed = {font.name for font in font_manager.fontManager.ttflist}
    # Matplotlib indexes the first face of a TTC. Register the SC face explicitly.
    if "Noto Sans CJK SC" not in installed and "Noto Sans CJK JP" in installed:
        from fontTools.ttLib import TTCollection

        source = Path(font_manager.findfont("Noto Sans CJK JP"))
        if source.suffix.lower() == ".ttc":
            target = Path(matplotlib.get_cachedir())/"NotoSansCJK-SC.otf"
            if not target.exists():
                collection = TTCollection(source, lazy=True)
                try:
                    face = next((f for f in collection.fonts if f["name"].getBestFamilyName() == "Noto Sans CJK SC"), None)
                    if face is not None:
                        atomic(target, face.save)
                finally:
                    collection.close()
            if target.exists():
                font_manager.fontManager.addfont(target)
                installed.add("Noto Sans CJK SC")
    candidates = ("Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei", "WenQuanYi Zen Hei",
                  "Noto Sans CJK JP", "DejaVu Sans")
    plt.rcParams.update({
        "font.family": [name for name in candidates if name in installed],
        "axes.unicode_minus": False,
        "figure.facecolor": "#1e2127",
        "axes.facecolor": "#282c34",
        "savefig.facecolor": "#1e2127",
        "text.color": "#abb2bf",
        "axes.labelcolor": "#abb2bf",
        "axes.titlecolor": "#c8ccd4",
        "axes.edgecolor": "#454c5a",
        "grid.color": "#3b4250",
        "xtick.color": "#abb2bf",
        "ytick.color": "#abb2bf",
        "legend.facecolor": "#21252b",
        "legend.edgecolor": "#454c5a",
        "font.size": 10,
    })


def series(ax, title, data, keys, *, normalized=False):
    ax.set_title(title, loc="left")
    for i, (key, label) in enumerate(keys):
        xy = [(r["update"],r[key]) for r in data if r.get(key) is not None]
        if xy:
            x, y = zip(*xy)
            ax.plot(x,y,color=COLORS[i % len(COLORS)],label=label,lw=1.6,marker="." if len(x)<5 else "")
    if normalized:
        ax.set_ylim(-.03,1.03)
    ax.set_xlabel("更新轮次")
    ax.grid(alpha=.66)
    if ax.lines:
        ax.legend(loc="best", fontsize=8)


def figure(rows, cols, title):
    fig, ax = plt.subplots(rows, cols, figsize=(cols*4.55,rows*3.0), layout="constrained")
    fig.suptitle(title, fontsize=19, color="#c8ccd4", fontweight="bold")
    return fig, ax.ravel()


def save(fig, folder, name):
    try:
        atomic(folder/name, lambda f: fig.savefig(f, format="png", dpi=150))
    finally:
        plt.close(fig)


def render(run):
    style()
    train = rows(run/"logs"/"metrics.jsonl")
    evals = rows(run/"logs"/"evaluation.jsonl")
    folder = run/"plots"
    fig, ax = figure(3,4,"训练诊断")
    columns = (
        ("损失",(("loss","总损失"),("policy_loss","策略"),("value_bce","价值 BCE"),("aux_loss","辅助"))),
        ("锚定 KL",(("anchor_kl","实际 KL"),)),
        ("磁铁 KL",(("magnet_cmd","指令"),("magnet_dir","方向"),("magnet_dist","距离"))),
        ("RIPO / PPO 概率比裁剪率",(("clip_move","空闲 / 移动"),("clip_skill","普攻 / 技能"),)),
        ("条件策略熵",(("entropy_cmd","指令"),("entropy_dir","方向"),("entropy_dist","距离"))),
        ("吞吐量（步 / 秒）",(("sample_s","采样环境步"),("train_s","训练席位步"))),
        ("学习率",(("lr","AdamW"),)),
        ("阻尼系数",(("beta","锚定"),("alpha_cmd","指令"),("alpha_dir","方向"),("alpha_dist","距离"))),
        ("梯度与优势过滤",(("grad_norm","梯度范数"),("filter_retained","保留比例"))),
        ("EMAgnet",(("magnet_ema_kl","联合 KL"),)),
        ("特权 Critic",(("priv_value_bce","即时观测 BCE"),)),
        ("PFSP 对手池",(("pfsp_min_wr","最低平滑胜率"),)),
    )
    for sub, (title, keys) in zip(ax,columns):
        series(sub,title,train,keys,normalized=keys[0][0] == "pfsp_min_wr")
    save(fig,folder,"dashboard.png")

    fig, ax = figure(1,2,"固定种子评测")
    ax[0].set_title("EMA 对脚本的胜率及 95% Wilson 区间",loc="left")
    if evals:
        x = [r["update"] for r in evals]
        for c, name in zip(COLORS,evals[0]["bots"]):
            scores = [r["bots"][name] for r in evals]
            win = [s["wins"]/s["games"] for s in scores]
            ax[0].plot(x,win,label=name,color=c,marker=".",lw=1.5)
            ci = np.asarray([wilson(v,s["games"]) for v,s in zip(win,scores)])
            ax[0].fill_between(x,ci[:,0],ci[:,1],color=c,alpha=.12)
        ax[0].legend(fontsize=8,loc="best")
    ax[0].axhline(.5,ls="--",c="#768398",lw=1)
    ax[0].set_ylim(-.03,1.03)
    ax[0].set_xlabel("更新轮次")
    ax[0].grid(alpha=.66)
    series(ax[1],"历史快照 Elo",evals,(("elo","固定历史对手"),))
    save(fig,folder,"evaluation.png")

    fig, ax = figure(3,3,"战术演化")
    data = [r["tactics"] | {"update":r["update"]} for r in train if r["tactics"]["games"]]
    metrics = (
        ("终局原因",(("kill_rate","击杀"),("timeout_rate","超时")),True),
        ("平均局时（秒）",(("duration","局时"),),False),
        ("平均间距（码）",(("distance","整局"),("tail_distance","末段 15 秒")),False),
        ("Q 命中与甜点占施放比例",tuple((f"q{i}_{k}",f"Q{i} {label}") for i in (1,2,3)
                                   for k,label in (("hit","命中"),("sweet","甜点"))),True),
        ("Q 联动次数（每局）",(("qe","Q-E"),("qflash","Q-闪现")),False),
        ("E 释放分布",(("e_early_share","Q 早期"),("e_late_share","Q 后期"),
                          ("e_defense_share","防守"),("e_other_share","其他")),True),
        ("W 命中与拉回比例",(("w_hit","命中 / 施放"),("w_pull","拉回 / 命中")),True),
        ("R 时机与血量占比",(("r_time","开启时刻（秒）"),),False),
        ("闪现分布",(("flash_offense_share","进攻"),("flash_defense_share","防守")),True),
    )
    for sub,(title,keys,normalized) in zip(ax,metrics):
        series(sub,title,data,keys,normalized=normalized)
    second = ax[7].twinx()
    xy = [(r["update"],r["r_hp"]) for r in data if r.get("r_hp") is not None]
    if xy:
        x,y = zip(*xy)
        second.plot(x,y,color=COLORS[1],lw=1.5,marker=".",label="血量占比")
        second.set_ylim(-.03,1.03)
        second.legend(loc="upper right", fontsize=8)
    save(fig,folder,"tactics.png")
