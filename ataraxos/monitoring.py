"""One Dark plots from the persisted metric streams."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.colors import LinearSegmentedColormap

from .arena import CHAMPIONS
from .artifacts import atomic, rows
from .evaluation import wilson

COLORS = ("#61afef", "#98c379", "#e5c07b", "#e06c75", "#c678dd", "#56b6c2", "#d19a66")
CHAMPION_ZH = {
    "aatrox": "亚托克斯", "darius": "德莱厄斯", "renekton": "雷克顿", "camille": "卡蜜尔",
    "ahri": "阿狸", "jayce": "杰斯", "akali": "阿卡丽", "hwei": "异画师",
    "syndra": "辛德拉", "irelia": "艾瑞莉娅", "ekko": "艾克", "talon": "泰隆", "zed": "劫",
}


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


def figure(rows_n, cols_n, title, *, cell_w=4.55, cell_h=3.0):
    fig, ax = plt.subplots(rows_n, cols_n, figsize=(cols_n*cell_w, rows_n*cell_h), layout="constrained")
    fig.suptitle(title, fontsize=19, color="#c8ccd4", fontweight="bold")
    return fig, ax.ravel()


def save(fig, folder, name):
    try:
        atomic(folder/name, lambda f: fig.savefig(f, format="png", dpi=150))
    finally:
        plt.close(fig)


def _run_champions(run, train):
    meta_file = run/"run.json"
    if meta_file.is_file():
        try:
            champs = json.loads(meta_file.read_text(encoding="utf-8")).get("champions")
            if isinstance(champs, list) and champs:
                return champs
        except (OSError, ValueError):
            pass
    for row in reversed(train):
        champs = (row.get("roster") or {}).get("champions")
        if champs:
            return [name for name in CHAMPIONS if name in champs]
    return ["aatrox"]


def _placeholder(ax, title, message):
    ax.set_title(title, loc="left")
    ax.text(.5, .5, message, ha="center", va="center", color="#768398", transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])


def _render_evaluation(evals, folder):
    fig, ax = figure(2, 2, "固定种子评测与种群博弈", cell_w=6.2, cell_h=4.1)
    ax[0].set_title("EMA 对脚本的胜率及 95% Wilson 区间", loc="left")
    if evals:
        x = [r["update"] for r in evals]
        for c, name in zip(COLORS, evals[0]["bots"]):
            scores = [r["bots"][name] for r in evals]
            win = [s["wins"]/s["games"] for s in scores]
            ax[0].plot(x, win, label=name, color=c, marker=".", lw=1.5)
            ci = np.asarray([wilson(v, s["games"]) for v, s in zip(win, scores)])
            ax[0].fill_between(x, ci[:, 0], ci[:, 1], color=c, alpha=.12)
        ax[0].legend(fontsize=8, loc="best")
    ax[0].axhline(.5, ls="--", c="#768398", lw=1)
    ax[0].set_ylim(-.03, 1.03)
    ax[0].set_xlabel("更新轮次")
    ax[0].grid(alpha=.66)

    series(ax[1], "历史快照 Elo", evals, (("elo", "固定历史对手"),))

    pop_rows = [
        {"update": r["update"],
         "restricted_gap": r["population"].get("restricted_gap"),
         "best_resp_adv": r["population"].get("last_ema_best_response_advantage")}
        for r in evals if r.get("population")
    ]
    if pop_rows:
        series(ax[2], "种群纳什均衡可利用度", pop_rows,
               (("restricted_gap", "受限纳什间隔"), ("best_resp_adv", "最新 EMA 最坏对策劣势")))
        ax[2].axhline(0, ls="--", c="#768398", lw=1)
    else:
        _placeholder(ax[2], "种群纳什均衡可利用度", "等待 2 个以上历史评测节点")

    latest_by_champ = next((r["by_champion"] for r in reversed(evals) if r.get("by_champion")), None)
    if latest_by_champ:
        entries = [(name, v["bot_score"], v["bot_games"])
                   for name, v in latest_by_champ.items() if v.get("bot_score") is not None]
        if entries:
            entries.sort(key=lambda item: item[1])
            labels = [CHAMPION_ZH.get(name, name) for name, _, _ in entries]
            vals = [score for _, score, _ in entries]
            games = [g for _, _, g in entries]
            y = np.arange(len(entries))
            bar_colors = ["#98c379" if v >= .55 else "#61afef" if v >= .45 else "#e06c75" for v in vals]
            ax[3].barh(y, vals, color=bar_colors, height=.68)
            ax[3].axvline(.5, ls="--", c="#768398", lw=1)
            ax[3].set_xlim(0, 1.16)
            ax[3].set_yticks(y, labels)
            ax[3].set_xlabel("对脚本评测得分")
            ax[3].set_title("各英雄对脚本评测胜率（最新节点）", loc="left")
            ax[3].grid(axis="x", alpha=.66)
            for idx, (v, g) in enumerate(zip(vals, games)):
                ax[3].text(min(1.02, v + .015), idx, f"{v:.0%} ({g})", va="center", fontsize=8, color="#d8dee9")
        else:
            _placeholder(ax[3], "各英雄对脚本评测胜率（最新节点）", "暂无分英雄评测样本")
    else:
        _placeholder(ax[3], "各英雄对脚本评测胜率（最新节点）", "暂无分英雄评测数据")
    save(fig, folder, "evaluation.png")


def _render_tactics_legacy(train, folder):
    fig, ax = figure(3, 3, "战术演化")
    data = [r["tactics"] | {"update": r["update"]} for r in train if r["tactics"]["games"]]
    metrics = (
        ("终局原因", (("kill_rate", "击杀"), ("timeout_rate", "超时")), True),
        ("平均局时（秒）", (("duration", "局时"),), False),
        ("平均间距（码）", (("distance", "整局"), ("tail_distance", "末段 15 秒")), False),
        ("Q 命中与甜点占施放比例", tuple((f"q{i}_{k}", f"Q{i} {label}") for i in (1, 2, 3)
                                   for k, label in (("hit", "命中"), ("sweet", "甜点"))), True),
        ("Q 联动次数（每局）", (("qe", "Q-E"), ("qflash", "Q-闪现")), False),
        ("E 释放分布", (("e_early_share", "Q 早期"), ("e_late_share", "Q 后期"),
                          ("e_defense_share", "防守"), ("e_other_share", "其他")), True),
        ("W 命中与拉回比例", (("w_hit", "命中 / 施放"), ("w_pull", "拉回 / 命中")), True),
        ("R 时机与血量占比", (("r_time", "开启时刻（秒）"),), False),
        ("闪现分布", (("flash_offense_share", "进攻"), ("flash_defense_share", "防守")), True),
    )
    for sub, (title, keys, normalized) in zip(ax, metrics):
        series(sub, title, data, keys, normalized=normalized)
    second = ax[7].twinx()
    xy = [(r["update"], r["r_hp"]) for r in data if r.get("r_hp") is not None]
    if xy:
        x, y = zip(*xy)
        second.plot(x, y, color=COLORS[1], lw=1.5, marker=".", label="血量占比")
        second.set_ylim(-.03, 1.03)
        second.legend(loc="upper right", fontsize=8)
    save(fig, folder, "tactics.png")


def _render_tactics_roster(train, folder):
    fig, ax = figure(3, 3, "全局战术与多英雄策略演化")
    tactic_rows = [r["tactics"] | {"update": r["update"]} for r in train if r.get("tactics", {}).get("games")]
    activity_keys = ("aa_hit", "passive_hit", "q_cast", "w_cast", "r_cast")
    seat_activity = [
        {"update": r["update"], **{key: r[key]/2 for key in activity_keys if r.get(key) is not None}}
        for r in tactic_rows
    ]
    enriched = []
    for r in train:
        roster = r.get("roster") or {}
        champs = roster.get("champions") or {}
        cmd_counts = roster.get("cmd_counts") or []
        cmd_total = sum(cmd_counts)
        ents = [c["entropy_cmd"] for c in champs.values() if c.get("entropy_cmd") is not None]
        bces = [c["value_bce"] for c in champs.values() if c.get("value_bce") is not None]
        cross_wrs = [c["cross_wins"] / c["cross_games"] for c in champs.values() if c.get("cross_games", 0) > 0]
        row = {"update": r["update"],
               "entropy_mean": r.get("entropy_cmd"),
               "ent_min": min(ents) if ents else r.get("roster_ent_min"),
               "ent_max": max(ents) if ents else r.get("roster_ent_max"),
               "bce_mean": r.get("value_bce"),
               "bce_min": min(bces) if bces else None,
               "bce_max": max(bces) if bces else r.get("roster_bce_max"),
               "wr_std": r.get("roster_wr_std"),
               "wr_min": min(cross_wrs) if cross_wrs else None,
               "wr_max": max(cross_wrs) if cross_wrs else None}
        if cmd_total > 0:
            row.update(
                move_share=cmd_counts[1]/cmd_total, aa_share=cmd_counts[2]/cmd_total,
                q_share=cmd_counts[3]/cmd_total, w_share=cmd_counts[4]/cmd_total,
                e_share=cmd_counts[5]/cmd_total, r_share=cmd_counts[6]/cmd_total,
                f_share=cmd_counts[7]/cmd_total,
            )
        enriched.append(row)

    series(ax[0], "终局原因", tactic_rows, (("kill_rate", "击杀"), ("timeout_rate", "超时")), normalized=True)
    series(ax[1], "平均局时（秒）", tactic_rows, (("duration", "局时"),))
    series(ax[2], "平均交战间距（码）", tactic_rows, (("distance", "整局"), ("tail_distance", "末段 15 秒")))
    series(ax[3], "全局动作指令占比", enriched,
           (("move_share", "移动"), ("aa_share", "普攻"), ("q_share", "Q"),
            ("w_share", "W"), ("e_share", "E"), ("r_share", "R"), ("f_share", "闪现")), normalized=True)
    series(ax[4], "场均攻击与技能释放（每席每局）", seat_activity,
           (("aa_hit", "普攻命中"), ("passive_hit", "被动触发"), ("q_cast", "Q 施放"),
            ("w_cast", "W 施放"), ("r_cast", "R 施放")))
    series(ax[5], "跨英雄胜率分化（极差与标准差）", enriched,
           (("wr_max", "最高单英雄胜率"), ("wr_min", "最低单英雄胜率"), ("wr_std", "胜率标准差")), normalized=True)
    series(ax[6], "各英雄命令策略熵区间", enriched,
           (("entropy_mean", "全局均值"), ("ent_max", "最高英雄"), ("ent_min", "最低英雄")))
    series(ax[7], "各英雄价值预测 BCE 区间", enriched,
           (("bce_mean", "全局均值"), ("bce_max", "最高英雄"), ("bce_min", "最低英雄")))
    series(ax[8], "R 时机与血量占比", tactic_rows, (("r_time", "开启时刻（秒）"),))
    second = ax[8].twinx()
    xy = [(r["update"], r["r_hp"]) for r in tactic_rows if r.get("r_hp") is not None]
    if xy:
        x, y = zip(*xy)
        second.plot(x, y, color=COLORS[1], lw=1.5, marker=".", label="血量占比")
        second.set_ylim(-.03, 1.03)
        second.legend(loc="upper right", fontsize=8)
    save(fig, folder, "tactics.png")


def _render_roster(train, active_champs, folder):
    roster_rows = [r for r in train if (r.get("roster") or {}).get("champions")]
    if not roster_rows:
        return
    window = roster_rows[-50:]
    latest = roster_rows[-1]["roster"]["champions"]
    champs = [c for c in CHAMPIONS if c in active_champs or c in latest]
    if len(champs) < 2:
        return
    n = len(champs)
    index = {name: i for i, name in enumerate(champs)}
    zh_labels = [CHAMPION_ZH.get(c, c) for c in champs]

    games_mat = np.zeros((n, n), dtype=np.float64)
    wins_mat = np.zeros((n, n), dtype=np.float64)
    agg = {c: {"steps": 0, "skill_steps": 0, "games": 0, "wins": 0.0,
               "cross_games": 0, "cross_wins": 0.0, "kills": 0, "kill_games": 0, "distance": 0.0}
           for c in champs}

    for r in window:
        roster = r["roster"]
        for c0, c1, g, w in roster.get("matchups") or ():
            n0, n1 = CHAMPIONS[c0], CHAMPIONS[c1]
            if n0 in index and n1 in index:
                i, j = index[n0], index[n1]
                games_mat[i, j] += g
                wins_mat[i, j] += w
        for name, stats in (roster.get("champions") or {}).items():
            if name not in agg:
                continue
            target = agg[name]
            cmds = stats.get("cmd_counts") or [0] * 8
            target["steps"] += stats.get("steps", 0)
            target["skill_steps"] += sum(cmds[2:])
            target["games"] += stats.get("games", 0)
            target["wins"] += stats.get("wins", 0.0)
            target["cross_games"] += stats.get("cross_games", 0)
            target["cross_wins"] += stats.get("cross_wins", 0.0)
            if stats.get("kill_games"):
                target["kills"] += stats["kills"]
                target["kill_games"] += stats["kill_games"]
            target["distance"] += stats.get("distance", 0.0)

    fig, ax = plt.subplots(2, 2, figsize=(16, 12.5), layout="constrained")
    ax = ax.ravel()
    fig.suptitle(f"多英雄 13×13 对战生态与英雄监控（近 {len(window)} 轮窗口）",
                 fontsize=19, color="#c8ccd4", fontweight="bold")

    # 1. 13x13 Matchup Win-Rate Matrix
    rates = np.divide(wins_mat, games_mat, out=np.full((n, n), np.nan), where=games_mat > 0)
    masked = np.ma.masked_invalid(rates)
    cmap = LinearSegmentedColormap.from_list("one-dark-wr", ["#e06c75", "#282c34", "#98c379"])
    cmap.set_bad("#1b1f27")
    img = ax[0].imshow(masked, vmin=0, vmax=1, cmap=cmap)
    for i, j in np.ndindex((n, n)):
        if np.isnan(rates[i, j]):
            continue
        val = rates[i, j]
        color = "#f3f3f3" if .32 < val < .68 else "#1e2127"
        ax[0].text(j, i, f"{val:.0%}", ha="center", va="center", fontsize=7.5, color=color, fontweight="bold")
    ax[0].set_xticks(range(n), zh_labels, rotation=38, ha="right", fontsize=8.5)
    ax[0].set_yticks(range(n), zh_labels, fontsize=8.5)
    ax[0].set_title("行英雄对列英雄对局胜率矩阵", loc="left")
    fig.colorbar(img, ax=ax[0], fraction=.046, pad=.03, label="胜率")

    # 2. Cross-Matchup Win Rate Ranking
    wr_rows = []
    for c in champs:
        d = agg[c]
        g = d["cross_games"] or d["games"]
        wr = (d["cross_wins"] / d["cross_games"]) if d["cross_games"] else ((d["wins"] / d["games"]) if d["games"] else .5)
        wr_rows.append((c, wr, g))
    wr_rows.sort(key=lambda item: item[1])
    y = np.arange(n)
    bar_c = ["#98c379" if w >= .52 else "#61afef" if w >= .48 else "#e06c75" for _, w, _ in wr_rows]
    ax[1].barh(y, [w for _, w, _ in wr_rows], color=bar_c, height=.68)
    ax[1].axvline(.5, ls="--", c="#768398", lw=1)
    ax[1].set_xlim(0, 1.18)
    ax[1].set_yticks(y, [CHAMPION_ZH.get(c, c) for c, _, _ in wr_rows], fontsize=9)
    ax[1].set_xlabel("跨英雄对局胜率")
    ax[1].set_title("各英雄跨对局综合胜率排名", loc="left")
    ax[1].grid(axis="x", alpha=.66)
    for idx, (_, wr, g) in enumerate(wr_rows):
        ax[1].text(min(1.02, wr + .015), idx, f"{wr:.1%} ({g}场)", va="center", fontsize=8, color="#d8dee9")

    # 3. Engagement Distance + Kill Rate + Skill Share Profile
    style_rows = []
    for c in champs:
        d = agg[c]
        g = d["games"]
        avg_dist = d["distance"] / g if g else 0.0
        kill_rate = d["kills"] / d["kill_games"] if d["kill_games"] else None
        skill_share = d["skill_steps"] / d["steps"] if d["steps"] else 0.0
        style_rows.append((c, avg_dist, kill_rate, skill_share))
    style_rows.sort(key=lambda item: item[1])
    max_dist = max((item[1] for item in style_rows), default=600.0)
    ax[2].barh(y, [d for _, d, _, _ in style_rows], color="#56b6c2", height=.68)
    ax[2].set_xlim(0, max(700.0, max_dist * 1.42))
    ax[2].set_yticks(y, [CHAMPION_ZH.get(c, c) for c, _, _, _ in style_rows], fontsize=9)
    ax[2].set_xlabel("平均交战间距（码）")
    ax[2].set_title("各英雄交战距离、击杀率与技能占比", loc="left")
    ax[2].grid(axis="x", alpha=.66)
    for idx, (_, dist, kr, sk) in enumerate(style_rows):
        kill_label = f"{kr:.0%}" if kr is not None else "无数据"
        ax[2].text(dist + 12, idx, f"{dist:.0f}码 · 击杀{kill_label} · 攻技{sk:.0%}",
                   va="center", fontsize=8, color="#d8dee9")

    # 4. Latest Per-Champion Policy Entropy & Value BCE
    ents = [latest.get(c, {}).get("entropy_cmd") or 0.0 for c in champs]
    bces = [latest.get(c, {}).get("value_bce") or 0.0 for c in champs]
    x = np.arange(n)
    w = .38
    ax[3].bar(x - w/2, ents, width=w, color="#61afef", label="命令策略熵")
    ax[3].set_xticks(x, zh_labels, rotation=38, ha="right", fontsize=8.5)
    ax[3].set_ylabel("命令策略熵")
    ax[3].set_title("各英雄最新策略熵与价值误差", loc="left")
    ax[3].grid(axis="y", alpha=.66)
    ax_bce = ax[3].twinx()
    ax_bce.bar(x + w/2, bces, width=w, color="#e5c07b", label="价值 BCE")
    ax_bce.set_ylabel("价值 BCE")
    h1, l1 = ax[3].get_legend_handles_labels()
    h2, l2 = ax_bce.get_legend_handles_labels()
    ax[3].legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)

    save(fig, folder, "roster.png")


def render(run):
    style()
    train = rows(run/"logs"/"metrics.jsonl")
    evals = rows(run/"logs"/"evaluation.jsonl")
    folder = run/"plots"
    fig, ax = figure(3, 4, "训练诊断")
    columns = (
        ("损失", (("loss", "总损失"), ("policy_loss", "策略"), ("value_bce", "价值 BCE"), ("aux_hp", "血量辅助"), ("aux_belief", "信念辅助"), ("priv_value_bce", "特权价值 BCE"))),
        ("锚定 KL", (("anchor_kl", "实际 KL"),)),
        ("磁铁 KL", (("magnet_cmd", "指令"), ("magnet_dir", "方向"), ("magnet_dist", "距离"))),
        ("RIPO / PPO 概率比裁剪率", (("clip_move", "空闲 / 移动"), ("clip_skill", "普攻 / 技能"))),
        ("条件策略熵", (("entropy_cmd", "指令"), ("entropy_dir", "方向"), ("entropy_dist", "距离"))),
        ("吞吐量（步 / 秒）", (("sample_s", "采样环境步"), ("train_s", "训练席位步"))),
        ("学习率", (("lr", "AdamW"),)),
        ("阻尼系数", (("beta", "锚定"), ("alpha_cmd", "指令"), ("alpha_dir", "方向"), ("alpha_dist", "距离"))),
        ("梯度与优势过滤", (("grad_norm", "梯度范数"), ("filter_retained", "保留比例"))),
        ("EMAgnet", (("magnet_ema_kl", "联合 KL"),)),
        ("特权 Critic", (("priv_value_bce", "即时观测 BCE"),)),
        ("PFSP 对手池", (("pfsp_min_wr", "最低平滑胜率"),)),
    )
    for sub, (title, keys) in zip(ax, columns):
        series(sub, title, train, keys, normalized=keys[0][0] == "pfsp_min_wr")
    save(fig, folder, "dashboard.png")

    _render_evaluation(evals, folder)

    active_champs = _run_champions(run, train)
    is_multi = len(active_champs) > 1 or any(len((r.get("roster") or {}).get("champions", {})) > 1 for r in train[-3:])
    if is_multi:
        _render_tactics_roster(train, folder)
        _render_roster(train, active_champs, folder)
    else:
        _render_tactics_legacy(train, folder)
