"""One Dark plots from the persisted metric streams."""
import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .arena import CHAMPIONS, Cmd, NUM_CMDS, NUM_DIRS, NUM_DISTS
from .artifacts import atomic, rows
from .evaluation import global_elo, wilson

COLORS = ("#61afef", "#98c379", "#e5c07b", "#e06c75", "#c678dd", "#56b6c2", "#d19a66")
CHAMPION_ZH = {
    "aatrox": "亚托克斯", "darius": "德莱厄斯", "renekton": "雷克顿", "camille": "卡蜜尔",
    "ahri": "阿狸", "jayce": "杰斯", "akali": "阿卡丽", "hwei": "异画师",
    "syndra": "辛德拉", "irelia": "艾瑞莉娅", "ekko": "艾克", "talon": "泰隆", "zed": "劫",
}
COMMANDS = ((Cmd.MOVE, "MOVE"), (Cmd.ATTACK, "AA"), (Cmd.Q, "Q"), (Cmd.W, "W"),
            (Cmd.E, "E"), (Cmd.R, "R"), (Cmd.FLASH, "FLASH"))
REFERENCE = "#768398"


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


def _trend(ax, x, y, label, color, fmt):
    label = f"{label}  {y[-1]:{fmt}}"
    if len(y) >= 15:
        ax.plot(x, y, color=color, alpha=.22, lw=.9)
        span = min(101, max(5, round(len(y) * .04)))
        end = np.arange(1, len(y) + 1)
        start = np.maximum(end - span, 0)
        origin = y[0]
        cumulative = np.concatenate(([0.], np.cumsum(np.asarray(y) - origin)))
        y = origin + (cumulative[end] - cumulative[start]) / (end - start)
    return ax.plot(x, y, color=color, label=label, lw=1.9, marker="." if len(x) < 5 else "")[0]


def _lines(ax, data, keys, fmt, *, offset=0):
    handles = []
    for i, (key, label) in enumerate(keys, start=offset):
        xy = [(r["update"], r[key]) for r in data if r.get(key) is not None and math.isfinite(r[key])]
        if xy:
            x, y = zip(*xy)
            handles.append(_trend(ax, x, y, label, COLORS[i % len(COLORS)], fmt))
    return handles


def _legend(ax, handles):
    if handles:
        ax.legend(handles=handles, loc="best", fontsize=8, ncols=2 if len(handles) > 4 else 1)


def _update_axis(ax):
    ax.set_xlabel("更新轮次")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=.66)


def series(ax, title, data, keys, *, normalized=False, fmt=None, right=(), right_normalized=False):
    ax.set_title(title, loc="left")
    handles = _lines(ax, data, keys, fmt or (".1%" if normalized else ".3g"))
    if normalized:
        ax.set_ylim(-.03, 1.03)
    _update_axis(ax)
    ax.ticklabel_format(axis="y", useOffset=False)
    second = None
    if right:
        second = ax.twinx()
        ax.set_zorder(second.get_zorder() + 1)
        ax.patch.set_visible(False)
        second.patch.set_visible(True)
        handles += _lines(second, data, right, ".1%" if right_normalized else ".3g", offset=len(keys))
        if right_normalized:
            second.set_ylim(-.03, 1.03)
        second.tick_params(axis="y", colors=COLORS[len(keys)])
        second.ticklabel_format(axis="y", useOffset=False)
    _legend(ax, handles)
    if not handles:
        ax.text(.5, .5, "暂无数据", ha="center", va="center", color=REFERENCE, transform=ax.transAxes)
    return second


def figure(rows_n, cols_n, title, status, *, cell_w=4.65, cell_h=3.1):
    height = rows_n * cell_h
    fig = plt.figure(figsize=(cols_n * cell_w, height + .72), layout="constrained")
    header, body = fig.subfigures(2, 1, height_ratios=(.72, height))
    header.text(.5, .69, title, ha="center", va="center", fontsize=19, color="#c8ccd4", fontweight="bold")
    header.text(.5, .20, status, ha="center", va="center", fontsize=10)
    ax = body.subplots(rows_n, cols_n, squeeze=False)
    return fig, ax.ravel()


def save(fig, folder, name):
    try:
        atomic(folder/name, lambda f: fig.savefig(f, format="png", dpi=150))
    finally:
        plt.close(fig)


def _run_meta(run):
    try:
        return json.loads((run/"run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _run_champions(meta, train):
    if meta.get("champions"):
        return meta["champions"]
    for row in reversed(train):
        champs = (row.get("roster") or {}).get("champions")
        if champs:
            return [name for name in CHAMPIONS if name in champs]
    return ["aatrox"]


def _run_status(config, train, evals):
    latest = train[-1] if train else {}
    update = latest.get("update", evals[-1]["update"] if evals else 0)
    parts = [f"第 {update:,} 轮"]
    if latest.get("elapsed") is not None:
        parts.append(f"已运行 {latest['elapsed'] / 3600:.1f}h")
    if mode := config.get("magnet_mode"):
        detail = []
        if mode.startswith("emagnet_") and "magnet_ema" in config:
            detail.append(f"ema={config['magnet_ema']:g}")
        if mode.startswith("window_"):
            if "magnet_window" in config:
                detail.append(f"w={config['magnet_window']}")
            if "magnet_interval" in config:
                detail.append(f"every={config['magnet_interval']}")
        if mode == "mix_rev" and "magnet_spans" in config:
            detail.append(f"spans={config['magnet_spans']}")
        if mode != "uniform" and "magnet_warmup" in config:
            detail.append(f"warmup={config['magnet_warmup']}")
        recipe = " / ".join(filter(None, (config.get("algo"), mode)))
        parts.append(f"{recipe} ({', '.join(detail)})" if detail else recipe)
    elif config.get("algo"):
        parts.append(config["algo"])
    if latest.get("lr") is not None:
        parts.append(f"lr={latest['lr']:.2e}")
    return " · ".join(parts)


def _command_shares(train):
    data = []
    for r in train:
        counts = (r.get("roster") or {}).get("cmd_counts") or []
        total = sum(counts)
        if total and len(counts) > Cmd.FLASH:
            data.append({"update": r["update"], **{label: counts[cmd] / total for cmd, label in COMMANDS}})
    return data


def _placeholder(ax, title, message):
    ax.set_title(title, loc="left")
    ax.text(.5, .5, message, ha="center", va="center", color="#768398", transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])


def _historical_scores(ax, evals, champion):
    data = []
    scores = {}
    for r in evals:
        scores = {int(key): sum(values) / len(values) for key, values in (r.get("historical") or {}).items() if values}
        mean, worst = r.get("hist_mean_score"), r.get("hist_min_score")
        if scores:
            mean = sum(scores.values()) / len(scores) if mean is None else mean
            worst = min(scores.values()) if worst is None else worst
        if mean is None:
            mean = ((r.get("by_champion") or {}).get(champion) or {}).get("hist_score", r.get("hist_score"))
        data.append({"update": r["update"], "hist_score": mean, "hist_min_score": worst})
    series(ax, "EMA 对历史快照的得分率", data,
           (("hist_score", "平均历史得分"), ("hist_min_score", "最差历史得分")), normalized=True)
    ax.axhline(.5, ls="--", c=REFERENCE, lw=1)
    if scores:
        opponent = min(scores, key=lambda key: (scores[key], key))
        ax.text(.98, .03, f"最难快照 · 第 {opponent:,} 轮 · 得分 {scores[opponent]:.1%}",
                ha="right", va="bottom", transform=ax.transAxes, fontsize=9,
                bbox=dict(facecolor="#21252b", edgecolor="none", alpha=.9))


def _render_evaluation(evals, folder, status, single_champ):
    multi = single_champ is None
    fig, ax = figure(3 if multi else 2, 2, "固定种子评测与种群博弈", status, cell_w=6.2, cell_h=4.1)
    ax[0].set_title("EMA 对脚本的胜率及 95% Wilson 区间", loc="left")
    bot_names = dict.fromkeys(name for r in evals for name in (r.get("bots") or {}))
    handles = []
    for i, name in enumerate(bot_names):
        samples = [(r["update"], bot["wins"] / bot["games"], bot["games"]) for r in evals
                   if (bot := (r.get("bots") or {}).get(name)) and bot.get("games", 0) > 0 and "wins" in bot]
        if samples:
            x, wins, games = zip(*samples)
            color = COLORS[i % len(COLORS)]
            handles.append(_trend(ax[0], x, wins, name, color, ".1%"))
            ci = np.asarray([wilson(v, g) for v, g in zip(wins, games)])
            ax[0].fill_between(x, ci[:, 0], ci[:, 1], color=color, alpha=.12)
    _legend(ax[0], handles)
    ax[0].axhline(.5, ls="--", c=REFERENCE, lw=1)
    ax[0].set_ylim(-.03, 1.03)
    _update_axis(ax[0])

    if any(scores and int(key) != r["update"] for r in evals for key, scores in (r.get("historical") or {}).items()):
        ratings = [{"update": key, "global_elo": rating} for key, rating in global_elo(evals).items()]
        series(ax[1], "全局 BT Elo", ratings, (("global_elo", "全局 BT Elo"),), fmt=".0f")
    else:
        series(ax[1], "历史快照 Elo", evals, (("elo", "固定历史对手"),), fmt=".0f")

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

    _historical_scores(ax[3], evals, single_champ)
    if multi:
        champion_ax = ax[4]
        ax[5].remove()
        champion_ax.set_subplotspec(champion_ax.get_gridspec()[-1, :])
        latest_by_champ = next((r["by_champion"] for r in reversed(evals) if r.get("by_champion")), {})
        entries = sorted(((name, v["bot_score"], v.get("bot_games", 0)) for name, v in latest_by_champ.items()
                          if v.get("bot_score") is not None and math.isfinite(v["bot_score"])), key=lambda item: item[1])
        title = "各英雄对脚本评测得分率（最新节点）"
        if entries:
            labels = [CHAMPION_ZH.get(name, name) for name, _, _ in entries]
            vals = [score for _, score, _ in entries]
            games = [g for _, _, g in entries]
            y = np.arange(len(entries))
            bar_colors = ["#98c379" if v >= .55 else "#61afef" if v >= .45 else "#e06c75" for v in vals]
            champion_ax.barh(y, vals, color=bar_colors, height=.68)
            champion_ax.axvline(.5, ls="--", c="#768398", lw=1)
            champion_ax.set_xlim(0, 1.16)
            champion_ax.set_yticks(y, labels)
            champion_ax.set_xlabel("对脚本评测得分")
            champion_ax.set_title(title, loc="left")
            champion_ax.grid(axis="x", alpha=.66)
            for idx, (v, g) in enumerate(zip(vals, games)):
                champion_ax.text(min(1.02, v + .015), idx, f"{v:.0%} ({g})", va="center", fontsize=8, color="#d8dee9")
        else:
            _placeholder(champion_ax, title, "暂无分英雄评测样本")
    save(fig, folder, "evaluation.png")


def _tactic_rows(train):
    return [r["tactics"] | {"update": r["update"]} for r in train if (r.get("tactics") or {}).get("games")]


def _seat_activity(data, keys):
    return [{"update": r["update"], **{key: r[key] / 2 for key, _ in keys if r.get(key) is not None}}
            for r in data]


def _render_tactics_single(train, folder, status):
    fig, ax = figure(3, 4, "战术演化", status)
    data = _tactic_rows(train)
    series(ax[0], "终局原因", data, (("kill_rate", "击杀"), ("timeout_rate", "超时")), normalized=True)
    series(ax[1], "平均局时（秒）", data, (("duration", "局时"),))
    series(ax[2], "平均交战间距（码）", data, (("distance", "整局"), ("tail_distance", "末段 15 秒")))
    series(ax[3], "Q 命中率", data, tuple((f"q{i}_hit", f"Q{i}") for i in (1, 2, 3)), normalized=True)
    series(ax[4], "Q 甜点率", data, tuple((f"q{i}_sweet", f"Q{i}") for i in (1, 2, 3)), normalized=True)
    series(ax[5], "Q 联动次数（每局）", data, (("qe", "Q-E"), ("qflash", "Q-闪现")))
    activity = (("aa_hit", "普攻命中"), ("passive_hit", "被动触发"), ("q_cast", "Q 施放"))
    series(ax[6], "场均攻击与 Q 施放（每席）", _seat_activity(data, activity), activity)
    series(ax[7], "E 用途分布", data, (("e_early_share", "Q 早期"), ("e_late_share", "Q 后期"),
                                      ("e_defense_share", "防守"), ("e_other_share", "其他")), normalized=True)
    series(ax[8], "E / 闪现距离（五档归一化）", train,
           (("e_dist_mean", "E"), ("flash_dist_mean", "闪现")), normalized=True)
    ax[8].set_yticks(np.linspace(0., 1., NUM_DISTS))
    series(ax[9], "W 命中与拉回率", data, (("w_hit", "命中 / 施放"), ("w_pull", "拉回 / 命中")), normalized=True)
    series(ax[10], "R 时机与血量占比", data, (("r_time", "开启时刻（秒）"),),
           right=(("r_hp", "血量占比"),), right_normalized=True)
    series(ax[11], "闪现用途分布", data, (("flash_offense_share", "进攻"), ("flash_defense_share", "防守")),
           normalized=True)
    save(fig, folder, "tactics.png")


def _render_tactics_roster(train, folder, status):
    fig, ax = figure(3, 3, "全局战术与多英雄策略演化", status)
    tactic_rows = _tactic_rows(train)
    enriched = []
    for r in train:
        roster = r.get("roster") or {}
        champs = roster.get("champions") or {}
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
        enriched.append(row)

    series(ax[0], "终局原因", tactic_rows, (("kill_rate", "击杀"), ("timeout_rate", "超时")), normalized=True)
    series(ax[1], "平均局时（秒）", tactic_rows, (("duration", "局时"),))
    series(ax[2], "平均交战间距（码）", tactic_rows, (("distance", "整局"), ("tail_distance", "末段 15 秒")))
    series(ax[3], "全局动作指令占比", _command_shares(train),
           tuple((label, label) for _, label in COMMANDS), normalized=True)
    activity = (("aa_hit", "普攻命中"), ("passive_hit", "被动触发"), ("q_cast", "Q 施放"),
                ("w_cast", "W 施放"), ("r_cast", "R 施放"))
    series(ax[4], "场均攻击与技能释放（每席每局）", _seat_activity(tactic_rows, activity), activity)
    series(ax[5], "跨英雄胜率分化（极差与标准差）", enriched,
           (("wr_max", "最高单英雄胜率"), ("wr_min", "最低单英雄胜率"), ("wr_std", "胜率标准差")), normalized=True)
    series(ax[6], "各英雄命令策略熵区间", enriched,
           (("entropy_mean", "全局均值"), ("ent_max", "最高英雄"), ("ent_min", "最低英雄")))
    series(ax[7], "各英雄价值预测 BCE 区间", enriched,
           (("bce_mean", "全局均值"), ("bce_max", "最高英雄"), ("bce_min", "最低英雄")))
    series(ax[8], "R 时机与血量占比", tactic_rows, (("r_time", "开启时刻（秒）"),),
           right=(("r_hp", "血量占比"),), right_normalized=True)
    save(fig, folder, "tactics.png")


def _render_roster(train, active_champs, folder, status):
    roster_rows = [r for r in train if (r.get("roster") or {}).get("champions")]
    if not roster_rows:
        fig, ax = figure(1, 1, "多英雄对战生态与英雄监控", status, cell_w=8, cell_h=4)
        _placeholder(ax[0], "英雄阵容", "暂无阵容统计")
        save(fig, folder, "roster.png")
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

    fig, ax = figure(2, 2, f"多英雄 {n}×{n} 对战生态与英雄监控（近 {len(window)} 轮）", status,
                     cell_w=8, cell_h=6)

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
    ax[0].get_figure().colorbar(img, ax=ax[0], fraction=.046, pad=.03, label="胜率")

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
    ax_bce.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)

    save(fig, folder, "roster.png")


def _render_dashboard(train, folder, config, status):
    fig, ax = figure(3, 4, "训练诊断", status)
    series(ax[0], "总损失与策略损失", train, (("loss", "总损失"),), right=(("policy_loss", "策略损失"),))
    series(ax[1], "价值估计（BCE）", train, (("value_bce", "Actor"), ("priv_value_bce", "特权 Critic")))
    series(ax[2], "辅助表征监督", train, (("aux_belief", "延迟信念"),), right=(("aux_hp", "血差预测"),))
    high = config.get("kl_target_high", 0)
    title = "锚定 KL 与目标区间" if high > 0 else "锚定 KL"
    series(ax[3], title, train, (("anchor_kl", "实际 KL"),))
    if high > 0:
        ax[3].axhspan(config.get("kl_target_low", 0), high, color=COLORS[1], alpha=.16, zorder=0)
    series(ax[4], "磁铁 KL（联合与分头）", train,
           (("magnet_ema_kl", "联合"), ("magnet_cmd", "指令"), ("magnet_dir", "方向"), ("magnet_dist", "距离")))
    if config.get("magnet_mode") != "uniform" and (warmup := config.get("magnet_warmup")) is not None:
        ax[4].axvline(warmup, ls="--", c=REFERENCE, lw=1)
        ax[4].annotate(f"启动 {warmup}", (warmup, .04), xycoords=ax[4].get_xaxis_transform(),
                       xytext=(4, 0), textcoords="offset points", fontsize=8)
    entropy_data = [r | {"cond_entropy_dir": None}
                    if "cond_entropy_move_dir" in r or "cond_entropy_skill_dir" in r else r for r in train]
    series(ax[5], "条件策略熵（虚线为均匀上限）", entropy_data,
           (("entropy_cmd", f"指令 ln {NUM_CMDS}"), ("cond_entropy_move_dir", f"移动方向 ln {NUM_DIRS}"),
            ("cond_entropy_skill_dir", f"技能方向 ln {NUM_DIRS}"), ("cond_entropy_dist", f"距离 ln {NUM_DISTS}"),
            ("cond_entropy_dir", f"方向 ln {NUM_DIRS}")))
    for color, size in ((COLORS[0], NUM_CMDS), (REFERENCE, NUM_DIRS), (COLORS[3], NUM_DISTS)):
        ax[5].axhline(math.log(size), ls="--", c=color, alpha=.55, lw=1)
    series(ax[6], "RIPO / PPO 裁剪率", train, (("clip_move", "空闲 / 移动"), ("clip_skill", "普攻 / 技能")),
           fmt=".1%")
    ax[6].yaxis.set_major_formatter(PercentFormatter(xmax=1.))
    series(ax[7], "动作指令占比", _command_shares(train), tuple((label, label) for _, label in COMMANDS),
           normalized=True)
    series(ax[8], "自适应学习率", train, (("lr", "实际学习率"),), fmt=".2e", right=(("lr_scale", "下一轮倍率"),))
    ax[8].ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    series(ax[9], "梯度范数", train, (("grad_norm", "裁剪前"),))
    if (clip := config.get("grad_clip")) is not None:
        ax[9].axhline(clip, ls="--", c=REFERENCE, lw=1)
        ax[9].annotate(f"裁剪阈值 {clip:g}", (.03, clip), xycoords=ax[9].get_yaxis_transform(),
                       xytext=(0, 3), textcoords="offset points", fontsize=8)
    series(ax[10], "PFSP 对手池平滑胜率", train, (("pfsp_min_wr", "最低"), ("pfsp_mean_wr", "平均")),
           normalized=True)
    ax[10].axhline(.5, ls="--", c=REFERENCE, lw=1)
    system = [{"update": r["update"], "sample_s": r.get("sample_s"), "train_s": r.get("train_s"),
               "vram_gib": peak / 1024 if (peak := r.get("cuda_peak_allocated_mib")) is not None else None}
              for r in train]
    second = series(ax[11], "系统吞吐与峰值显存", system, (("sample_s", "采样步 / 秒"), ("train_s", "训练步 / 秒")),
                    right=(("vram_gib", "显存 GiB"),))
    second.set_ylabel("GiB")
    save(fig, folder, "dashboard.png")


def render(run):
    style()
    train = rows(run/"logs"/"metrics.jsonl")
    evals = rows(run/"logs"/"evaluation.jsonl")
    folder = run/"plots"
    meta = _run_meta(run)
    config = meta.get("config") or {}
    status = _run_status(config, train, evals)
    active_champs = _run_champions(meta, train)
    is_multi = len(active_champs) > 1 or any(len((r.get("roster") or {}).get("champions", {})) > 1 for r in train[-3:])
    _render_dashboard(train, folder, config, status)
    _render_evaluation(evals, folder, status, None if is_multi else active_champs[0])
    if is_multi:
        _render_tactics_roster(train, folder, status)
        _render_roster(train, active_champs, folder, status)
    else:
        _render_tactics_single(train, folder, status)
