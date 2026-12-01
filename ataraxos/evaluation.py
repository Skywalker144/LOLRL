"""Paired fixed-seed evaluation, tactical aggregates and physics-frame replays."""
import math
import time
from contextlib import nullcontext

import numpy as np
import torch

from .arena import (Batch, CHAMPIONS, Duel, FIELDS, METRICS, NUM_CMDS, entity_limit,
                    select_obs, spec_champions, trim_entities)
from .bots import BOTS, actions
from .policy import Policy, chosen, command_row, logs, reset_hidden, tensor_obs
from .population import bradley_terry
from .trainer import CHECKPOINT_VERSION

INDEX = {name: i for i, name in enumerate(METRICS)}
NOOP = (0, 0, 0)


def tactics(data):
    if not len(data):
        return {"games": 0}
    total = dict(zip(METRICS, data.sum(0).tolist()))
    games = len(data)

    def ratio(a, b):
        return total[a] / total[b] if total[b] else None

    result = {"games": games, "kill_rate": total["kill"]/games,
              "timeout_rate": 1-total["kill"]/games, "duration": total["duration"]/games,
              "distance": total["distance"]/games, "tail_distance": total["tail_distance"]/games}
    for stage in ("q1", "q2", "q3"):
        result[f"{stage}_hit"] = ratio(f"{stage}_hit", f"{stage}_cast")
        result[f"{stage}_sweet"] = ratio(f"{stage}_sweet", f"{stage}_cast")
    result["w_hit"] = ratio("w_hit", "w_cast")
    result["w_pull"] = ratio("w_pull", "w_hit")
    result["q_cast"] = sum(total[f"q{i}_cast"] for i in (1, 2, 3))/games
    result["w_cast"] = total["w_cast"]/games
    result["r_time"] = ratio("r_time", "r_cast")
    result["r_hp"] = ratio("r_hp", "r_cast")
    for name in ("qe", "qflash", "e_early", "e_late", "e_defense", "e_other", "r_cast", "flash_offense",
                 "flash_defense", "aa_hit", "passive_hit"):
        result[name] = total[name]/games
    e_total = sum(total[name] for name in ("e_early","e_late","e_defense","e_other"))
    f_total = total["flash_offense"] + total["flash_defense"]
    for name in ("e_early","e_late","e_defense","e_other"):
        result[name+"_share"] = total[name]/e_total if e_total else None
    for name in ("flash_offense","flash_defense"):
        result[name+"_share"] = total[name]/f_total if f_total else None
    return result


def wilson(p, n, z=1.95996398454):
    m = 1 + z*z/n
    center = (p + z*z/(2*n)) / m
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / m
    return max(0., center-half), min(1., center+half)


def expected(diff):
    return 1 / (1 + 10 ** (-diff/400))


def elo(scores, ratings, initial=1000.):
    """Estimate candidate Elo from fixed opponents with a weak 50% prior."""
    if not scores:
        return initial
    anchors = [initial, *(ratings.get(k, initial) for k in scores)]
    lo, hi = min(anchors)-1600, max(anchors)+1600
    actual = sum(sum(values) for values in scores.values()) + .5
    for _ in range(40):
        mid = (lo+hi)/2
        predicted = sum(len(values) * expected(mid-ratings.get(key, initial))
                        for key, values in scores.items()) + expected(mid-initial)
        if predicted < actual:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def select_eval_opponents(eligible, *, anchors=6, recent=2):
    """Sample evenly across older updates and keep the newest snapshots."""
    keys = sorted(set(eligible))
    split = max(0, len(keys) - recent)
    earlier = keys[:split]
    indices = np.linspace(0, len(earlier) - 1, min(anchors, len(earlier))).round().astype(int)
    return [earlier[i] for i in indices] + keys[split:]


def global_elo(evaluations) -> dict[int, float]:
    """Jointly fit all historical results and anchor the earliest update at 1000."""
    nodes = set()
    comparisons = []
    for row in evaluations:
        current = int(row["update"])
        nodes.add(current)
        for key, scores in (row.get("historical") or {}).items():
            opponent = int(key)
            nodes.add(opponent)
            if current != opponent and scores:
                comparisons.append((current, opponent, sum(scores), len(scores)))
    if not comparisons:
        return dict.fromkeys(sorted(nodes), 1000.)

    updates = sorted(nodes)
    index = {key: i for i, key in enumerate(updates)}
    wins = np.zeros((len(updates), len(updates)))
    games = np.zeros_like(wins)
    for current, opponent, score, count in comparisons:
        i, j = index[current], index[opponent]
        wins[i, j] += score
        wins[j, i] += count - score
        games[i, j] += count
        games[j, i] += count
    ratings = bradley_terry(wins, games)
    return dict(zip(updates, (1000. + (ratings - ratings[0])).tolist()))


def amp(device, enabled):
    return torch.autocast("cuda", dtype=torch.bfloat16) if enabled and device.type == "cuda" else nullcontext()


def load_model(data, device):
    if data.get("version") != CHECKPOINT_VERSION or data.get("kind") not in ("mirror-policy", "mirror-training"):
        raise ValueError("Unsupported model file")
    cfg = data["config"]
    model = Policy(cfg["width"], cfg["layers"], cfg["auxiliary_weight"] > 0,
                   cfg["aim_bias"], cfg["entity_dim"]).to(device)
    model.load_state_dict(data["ema"])
    return model.eval().requires_grad_(False)


def paired_openings(spec, pairs, rng, threads):
    names = spec_champions(spec)
    if len(names) <= 6 or 2*pairs < len(names):
        return rng.integers(0, 2**32, size=pairs, dtype=np.uint64)
    # Choose a fixed sample with broad hero coverage without evaluating every matchup.
    candidates = rng.integers(0, 2**32, size=max(24*len(names), pairs), dtype=np.uint64)
    probe = Batch(spec, len(candidates), threads=threads, mirror=False)
    probe.seeds(candidates.tolist())
    ids = probe.observe()["fighter_cats"][..., 0, FIELDS["fighter_cats"]["champion_id"]]
    rosters = (ids[..., None] == [CHAMPIONS.index(name) for name in names]).any(axis=1)
    unseen = np.ones(len(names), dtype=bool)
    selected = []
    for _ in range(pairs):
        gain = (rosters & unseen).sum(axis=1)
        gain[selected] = -1
        pick = int(gain.argmax())
        selected.append(pick)
        unseen &= ~rosters[pick]
    return candidates[selected]


@torch.inference_mode()
def evaluate(model, history, ratings, spec, *, pairs, seed, device, threads=4, temperature=.7, bf16=True):
    """Run all opponents together; each initial seed plays both seat assignments."""
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    seeds = paired_openings(spec, pairs, rng, threads).repeat(2)
    opponents = [*BOTS, *history]
    size = len(seeds) * len(opponents)
    pair_seats = np.tile([0, 1], size//2)
    group_seeds = np.tile(seeds, len(opponents))
    batch = Batch(spec, size, threads=threads, mirror=False)
    batch.seeds(group_seeds.tolist())
    arena = (spec if isinstance(spec, dict) else spec[0])["arena"]
    dev = torch.device(device)
    entity_count = entity_limit(spec)
    gen = torch.Generator(device=dev).manual_seed(seed)
    h = model.initial(size, dev)
    history_state = {key: net.initial(len(seeds), dev) for key, net in history.items()}
    cmd = np.zeros((size, 2, 3), dtype=np.int32)
    all_stats = np.empty((size, len(METRICS)))
    completed = np.zeros(size, dtype=bool)
    scores = np.empty(size)
    seat_rows = np.arange(size)
    rows = torch.arange(size, device=dev)
    side = torch.as_tensor(pair_seats, device=dev)
    turn = 0
    ema_champions = None
    while not completed.all():
        native = trim_entities(batch.observe(), entity_count)
        if ema_champions is None:
            ema_champions = native["fighter_cats"][seat_rows, pair_seats, 0, FIELDS["fighter_cats"]["champion_id"]]
        obs = tensor_obs(native, dev)
        with amp(dev, bf16):
            action, _, _, h = model.act(select_obs(obs, (None, rows, side)), h, gen, temperature)
            cmd[seat_rows, pair_seats] = action[0].cpu().numpy()
            for i, name in enumerate(opponents):
                idx = slice(i*len(seeds), (i+1)*len(seeds))
                if name in BOTS:
                    bot = actions(name, select_obs(native, (seat_rows[idx], 1-pair_seats[idx])),
                                  seeds, turn, arena["radius"])
                else:
                    rival_obs = select_obs(obs, (None, rows[idx], 1-side[idx]))
                    action, _, _, history_state[name] = history[name].act(
                        rival_obs, history_state[name], gen, temperature)
                    bot = action[0].cpu().numpy()
                cmd[seat_rows[idx], 1-pair_seats[idx]] = bot
        done, result, data = batch.advance(cmd)
        finished = done & ~completed
        scores[finished] = np.where(pair_seats[finished], 1-result[finished], result[finished])
        all_stats[finished] = data[finished]
        completed |= done
        if done.any():
            h = reset_hidden(h, torch.as_tensor(done, device=dev))
            for j, key in enumerate(history, start=len(BOTS)):
                d = torch.as_tensor(done[j*len(seeds):(j+1)*len(seeds)], device=dev)
                history_state[key] = reset_hidden(history_state[key], d)
        turn += 1

    panel, historical = {}, {}
    for i, name in enumerate(opponents):
        idx = slice(i*len(seeds), (i+1)*len(seeds))
        values = scores[idx]
        if name in BOTS:
            mean = float(values.mean())
            panel[name] = dict(score=mean, ci95=wilson(mean, len(values)), games=len(values),
                               wins=int((values == 1).sum()), draws=int((values == .5).sum()),
                               losses=int((values == 0).sum()), tactics=tactics(all_stats[idx]),
                               outcomes=values.tolist())
        else:
            historical[name] = values.tolist()
    bot_end = len(BOTS) * len(seeds)
    by_champion = {}
    for name in spec_champions(spec):
        cid = CHAMPIONS.index(name)
        bot_mask = (ema_champions[:bot_end] == cid) if bot_end else np.zeros(0, dtype=bool)
        hist_mask = (ema_champions[bot_end:] == cid) if size > bot_end else np.zeros(0, dtype=bool)
        by_champion[name] = {
            "bot_games": int(bot_mask.sum()),
            "bot_score": float(scores[:bot_end][bot_mask].mean()) if bot_mask.any() else None,
            "hist_games": int(hist_mask.sum()),
            "hist_score": float(scores[bot_end:][hist_mask].mean()) if hist_mask.any() else None,
        }
    return dict(bots=panel, elo=elo(historical, ratings), historical=historical, by_champion=by_champion,
                seed=seed, pairs=pairs, temperature=temperature, panel_seconds=time.perf_counter()-start)


class Pilot:
    def __init__(self, model, device, seed, temperature=.7, bf16=True):
        self.device = torch.device(device)
        self.network = model
        self.hidden = model.initial(1, self.device)
        self.temperature = temperature
        self.bf16 = bf16
        self.gen = torch.Generator(device=self.device).manual_seed(seed)

    @torch.inference_mode()
    def command(self, obs):
        o = select_obs(tensor_obs(obs, self.device), (None, None))
        with amp(self.device, self.bf16):
            action, logits, value, self.hidden = self.network.act(o, self.hidden, self.gen, self.temperature)
        cmd = action[..., 0]
        dist = logs(logits if not self.temperature else type(logits)(*(x / self.temperature for x in logits)),
                    o["legal_cmd"])
        direction = command_row(dist.direction, cmd)
        a = action[0, 0].tolist()
        return a, dict(win=float(value[0, 0].sigmoid().item()), action=a, cmd=dist.cmd[0, 0].exp().tolist(),
                       dir=direction[0, 0].exp().tolist() if chosen(o["uses_dir"], cmd).item() else None,
                       dist=dist.distance[0, 0].exp().tolist() if chosen(o["uses_dist"], cmd).item() else None)


def replay(model, spec, *, seed, device, opponent=None, temperature=.7, bf16=True):
    roster = (spec,) if isinstance(spec, dict) else spec
    if len(roster) > 2:
        rng = np.random.default_rng(seed)
        picks = rng.integers(len(roster), size=2)
        roster = [roster[i] for i in picks]
    game = Duel(roster[0] if len(roster) == 1 else roster, seed)
    first = Pilot(model, device, seed, temperature, bf16)
    second = None if opponent else Pilot(model, device, seed+1, temperature, bf16)
    frames = [game.snapshot()]
    a = roster[0]["arena"]
    turn = 0
    entity_count = entity_limit(roster)
    while not frames[-1]["done"]:
        o = trim_entities(game.observe(0), entity_count)
        x, px = first.command(o)
        o = trim_entities(game.observe(1), entity_count)
        if opponent:
            y = actions(opponent, o, [seed], turn, a["radius"])[0].tolist()
            py = {"action": y, "cmd": [int(y[0] == i) for i in range(NUM_CMDS)], "dir": None, "dist": None, "win": None}
        else:
            y, py = second.command(o)
        game.advance((x,y), ticks=1)
        for j in range(a["decision_ticks"]):
            if j:
                game.continue_tick()
            frame = game.snapshot()
            frame["policy"] = [px, py]
            frames.append(frame)
            if frame["done"]:
                break
        turn += 1
    champions = [player.get("champion", "aatrox") for player in frames[0]["players"]]
    return dict(version=1, mode="evaluation" if opponent else "selfplay", patch=roster[0].get("patch"),
                seed=seed, hz=a["hz"], participants=["EMA", opponent or "EMA"], champions=champions, frames=frames)
