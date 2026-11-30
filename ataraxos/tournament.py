"""Fixed-seed, double-sided round robin for checkpoints and scripted policies."""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import re

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch

from .arena import (Batch, CHAMPIONS, entity_limit, load_champion, parse_champions, select_obs,
                    spec_champions, trim_entities)
from .artifacts import write_json
from .bots import BOTS, actions
from .evaluation import amp, load_model
from .monitoring import save, style, plt
from .policy import tensor_obs
from .population import solve


@dataclass
class Entrant:
    name: str
    champions: tuple[str, ...]
    model: torch.nn.Module | None = None
    bot: str | None = None
    checkpoint: str | None = None
    update: int | None = None
    algo: str | None = None
    magnet_mode: str | None = None
    bf16: bool = False

    def metadata(self):
        return dict(name=self.name, champions=list(self.champions), bot=self.bot,
                    checkpoint=self.checkpoint, update=self.update, algo=self.algo,
                    magnet_mode=self.magnet_mode)


def checkpoint_path(source, update=None):
    source = Path(source).expanduser().resolve()
    if source.is_file() and source.suffix == ".pt":
        return source
    if not source.is_dir():
        raise ValueError(f"No checkpoint at {source}")
    files = list((source/"snapshots").glob("*.pt")) or list(source.glob("*.pt"))

    def number(file):
        match = re.search(r"(?:^|-)\s*(\d+)$", file.stem)
        return int(match.group(1)) if match else -1

    if update is not None:
        files = [file for file in files if number(file) == update]
    if not files:
        raise ValueError(f"No checkpoint for requested round in {source}")
    return max(files, key=lambda file: (number(file), file.stat().st_mtime_ns, file.name))


def load_entrants(paths, bots, device, update=None):
    entrants = []
    arena = None
    used_paths = set()
    for source in paths:
        path = checkpoint_path(source, update)
        if path in used_paths:
            raise ValueError(f"Checkpoint entered twice: {path}")
        used_paths.add(path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        cfg = state["config"]
        supported = tuple(state.get("champions") or spec_champions(state["spec"]))
        if not supported or not set(supported) <= set(CHAMPIONS):
            raise ValueError(f"Invalid champion metadata in {path}")
        if arena is None:
            spec = state["spec"]
            arena = dict((spec if isinstance(spec, dict) else spec[0])["arena"])
        run = path.parent.parent if path.parent.name == "snapshots" else path.parent
        name = f"{run.name}/{path.stem}"
        if name in {entrant.name for entrant in entrants}:
            name = str(path)
        entrants.append(Entrant(name, supported, load_model(state, device), checkpoint=str(path),
                                update=state.get("update"), algo=cfg.get("algo"),
                                magnet_mode=cfg.get("magnet_mode", "uniform"), bf16=cfg.get("bf16", False)))
    entrants.extend(Entrant(f"bot/{bot}", tuple(CHAMPIONS), bot=bot) for bot in bots)
    return entrants, arena


def champion_pairings(first, second, roster, *, cross_only=False):
    possible = [(a, b) for a in roster for b in roster
                if a in first.champions and b in second.champions and (not cross_only or a != b)]
    if not possible:
        raise ValueError(f"No eligible matchup for {first.name} and {second.name} in {','.join(roster)}")
    return possible


@torch.inference_mode()
def play_leg(entrants, spec, seeds, *, device, threads, temperature, salt):
    """Play one fixed seat assignment, returning one score per opening seed."""
    args = dict(count=len(seeds), threads=threads, mirror=False)
    batch = Batch(spec, **args) if isinstance(spec, dict) else Batch(spec, swap=False, **args)
    batch.seeds(seeds.tolist())
    arena = (spec if isinstance(spec, dict) else spec[0])["arena"]
    entity_count = entity_limit(spec)
    generators = [torch.Generator(device=device).manual_seed(int(salt[key])) for key, _ in entrants]
    hidden = [e.model.initial(len(seeds), device) if e.model is not None else None for _, e in entrants]
    orders = np.zeros((len(seeds), 2, 3), dtype=np.int32)
    completed = np.zeros(len(seeds), dtype=bool)
    scores = np.empty(len(seeds), dtype=np.float32)
    turn = 0
    while not completed.all():
        obs = trim_entities(batch.observe(), entity_count)
        for seat, (_, e) in enumerate(entrants):
            if e.bot is not None:
                orders[:, seat] = actions(e.bot, select_obs(obs, (slice(None), seat)), seeds, turn, arena["radius"])
                continue
            o = tensor_obs(select_obs(obs, (None, slice(None), seat)), device)
            with amp(device, e.bf16):
                action, _, _, hidden[seat] = e.model.act(o, hidden[seat], generators[seat], temperature)
                orders[:, seat] = action[0].cpu().numpy()
        orders[completed] = 0
        done, outcomes, _ = batch.advance(orders)
        fresh = done & ~completed
        scores[fresh] = outcomes[fresh]
        completed |= done
        turn += 1
    return scores


def bradley_terry(wins, games):
    """Fit all players jointly, with a weak prior for otherwise unbeaten entries."""
    n = len(games)
    a, b = np.triu_indices(n, 1)
    counts, actual = games[a, b], wins[a, b]

    def loss(weights):
        diff = weights[a] - weights[b]
        residual = counts * expit(diff) - actual
        grad = weights.copy()
        np.add.at(grad, a, residual)
        np.add.at(grad, b, -residual)
        return np.dot(counts, np.logaddexp(0., diff)) - np.dot(actual, diff) + .5*np.dot(weights, weights), grad

    fit = minimize(loss, np.zeros(n), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(f"Bradley–Terry fit failed: {fit.message}")
    return 1000 + 400/math.log(10)*fit.x


def round_robin(entrants, roster, specs, *, pairs, seed, device, threads, temperature, cross_only=False):
    if len(entrants) < 2 or pairs < 1:
        raise ValueError("Enter at least two players and one seed pair")
    device = torch.device(device)
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 2**32, size=pairs, dtype=np.uint64)
    salt = rng.integers(0, 2**63, size=len(entrants), dtype=np.uint64)
    games = np.zeros((len(entrants), len(entrants)), dtype=int)
    wins = np.zeros_like(games)
    draws = np.zeros_like(games)
    rows = []
    for i, first in enumerate(entrants):
        for j in range(i+1, len(entrants)):
            second = entrants[j]
            for a, b in champion_pairings(first, second, roster, cross_only=cross_only):
                left, right = specs[a], specs[b]
                forward = play_leg(((i, first), (j, second)), left if a == b else (left, right), seeds,
                                   device=device, threads=threads, temperature=temperature, salt=salt)
                backward = play_leg(((j, second), (i, first)), left if a == b else (right, left), seeds,
                                    device=device, threads=threads, temperature=temperature, salt=salt)
                outcomes = np.concatenate((forward, 1-backward))
                w, d, l = (int((outcomes == score).sum()) for score in (1, .5, 0))
                games[i, j] += len(outcomes)
                games[j, i] += len(outcomes)
                wins[i, j] += w
                wins[j, i] += l
                draws[i, j] += d
                draws[j, i] += d
                rows.append(dict(players=[i, j], champions=[a, b], games=len(outcomes), wins=w,
                                 draws=d, losses=l, score=float(outcomes.mean()),
                                 seat0=forward.tolist(), seat1=(1-backward).tolist()))
    points = wins + .5*draws
    rates = np.divide(points, games, out=np.full(points.shape, .5), where=games > 0)
    win_rates = np.divide(wins, games, out=np.zeros(points.shape), where=games > 0)
    payoff = rates - .5
    nash, gap = solve(payoff)
    ratings = bradley_terry(points, games)
    ranking = []
    for i in np.argsort(-ratings, kind="stable"):
        rivals = np.flatnonzero(games[i])
        worst = int(rivals[np.argmin(rates[i, rivals])])
        ranking.append(dict(name=entrants[i].name, algo=entrants[i].algo, magnet_mode=entrants[i].magnet_mode,
                            elo=float(ratings[i]),
                            score=float(points[i].sum()/games[i].sum()), nash_support=float(nash[i]),
                            worst_opponent=entrants[worst].name, worst_matchup=float(rates[i, worst]),
                            worst_win_rate=float(win_rates[i, rivals].min()),
                            max_exploitability=float(max(0., payoff[:, i].max()))))
    return dict(seed=seed, opening_seeds=seeds.tolist(), pairs=pairs, champions=list(roster),
                temperature=temperature, players=[e.metadata() for e in entrants], matches=rows, ranking=ranking,
                games=games.tolist(), wins=wins.tolist(), draws=draws.tolist(), win_rates=win_rates.tolist(),
                scores=rates.tolist(), payoff=payoff.tolist(),
                nash_support=nash.tolist(), max_exploitability=float(max(0., gap)))


def heatmap(report, folder):
    from matplotlib.colors import LinearSegmentedColormap

    style()
    names = [e["name"] for e in report["players"]]
    values = np.ma.masked_where(np.asarray(report["games"]) == 0, report["win_rates"])
    fig, ax = plt.subplots(figsize=(max(6, len(names)*.85+2), max(5, len(names)*.62+2)), layout="constrained")
    palette = LinearSegmentedColormap.from_list("one-dark", ["#e06c75", "#282c34", "#98c379"])
    img = ax.imshow(values, vmin=0, vmax=1, cmap=palette)
    for i, j in np.ndindex(values.shape):
        if values.mask[i, j]:
            continue
        ax.text(j, i, f"{values[i,j]:.0%}", color="#f3f3f3" if .30 < values[i,j] < .7 else "#1e2127",
                ha="center", va="center")
    ax.set_xticks(range(len(names)), names, rotation=36, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_title("Round-robin win rate by row player")
    fig.colorbar(img, ax=ax, label="Wins / games")
    save(fig, folder, "heatmap.png")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoints", nargs="*", type=Path)
    p.add_argument("--bots", default="", help="comma-separated bot names, or all")
    p.add_argument("--champions", help="one ID, two comma-separated IDs, or all")
    p.add_argument("--round", type=int, dest="update", help="choose this update from checkpoint directories")
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261126)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--temperature", type=float, default=.7)
    p.add_argument("--limit", type=float, help="use a common time limit in seconds")
    p.add_argument("--out", type=Path, default=Path("runs/tournament"))
    argv = p.parse_args()
    bots = BOTS if argv.bots == "all" else tuple(dict.fromkeys(name.strip() for name in argv.bots.split(",") if name.strip()))
    if not set(bots) <= set(BOTS):
        p.error(f"Unknown bot; choose from {', '.join(BOTS)}")
    if argv.pairs < 1 or not 1 <= argv.threads <= 256 or not math.isfinite(argv.temperature) or argv.temperature < 0:
        p.error("Invalid pair count, thread count, or temperature")
    torch.set_num_threads(1)
    device = torch.device(argv.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA device is inaccessible")
    try:
        entrants, common = load_entrants(argv.checkpoints, bots, device, argv.update)
        if argv.champions is not None:
            roster = tuple(dict.fromkeys(parse_champions(argv.champions)))
        else:
            used = {key for e in entrants if e.model is not None for key in e.champions}
            roster = tuple(key for key in CHAMPIONS if key in used) or ("aatrox",)
        common = common or {}
        if argv.limit is not None:
            common["limit"] = argv.limit
        specs = {key: load_champion(key, **common) for key in roster}
        report = round_robin(entrants, roster, specs, pairs=argv.pairs, seed=argv.seed, device=device,
                             threads=argv.threads, temperature=argv.temperature,
                             cross_only=argv.champions is not None and len(roster) == 2)
    except (ValueError, OSError, KeyError) as err:
        p.error(str(err))
    report["arena"] = next(iter(specs.values()))["arena"]
    write_json(argv.out/"tournament.json", report)
    heatmap(report, argv.out)
    print(f"{'Player':<36} {'Recipe':<27} {'Elo':>7} {'Score':>7} {'Nash':>7} {'MinWin':>7} {'Exploit':>8}")
    for row in report["ranking"]:
        recipe = f"{row['algo']}/{row['magnet_mode']}" if row['algo'] else "script"
        print(f"{row['name']:<36} {recipe:<27} {row['elo']:7.1f} {row['score']:7.1%} {row['nash_support']:7.1%} "
              f"{row['worst_win_rate']:7.1%} {row['max_exploitability']:8.1%}")
    print(f"Nash mixture exploitability {report['max_exploitability']:.2%}")


if __name__ == "__main__":
    main()
