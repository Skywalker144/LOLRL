"""Training entry point, periodic diagnostics and resumable run lifecycle."""
import argparse
from copy import deepcopy
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch

from .arena import SPEC, load_champion, load_spec, parse_champions, spec_champions
from .artifacts import align, append, rows, save, write_json
from .evaluation import evaluate, global_elo, replay, select_eval_opponents, tactics
from .learning import MAGNET_MODES, Recipe
from .monitoring import render
from .population import empirical
from .trainer import CHECKPOINT_VERSION, Trainer


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path(f"runs/mirror-v{CHECKPOINT_VERSION}"))
    p.add_argument("--updates", type=int, default=1500)
    p.add_argument("--hours", type=float)
    p.add_argument("--device", default="cuda")
    arena = p.add_mutually_exclusive_group()
    arena.add_argument("--spec", type=Path)
    arena.add_argument("--champions", help="One champion, a comma-separated matchup or pool, or 'all' (default: aatrox)")
    p.add_argument("--envs", type=int)
    p.add_argument("--algo", choices=("ppo", "ripo", "ripo_factored"))
    p.add_argument("--magnet-mode", choices=MAGNET_MODES)
    p.add_argument("--privileged-critic", action=argparse.BooleanOptionalAction)
    p.add_argument("--pfsp", action=argparse.BooleanOptionalAction)
    p.add_argument("--seed", type=int)
    p.add_argument("--radius", type=float)
    p.add_argument("--limit", type=float)
    p.add_argument("--delay-ms", type=float)
    p.add_argument("--decision-ticks", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--auto-resume", action=argparse.BooleanOptionalAction, default=False,
                   help="continue training.pt with its saved recipe, arena, seed and evaluation settings")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--eval-pairs", type=int, default=24)
    p.add_argument("--eval-seed", type=int, default=20261126)
    p.add_argument("--eval-temperature", type=float, default=.7)
    p.add_argument("--eval-every", type=int, default=Recipe.snapshot_every)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--plot-every", type=int, default=25)
    p.add_argument("--replay-every", type=int, default=75)
    return p


def config(args, payload):
    cfg = Recipe(**payload["config"]) if payload else Recipe()
    if payload is not None and args.auto_resume and not args.resume:
        return cfg.validate(), deepcopy(payload["spec"]), payload["seed"]
    for name in ("envs", "algo", "magnet_mode", "privileged_critic", "pfsp"):
        value = getattr(args, name)
        if value is not None:
            setattr(cfg, name, value)
    for item in args.set:
        key, sep, value = item.partition("=")
        if not sep or key not in asdict(cfg):
            raise ValueError(f"Unknown recipe override '{item}'")
        default = getattr(cfg,key)
        parsed = type(default)(value) if not isinstance(default,bool) else {"true": True, "false": False}[value.lower()]
        setattr(cfg,key,parsed)
    if args.compile:
        cfg.compile = True
    if args.champions is not None:
        names = parse_champions(args.champions)
        specs = [load_spec(SPEC) if name == "aatrox" else load_champion(name) for name in names]
        spec = specs[0] if len(specs) == 1 else specs
    elif args.spec or not payload:
        spec = load_spec(args.spec or SPEC)
    else:
        spec = deepcopy(payload["spec"])
    for item in (spec,) if isinstance(spec, dict) else spec:
        for arg, key in ((args.radius, "radius"), (args.limit, "limit"), (args.decision_ticks, "decision_ticks")):
            if arg is not None:
                item["arena"][key] = arg
        if args.delay_ms is not None:
            ticks = args.delay_ms * item["arena"]["hz"] / 1000
            if abs(ticks - round(ticks)) > 1e-8:
                raise ValueError("Reaction delay must be a whole number of physics ticks")
            item["arena"]["delay_ticks"] = round(ticks)
    seed = args.seed if args.seed is not None else payload["seed"] if payload else 42
    return cfg.validate(), spec, seed


def run(args):
    if args.updates < 0:
        raise ValueError("Updates must be nonnegative; use 0 for indefinite training")
    if min(args.eval_every,args.save_every,args.plot_every,args.replay_every) < 1:
        raise ValueError("Logging intervals must be positive")
    if args.hours is not None and args.hours <= 0:
        raise ValueError("Training hours must be positive")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    root = args.out.resolve()
    root.mkdir(parents=True,exist_ok=True)
    training = root/"training.pt"
    stop = False

    def finish_soon(signum, _frame):
        nonlocal stop
        if not stop:
            label = "Ctrl+C" if signum == signal.SIGINT else "SIGTERM"
            print(f"收到 {label}，将在本轮更新结束后安全保存 training.pt、最新快照与图表后退出...", flush=True)
        stop = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig,finish_soon)

    auto_resumed = args.auto_resume and not args.resume and training.is_file()
    if training.exists() and not (args.resume or auto_resumed):
        raise ValueError(f"Run already exists at {root}. Use --resume or --auto-resume, or choose a new directory.")
    data = torch.load(training,map_location="cpu",weights_only=True,mmap=True) if args.resume or auto_resumed else None
    if data is not None and (data.get("version") != CHECKPOINT_VERSION or data.get("kind") != "mirror-training"):
        raise ValueError(f"Training requires a v{CHECKPOINT_VERSION} training checkpoint")
    cfg,spec,seed = config(args,data)
    device = args.device
    panel_config = dict(pairs=args.eval_pairs, seed=args.eval_seed, temperature=args.eval_temperature)
    if auto_resumed:
        panel_config = dict(data["panel"])
        device = data.get("device", device)
    elif data and panel_config != data["panel"]:
        raise ValueError("Evaluation pairs, seed and temperature must match the original run")
    if panel_config["pairs"] < 1:
        raise ValueError("Evaluation pairs must be positive")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device is inaccessible")
    trainer = Trainer(cfg,spec,device,seed)
    resumed = data is not None
    elapsed = data["elapsed"] if resumed else 0
    if resumed:
        trainer.restore(data)
    del data
    write_json(root/"run.json",dict(config=asdict(cfg),spec=spec,champions=spec_champions(spec),
                                   seed=seed,device=str(trainer.device),panel=panel_config))
    write_json(root/"trainer.pid",os.getpid())
    start = time.monotonic()
    metrics_file = root/"logs"/"metrics.jsonl"
    eval_file = root/"logs"/"evaluation.jsonl"
    if resumed:
        align(metrics_file,trainer.update)
        align(eval_file,trainer.update)
    evaluations = rows(eval_file)
    rating = {r["update"]:r["elo"] for r in evaluations}

    def wall():
        return elapsed + time.monotonic()-start

    def checkpoint():
        save(training,trainer.state() |
             dict(elapsed=wall(),panel=panel_config,device=str(trainer.device)))

    def export_policy():
        save(root/"snapshots"/f"policy-{trainer.update:05d}.pt",trainer.policy_payload())

    def panel():
        if trainer.update in rating:
            return
        eligible = [key for key in trainer.eligible_opponents() if key < trainer.update and key in rating]
        known = {key: trainer.pool_model(key) for key in select_eval_opponents(eligible, anchors=6, recent=2)}
        output = evaluate(trainer.ema,known,rating,spec,device=trainer.device,bf16=cfg.bf16,
                          threads=cfg.threads,**panel_config)
        output["update"] = trainer.update
        hist_scores = [sum(scores) / len(scores) for scores in output["historical"].values() if scores]
        output["hist_mean_score"] = sum(hist_scores) / len(hist_scores) if hist_scores else None
        output["hist_min_score"] = min(hist_scores) if hist_scores else None
        history = [*evaluations, output]
        output["global_elo"] = global_elo(history).get(trainer.update, 1000.)
        output["population"] = empirical(history, max_size=8)
        evaluations.append(output)
        rating[trainer.update] = output["elo"]
        append(eval_file,output)
        print(json.dumps(dict(update=trainer.update,evaluation={k: round(v["score"],4)
                         for k,v in output["bots"].items()},elo=round(output["elo"],1),
                              global_elo=round(output["global_elo"],1),
                              panel_seconds=round(output["panel_seconds"],2))),flush=True)

    def replays():
        multi = len(spec_champions(spec)) > 2
        replay_seed = panel_config["seed"] + (trainer.update if multi else 0)
        for label, opponent in (("selfplay",None),("script","AggressiveQE")):
            path = root/"replays"/f"{label}-{trainer.update:05d}.json"
            if not path.exists():
                r = replay(trainer.ema,spec,seed=replay_seed,device=trainer.device,opponent=opponent,
                           temperature=panel_config["temperature"],bf16=cfg.bf16)
                write_json(path,r)

    try:
        if not resumed and not stop:
            checkpoint()
            export_policy()
            if not stop:
                panel()
        print(json.dumps(dict(run=str(root),resume=resumed,auto_resume=auto_resumed,update=trainer.update,
                              device=str(trainer.device))),flush=True)
        while not stop and (args.updates == 0 or trainer.update < args.updates):
            if args.hours is not None and wall() >= args.hours * 3600:
                break
            m, combat = trainer.train_step()
            if not all(v is None or np.isfinite(v).all() for v in m.values()):
                raise FloatingPointError("Non-finite training metric")
            m["elapsed"] = wall()
            m["tactics"] = tactics(combat)
            if trainer.last_roster is not None:
                m["roster"] = trainer.last_roster
            append(metrics_file,m)
            print(json.dumps({k: round(m[k],5) for k in ("update","loss","value_bce","sample_s","train_s",
                                                        "cuda_peak_allocated_mib","cuda_reserved_mib") if k in m},
                             separators=(",",":")),flush=True)
            if stop:
                break
            update = trainer.update
            evaluation_due = update % args.eval_every == 0
            replay_due = update % args.replay_every == 0
            snapshot_due = update % cfg.snapshot_every == 0 or (cfg.archive_size and update % cfg.archive_every == 0)
            if update % args.save_every == 0 or evaluation_due or replay_due or snapshot_due:
                checkpoint()
            if snapshot_due:
                export_policy()
            if evaluation_due and not stop:
                panel()
            if replay_due and not stop:
                replays()
            if (update == 1 or evaluation_due or update % args.plot_every == 0) and not stop:
                render(root)
        checkpoint()
        export_policy()
        if not stop:
            panel()
            replays()
        render(root)
        print(json.dumps(dict(update=trainer.update,seconds=round(wall(),1),stopped=stop)),flush=True)
    finally:
        (root/"trainer.pid").unlink(missing_ok=True)


def main():
    args = parser().parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/".trainer.lock").open("w") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Training is already running at {args.out}") from None
        run(args)


if __name__ == "__main__":
    main()
