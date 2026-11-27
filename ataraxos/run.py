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

from .arena import load_spec, SPEC
from .artifacts import align, append, rows, save, write_json
from .evaluation import evaluate, replay, tactics
from .learning import Recipe
from .monitoring import render
from .population import empirical
from .trainer import Trainer


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/mirror"))
    p.add_argument("--updates", type=int, default=1500)
    p.add_argument("--hours", type=float)
    p.add_argument("--device", default="cuda")
    p.add_argument("--spec", type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--radius", type=float)
    p.add_argument("--limit", type=float)
    p.add_argument("--delay-ms", type=float)
    p.add_argument("--decision-ticks", type=int)
    p.add_argument("--resume", action="store_true")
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
    for item in args.set:
        key, sep, value = item.partition("=")
        if not sep or key not in asdict(cfg):
            raise ValueError(f"Unknown recipe override '{item}'")
        default = getattr(cfg,key)
        parsed = type(default)(value) if not isinstance(default,bool) else {"true": True, "false": False}[value.lower()]
        setattr(cfg,key,parsed)
    if args.compile:
        cfg.compile = True
    spec = load_spec(args.spec or SPEC) if args.spec or not payload else deepcopy(payload["spec"])
    for arg, key in ((args.radius,"radius"),(args.limit,"limit"),(args.decision_ticks,"decision_ticks")):
        if arg is not None:
            spec["arena"][key] = arg
    if args.delay_ms is not None:
        ticks = args.delay_ms*spec["arena"]["hz"]/1000
        if abs(ticks-round(ticks)) > 1e-8:
            raise ValueError("Reaction delay must be a whole number of physics ticks")
        spec["arena"]["delay_ticks"] = round(ticks)
    seed = args.seed if args.seed is not None else payload["seed"] if payload else 42
    return cfg.validate(), spec, seed


def run(args):
    if min(args.updates,args.eval_pairs,args.eval_every,args.save_every,args.plot_every,args.replay_every) < 1:
        raise ValueError("Training and logging intervals must be positive")
    if args.hours is not None and args.hours <= 0:
        raise ValueError("Training hours must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device is inaccessible")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    root = args.out.resolve()
    root.mkdir(parents=True,exist_ok=True)
    training = root/"training.pt"
    if training.exists() and not args.resume:
        raise ValueError(f"Run already exists at {root}. Use --resume or choose a new directory.")
    data = torch.load(training,map_location="cpu",weights_only=True) if args.resume else None
    cfg,spec,seed = config(args,data)
    trainer = Trainer(cfg,spec,args.device,seed)
    if data:
        trainer.restore(data)
    panel_config = dict(pairs=args.eval_pairs, seed=args.eval_seed, temperature=args.eval_temperature)
    if data and panel_config != data["panel"]:
        raise ValueError("Evaluation pairs, seed and temperature must match the original run")
    write_json(root/"run.json",dict(config=asdict(cfg),spec=spec,seed=seed,device=args.device,panel=panel_config))
    write_json(root/"trainer.pid",os.getpid())
    start = time.monotonic()
    elapsed = data["elapsed"] if data else 0
    metrics_file = root/"logs"/"metrics.jsonl"
    eval_file = root/"logs"/"evaluation.jsonl"
    if data:
        align(metrics_file,trainer.update)
        align(eval_file,trainer.update)
    evaluations = rows(eval_file)
    rating = {r["update"]:r["elo"] for r in evaluations}
    stop = False

    def finish_soon(signum, _frame):
        nonlocal stop
        stop = True
        print(f"received signal {signum}; saving at the update boundary", flush=True)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig,finish_soon)

    def wall():
        return elapsed + time.monotonic()-start

    def checkpoint():
        save(training,trainer.state() | dict(elapsed=wall(),panel=panel_config))

    def export_policy():
        save(root/"snapshots"/f"policy-{trainer.update:05d}.pt",trainer.policy_payload())

    def panel():
        if trainer.update in rating:
            return
        eligible = {k: v for k,v in sorted(trainer.pool.items()) if k < trainer.update and k in rating}
        known = dict(list(eligible.items())[-3:])
        output = evaluate(trainer.ema,known,rating,spec,device=trainer.device,bf16=cfg.bf16,
                          threads=cfg.threads,**panel_config)
        output["update"] = trainer.update
        output["population"] = empirical([*evaluations, output])
        evaluations.append(output)
        rating[trainer.update] = output["elo"]
        append(eval_file,output)
        print(json.dumps(dict(update=trainer.update,evaluation={k: round(v["score"],4)
                         for k,v in output["bots"].items()},elo=round(output["elo"],1))),flush=True)

    def replays():
        for label, opponent in (("selfplay",None),("script","AggressiveQE")):
            path = root/"replays"/f"{label}-{trainer.update:05d}.json"
            if not path.exists():
                r = replay(trainer.ema,spec,seed=args.eval_seed,device=trainer.device,opponent=opponent,
                           temperature=args.eval_temperature,bf16=cfg.bf16)
                write_json(path,r)

    if not data:
        checkpoint()
        export_policy()
        panel()
    print(json.dumps(dict(run=str(root),resume=bool(data),update=trainer.update,device=str(trainer.device))),flush=True)
    try:
        while trainer.update < args.updates and not stop:
            if args.hours is not None and wall() >= args.hours * 3600:
                break
            m, combat = trainer.train_step()
            if not all(np.isfinite(v) for v in m.values()):
                raise FloatingPointError("Non-finite training metric")
            m["elapsed"] = wall()
            m["tactics"] = tactics(combat)
            append(metrics_file,m)
            print(json.dumps({k: round(m[k],5) for k in ("update","loss","value_bce","sample_s","train_s")},
                             separators=(",",":")),flush=True)
            update = trainer.update
            evaluation_due = update % args.eval_every == 0
            replay_due = update % args.replay_every == 0
            snapshot_due = update % cfg.snapshot_every == 0
            if update % args.save_every == 0 or evaluation_due or replay_due or snapshot_due:
                checkpoint()
            if snapshot_due:
                export_policy()
            if evaluation_due:
                panel()
            if replay_due:
                replays()
            if update == 1 or evaluation_due or update % args.plot_every == 0:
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
