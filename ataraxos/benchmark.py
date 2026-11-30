"""Measure native decision steps, including twin observations and auto-reset."""
import argparse
import json
import time

import numpy as np

from .arena import NUM_CMDS, NUM_DIRS, NUM_DISTS, Batch, load_spec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--threads", type=int, nargs="+", default=[1, 4, 8, 16, 20])
    args = p.parse_args()
    rng = np.random.default_rng(2026)
    for threads in args.threads:
        batch = Batch(load_spec(), args.envs, seed=26, threads=threads)
        commands = rng.integers(0, [NUM_CMDS, NUM_DIRS, NUM_DISTS], (16, args.envs, 2, 3), dtype=np.int32)
        for a in commands:
            batch.observe()
            batch.advance(a)
        start = time.perf_counter()
        for i in range(args.steps):
            batch.observe()
            batch.advance(commands[i % len(commands)])
        elapsed = time.perf_counter() - start
        print(json.dumps(dict(envs=args.envs, threads=threads, seconds=elapsed,
                              env_steps_s=round(args.steps * args.envs / elapsed))), flush=True)


if __name__ == "__main__":
    main()
