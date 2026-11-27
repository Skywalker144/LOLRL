"""Rollout collection, frozen opponents, BPTT and reproducible training state."""
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
import math
import time

import numpy as np
import torch

from .arena import Batch, FIELDS, METRICS, OBS_SIZE
from .learning import auxiliary_targets, lambda_returns, objective, segments
from .policy import Factorized, LOGITS, Policy, reset_hidden

CHECKPOINT_VERSION = 1
HP_DIFF = METRICS.index("hp_diff")


def cpu_weights(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


class Trainer:
    def __init__(self, cfg, spec, device, seed):
        self.cfg, self.spec, self.device, self.seed = cfg.validate(), spec, torch.device(device), seed
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.generator = torch.Generator(device=self.device).manual_seed(seed + 1)
        self.batch = Batch(spec, cfg.envs, seed, cfg.threads)
        self.net = Policy(cfg.width, cfg.layers, cfg.auxiliary_weight > 0, cfg.aim_bias).to(self.device)
        self.ema = deepcopy(self.net).eval().requires_grad_(False)
        self.optimizer = torch.optim.AdamW(self.net.parameters(), lr=cfg.lr, fused=self.device.type == "cuda")
        self.forward = torch.compile(self.net, dynamic=True) if cfg.compile else self.net
        self.policy = Factorized(self.device)
        self.update = 0
        self.grad_steps = 0
        self.size = cfg.envs * 2
        self.steps = cfg.chunk * cfg.chunks
        a = spec["arena"]
        horizon = math.ceil(math.ceil(a["limit"] * a["hz"]) / a["decision_ticks"])
        self.prefix = torch.zeros((self.size, horizon, OBS_SIZE), device=self.device)
        self.age = np.zeros(self.size, dtype=np.int64)
        self.h = self.net.initial(self.size, self.device)
        self.assignment = np.full((cfg.envs, 2), -1, dtype=np.int64)
        self.pool = {}
        self.snapshot()
        self.assign(np.arange(cfg.envs))

    def amp(self):
        if self.cfg.bf16 and self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    def assign(self, ids):
        self.assignment[ids] = -1
        freeze = ids[self.rng.random(len(ids)) < self.cfg.historical]
        if len(freeze):
            eligible = sorted(self.pool)[-self.cfg.pool_size:]
            self.assignment[freeze, self.rng.integers(0, 2, len(freeze))] = self.rng.choice(eligible, len(freeze))

    def snapshot(self):
        self.pool[self.update] = deepcopy(self.ema)
        eligible = set(sorted(self.pool)[-self.cfg.pool_size:])
        active = set(self.assignment.ravel())
        self.pool = {key: model for key, model in self.pool.items() if key in eligible or key in active}

    def tensor(self, arr):
        return torch.as_tensor(arr, device=self.device)

    @torch.no_grad()
    def inference(self, obs, h):
        with self.amp():
            logits, value, _, next_h = self.forward(obs[None], h.clone())
            assignments = self.assignment.reshape(-1)
            for key in np.unique(assignments[assignments >= 0]):
                idx = self.tensor(np.flatnonzero(assignments == key))
                l, v, _, h_group = self.pool[key](obs[None, idx], h[:, idx])
                logits[:, idx], value[:, idx], next_h[:, idx] = l, v, h_group
        return logits[0], value[0], next_h.float()

    @torch.no_grad()
    def collect(self):
        t, s = self.steps, self.size
        o = torch.empty((t, s, OBS_SIZE), device=self.device)
        m = torch.empty((t, s, 8), device=self.device, dtype=torch.bool)
        logits = torch.empty((t, s, LOGITS), device=self.device)
        actions = torch.empty((t, s, 3), device=self.device, dtype=torch.int32)
        values = torch.empty((t+1, s), device=self.device)
        h0 = []
        ends = np.empty((t, s), dtype=bool)
        learner = np.empty((t, s), dtype=bool)
        scores = np.zeros((t, s), dtype=np.float32)
        hp_after = np.empty((t, self.cfg.envs, 2), dtype=np.float32)
        tactic = []
        obs, legal = self.batch.observe()
        seat = torch.arange(s, device=self.device)
        for k in range(t):
            if k % self.cfg.chunk == 0:
                h0.append(self.h.clone())
            learner[k] = self.assignment.reshape(-1) == -1
            o[k].copy_(self.tensor(obs.reshape(s, -1)))
            m[k].copy_(self.tensor(legal.reshape(s, -1)))
            self.prefix[seat, self.tensor(self.age)] = o[k]
            self.age += 1
            prop, v, self.h = self.inference(o[k], self.h)
            logits[k], values[k] = prop, v.sigmoid()
            actions[k] = self.policy.sample(prop, m[k], self.generator)
            done, outcome, stats = self.batch.advance(actions[k].cpu().numpy().reshape(-1, 2, 3))
            d = np.repeat(done, 2)
            ends[k] = d
            scores[k, ::2], scores[k, 1::2] = outcome, 1 - outcome
            obs, legal = self.batch.observe()
            diff = obs[:, 0, FIELDS["own_hp"]] - obs[:, 1, FIELDS["own_hp"]]
            diff[done] = stats[done, HP_DIFF]
            hp_after[k, :, 0], hp_after[k, :, 1] = diff, -diff
            if done.any():
                self.h = reset_hidden(self.h, self.tensor(d))
                self.age[d] = 0
                self.assign(np.flatnonzero(done))
                tactic.append(stats[done])
        _, v, _ = self.inference(self.tensor(obs.reshape(s, -1)), self.h)
        values[-1] = v.sigmoid()
        value_cpu = values.cpu().numpy()
        advantage = lambda_returns(value_cpu, scores, ends, self.cfg.adv_lambda) - value_cpu[:-1]
        target = lambda_returns(value_cpu, scores, ends, self.cfg.value_lambda)
        active = advantage[learner]
        advantage = (advantage - active.mean()) / max(float(active.std()), 1e-5)
        keep = learner.copy()
        if self.cfg.filter_quantile:
            keep &= abs(advantage) >= np.quantile(abs(advantage[learner]), self.cfg.filter_quantile)
        aux, valid = auxiliary_targets(hp_after, ends[:, ::2])
        return (o, m, logits, actions, self.tensor(advantage), self.tensor(target),
                self.tensor(aux.reshape(t, s, 2)), self.tensor(valid.reshape(t, s)),
                ends, self.tensor(learner), self.tensor(keep), torch.stack(h0),
                np.concatenate(tactic) if tactic else np.empty((0, len(METRICS))))

    @torch.no_grad()
    def refresh(self):
        """Recompute live current-policy states after each update from episode starts."""
        idx = np.flatnonzero((self.age > 0) & (self.assignment.reshape(-1) == -1))
        # Similar lengths avoid encoding long runs of padding.
        idx = idx[np.argsort(self.age[idx])]
        for start in range(0, len(idx), self.cfg.minibatch):
            group = idx[start:start+self.cfg.minibatch]
            gpu = self.tensor(group)
            lengths = torch.as_tensor(self.age[group])
            steps = int(self.age[group].max())
            with self.amp():
                hidden = self.net.rehydrate(self.prefix[gpu, :steps].transpose(0, 1), lengths)
            self.h[:, gpu] = hidden

    def train_step(self):
        before = time.perf_counter()
        batch = self.collect()
        sampled = time.perf_counter()
        obs, masks, old, actions, adv, target, aux, aux_valid, done, learner, keep, h0, tactics = batch
        cfg = self.cfg
        lr, alphas = cfg.schedule(self.update)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        ids = np.indices((cfg.chunks, self.size)).reshape(2, -1).T
        self.rng.shuffle(ids)
        weighted = []
        for offset in range(0, len(ids), cfg.minibatch):
            times, seats, padding, starts = segments(ids[offset:offset+cfg.minibatch], done, cfg.chunk)
            tt, ss = self.tensor(times), self.tensor(seats)
            h = h0[self.tensor(starts.clip(min=0)), :, ss].transpose(0, 1).contiguous()
            h = reset_hidden(h, self.tensor(starts < 0))
            packed = self.tensor(padding)
            active = packed & learner[tt, ss]
            selected = packed & keep[tt, ss]
            if not active.any().item():
                continue
            with self.amp():
                prop, value, aux_pred, _ = self.forward(obs[tt, ss], h)
            loss, metrics = objective(prop, value, aux_pred, old[tt, ss], actions[tt, ss],
                                      masks[tt, ss], adv[tt, ss], target[tt, ss], aux[tt, ss],
                                      aux_valid[tt, ss], active, selected, self.policy, cfg, alphas)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), cfg.grad_clip, error_if_nonfinite=True)
            self.optimizer.step()
            self.grad_steps += 1
            decay = min(cfg.ema, (1+self.grad_steps)/(10+self.grad_steps)) if cfg.ema_warmup else cfg.ema
            with torch.no_grad():
                torch._foreach_lerp_(list(self.ema.parameters()), list(self.net.parameters()), 1-decay)
            metrics["grad_norm"] = norm
            weighted.append((active.sum(), torch.stack(tuple(metrics.values())).detach()))
        self.refresh()
        self.update += 1
        if self.update % cfg.snapshot_every == 0:
            self.snapshot()
        total = sum(w for w, _ in weighted)
        aggregated = sum(w * vals for w, vals in weighted) / total
        result = dict(zip(metrics, aggregated.cpu().tolist()))
        end = time.perf_counter()
        result.update(update=self.update, lr=lr, beta=cfg.beta, alpha_cmd=alphas[0], alpha_dir=alphas[1],
                      alpha_dist=alphas[2], env_steps=int(cfg.envs*self.steps),
                      sample_s=cfg.envs*self.steps/(sampled-before),
                      train_s=int(total.item())/(end-sampled), sample_seconds=sampled-before,
                      train_seconds=end-sampled)
        return result, tactics

    def policy_payload(self):
        return dict(version=CHECKPOINT_VERSION, update=self.update, ema=cpu_weights(self.ema),
                    config=asdict(self.cfg), spec=self.spec, kind="mirror-policy")

    def state(self):
        stop = int(self.age.max())
        return self.policy_payload() | dict(kind="mirror-training", net=cpu_weights(self.net),
                optim=self.optimizer.state_dict(), pool={key: cpu_weights(model) for key, model in self.pool.items()},
                assignment=torch.from_numpy(self.assignment.copy()), native=self.batch.state(), age=torch.from_numpy(self.age.copy()), prefix=self.prefix[:, :stop].cpu(),
                hidden=self.h.cpu(), seed=self.seed, grad_steps=self.grad_steps, numpy_rng=self.rng.bit_generator.state,
                torch_rng=torch.get_rng_state(), generator=self.generator.get_state(),
                cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None)

    def restore(self, data):
        if data["version"] != CHECKPOINT_VERSION or data["kind"] != "mirror-training":
            raise ValueError("Unsupported training checkpoint")
        if data["config"] != asdict(self.cfg) or data["spec"] != self.spec or data["seed"] != self.seed:
            raise ValueError("Checkpoint recipe, game specification, and seed must match")
        self.update, self.grad_steps = data["update"], data["grad_steps"]
        self.net.load_state_dict(data["net"])
        self.ema.load_state_dict(data["ema"])
        self.optimizer.load_state_dict(data["optim"])
        self.batch.restore(data["native"])
        self.assignment = data["assignment"].numpy().copy()
        self.age = data["age"].numpy().copy()
        self.prefix[:, :data["prefix"].shape[1]].copy_(data["prefix"])
        self.h = data["hidden"].to(self.device)
        self.pool = {}
        for key, weights in data["pool"].items():
            model = deepcopy(self.ema)
            model.load_state_dict(weights)
            self.pool[key] = model
        self.rng.bit_generator.state = data["numpy_rng"]
        torch.set_rng_state(data["torch_rng"])
        self.generator.set_state(data["generator"])
        if data["cuda_rng"] is not None and self.device.type == "cuda":
            torch.cuda.set_rng_state(data["cuda_rng"], self.device)
