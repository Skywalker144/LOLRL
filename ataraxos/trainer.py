"""Rollout collection, frozen opponents, BPTT and reproducible training state."""
from bisect import insort
from collections import deque
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass
import math
import time
import zlib

import numpy as np
import torch
from torch.nn import functional as F

from .arena import (ACTION_FIELDS, ENCODER_FIELDS, ENTITY_FIELDS, FIELDS, Batch, CHAMPIONS, Cmd, METRICS,
                    NUM_CMDS, NUM_DIRS, NUM_DISTS, OBS_SHAPES, SEAT_METRICS, entity_limit, select_obs,
                    spec_champions)
from .learning import Recipe, auxiliary_targets, lambda_returns, masked_mean, objective, parse_spans, segments
from .policy import (ActionLogits, Policy, PrivilegedCritic, chosen, command_row, entropy, logs, mix_magnets,
                     reset_hidden)

CHECKPOINT_VERSION = 5
HP_DIFF = METRICS.index("hp_diff")
DURATION_IDX = METRICS.index("duration")
KILL_IDX = METRICS.index("kill")
DISTANCE_IDX = METRICS.index("distance")
TAIL_DISTANCE_IDX = METRICS.index("tail_distance")
SEAT_INDEX = {name: i for i, name in enumerate(SEAT_METRICS)}
COMBAT_COUNTS = {"aa_hits": "aa_hit", "passive_hits": "passive_hit", "q_casts": "q_cast",
                 "w_casts": "w_cast", "r_casts": "r_cast"}
PFSP_WINDOW = 64


def terminal_rewards(done, outcome, stats, limit, cfg):
    """Return the two seats' training rewards for completed matches."""
    s0 = np.zeros(done.shape, dtype=np.float32)
    s1 = np.zeros_like(s0)
    result = outcome[done]
    s0[done], s1[done] = result, 1.0 - result
    kills = stats[:, KILL_IDX].astype(bool)
    if cfg.timeout_value >= 0.0:
        timeout = done & ~kills
        s0[timeout] = s1[timeout] = cfg.timeout_value
    if cfg.kill_time_bonus:
        killed = done & kills
        decay = 1.0 - cfg.kill_time_bonus * np.clip(stats[killed, DURATION_IDX] / limit, 0.0, 1.0)
        s0[killed] *= decay
        s1[killed] *= decay
    return s0, s1


def cpu_weights(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


ACTOR_FIELDS = ENCODER_FIELDS + ACTION_FIELDS
CRITIC_FIELDS = ENCODER_FIELDS + ("privileged_feat",)


def _prefix_mask(prefix, age):
    rows = prefix["global_feat"]
    lengths = torch.as_tensor(age, device=rows.device)
    return torch.arange(rows.shape[1], device=rows.device) < lengths[:, None]


def _prefix_blocks(age):
    offset = 0
    for start in range(0, len(age), 64):
        seats = slice(start, start + 64)
        stop = offset + int(age[seats].sum())
        yield seats, slice(offset, stop)
        offset = stop


def _pack_prefix(prefix, age):
    valid = _prefix_mask(prefix, age)
    encoded = {}
    for key, field in prefix.items():
        packed = torch.empty((int(age.sum()), *field.shape[2:]), dtype=field.dtype)
        for seats, rows in _prefix_blocks(age):
            packed[rows].copy_(field[seats][valid[seats]])
        raw = memoryview(packed.view(torch.uint8).numpy())
        encoded[key] = torch.frombuffer(bytearray(zlib.compress(raw, level=1)), dtype=torch.uint8)
    return encoded


def _decode_prefix(encoded, rows, field):
    if encoded.ndim != 1 or encoded.dtype != torch.uint8:
        raise ValueError("Invalid compressed training prefix")
    shape = (rows, *field.shape[2:])
    size = math.prod(shape) * field.element_size()
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(memoryview(encoded.numpy()), max_length=size + 1)
    except zlib.error as exc:
        raise ValueError("Invalid compressed training prefix") from exc
    if len(raw) != size or not decoder.eof or decoder.unused_data:
        raise ValueError("Invalid compressed training prefix length")
    if not size:
        return torch.empty(shape, dtype=field.dtype)
    return torch.frombuffer(bytearray(raw), dtype=field.dtype).reshape(shape)


def _restore_prefix(target, encoded, age):
    if target.keys() != encoded.keys():
        raise ValueError("Invalid training prefix fields")
    valid = _prefix_mask(target, age)
    for key, field in target.items():
        packed = _decode_prefix(encoded[key], int(age.sum()), field)
        for seats, rows in _prefix_blocks(age):
            field[seats][valid[seats]] = packed[rows].to(field.device)


@dataclass
class Rollout:
    obs: dict[str, torch.Tensor]
    logits: ActionLogits
    mag_logits: ActionLogits | None  # Already normalized over legal actions.
    privileged: dict[str, torch.Tensor] | None
    belief: torch.Tensor | None
    belief_cast: torch.Tensor | None
    actions: torch.Tensor
    advantage: torch.Tensor
    target: torch.Tensor
    aux: torch.Tensor
    aux_valid: torch.Tensor
    done: np.ndarray
    learner: torch.Tensor
    keep: torch.Tensor
    hidden: torch.Tensor
    critic_hidden: torch.Tensor | None
    tactics: np.ndarray
    roster: dict | None = None


class Trainer:
    def __init__(self, cfg, spec, device, seed):
        self.cfg, self.spec, self.device, self.seed = cfg.validate(), spec, torch.device(device), seed
        self.roster_champions = spec_champions(spec)
        self.last_roster = None
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.generator = torch.Generator(device=self.device).manual_seed(seed + 1)
        self.batch = Batch(spec, cfg.envs, seed, cfg.threads)
        self.net = Policy(cfg.width, cfg.layers, cfg.auxiliary_weight > 0, cfg.aim_bias, cfg.entity_dim).to(self.device)
        self.ema = deepcopy(self.net).eval().requires_grad_(False)
        self.magnet = deepcopy(self.ema) if cfg.magnet_mode.startswith("emagnet_") else None
        self.magnet_ready = False
        self.magnet_keys: list[int] = []
        self.magnet_window: list[Policy] = []
        self.h_mag_window: list[torch.Tensor] = []
        self.critic = PrivilegedCritic(cfg.critic_width, cfg.layers, cfg.entity_dim).to(self.device) if cfg.privileged_critic else None
        self.optimizer = self.make_optimizer(self.net, cfg.lr)
        self.critic_optimizer = self.make_optimizer(self.critic, cfg.lr * cfg.critic_lr_scale) if self.critic else None
        self.forward = torch.compile(self.net, dynamic=True) if cfg.compile else self.net
        self.update = 0
        self.grad_steps = 0
        self.lr_scale = 1.0
        self.size = cfg.envs * 2
        self.steps = cfg.chunk * cfg.chunks
        a = (spec if isinstance(spec, dict) else spec[0])["arena"]
        self.limit = a["limit"]
        horizon = math.ceil(math.ceil(self.limit * a["hz"]) / a["decision_ticks"])
        self.entity_count = entity_limit(spec)
        self.prefix = self.observation_storage((self.size, horizon), ENCODER_FIELDS)
        self.prefix_priv = self.observation_storage((self.size, horizon), CRITIC_FIELDS) if self.critic else None
        self.age = np.zeros(self.size, dtype=np.int64)
        self.h = self.net.initial(self.size, self.device)
        self.h_mag = self.magnet.initial(self.size, self.device) if self.magnet else None
        self.h_critic = self.critic.initial(self.size, self.device) if self.critic else None
        self.assignment = np.full((cfg.envs, 2), -1, dtype=np.int64)
        self.pool = {}
        self.recent = deque(maxlen=cfg.pool_size)
        self.archive: list[int] = []
        self.pfsp_outcomes = {}
        self.active_models = {}
        self.active_roster: list[int] = []
        self.snapshot()
        self.refresh_active_roster()
        self.assign(np.arange(cfg.envs))
        if cfg.magnet_warmup == 0:
            self.refresh(capture_magnet=True)

    def make_optimizer(self, model, lr):
        return torch.optim.AdamW(model.parameters(), lr=lr, fused=self.device.type == "cuda")

    def amp(self):
        if self.cfg.bf16 and self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    def assign(self, ids):
        self.assignment[ids] = -1
        freeze = ids[self.rng.random(len(ids)) < self.cfg.historical]
        if len(freeze):
            candidates = self.active_roster or self.eligible_opponents()
            weights = self.pfsp_weights(candidates) if self.cfg.pfsp else None
            picks = self.rng.choice(candidates, len(freeze), p=weights)
            self.assignment[freeze, self.rng.integers(0, 2, len(freeze))] = picks
        self.prune_pool()

    def eligible_opponents(self):
        return sorted(set(self.recent) | set(self.archive))

    def refresh_active_roster(self):
        eligible = self.eligible_opponents()
        count = self.cfg.active_opponents
        if len(eligible) <= count:
            self.active_roster = eligible
        else:
            weights = self.pfsp_weights(eligible) if self.cfg.pfsp else None
            self.active_roster = sorted(self.rng.choice(eligible, count, replace=False, p=weights).tolist())
        self.prune_pool()

    def win_rate(self, opponent):
        scores = self.pfsp_outcomes[opponent]
        return (1. + sum(scores)) / (2. + len(scores))

    def pfsp_weights(self, opponents):
        # In log space even a large exponent leaves finite relative weights.
        loss = np.log([1. - self.win_rate(key) for key in opponents])
        # Keep every candidate reachable when sampling distinct opponents.
        with np.errstate(over="ignore"):
            scaled = (loss - loss.max()) * self.cfg.pfsp_power
        weights = np.exp(np.maximum(scaled, math.log(np.finfo(float).tiny)))
        return weights / weights.sum()

    def record_results(self, done, outcomes):
        for row in np.flatnonzero(done):
            for side, opponent in enumerate(self.assignment[row]):
                if opponent >= 0:
                    self.pfsp_outcomes[opponent].append(1. - float(outcomes[row]) if side == 0 else float(outcomes[row]))

    def snapshot(self):
        key = self.update
        if key not in self.pool:
            self.pool[key] = cpu_weights(self.ema)
            self.pfsp_outcomes[key] = deque(maxlen=PFSP_WINDOW)
        if key % self.cfg.snapshot_every == 0 and key not in self.recent:
            self.recent.append(key)
        size = self.cfg.archive_size
        if key and size and key % self.cfg.archive_every == 0 and key not in self.archive:
            insort(self.archive, key)
            if len(self.archive) > size:
                if size == 1:
                    self.archive[:] = self.archive[-1:]
                elif size == 2:
                    self.archive[:] = [self.archive[0], self.archive[-1]]
                else:
                    index = min(range(1, len(self.archive) - 1), key=lambda i: self.archive[i + 1] - self.archive[i - 1])
                    self.archive.pop(index)
        self.prune_pool()

    def prune_pool(self):
        active = set(self.assignment.ravel()) | set(self.active_roster)
        keep = active | set(self.eligible_opponents()) | set(self.magnet_keys)
        self.pool = {key: weights for key, weights in self.pool.items() if key in keep}
        self.pfsp_outcomes = {key: outcomes for key, outcomes in self.pfsp_outcomes.items() if key in keep}
        self.active_models = {key: model for key, model in self.active_models.items() if key in active}

    def pool_model(self, key):
        if key in self.active_models:
            return self.active_models[key]
        return self.frozen_model(self.pool[key])

    def frozen_model(self, weights):
        model = deepcopy(self.ema)
        model.load_state_dict(weights)
        return model

    def tensor(self, arr):
        return torch.as_tensor(arr, device=self.device)

    def observation_storage(self, leading, fields):
        store = {}
        for key in fields:
            tail = OBS_SHAPES[key]
            if key in ENTITY_FIELDS:
                tail = (self.entity_count, *tail[1:])
            dtype = (torch.bfloat16 if key.endswith("_feat") else torch.uint8 if key.endswith("_cats")
                     else torch.bool)
            store[key] = torch.empty((*leading, *tail), device=self.device, dtype=dtype)
        return store

    def observation(self, native, fields):
        result = {}
        for key in fields:
            values = native[key]
            if key in ENTITY_FIELDS:
                values = values[:, :, :self.entity_count]
            dtype = torch.bfloat16 if key.endswith("_feat") else None
            result[key] = torch.as_tensor(np.ascontiguousarray(values), device=self.device, dtype=dtype).flatten(0, 1)
        return result

    def logits_storage(self, *leading):
        return ActionLogits(*(torch.empty((*leading, *shape), device=self.device) for shape in
                              ((NUM_CMDS,), (NUM_CMDS, NUM_DIRS), (NUM_DISTS,))))

    def actor_groups(self):
        assignments = self.assignment.reshape(-1)
        keys = np.unique(assignments)
        if len(keys) == 1:
            return [(slice(None), self.net)]
        groups = []
        for key in keys:
            model = self.net if key < 0 else self.pool_model(key)
            if key >= 0:
                self.active_models[key] = model
            groups.append((self.tensor(np.flatnonzero(assignments == key)), model))
        return groups

    @torch.no_grad()
    def inference(self, obs, hidden, groups, *, actions=True):
        value = torch.empty(self.size, device=self.device)
        if actions:
            logits = self.logits_storage(self.size)
            orders = torch.empty((self.size, 3), device=self.device, dtype=torch.int32)
            next_hidden = torch.empty_like(hidden)
        with self.amp():
            for idx, model in groups:
                group = {key: x[None, idx] for key, x in obs.items()}
                trunk, v, _, h = model(group, hidden[:, :, idx], auxiliary=False)
                value[idx] = v[0]
                if actions:
                    action, props = model.sample(trunk, group, self.generator)
                    orders[idx] = action[0].int()
                    for out, prop in zip(logits, props):
                        out[idx] = prop[0]
                    next_hidden[:, :, idx] = h
        if actions:
            return orders, logits, value, next_hidden
        return value

    @torch.no_grad()
    def collect(self):
        self.refresh_active_roster()
        t, s = self.steps, self.size
        o = self.observation_storage((t, s), ACTOR_FIELDS)
        logits = self.logits_storage(t, s)
        use_ema_magnet = self.magnet is not None and self.magnet_ready
        magnet_models = [self.magnet] if use_ema_magnet else self.magnet_window
        magnet_hidden = [self.h_mag] if use_ema_magnet else self.h_mag_window
        mag_logits = self.logits_storage(t, s) if magnet_models else None
        privileged = self.observation_storage((t, s), CRITIC_FIELDS) if self.critic else None
        belief = torch.empty((t, s, *OBS_SHAPES["belief_target"]), device=self.device) if self.net.aux else None
        belief_cast = torch.empty((t, s), device=self.device, dtype=torch.uint8) if self.net.aux else None
        actions = torch.empty((t, s, 3), device=self.device, dtype=torch.int32)
        values = torch.empty((t+1, s), device=self.device)
        h0, critic_h0 = [], []
        ends = np.empty((t, s), dtype=bool)
        learner = np.empty((t, s), dtype=bool)
        scores = np.zeros((t, s), dtype=np.float32)
        hp_after = np.empty((t, self.cfg.envs, 2), dtype=np.float32)
        tactic, finished_matches = [], []
        native = self.batch.observe()
        groups = self.actor_groups()
        seat = torch.arange(s, device=self.device)
        for k in range(t):
            if k % self.cfg.chunk == 0:
                h0.append(self.h)
                if self.critic:
                    critic_h0.append(self.h_critic)
            learner[k] = self.assignment.reshape(-1) == -1
            obs = self.observation(native, ACTOR_FIELDS)
            age = self.tensor(self.age)
            for key, field in obs.items():
                o[key][k].copy_(field)
                if key in self.prefix:
                    self.prefix[key][seat, age] = field
            if self.critic or self.net.aux:
                immediate = self.batch.observe_privileged()
                if self.net.aux:
                    belief[k].copy_(self.tensor(immediate["belief_target"].reshape(s, -1)))
                    belief_cast[k].copy_(self.tensor(immediate["belief_cast"].reshape(s)))
                if self.critic:
                    for key, field in self.observation(immediate, CRITIC_FIELDS).items():
                        privileged[key][k].copy_(field)
                        self.prefix_priv[key][seat, age] = field
            self.age += 1
            orders, prop, v, self.h = self.inference(obs, self.h, groups)
            actions[k] = orders
            with self.amp():
                if magnet_models:
                    magnet_obs = select_obs(obs, None)
                    references = []
                    for j, model in enumerate(magnet_models):
                        trunk, _, _, magnet_hidden[j] = model(magnet_obs, magnet_hidden[j], auxiliary=False)
                        references.append(logs(model.action_logits(trunk, orders[None]), magnet_obs["legal_cmd"]))
                    reference = mix_magnets(references, magnet_obs["legal_cmd"],
                                            reverse=self.cfg.magnet_mode == "window_rev")
                    for dest, src in zip(mag_logits, reference):
                        dest[k] = src[0]
                if self.critic:
                    prediction, self.h_critic = self.critic(select_obs(privileged, slice(k, k+1)), self.h_critic)
                    v = prediction[0]
            for dest, src in zip(logits, prop):
                dest[k] = src
            values[k] = v.sigmoid()
            done, outcome, stats, seat_stats = self.batch.advance(
                orders.cpu().numpy().reshape(-1, 2, 3), seat_stats=True)
            if done.any():
                scores[k, ::2], scores[k, 1::2] = terminal_rewards(done, outcome, stats, self.limit, self.cfg)
                heroes = native["fighter_cats"][done, :, 0, FIELDS["fighter_cats"]["champion_id"]]
                match_stats = stats[done]
                finished_matches.append((heroes, outcome[done], match_stats, seat_stats[done]))
                tactic.append(match_stats)
            d = np.repeat(done, 2)
            ends[k] = d
            native = self.batch.observe()
            hp = native["fighter_feat"][:, :, 0, FIELDS["fighter_feat"]["hp"]]
            diff = hp[:, 0] - hp[:, 1]
            diff[done] = stats[done, HP_DIFF]
            hp_after[k, :, 0], hp_after[k, :, 1] = diff, -diff
            if done.any():
                ended = self.tensor(d)
                self.h = reset_hidden(self.h, ended)
                for j, hidden in enumerate(magnet_hidden):
                    magnet_hidden[j] = reset_hidden(hidden, ended)
                if self.critic:
                    self.h_critic = reset_hidden(self.h_critic, ended)
                self.age[d] = 0
                self.record_results(done, outcome)
                self.assign(np.flatnonzero(done))
                groups = self.actor_groups()
        if use_ema_magnet:
            self.h_mag = magnet_hidden[0]
        if self.critic:
            immediate = self.observation(self.batch.observe_privileged(), CRITIC_FIELDS)
            with self.amp():
                prediction, _ = self.critic(select_obs(immediate, None), self.h_critic)
            v = prediction[0]
        else:
            v = self.inference(self.observation(native, ACTOR_FIELDS), self.h, groups, actions=False)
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
        target_t = self.tensor(target)
        learner_t = self.tensor(learner)
        roster = self._roster_summary(o, logits, actions, values[:-1], target_t, learner_t, finished_matches)
        return Rollout(o, logits, mag_logits, privileged, belief, belief_cast, actions, self.tensor(advantage), target_t,
                       self.tensor(aux.reshape(t, s, 2)), self.tensor(valid.reshape(t, s).copy()),
                       ends, learner_t, self.tensor(keep), torch.stack(h0),
                       torch.stack(critic_h0) if critic_h0 else None,
                       np.concatenate(tactic) if tactic else np.empty((0, len(METRICS))), roster)

    @staticmethod
    @torch.no_grad()
    def action_diagnostics(rollout):
        cmd, _, dist = rollout.actions.long().unbind(-1)
        dir_active = rollout.learner & chosen(rollout.obs["uses_dir"], cmd)
        move_dir = dir_active & (cmd == Cmd.MOVE)
        skill_dir = dir_active & (cmd != Cmd.MOVE)
        dist_active = rollout.learner & chosen(rollout.obs["uses_dist"], cmd)
        dir_entropy = entropy(F.log_softmax(command_row(rollout.logits.direction, cmd), dim=-1))
        dist_entropy = entropy(F.log_softmax(rollout.logits.distance, dim=-1))
        sums = torch.stack(((dir_entropy * move_dir).sum(), (dir_entropy * skill_dir).sum(),
                            (dist_entropy * dist_active).sum()))
        counts = torch.stack((move_dir.sum(), skill_dir.sum(), dist_active.sum()))
        # Fixed bins keep histogram counting on-device until the single transfer.
        bins = torch.where(dist_active & (cmd == Cmd.E), dist,
                           torch.where(dist_active & (cmd == Cmd.FLASH), dist + NUM_DISTS, 2 * NUM_DISTS))
        hist = (bins.flatten()[:, None] == torch.arange(2 * NUM_DISTS, device=cmd.device)).sum(0)
        move_sum, skill_sum, dist_sum, move_count, skill_count, dist_count, *hist_values = torch.cat(
            (sums.double(), counts, hist)).tolist()
        hist_values = list(map(int, hist_values))
        e_hist, flash_hist = hist_values[:NUM_DISTS], hist_values[NUM_DISTS:]

        def mean_distance(counts):
            count = sum(counts)
            return sum(i * n for i, n in enumerate(counts)) / ((NUM_DISTS - 1) * count) if count else None

        dir_count = move_count + skill_count
        return dict(cond_entropy_dir=(move_sum + skill_sum) / dir_count if dir_count else None,
                    cond_entropy_move_dir=move_sum / move_count if move_count else None,
                    cond_entropy_skill_dir=skill_sum / skill_count if skill_count else None,
                    cond_entropy_dist=dist_sum / dist_count if dist_count else None,
                    e_dist_mean=mean_distance(e_hist), flash_dist_mean=mean_distance(flash_hist),
                    e_dist_hist=e_hist)

    @torch.no_grad()
    def _roster_summary(self, obs, logits, actions, values, target, learner_mask, finished_matches):
        champ_ids = obs["fighter_cats"][..., 0, FIELDS["fighter_cats"]["champion_id"]]
        cmds = actions[..., 0].long()
        cmd_logp = F.log_softmax(logits.cmd.masked_fill(~obs["legal_cmd"], -1e9), dim=-1)
        ent_cmd = -(cmd_logp.exp() * cmd_logp).sum(-1)
        val_bce = F.binary_cross_entropy(values.clamp(1e-6, 1. - 1e-6), target, reduction="none")

        active_cmds = cmds[learner_mask]
        cmd_counts = torch.bincount(active_cmds, minlength=NUM_CMDS).cpu().tolist()
        per_champ = {}
        for idx, name in enumerate(CHAMPIONS):
            if name not in self.roster_champions:
                continue
            mask = learner_mask & (champ_ids == idx)
            steps = int(mask.sum().item())
            c_cmds = torch.bincount(cmds[mask], minlength=NUM_CMDS).cpu().tolist() if steps else [0] * NUM_CMDS
            per_champ[name] = {
                "steps": steps,
                "cmd_counts": c_cmds,
                "entropy_cmd": float(ent_cmd[mask].mean().item()) if steps else None,
                "value_bce": float(val_bce[mask].mean().item()) if steps else None,
                "games": 0, "wins": 0.0, "mirror_games": 0, "cross_games": 0, "cross_wins": 0.0,
                "kills": 0, "kill_games": 0, "combat_games": 0,
                "duration": 0.0, "distance": 0.0, "tail_distance": 0.0,
                **dict.fromkeys(COMBAT_COUNTS, 0),
            }

        matchups = {}
        for heroes, outcomes, stats, seat_stats in finished_matches:
            for (c0, c1), s0, row, (seat0, seat1) in zip(heroes.tolist(), outcomes.tolist(), stats, seat_stats):
                s1 = 1.0 - s0
                matchups[(c0, c1)] = matchups.get((c0, c1), [0, 0.0])
                matchups[(c0, c1)][0] += 1
                matchups[(c0, c1)][1] += s0
                matchups[(c1, c0)] = matchups.get((c1, c0), [0, 0.0])
                matchups[(c1, c0)][0] += 1
                matchups[(c1, c0)][1] += s1

                duration = float(row[DURATION_IDX])
                dist = float(row[DISTANCE_IDX])
                tail_dist = float(row[TAIL_DISTANCE_IDX])
                mirror = c0 == c1
                for cid, score, seat in ((c0, s0, seat0), (c1, s1, seat1)):
                    entry = per_champ.get(CHAMPIONS[cid])
                    if entry is None:
                        continue
                    entry["games"] += 1
                    entry["wins"] += score
                    if mirror:
                        entry["mirror_games"] += 1
                    else:
                        entry["cross_games"] += 1
                        entry["cross_wins"] += score
                    entry["kills"] += int(seat[SEAT_INDEX["kill"]])
                    entry["kill_games"] += 1
                    entry["duration"] += duration
                    entry["distance"] += dist
                    entry["tail_distance"] += tail_dist
                    if seat[SEAT_INDEX["complete"]]:
                        entry["combat_games"] += 1
                        for key, metric in COMBAT_COUNTS.items():
                            entry[key] += int(seat[SEAT_INDEX[metric]])

        matchup_rows = [[c0, c1, g, round(w, 2)] for (c0, c1), (g, w) in sorted(matchups.items())]
        return {"cmd_counts": cmd_counts, "champions": per_champ, "matchups": matchup_rows}

    def prefix_groups(self, idx):
        # Similar lengths avoid encoding long runs of padding.
        idx = idx[np.argsort(self.age[idx])]
        for start in range(0, len(idx), self.cfg.minibatch):
            group = idx[start:start+self.cfg.minibatch]
            lengths = torch.from_numpy(self.age[group])
            yield self.tensor(group), lengths, int(lengths[-1])

    def desired_mix_keys(self) -> list[int]:
        keys = [key for key in self.eligible_opponents() if 0 < key <= self.update]
        if not keys or self.update < self.cfg.magnet_warmup:
            return []
        targets = (max(self.cfg.magnet_warmup, round(span * self.update))
                   for span in parse_spans(self.cfg.magnet_spans))
        return list(dict.fromkeys(min(keys, key=lambda key: (abs(key - target), -key)) for target in targets))

    @torch.no_grad()
    def refresh(self, *, capture_magnet=False):
        """Recompute recurrent states in their updated networks' hidden spaces."""
        def prefix_at(prefix, seats, steps):
            return {key: field[seats, :steps].transpose(0, 1) for key, field in prefix.items()}

        entering = []
        if capture_magnet and self.update >= self.cfg.magnet_warmup:
            if self.magnet is not None and not self.magnet_ready:
                self.magnet.load_state_dict(self.ema.state_dict())
                self.magnet_ready = True
            elif self.cfg.magnet_mode == "mix_rev":
                wanted = self.desired_mix_keys() or [0]
                if wanted != self.magnet_keys:
                    cached = dict(zip(self.magnet_keys, zip(self.magnet_window, self.h_mag_window)))
                    for key in wanted:
                        if key not in cached:
                            model = self.frozen_model(self.pool[key])
                            hidden = model.initial(self.size, self.device)
                            cached[key] = model, hidden
                            entering.append((model, hidden))
                    self.magnet_window = [cached[key][0] for key in wanted]
                    self.h_mag_window = [cached[key][1] for key in wanted]
                    self.magnet_keys = wanted
                    self.prune_pool()
                self.magnet_ready = bool(self.magnet_window)
            elif (self.cfg.magnet_mode.startswith("window_")
                  and (self.update - self.cfg.magnet_warmup) % self.cfg.magnet_interval == 0):
                model = deepcopy(self.ema)
                hidden = model.initial(self.size, self.device)
                self.magnet_window.append(model)
                self.h_mag_window.append(hidden)
                if len(self.magnet_window) > self.cfg.magnet_window:
                    self.magnet_window.pop(0)
                    self.h_mag_window.pop(0)
                entering.append((model, hidden))
                self.magnet_ready = True

        idx = np.flatnonzero((self.age > 0) & (self.assignment.reshape(-1) == -1))
        ema_active = self.magnet is not None and self.magnet_ready
        with self.amp():
            for gpu, lengths, steps in self.prefix_groups(idx):
                self.h[:, :, gpu] = self.net.rehydrate(prefix_at(self.prefix, gpu, steps), lengths)
            if ema_active or entering or self.critic:
                for gpu, lengths, steps in self.prefix_groups(np.flatnonzero(self.age > 0)):
                    if ema_active or entering:
                        prefix = prefix_at(self.prefix, gpu, steps)
                        if ema_active:
                            self.h_mag[:, :, gpu] = self.magnet.rehydrate(prefix, lengths)
                        for model, hidden in entering:
                            hidden[:, :, gpu] = model.rehydrate(prefix, lengths)
                    if self.critic:
                        self.h_critic[:, :, gpu] = self.critic.rehydrate(prefix_at(self.prefix_priv, gpu, steps), lengths)

    def adapt_lr(self, anchor_kl):
        cfg = self.cfg
        if cfg.kl_target_high > 0:
            if anchor_kl > cfg.kl_target_high:
                self.lr_scale = max(cfg.lr_scale_min, self.lr_scale * cfg.kl_lr_down)
            elif anchor_kl < cfg.kl_target_low and (cfg.magnet_mode == "uniform" or self.update > cfg.magnet_warmup):
                self.lr_scale = min(cfg.lr_scale_max, self.lr_scale * cfg.kl_lr_up)

    def train_step(self):
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        before = time.perf_counter()
        rollout = self.collect()
        sampled = time.perf_counter()
        cfg = self.cfg
        base_lr, alphas = cfg.schedule(self.update)
        lr = base_lr * self.lr_scale
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        if self.critic_optimizer:
            for group in self.critic_optimizer.param_groups:
                group["lr"] = lr * cfg.critic_lr_scale
        ids = np.indices((cfg.chunks, self.size)).reshape(2, -1).T
        self.rng.shuffle(ids)
        weighted = []
        for offset in range(0, len(ids), cfg.minibatch):
            times, seats, padding, starts = segments(ids[offset:offset+cfg.minibatch], rollout.done, cfg.chunk)
            tt, ss = self.tensor(times), self.tensor(seats)
            packed = self.tensor(padding)
            active = packed & rollout.learner[tt, ss]
            selected = packed & rollout.keep[tt, ss]
            if not active.any().item():
                continue
            initial = self.tensor(starts.clip(min=0))
            fresh = self.tensor(starts < 0)
            h = reset_hidden(rollout.hidden[initial, :, :, ss].permute(1, 2, 0, 3), fresh)
            obs, target = select_obs(rollout.obs, (tt, ss)), rollout.target[tt, ss]
            action = rollout.actions[tt, ss]
            with self.amp():
                trunk, value, aux_pred, _ = self.forward(obs, h)
                prop = self.net.action_logits(trunk, action)
                if self.critic:
                    h_critic = rollout.critic_hidden[initial, :, :, ss].permute(1, 2, 0, 3)
                    privileged_value, _ = self.critic(select_obs(rollout.privileged, (tt, ss)), reset_hidden(h_critic, fresh))
            magnet = rollout.mag_logits.at((tt, ss)) if rollout.mag_logits is not None else None
            belief = rollout.belief[tt, ss] if aux_pred is not None else None
            cast = rollout.belief_cast[tt, ss] if aux_pred is not None else None
            loss, metrics = objective(prop, value, aux_pred, rollout.logits.at((tt, ss)), action, obs,
                                      rollout.advantage[tt, ss], target, rollout.aux[tt, ss],
                                      rollout.aux_valid[tt, ss], belief, cast, active, selected, cfg, alphas, magnet)
            self.optimizer.zero_grad(set_to_none=True)
            if self.critic_optimizer:
                self.critic_optimizer.zero_grad(set_to_none=True)
                privileged_bce = masked_mean(F.binary_cross_entropy_with_logits(
                    privileged_value, target, reduction="none"), active)
                loss = loss + cfg.value_weight * privileged_bce
                metrics["loss"] = loss
                metrics["priv_value_bce"] = privileged_bce
            else:
                metrics["priv_value_bce"] = loss.new_zeros(())
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), cfg.grad_clip, error_if_nonfinite=True)
            if self.critic_optimizer:
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.grad_clip, error_if_nonfinite=True)
                self.critic_optimizer.step()
            self.optimizer.step()
            self.grad_steps += 1
            decay = min(cfg.ema, (1+self.grad_steps)/(10+self.grad_steps)) if cfg.ema_warmup else cfg.ema
            with torch.no_grad():
                current = list(self.net.parameters())
                torch._foreach_lerp_(list(self.ema.parameters()), current, 1-decay)
                if self.magnet is not None and self.magnet_ready:
                    torch._foreach_lerp_(list(self.magnet.parameters()), current, 1-cfg.magnet_ema)
            metrics["grad_norm"] = norm
            weighted.append((active.sum(), torch.stack(tuple(metrics.values())).detach()))
        self.update += 1
        if self.update % cfg.snapshot_every == 0 or (cfg.archive_size and self.update % cfg.archive_every == 0):
            self.snapshot()
        self.refresh(capture_magnet=True)
        total = sum(w for w, _ in weighted)
        aggregated = sum(w * vals for w, vals in weighted) / total
        result = dict(zip(metrics, aggregated.cpu().tolist()))
        self.adapt_lr(result["anchor_kl"])
        result.update(self.action_diagnostics(rollout))
        end = time.perf_counter()
        roster = rollout.roster or {}
        cmd_counts = roster.get("cmd_counts") or [0] * NUM_CMDS
        cmd_total = sum(cmd_counts)
        champ_stats = (roster.get("champions") or {}).values()
        ents = [c["entropy_cmd"] for c in champ_stats if c.get("entropy_cmd") is not None]
        bces = [c["value_bce"] for c in champ_stats if c.get("value_bce") is not None]
        cross_wrs = [c["cross_wins"] / c["cross_games"] for c in champ_stats if c.get("cross_games", 0) > 0]
        pfsp_rates = [self.win_rate(key) for key in self.eligible_opponents()]
        self.last_roster = rollout.roster
        result.update(update=self.update, lr=lr, lr_scale=self.lr_scale, magnet_active=int(rollout.mag_logits is not None),
                      beta=cfg.beta, alpha_cmd=alphas[0], alpha_dir=alphas[1],
                      alpha_dist=alphas[2], env_steps=int(cfg.envs*self.steps),
                      sample_s=cfg.envs*self.steps/(sampled-before),
                      train_s=int(total.item())/(end-sampled), sample_seconds=sampled-before,
                      train_seconds=end-sampled, pfsp_min_wr=min(pfsp_rates), pfsp_mean_wr=sum(pfsp_rates)/len(pfsp_rates),
                      skill_rate=(sum(cmd_counts[2:]) / cmd_total) if cmd_total else 0.0,
                      roster_ent_min=min(ents) if ents else 0.0,
                      roster_ent_max=max(ents) if ents else 0.0,
                      roster_bce_max=max(bces) if bces else 0.0,
                      roster_wr_std=float(np.std(cross_wrs)) if len(cross_wrs) >= 2 else 0.0)
        if self.device.type == "cuda":
            result["cuda_peak_allocated_mib"] = torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
            result["cuda_reserved_mib"] = torch.cuda.memory_reserved(self.device) / (1024 ** 2)
        return result, rollout.tactics

    def policy_payload(self):
        return dict(version=CHECKPOINT_VERSION, update=self.update, ema=cpu_weights(self.ema),
                    config=asdict(self.cfg), spec=self.spec, kind="mirror-policy",
                    champions=list(spec_champions(self.spec)))

    def state(self):
        age = torch.from_numpy(self.age.copy())
        payload = self.policy_payload() | dict(
            kind="mirror-training", net=cpu_weights(self.net), optim=deepcopy(self.optimizer.state_dict()), pool=self.pool,
            recent=list(self.recent), archive=list(self.archive), active_roster=list(self.active_roster),
            pfsp_outcomes={key: list(scores) for key, scores in self.pfsp_outcomes.items()},
            assignment=torch.from_numpy(self.assignment.copy()), native=self.batch.state(),
            age=age, prefix_packed=_pack_prefix(self.prefix, self.age),
            hidden=self.h.to("cpu", copy=True), seed=self.seed, grad_steps=self.grad_steps, lr_scale=self.lr_scale,
            magnet_ready=self.magnet_ready, magnet_keys=list(self.magnet_keys),
            magnet_window=[cpu_weights(model) for model in self.magnet_window],
            hidden_mag_window=[h.to("cpu", copy=True) for h in self.h_mag_window],
            numpy_rng=self.rng.bit_generator.state, torch_rng=torch.get_rng_state(), generator=self.generator.get_state(),
            cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        )
        if self.magnet:
            payload.update(magnet=cpu_weights(self.magnet), hidden_mag=self.h_mag.to("cpu", copy=True))
        if self.critic:
            payload.update(critic=cpu_weights(self.critic), critic_optim=deepcopy(self.critic_optimizer.state_dict()),
                           prefix_priv_packed=_pack_prefix(self.prefix_priv, self.age),
                           hidden_critic=self.h_critic.to("cpu", copy=True))
        return payload

    def restore(self, data):
        if data.get("kind") != "mirror-training":
            raise ValueError("Unsupported training checkpoint")
        if data.get("version") != CHECKPOINT_VERSION:
            raise ValueError(f"Training checkpoint version is incompatible. Expected v{CHECKPOINT_VERSION}")

        def normalized(spec):
            specs = (spec,) if isinstance(spec, dict) else spec
            return tuple({"champion": "aatrox"} | item for item in specs)

        try:
            config = data["config"]
            Recipe(**config).validate()
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid checkpoint recipe") from exc
        same_spec = normalized(data["spec"]) == normalized(self.spec)
        if config != asdict(self.cfg) or not same_spec or data["seed"] != self.seed:
            raise ValueError("Checkpoint recipe, game specification, and seed must match")
        age = data["age"].numpy().copy()
        if age.shape != self.age.shape or np.any((age < 0) | (age > self.prefix["global_feat"].shape[1])):
            raise ValueError("Invalid training prefix ages")

        self.update, self.grad_steps = data["update"], data["grad_steps"]
        self.lr_scale, self.magnet_ready = data["lr_scale"], data["magnet_ready"]
        self.net.load_state_dict(data["net"])
        self.ema.load_state_dict(data["ema"])
        self.optimizer.load_state_dict(deepcopy(data["optim"]))
        if self.magnet:
            self.magnet.load_state_dict(data["magnet"])
            self.h_mag = data["hidden_mag"].to(self.device)
        self.magnet_keys = list(data["magnet_keys"])
        self.magnet_window, self.h_mag_window = [], []
        for weights, hidden in zip(data["magnet_window"], data["hidden_mag_window"], strict=True):
            self.magnet_window.append(self.frozen_model(weights))
            self.h_mag_window.append(hidden.to(self.device))
        if self.critic:
            self.critic.load_state_dict(data["critic"])
            self.critic_optimizer.load_state_dict(deepcopy(data["critic_optim"]))
            _restore_prefix(self.prefix_priv, data["prefix_priv_packed"], age)
            self.h_critic = data["hidden_critic"].to(self.device)
        self.batch.restore(data["native"])
        self.assignment = data["assignment"].numpy().copy()
        self.age = age
        _restore_prefix(self.prefix, data["prefix_packed"], age)
        self.h = data["hidden"].to(self.device)
        self.pool = {key: {name: value.to("cpu", copy=True) for name, value in weights.items()}
                     for key, weights in data["pool"].items()}
        self.active_models.clear()
        self.recent = deque(data["recent"], maxlen=self.cfg.pool_size)
        self.archive = list(data["archive"])
        self.active_roster = list(data["active_roster"])
        self.pfsp_outcomes = {key: deque(scores, maxlen=PFSP_WINDOW) for key, scores in data["pfsp_outcomes"].items()}
        self.rng.bit_generator.state = data["numpy_rng"]
        torch.set_rng_state(data["torch_rng"])
        self.generator.set_state(data["generator"])
        if data["cuda_rng"] is not None and self.device.type == "cuda":
            torch.cuda.set_rng_state(data["cuda_rng"], self.device)
