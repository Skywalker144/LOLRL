"""Single-epoch recurrent self-play with analytic KL and clipped importance ratios."""
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .arena import Cmd, NUM_CMDS, NUM_DIRS, NUM_DISTS
from .policy import chosen, divergence, entropy, logs, logp, logp_heads, uniform_divergence

MAGNET_MODES = ("uniform", "emagnet_fwd", "emagnet_rev", "window_fwd", "window_rev", "mix_rev")


def parse_spans(spec: str) -> tuple[float, ...]:
    message = "magnet_spans must be a comma-separated list of strictly increasing fractions in (0, 1]"
    try:
        spans = tuple(float(part) for part in spec.split(","))
    except (AttributeError, ValueError) as exc:
        raise ValueError(message) from exc
    if not all(0 < span <= 1 for span in spans) or any(a >= b for a, b in zip(spans, spans[1:])):
        raise ValueError(message)
    return spans


@dataclass
class Recipe:
    envs: int = 512
    threads: int = 12
    width: int = 256
    layers: int = 2
    entity_dim: int = 128
    chunk: int = 64
    chunks: int = 2
    minibatch: int = 128
    lr: float = 0.00035
    lr_floor: float = 0.1
    anneal: int = 1500
    kl_target_low: float = 0.002
    kl_target_high: float = 0.012
    kl_lr_up: float = 1.03
    kl_lr_down: float = 0.95
    lr_scale_min: float = 0.15
    lr_scale_max: float = 1.2
    beta: float = 0.06
    alpha: float = 0.03
    alpha_dir: float = 0.006
    alpha_dist: float = 0.008
    alpha_tail: float = 0.001
    magnet_mode: str = "mix_rev"
    magnet_spans: str = "0.5,0.75,0.9"
    magnet_ema: float = 0.9997
    magnet_weight: float = 0.03
    magnet_warmup: int = 50
    magnet_window: int = 3
    magnet_interval: int = 50
    entropy_floor: float = 0.0
    entropy_barrier: float = 0.5
    target_ent_cmd: float = 0.22
    target_ent_move: float = 0.45
    target_ent_skill: float = 0.15
    target_ent_dist: float = 0.15
    adv_lambda: float = 0.96
    value_lambda: float = 0.99
    delta: float = 0.01
    epsilon_max: float = 2.
    ppo_clip: float = 0.2
    algo: str = "ripo_factored"
    value_weight: float = 0.5
    privileged_critic: bool = True
    critic_width: int = 256
    critic_lr_scale: float = 1.0
    auxiliary_weight: float = 0.1
    grad_clip: float = 1.
    filter_quantile: float = 0.
    ema: float = 0.999
    ema_warmup: bool = True
    historical: float = 0.40
    snapshot_every: int = 50
    pool_size: int = 6
    pfsp: bool = True
    pfsp_power: float = 2.0
    archive_every: int = 100
    archive_size: int = 64
    active_opponents: int = 6
    aim_bias: float = 1.1
    bf16: bool = True
    compile: bool = False
    timeout_value: float = -1.0
    kill_time_bonus: float = 0.0

    def validate(self):
        if min(self.envs, self.threads, self.width, self.chunk, self.chunks, self.minibatch, self.anneal,
               self.snapshot_every, self.pool_size, self.critic_width, self.archive_every) < 1 \
                or self.layers not in (1, 2, 3) or self.entity_dim < 4 or self.entity_dim % 4 or self.archive_size < 0:
            raise ValueError("Invalid training dimensions")
        if type(self.active_opponents) is not int or self.active_opponents < 1:
            raise ValueError("active_opponents must be a positive integer")
        if not (0 <= self.adv_lambda <= 1 and 0 <= self.value_lambda <= 1
                and 0 <= self.filter_quantile < 1 and 0 <= self.ema < 1
                and 0 <= self.historical <= 1 and self.algo in ("ripo", "ppo", "ripo_factored")
                and self.magnet_mode in MAGNET_MODES
                and 0 <= self.magnet_ema < 1 and 0 <= self.magnet_weight < math.inf
                and 0 <= self.entropy_floor < math.inf and 0 < self.critic_lr_scale < math.inf
                and 0 <= self.pfsp_power < math.inf
                and self.lr > 0 and 0 < self.lr_floor <= 1 and self.grad_clip > 0
                and self.delta > 0 and self.epsilon_max > 0 and 0 < self.ppo_clip < 1):
            raise ValueError("Invalid training coefficients")
        if not all(0 <= alpha < math.inf for alpha in (self.alpha, self.alpha_dir, self.alpha_dist, self.alpha_tail)):
            raise ValueError("Alpha coefficients must be finite and nonnegative")
        if any(type(value) is not int or value < minimum for value, minimum in
               ((self.magnet_warmup, 0), (self.magnet_window, 1), (self.magnet_interval, 1))):
            raise ValueError("Invalid magnet warmup, window or interval")
        parse_spans(self.magnet_spans)
        if not 0 <= self.entropy_barrier < math.inf:
            raise ValueError("entropy_barrier must be finite and nonnegative")
        for head, size in (("cmd", NUM_CMDS), ("move", NUM_DIRS), ("skill", NUM_DIRS), ("dist", NUM_DISTS)):
            field = f"target_ent_{head}"
            if not 0 <= getattr(self, field) <= math.log(size):
                raise ValueError(f"{field} must be in [0, log({size})]")
        if not (0 <= self.kl_target_low < math.inf and 0 <= self.kl_target_high < math.inf
                and (self.kl_target_high == 0 or self.kl_target_low <= self.kl_target_high)
                and 1 <= self.kl_lr_up < math.inf and 0 < self.kl_lr_down <= 1
                and 0 < self.lr_scale_min <= 1 <= self.lr_scale_max < math.inf):
            raise ValueError("Invalid adaptive learning rate coefficients")
        if not (self.timeout_value == -1.0 or 0.0 <= self.timeout_value <= 1.0):
            raise ValueError("timeout_value must be -1.0 or in [0.0, 1.0]")
        if not 0.0 <= self.kill_time_bonus < 1.0:
            raise ValueError("kill_time_bonus must be in [0.0, 1.0)")
        return self

    def schedule(self, i):
        progress = min(i / (self.anneal - 1), 1.) if self.anneal > 1 else 1.
        weight = .5 * (1 + math.cos(math.pi * progress))
        if self.magnet_mode == "uniform" or i < self.magnet_warmup:
            starts = (self.alpha, self.alpha_dir, self.alpha_dist)
            tails = tuple(min(self.alpha_tail, x) for x in starts)
            alphas = tuple(tail + (x - tail) * weight for x, tail in zip(starts, tails))
        else:
            dir_ratio = self.alpha_dir / self.alpha if self.alpha > 0 else 0.
            dist_ratio = self.alpha_dist / self.alpha if self.alpha > 0 else 0.
            alphas = (self.magnet_weight, self.magnet_weight * dir_ratio, self.magnet_weight * dist_ratio)
        return self.lr * (self.lr_floor + (1 - self.lr_floor) * weight), alphas


def lambda_returns(values, scores, done, lam):
    """Undiscounted truncated lambda returns with soft terminal W/D/L labels."""
    # The lower triangular recurrence is small, and evaluating it on CPU
    # avoids hundreds of synchronized tiny GPU launches per rollout.
    out = np.empty_like(scores, dtype=np.float32)
    end = values[-1].copy()
    for t in range(len(scores) - 1, -1, -1):
        end = np.where(done[t], scores[t], (1 - lam) * values[t + 1] + lam * end)
        out[t] = end
    return out


def auxiliary_targets(hp, done, horizon=12):
    """Short-future and terminal/bootstrapped health-difference targets."""
    t = np.arange(len(done))[:, None]
    end = np.minimum.accumulate(np.where(done, t, len(done))[::-1], axis=0)[::-1]
    take = np.minimum(np.minimum(end, len(done) - 1), t + horizon)
    short = np.take_along_axis(hp, take[..., None], axis=0)
    final = np.take_along_axis(hp, np.minimum(end, len(done) - 1)[..., None], axis=0)
    valid = np.broadcast_to((end < len(done))[..., None], final.shape)
    return np.stack((short, final), axis=-1), valid


def segments(chunk_ids, done, chunk_len):
    """Pack each episode fragment independently, preserving chunk start state."""
    starts, ends, seats, initial = [], [], [], []
    for chunk, seat in chunk_ids:
        lo = chunk * chunk_len
        hi = lo + chunk_len
        breaks = np.flatnonzero(done[lo:hi - 1, seat]) + lo + 1
        for index, (a, b) in enumerate(zip(np.r_[lo, breaks], np.r_[breaks, hi])):
            starts.append(a)
            ends.append(b)
            seats.append(seat)
            initial.append(chunk if index == 0 else -1)
    length = np.asarray(ends) - starts
    grid = np.arange(length.max())[:, None]
    return (np.minimum(grid + starts, np.asarray(ends) - 1), np.asarray(seats),
            grid < length, np.asarray(initial))


def masked_mean(values, mask):
    return (values * mask).sum() / mask.sum().clamp_min(1)


def clipped_surrogate(dist, old, action, advantage, obs, cfg):
    if cfg.algo == "ripo_factored":
        log_new, active = logp_heads(dist, action, obs)
        log_old, _ = logp_heads(old, action, obs)
        ratio = (log_new - log_old).clamp(-20., 20.).exp()
        epsilon = (2 * cfg.delta * (-log_old).clamp_max(40.).exp()).sqrt().clamp_max(cfg.epsilon_max)
        clipped = ratio.clamp(1 - epsilon, 1 + epsilon)
        surplus = torch.minimum(advantage[..., None] * ratio, advantage[..., None] * clipped)
        per_action = (surplus * active).sum(-1)
        return per_action, (((ratio - 1).abs() > epsilon) & active).any(-1).float()

    log_new, log_old = logp(dist, action, obs), logp(old, action, obs)
    ratio = (log_new - log_old).clamp(-20., 20.).exp()
    epsilon = (cfg.delta * (-log_old).clamp_max(40.).exp()).sqrt().clamp_max(cfg.epsilon_max)
    if cfg.algo == "ppo":
        epsilon = torch.full_like(epsilon, cfg.ppo_clip)
    clipped = ratio.clamp(1 - epsilon, 1 + epsilon)
    return torch.minimum(advantage * ratio, advantage * clipped), ((ratio - 1).abs() > epsilon).float()


def objective(new_logits, value, aux, old_logits, action, obs, advantage, target,
              aux_target, aux_valid, belief, belief_cast, active, selected, cfg, alphas, magnet=None):
    legal = obs["legal_cmd"]
    dist, old = logs(new_logits, legal), logs(old_logits, legal)
    surplus, clipped_mask = clipped_surrogate(dist, old, action, advantage, obs, cfg)
    policy_loss = -masked_mean(surplus, selected)
    bce = masked_mean(F.binary_cross_entropy_with_logits(value, target, reduction="none"), active)
    aux_hp = aux_belief = value.new_zeros(())
    if aux is not None:
        short = masked_mean((aux.hp[..., 0] - aux_target[..., 0]).square(), active)
        final = masked_mean((aux.hp[..., 1] - aux_target[..., 1]).square(), active & aux_valid)
        aux_hp = (short + final) / 2
        position = F.smooth_l1_loss(aux.position, belief[..., :2], reduction="none").mean(-1)
        velocity = F.smooth_l1_loss(aux.velocity, belief[..., 2:], reduction="none").mean(-1)
        cast = F.cross_entropy(aux.cast.reshape(-1, NUM_CMDS), belief_cast.long().reshape(-1),
                               reduction="none").reshape_as(value)
        aux_belief = masked_mean(position + velocity + cast, active)
    use_magnet = cfg.magnet_mode != "uniform" and magnet is not None
    effective_mode = cfg.magnet_mode if use_magnet else "uniform"
    kl, magnets, entropies = divergence(dist, old, obs, action, magnet, effective_mode)
    kl = masked_mean(kl, active)
    magnets = tuple(masked_mean(m, active) for m in magnets)
    mean_entropies = tuple(masked_mean(e, active) for e in entropies)
    loss = policy_loss + cfg.value_weight * bce + cfg.auxiliary_weight * (aux_hp + aux_belief) + cfg.beta * kl \
        + sum(a * k for a, k in zip(alphas, magnets))
    zero = value.new_zeros(())
    ema_kl = sum(magnets) if use_magnet else zero
    barrier = zero
    if use_magnet and cfg.entropy_barrier > 0:
        cmd_probs = dist.cmd.exp().detach()
        h_cmd = masked_mean(entropies[0], active)
        move_w = cmd_probs[..., Cmd.MOVE] * obs["uses_dir"][..., Cmd.MOVE]
        move_share = masked_mean(move_w, active)
        dir_entropy = entropy(dist.direction)
        h_move = masked_mean(dir_entropy[..., Cmd.MOVE] * move_w, active) / move_share.clamp_min(1e-6)
        skill_mask = obs["uses_dir"].clone()
        skill_mask[..., Cmd.MOVE] = False
        skill_w = cmd_probs * skill_mask
        skill_share = masked_mean(skill_w.sum(-1), active)
        h_skill = masked_mean((dir_entropy * skill_w).sum(-1), active) / skill_share.clamp_min(1e-6)
        dist_active = active & chosen(obs["uses_dist"], action[..., 0].long())
        dist_count = dist_active.sum()
        dist_share = dist_count / active.sum().clamp_min(1)
        h_dist = (entropy(dist.distance) * dist_active).sum() / dist_count.clamp_min(1)
        barrier = (
            F.relu(cfg.target_ent_cmd - h_cmd).square()
            + torch.where(move_share > 1e-6, move_share * F.relu(cfg.target_ent_move - h_move).square(), zero)
            + torch.where(skill_share > 1e-6, skill_share * F.relu(cfg.target_ent_skill - h_skill).square(), zero)
            + torch.where(dist_count > 0, dist_share * F.relu(cfg.target_ent_dist - h_dist).square(), zero)
        )
        loss = loss + cfg.entropy_barrier * barrier
    if use_magnet and cfg.entropy_floor > 0:
        distance_active = chosen(obs["uses_dist"], action[..., 0].long())
        floor = uniform_divergence(dist.cmd, obs, entropies, distance_active)
        floor_weights = (1., cfg.alpha_dir / cfg.alpha, cfg.alpha_dist / cfg.alpha) if cfg.alpha > 0 else (1., 1., 1.)
        loss = loss + cfg.entropy_floor * sum(w * masked_mean(f, active) for w, f in zip(floor_weights, floor))
    movement = action[..., 0] <= Cmd.MOVE
    metrics = dict(loss=loss, policy_loss=policy_loss, value_bce=bce, aux_hp=aux_hp, aux_belief=aux_belief,
                   anchor_kl=kl, clip_move=masked_mean(clipped_mask, active & movement),
                   clip_skill=masked_mean(clipped_mask, active & ~movement), magnet_ema_kl=ema_kl,
                   entropy_barrier=barrier, filter_retained=selected.sum()/active.sum().clamp_min(1))
    for name, k, ent in zip(("cmd", "dir", "dist"), magnets, mean_entropies):
        metrics[f"magnet_{name}"] = k
        metrics[f"entropy_{name}"] = ent
    return loss, metrics
