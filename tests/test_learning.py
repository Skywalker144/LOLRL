import itertools
import json
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from ataraxos.arena import (ACTION_FIELDS, Batch, CHAMPIONS, Cmd, FIELDS, MAX_ENTITIES, METRICS, NUM_CMDS,
                            NUM_DIRS, NUM_DISTS, NUM_ENTITY_KINDS, OBS_SHAPES, ROOT, SEAT_METRICS,
                            load_champion, load_spec, select_obs)
from ataraxos import monitoring
from ataraxos.artifacts import append, rows, save, write_json
from ataraxos.bots import BOTS, actions
from ataraxos.evaluation import evaluate, global_elo, load_model, paired_openings, replay, select_eval_opponents, wilson
from ataraxos.learning import Recipe, clipped_surrogate, lambda_returns, objective, parse_spans, segments
from ataraxos.policy import (ActionHead, ActionLogits, Policy, PrivilegedCritic, chain_kl, divergence, entropy, logs, logp,
                             logp_heads, mix_magnets, reset_hidden)
from ataraxos.trainer import CHECKPOINT_VERSION, Trainer, terminal_rewards

torch.set_num_threads(1)

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device unavailable"))]


@pytest.fixture(autouse=True)
def _deterministic_cuda_in_tests(request):
    if request.node.callspec.params.get("device") != "cuda" if hasattr(request.node, "callspec") else True:
        yield
        return
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(False)
TIMING_METRICS = {"sample_s", "train_s", "sample_seconds", "train_seconds",
                  "cuda_peak_allocated_mib", "cuda_reserved_mib"}


def assert_finite_metrics(metrics):
    assert all(v is None or np.isfinite(v).all() for v in metrics.values())


def synthetic_obs(*shape, random=True, privileged=False):
    obs = {}
    for key, tail in OBS_SHAPES.items():
        if not privileged and key in ("privileged_feat", "belief_target", "belief_cast"):
            continue
        if key.endswith("_feat"):
            obs[key] = torch.randn(*shape, *tail) if random else torch.zeros(*shape, *tail)
        else:
            dtype = torch.bool if key == "entity_mask" or key in ACTION_FIELDS else torch.uint8
            obs[key] = torch.zeros(*shape, *tail, dtype=dtype)
    obs["legal_cmd"].fill_(True)
    obs["uses_dir"][..., [Cmd.MOVE, Cmd.Q, Cmd.W, Cmd.E, Cmd.FLASH]] = True
    obs["uses_dist"][..., [Cmd.E, Cmd.FLASH]] = True
    return obs


def make_logits(*shape):
    return ActionLogits(torch.randn(*shape, NUM_CMDS), torch.randn(*shape, NUM_CMDS, NUM_DIRS),
                        torch.randn(*shape, NUM_DISTS))


def test_exact_command_direction_kl_and_sampled_distance_conditionals():
    torch.manual_seed(4)
    obs = synthetic_obs()
    legal = obs["legal_cmd"]
    legal[[Cmd.ATTACK, Cmd.W]] = False
    a, b, u = (logs(x, legal) for x in (make_logits(), make_logits(), ActionLogits(*(x * 0 for x in make_logits()))))
    pairs = torch.tensor([(c, d, 0) for c in range(NUM_CMDS) if legal[c]
                          for d in range(NUM_DIRS if obs["uses_dir"][c] else 1)])
    no_dist = obs | {"uses_dist": torch.zeros_like(legal)}
    pa, pb, pu = (logp(ActionLogits(*(x.expand(len(pairs), *x.shape) for x in dist)), pairs,
                       {k: v.expand(len(pairs), -1) for k, v in no_dist.items() if k in ACTION_FIELDS})
                  for dist in (a, b, u))

    active = torch.tensor([Cmd.E, 2, 0])
    inactive = torch.tensor([Cmd.ATTACK, 0, 0])
    anchor, magnets, ent = divergence(a, b, obs, inactive)
    assert pa.exp().sum().item() == pytest.approx(1, abs=1e-6)
    assert anchor.item() == pytest.approx((pa.exp() * (pa-pb)).sum().item(), abs=1e-6)
    assert sum(magnets).item() == pytest.approx((pa.exp() * (pa-pu)).sum().item(), abs=1e-6)
    assert sum(ent).item() == pytest.approx(-(pa.exp() * pa).sum().item(), abs=1e-6)
    _, forward, _ = divergence(a, b, obs, inactive, b, "emagnet_fwd")
    _, reverse, _ = divergence(a, b, obs, inactive, b, "emagnet_rev")
    assert sum(forward).item() == pytest.approx((pb.exp() * (pb - pa)).sum().item(), abs=1e-6)
    assert sum(reverse).item() == pytest.approx(anchor.item(), abs=1e-6)
    full, cond, ent_dist = divergence(a, b, obs, active, b, "emagnet_rev")
    assert cond[2] > 0 and ent_dist[2] > 0
    torch.testing.assert_close(full - anchor, cond[2])
    zero, same, _ = divergence(a, a, obs, active, a, "emagnet_fwd")
    assert zero == 0 and all(value == 0 for value in same)


def test_direction_projection_initializes_skill_aim_and_separates_command_gradients():
    width, aim_bias = 16, 1.1
    head = ActionHead(width, aim_bias)
    _, direction, _ = head.first_two(torch.zeros(width))
    torch.testing.assert_close(direction[:Cmd.Q], torch.zeros(Cmd.Q, NUM_DIRS), atol=0, rtol=0)
    skill_bias = (torch.arange(NUM_DIRS) * (math.tau / NUM_DIRS)).cos() * aim_bias
    torch.testing.assert_close(direction[Cmd.Q:], skill_bias.expand(NUM_CMDS - Cmd.Q, -1))

    _, direction, _ = head.first_two(torch.ones(width))
    for cmd in (Cmd.MOVE, Cmd.Q):
        loss = -direction[cmd].log_softmax(-1)[0]
        grad, = torch.autograd.grad(loss, head.direction.weight, retain_graph=cmd == Cmd.MOVE)
        grad_by_cmd = grad.reshape(NUM_CMDS, NUM_DIRS, width)
        assert grad_by_cmd.ne(0).any(dim=(1, 2)).tolist() == [i == cmd for i in range(NUM_CMDS)]


def test_autoregressive_distance_matches_sampled_pair_and_ignores_unused_parameters():
    torch.manual_seed(21)
    model = Policy(width=16, entity_dim=16)
    obs = synthetic_obs(1, 32)
    obs["legal_cmd"].zero_()
    obs["legal_cmd"][..., :16, Cmd.E] = True
    obs["legal_cmd"][..., 16:, Cmd.NOOP] = True
    trunk, _, _, _ = model(obs, model.initial(32, "cpu"))
    action, sampled = model.sample(trunk, obs, torch.Generator().manual_seed(8))
    rebuilt = model.action_logits(trunk, action)
    torch.testing.assert_close(sampled, rebuilt)
    assert (action[..., :16, 0] == Cmd.E).all() and not action[..., 16:, :].any()
    changed = action.clone()
    changed[..., 1] = (changed[..., 1] + 1) % NUM_DIRS
    assert not torch.equal(model.action_logits(trunk, changed).distance, sampled.distance)
    head, active = logp_heads(logs(rebuilt, obs["legal_cmd"]), action, obs)
    assert active[..., :16, :].all()
    assert not active[..., 16:, 1:].any()
    assert not head[..., 16:, 1:].any()


def test_factored_ripo_gradient_at_reference_and_independent_clipping():
    torch.manual_seed(17)
    obs = synthetic_obs(4)
    legal = obs["legal_cmd"]
    actions = torch.tensor([[Cmd.ATTACK, 0, 0], [Cmd.Q, 1, 0], [Cmd.E, 2, 1], [Cmd.FLASH, 15, 1]])
    advantage = torch.tensor([.5, -.2, -.8, 1.7])
    proposal = ActionLogits(*(x.requires_grad_() for x in make_logits(4)))
    current = logs(proposal, legal)
    old = logs(ActionLogits(*(x.detach() for x in proposal)), legal)
    joint, _ = clipped_surrogate(current, old, actions, advantage, obs, Recipe(algo="ripo"))
    factored, _ = clipped_surrogate(current, old, actions, advantage, obs, Recipe())
    gradients = torch.autograd.grad(factored.sum(), proposal, retain_graph=True)
    assert all(torch.count_nonzero(gradient) for gradient in gradients)
    torch.testing.assert_close(torch.autograd.grad(joint.sum(), proposal), gradients)

    diffuse = ActionLogits(*(torch.zeros_like(x) for x in proposal))
    proposal = ActionLogits(*(x.clone() for x in diffuse))
    proposal.cmd[:, Cmd.E] = proposal.direction[:, Cmd.E, 0] = proposal.distance[:, 0] = 9.
    actions[:] = torch.tensor([Cmd.E, 0, 0])
    cfg = Recipe(delta=.01)
    current, old = logs(proposal, legal), logs(diffuse, legal)
    factored, clipped = clipped_surrogate(current, old, actions, torch.ones(4), obs, cfg)
    expected = sum(1. + (2 * cfg.delta * choices) ** .5 for choices in (NUM_CMDS, NUM_DIRS, NUM_DISTS))
    torch.testing.assert_close(factored, torch.full((4,), expected))
    assert clipped.bool().all()
    actions[:] = torch.tensor([Cmd.ATTACK, 0, 0])
    factored, _ = clipped_surrogate(current, old, actions, torch.ones(4), obs, cfg)
    joint, _ = clipped_surrogate(current, old, actions, torch.ones(4), obs, Recipe(algo="ripo"))
    torch.testing.assert_close(factored, joint)


def test_undiscounted_returns_respect_draw_termination_and_bootstrap():
    v = np.array([[.1,.1], [.1,.2], [.1,.3], [.1,.4], [.1,.5]], np.float32)
    s = np.array([[1,0], [1,0], [.5,0], [0,.5]], np.float32)
    d = np.array([[0,0], [1,0], [1,0], [0,0]], bool)
    result = lambda_returns(v,s,d,1)
    np.testing.assert_allclose(result, [[1,.5],[1,.5],[.5,.5],[.1,.5]])
    np.testing.assert_allclose(lambda_returns(v,s,d,0), [[.1,.2],[1,.3],[.5,.4],[.1,.5]])


@pytest.mark.parametrize("field, value", [
    ("timeout_value", -.5), ("timeout_value", 1.01), ("timeout_value", np.nan),
    ("kill_time_bonus", -.1), ("kill_time_bonus", 1.), ("kill_time_bonus", np.inf),
])
def test_recipe_rejects_invalid_terminal_reward_parameters(field, value):
    with pytest.raises(ValueError, match=field):
        Recipe(**{field: value}).validate()


def test_terminal_rewards_preserve_default_scores_and_shape_completed_matches():
    done = np.array([False, True, True, True, True, True, True, True, True])
    outcome = np.array([np.nan, 1., .5, 1., 0., .5, 1., 0., 1.], dtype=np.float32)
    stats = np.zeros((len(done), len(METRICS)))
    stats[:, METRICS.index("kill")] = [1, 0, 0, 1, 1, 1, 1, 1, 1]
    stats[:, METRICS.index("duration")] = [np.nan, 60., 60., 0., 30., 30., 60., 90., -1.]

    legacy = terminal_rewards(done, outcome, stats, 60., Recipe().validate())
    np.testing.assert_array_equal(legacy, [[0., 1., .5, 1., 0., .5, 1., 0., 1.],
                                           [0., 0., .5, 0., 1., .5, 0., 1., 0.]])
    cfg = Recipe(timeout_value=0.0, kill_time_bonus=0.1).validate()
    s0, s1 = terminal_rewards(done, outcome, stats, 60., cfg)
    assert s0.dtype == s1.dtype == np.float32
    np.testing.assert_allclose(s0, [0., 0., 0., 1., 0., .475, .90, 0., 1.])
    np.testing.assert_allclose(s1, [0., 0., 0., 0., .95, .475, 0., .90, 0.])
    payoffs = terminal_rewards(done, outcome, stats, 60., Recipe(timeout_value=1.0).validate())
    np.testing.assert_array_equal(np.asarray(payoffs)[:, 1:3], np.ones((2, 2)))


@pytest.mark.parametrize("layers", [1, 2, 3])
def test_lstm_chunk_shuffle_and_per_seat_reset(layers):
    torch.manual_seed(42)
    model = Policy(width=16, layers=layers, entity_dim=16)
    t, s = 12, 3
    obs = synthetic_obs(t, s)
    done = np.zeros((t,s),dtype=bool)
    done[1,0] = done[4,1] = done[3,2] = done[6,2] = done[11,0] = True
    h = model.initial(s, "cpu")
    h0, frames = [], []
    for i in range(t):
        if i % 4 == 0:
            h0.append(h)
        _, v, _, h = model(select_obs(obs, slice(i, i+1)), h)
        frames.append(v[0])
        h = reset_hidden(h, torch.from_numpy(done[i]))
        assert torch.count_nonzero(h[:, :, done[i]]) == 0
    grids = [(chunk, seat) for seat in (2,1,0) for chunk in (1,0,2)]
    tt, ss, valid, starts = segments(grids, done, 4)
    cached = torch.stack(h0)[starts.clip(min=0), :, :, ss].permute(1, 2, 0, 3)
    cached = reset_hidden(cached, torch.from_numpy(starts < 0))
    _, out, _, _ = model(select_obs(obs, (tt, ss)), cached)
    torch.testing.assert_close(out[valid], torch.stack(frames)[tt,ss][valid])
    independent = torch.cat([model(select_obs(obs, (slice(j), slice(i, i+1))), model.initial(1, "cpu"))[-1]
                             for i, j in enumerate((7,5,9))], dim=2)
    lengths = torch.tensor([7, 5, 9])
    for key in ("global_cats", "fighter_cats", "entity_cats"):
        obs[key][torch.arange(t)[:, None] >= lengths] = 255
    packed = model.rehydrate(obs, lengths)
    torch.testing.assert_close(packed, independent, atol=5e-7, rtol=5e-6)
    for layer in model.recurrent.layers:
        torch.testing.assert_close(layer.bias_ih_l0[16:32] + layer.bias_hh_l0[16:32], torch.ones(16))


def test_entity_attention_handles_empty_and_is_permutation_invariant_with_full_set():
    torch.manual_seed(9)
    actor = Policy(width=12, entity_dim=16)
    critic = PrivilegedCritic(width=12, entity_dim=16)
    obs = synthetic_obs(2, 3, privileged=True)
    for net in (actor, critic):
        encoded, _ = net.encoder(obs)
        assert torch.isfinite(encoded).all()
        blank = obs | {"entity_feat": obs["entity_feat"] * 0}
        torch.testing.assert_close(encoded, net.encoder(blank)[0])
    obs["entity_mask"].fill_(True)
    obs["entity_mask"][0, 0, 4:] = False
    obs["entity_cats"][..., 0] = 1
    obs["entity_cats"][..., 1] = torch.randint(1, NUM_ENTITY_KINDS, (2, 3, MAX_ENTITIES))
    order = torch.randperm(MAX_ENTITIES)
    permuted = obs | {"entity_feat": obs["entity_feat"][..., order, :],
                      "entity_cats": obs["entity_cats"][..., order, :], "entity_mask": obs["entity_mask"][..., order]}
    for net in (actor, critic):
        torch.testing.assert_close(net.encoder(obs)[0], net.encoder(permuted)[0], atol=1e-6, rtol=1e-5)


def test_privileged_critic_learns_from_immediate_input_and_rehydrates():
    torch.manual_seed(23)
    critic = PrivilegedCritic(width=12, entity_dim=16)
    immediate = synthetic_obs(4, 5, privileged=True)
    target = (immediate["global_feat"][..., 0] > 0).float()
    h = critic.initial(5, "cpu")
    optimizer = torch.optim.Adam(critic.parameters(), lr=.02)
    losses = []
    for _ in range(35):
        pred, hidden = critic(immediate, h)
        assert pred.shape == (4, 5) and hidden.shape == (2, 2, 5, 12)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(pred, target)
        losses.append(loss.item())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    assert losses[-1] < losses[0] * .2
    lengths = torch.tensor([1, 4, 3, 2, 4])
    expected = torch.cat([critic(select_obs(immediate, (slice(n), slice(i, i+1))), h[:, :, i:i+1])[1]
                          for i, n in enumerate(lengths)], dim=2)
    torch.testing.assert_close(critic.rehydrate(immediate, lengths), expected, atol=8e-7, rtol=5e-6)


@pytest.mark.parametrize("version", [1, 2, 3, 4])
def test_old_policy_and_training_versions_are_rejected(version):
    cfg = Recipe(width=8, entity_dim=8, envs=1, privileged_critic=False, magnet_mode="uniform")
    trainer = Trainer(cfg, load_spec(limit=.4), "cpu", 5)
    with pytest.raises(ValueError, match="Unsupported"):
        load_model(trainer.policy_payload() | {"version": version}, "cpu")
    with pytest.raises(ValueError, match="incompatible"):
        trainer.restore(trainer.state() | {"version": version})


@pytest.mark.parametrize("device", DEVICES)
def test_training_checkpoint_serializes_exactly_and_log_metrics_finite(tmp_path, device):
    cfg = Recipe(envs=4, width=16, layers=2, entity_dim=16, chunk=4, chunks=2, minibatch=4, threads=1,
                 historical=.8, snapshot_every=1, pool_size=1, critic_width=16, archive_every=1, archive_size=2,
                 magnet_mode="emagnet_fwd", magnet_warmup=0)
    spec = load_spec(limit=.4)
    trainer = Trainer(cfg, spec, device, 5)
    metrics, tactics = trainer.train_step()
    assert_finite_metrics(metrics)
    assert len(tactics) > 0
    assert trainer.grad_steps == 4
    for i, age in enumerate(trainer.age):
        if age:
            prefix = {key: field[i:i+1, :age].transpose(0, 1) for key, field in trainer.prefix.items()}
            with torch.no_grad(), trainer.amp():
                aligned = trainer.magnet.rehydrate(prefix, torch.tensor([age]))
            tolerance = .016 if device == "cuda" else 1e-6
            torch.testing.assert_close(trainer.h_mag[:, :, i:i+1], aligned, atol=tolerance, rtol=tolerance)
    path = tmp_path/"training.pt"
    save(path, trainer.state())
    restored = Trainer(cfg, spec, device, 5)
    restored.restore(torch.load(path, weights_only=True))
    for key in ("h", "h_mag", "h_critic"):
        torch.testing.assert_close(getattr(trainer, key), getattr(restored, key), atol=0, rtol=0)
    first, second = trainer.batch.observe(), restored.batch.observe()
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
    x, a = trainer.train_step()
    y, b = restored.train_step()
    np.testing.assert_array_equal(a,b)
    for key in x.keys() - TIMING_METRICS:
        assert x[key] == y[key]
    for name in ("net", "ema", "magnet", "critic"):
        for a, b in zip(getattr(trainer, name).parameters(), getattr(restored, name).parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert trainer.pfsp_outcomes == restored.pfsp_outcomes
    assert trainer.eligible_opponents() == restored.eligible_opponents()
    np.testing.assert_array_equal(trainer.assignment, restored.assignment)


def checkpoint_clone(trainer, path):
    save(path, trainer.state())
    clone = Trainer(trainer.cfg, trainer.spec, trainer.device, trainer.seed)
    clone.restore(torch.load(path, weights_only=True, map_location="cpu"))
    assert clone.lr_scale == trainer.lr_scale and clone.magnet_ready == trainer.magnet_ready
    source, target = ([trainer.h_mag], [clone.h_mag]) if trainer.h_mag is not None else (
        trainer.h_mag_window, clone.h_mag_window)
    for a, b in zip(source, target, strict=True):
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    return clone


def assert_same_update(trainer, clone):
    metrics, tactics = trainer.train_step()
    resumed, resumed_tactics = clone.train_step()
    assert {k: v for k, v in metrics.items() if k not in TIMING_METRICS} == {
        k: v for k, v in resumed.items() if k not in TIMING_METRICS}
    np.testing.assert_array_equal(tactics, resumed_tactics)
    assert clone.lr_scale == trainer.lr_scale and clone.magnet_ready == trainer.magnet_ready
    torch.testing.assert_close(clone.net.state_dict(), trainer.net.state_dict(), atol=0, rtol=0)
    return metrics


def assert_rehydrated(trainer, magnet, hidden):
    assert np.any(trainer.age > 0)
    expected = magnet.initial(trainer.size, trainer.device)
    with torch.no_grad(), trainer.amp():
        for seats, lengths, steps in trainer.prefix_groups(np.flatnonzero(trainer.age > 0)):
            prefix = {k: v[seats, :steps].transpose(0, 1) for k, v in trainer.prefix.items()}
            expected[:, :, seats] = magnet.rehydrate(prefix, lengths)
    torch.testing.assert_close(hidden, expected, atol=0, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["emagnet_fwd", "emagnet_rev"])
def test_emagnet_warmup_initializes_from_ema_and_resumes_at_boundary(tmp_path, device, mode):
    cfg = Recipe(envs=2, threads=1, width=8, entity_dim=8, chunk=2, chunks=1, minibatch=2,
                 historical=1., privileged_critic=False, magnet_mode=mode, magnet_warmup=2)
    trainer = Trainer(cfg, load_spec(limit=.7), device, 17)
    initial = {k: v.clone() for k, v in trainer.magnet.state_dict().items()}
    with mock.patch.object(trainer.magnet, "forward", side_effect=AssertionError("magnet ran during warmup")):
        first, _ = trainer.train_step()
        assert not trainer.magnet_ready and not trainer.h_mag.any()
        torch.testing.assert_close(trainer.magnet.state_dict(), initial, atol=0, rtol=0)
        before = checkpoint_clone(trainer, tmp_path/"before.pt")
        last_warmup = assert_same_update(trainer, before)
    for metrics in (first, last_warmup):
        assert metrics["magnet_active"] == metrics["magnet_ema_kl"] == 0
        assert metrics["alpha_cmd"] > 0 and metrics["alpha_dir"] > 0 and metrics["alpha_dist"] > 0
        assert metrics["lr_scale"] <= 1.0
    assert trainer.update == cfg.magnet_warmup and trainer.magnet_ready
    torch.testing.assert_close(trainer.magnet.state_dict(), trainer.ema.state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(trainer.h_mag, before.h_mag, atol=0, rtol=0)
    assert_rehydrated(trainer, trainer.magnet, trainer.h_mag)
    after = checkpoint_clone(trainer, tmp_path/"after.pt")
    torch.testing.assert_close(trainer.h_mag, after.h_mag, atol=0, rtol=0)
    active = assert_same_update(trainer, after)
    assert active["magnet_active"] == 1 and active["alpha_cmd"] == cfg.magnet_weight
    assert active["magnet_ema_kl"] >= 0
    torch.testing.assert_close(trainer.magnet.state_dict(), after.magnet.state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(trainer.h_mag, after.h_mag, atol=0, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["window_fwd", "window_rev"])
def test_magnet_window_capture_eviction_and_checkpoint(tmp_path, device, mode):
    cfg = Recipe(envs=2, threads=1, width=8, entity_dim=8, chunk=3, chunks=1, minibatch=2, historical=.5,
                 privileged_critic=False, magnet_mode=mode, magnet_warmup=1, magnet_interval=2, magnet_window=2)
    spec = load_spec(limit=.53)
    trainer = Trainer(cfg, spec, device, 18)
    assert not trainer.magnet_window and not trainer.magnet_ready
    assert len(Trainer(replace(cfg, magnet_warmup=0), spec, device, 18).magnet_window) == 1
    before = checkpoint_clone(trainer, tmp_path/"before.pt")
    assert assert_same_update(trainer, before)["magnet_active"] == 0
    assert trainer.magnet_ready
    first, = trainer.magnet_window
    first_weights = {k: v.clone() for k, v in first.state_dict().items()}
    torch.testing.assert_close(first_weights, trainer.ema.state_dict(), atol=0, rtol=0)
    assert_rehydrated(trainer, first, trainer.h_mag_window[0])
    trainer.train_step()
    assert trainer.magnet_window == [first]
    trainer.train_step()
    second = trainer.magnet_window[1]
    assert_rehydrated(trainer, second, trainer.h_mag_window[1])
    torch.testing.assert_close(first_weights, first.state_dict(), atol=0, rtol=0)

    clone = checkpoint_clone(trainer, tmp_path/"full.pt")
    for weights, restored in zip(trainer.magnet_window, clone.magnet_window, strict=True):
        torch.testing.assert_close(weights.state_dict(), restored.state_dict(), atol=0, rtol=0)
        assert not restored.training and all(not p.requires_grad for p in restored.parameters())
    torch.testing.assert_close(trainer.h_mag_window, clone.h_mag_window, atol=0, rtol=0)
    for _ in range(4):
        metrics = assert_same_update(trainer, clone)
        assert metrics["magnet_active"] == 1 and metrics["magnet_ema_kl"] >= 0
        torch.testing.assert_close(trainer.h_mag_window, clone.h_mag_window, atol=0, rtol=0)
        for a, b in zip(trainer.magnet_window, clone.magnet_window, strict=True):
            torch.testing.assert_close(a.state_dict(), b.state_dict(), atol=0, rtol=0)
        if trainer.update == 5:
            assert len(trainer.magnet_window) == 2 and trainer.magnet_window[0] is second
            assert_rehydrated(trainer, trainer.magnet_window[-1], trainer.h_mag_window[-1])


@pytest.mark.parametrize("mode", ["window_fwd", "window_rev", "mix_rev"])
def test_magnet_window_mixtures_are_normalized_and_have_expected_gradients(mode):
    torch.manual_seed(41)
    obs = synthetic_obs(3)
    legal = obs["legal_cmd"]
    legal[:, Cmd.W] = False
    action = torch.tensor([[Cmd.E, 2, 1], [Cmd.FLASH, 4, 2], [Cmd.ATTACK, 0, 0]])
    references = [logs(make_logits(3), legal) for _ in range(3)]
    proposal = ActionLogits(*(x.requires_grad_() for x in make_logits(3)))
    current = logs(proposal, legal)
    reverse = mode == "window_rev"
    mixture = mix_magnets(references, legal, reverse=reverse)
    assert not mixture.cmd.exp()[~legal].any()
    for head in mixture:
        torch.testing.assert_close(head.exp().sum(-1), torch.ones_like(head[..., 0]))
    _, kl, _ = divergence(current, current, obs, action, mixture, mode)
    assert all((head >= 0).all() for head in kl)
    if reverse:
        expected = logs(ActionLogits(*(torch.stack(heads).mean(0) for heads in zip(*references))), legal)
        torch.testing.assert_close(mixture, expected)
    else:
        cmd = torch.stack([ref.cmd.exp() for ref in references]).mean(0)
        joint = torch.stack([ref.cmd.exp()[..., None] * ref.direction.exp() for ref in references]).mean(0)
        torch.testing.assert_close(mixture.cmd.exp(), cmd)
        torch.testing.assert_close(mixture.cmd.exp()[..., None] * mixture.direction.exp(), joint)
        torch.testing.assert_close(mixture.distance.exp(), torch.stack([r.distance.exp() for r in references]).mean(0))
        expected = mixture
    sampled_distance = action[:, 0] != Cmd.ATTACK
    if mode == "window_fwd":
        expected_kl = torch.stack([sum(chain_kl(r, current, obs["uses_dir"], sampled_distance))
                                  for r in references]).mean(0)
    else:
        conditional = (current.direction.exp() * (current.direction - expected.direction)).sum(-1)
        expected_kl = ((current.cmd.exp() * (current.cmd - expected.cmd)).sum(-1)
                       + (current.cmd.exp() * obs["uses_dir"] * conditional).sum(-1)
                       + (current.distance.exp() * (current.distance - expected.distance)).sum(-1) * sampled_distance)
    torch.testing.assert_close(torch.autograd.grad(sum(kl).sum(), proposal, retain_graph=True),
                               torch.autograd.grad(expected_kl.sum(), proposal))

    current = logs(proposal, legal)
    frozen = ActionLogits(*(head.detach() for head in current))
    same = mix_magnets([frozen] * 3, legal, reverse=reverse)
    _, at_zero, _ = divergence(current, current, obs, action, same, mode)
    torch.testing.assert_close(sum(at_zero), torch.zeros(3), atol=2e-7, rtol=0)
    for grad in torch.autograd.grad(sum(at_zero).sum(), proposal):
        torch.testing.assert_close(grad, torch.zeros_like(grad), atol=2e-7, rtol=0)


def test_forward_magnet_window_handles_zero_mass_command():
    legal = torch.ones(NUM_CMDS, dtype=torch.bool)
    legal[Cmd.W] = False
    logits = [make_logits(), make_logits()]
    for ref in logits:
        ref.cmd[Cmd.E] = -torch.inf
    mix = mix_magnets([logs(ref, legal) for ref in logits], legal, reverse=False)
    assert torch.count_nonzero(mix.cmd.exp()[[Cmd.E, Cmd.W]]) == 0
    assert mix.direction.isfinite().all()
    torch.testing.assert_close(mix.direction.exp().sum(-1), torch.ones(NUM_CMDS))


def test_mix_rev_preserves_minority_support_and_is_mode_seeking():
    obs = synthetic_obs()
    common, rare = Cmd.ATTACK, Cmd.Q
    obs["legal_cmd"].zero_()
    obs["legal_cmd"][[common, rare]] = True
    obs["uses_dir"].zero_()
    obs["uses_dist"].zero_()
    action = torch.tensor([common, 0, 0])
    zero = ActionLogits(*(torch.zeros_like(head) for head in make_logits()))

    def reference(rare_logit):
        cmd = zero.cmd.clone()
        cmd[rare] = rare_logit
        return logs(ActionLogits(cmd, zero.direction, zero.distance), obs["legal_cmd"])

    references = [reference(-torch.inf), reference(-torch.inf), reference(0.)]
    arithmetic = mix_magnets(references, obs["legal_cmd"], reverse=False)
    geometric = mix_magnets(references, obs["legal_cmd"], reverse=True)
    assert arithmetic.cmd.exp()[rare].item() == pytest.approx(1 / 6)
    assert geometric.cmd.exp()[rare] == 0
    proposal = reference(8.)
    mix_kl = divergence(proposal, proposal, obs, action, arithmetic, "mix_rev")[1][0]
    window_kl = divergence(proposal, proposal, obs, action, geometric, "window_rev")[1][0]
    assert mix_kl < 2 and window_kl.isinf()

    cmd = zero.cmd.clone()
    cmd[rare] = -8.
    cmd.requires_grad_()
    proposal = logs(ActionLogits(cmd, zero.direction, zero.distance), obs["legal_cmd"])
    mix_kl = divergence(proposal, proposal, obs, action, arithmetic, "mix_rev")[1][0]
    forward_kl = divergence(proposal, proposal, obs, action, arithmetic, "window_fwd")[1][0]
    mix_grad = torch.autograd.grad(mix_kl, cmd, retain_graph=True)[0][rare]
    forward_grad = torch.autograd.grad(forward_kl, cmd)[0][rare]
    assert forward_grad < -.15 < -.003 < mix_grad < 0


@pytest.mark.parametrize("device", DEVICES)
def test_kl_adaptive_lr_bounds_disable_and_checkpoint(tmp_path, device):
    cfg = Recipe(envs=2, threads=1, width=8, entity_dim=8, critic_width=8, chunk=2, chunks=1, minibatch=2,
                 magnet_mode="uniform", kl_target_low=.003, kl_target_high=.012, kl_lr_up=1.25, kl_lr_down=.5,
                 lr_scale_min=.4, lr_scale_max=1.2, critic_lr_scale=2.)
    trainer = Trainer(cfg, load_spec(limit=.5), device, 5)
    trainer.adapt_lr(cfg.kl_target_high * 2)
    assert trainer.lr_scale == .5
    trainer.adapt_lr(cfg.kl_target_high * 2)
    assert trainer.lr_scale == cfg.lr_scale_min
    for kl in (cfg.kl_target_low, cfg.kl_target_high, .005):
        trainer.adapt_lr(kl)
        assert trainer.lr_scale == cfg.lr_scale_min
    trainer.adapt_lr(0.)
    assert trainer.lr_scale == .5
    for _ in range(8):
        trainer.adapt_lr(0.)
    assert trainer.lr_scale == cfg.lr_scale_max

    clone = checkpoint_clone(trainer, tmp_path/"adaptive.pt")
    expected_lr = cfg.schedule(trainer.update)[0] * cfg.lr_scale_max
    metrics = assert_same_update(trainer, clone)
    assert trainer.optimizer.param_groups[0]["lr"] == metrics["lr"] == expected_lr
    assert trainer.critic_optimizer.param_groups[0]["lr"] == expected_lr * cfg.critic_lr_scale
    assert metrics["lr_scale"] == trainer.lr_scale
    rates = [trainer.win_rate(key) for key in trainer.eligible_opponents()]
    assert metrics["pfsp_mean_wr"] == pytest.approx(np.mean(rates)) and metrics["pfsp_min_wr"] == min(rates)

    disabled = Trainer(replace(cfg, kl_target_high=0.), trainer.spec, device, 5)
    for kl in (0., .2):
        disabled.adapt_lr(kl)
        assert disabled.lr_scale == 1.
    metrics, _ = disabled.train_step()
    assert metrics["lr"] == disabled.cfg.schedule(0)[0] and metrics["lr_scale"] == 1.


@pytest.mark.parametrize("field,value", [
    ("magnet_warmup", -1), ("magnet_warmup", 2.5), ("magnet_window", 0), ("magnet_interval", True),
    ("active_opponents", 0), ("active_opponents", 1.5), ("active_opponents", True),
    ("entropy_barrier", -.1), ("entropy_barrier", math.inf), ("entropy_barrier", math.nan),
    ("kl_target_high", .001), ("kl_target_low", -1.), ("kl_lr_up", .99), ("kl_lr_down", 0.),
    ("lr_scale_min", 1.1), ("lr_scale_max", math.inf),
])
def test_recipe_rejects_invalid_magnet_and_lr_parameters(field, value):
    with pytest.raises(ValueError):
        Recipe(**{field: value}).validate()


@pytest.mark.parametrize("spec", ["", "0.5,", "0.5,,0.8", "0.7,0.5", "0.5,0.50", "0", "-0.1", "1.01", "nan", "inf"])
def test_recipe_rejects_invalid_magnet_spans(spec):
    with pytest.raises(ValueError, match="magnet_spans"):
        Recipe(magnet_spans=spec).validate()


@pytest.mark.parametrize("head,size", [("cmd", NUM_CMDS), ("move", NUM_DIRS), ("skill", NUM_DIRS), ("dist", NUM_DISTS)])
def test_recipe_validates_entropy_target_bounds(head, size):
    field = f"target_ent_{head}"
    for value in (-.01, math.nan, math.log(size) + .01):
        with pytest.raises(ValueError, match=field):
            Recipe(**{field: value}).validate()
    for value in (0., math.log(size)):
        assert getattr(Recipe(**{field: value}).validate(), field) == value


@pytest.mark.parametrize("field", ["alpha", "alpha_dir", "alpha_dist", "alpha_tail"])
def test_recipe_rejects_invalid_alpha_coefficients(field):
    for value in (-.01, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="Alpha coefficients"):
            Recipe(**{field: value}).validate()


@pytest.mark.parametrize("alpha, expected", [(.04, (.08, .02, .04)), (0., (.08, 0., 0.))])
def test_magnet_schedule_scales_heads_by_configured_command_alpha(alpha, expected):
    cfg = Recipe(alpha=alpha, alpha_dir=.01, alpha_dist=.02, magnet_weight=.08, magnet_warmup=2)
    assert cfg.schedule(0)[1] == pytest.approx((alpha, .01, .02))
    assert cfg.schedule(1) == replace(cfg, magnet_mode="uniform").schedule(1)
    assert cfg.schedule(2)[1] == pytest.approx(expected)


@pytest.mark.parametrize("alpha, floor_weights", [(.04, (1., .25, .5)), (0., (1., 1., 1.))])
def test_objective_weights_active_magnet_entropy_floor_by_head(alpha, floor_weights):
    torch.manual_seed(123)
    cfg = Recipe(alpha=alpha, alpha_dir=.01, alpha_dist=.02, entropy_floor=.12, entropy_barrier=0.,
                 beta=0., value_weight=0.)
    obs = synthetic_obs(3)
    action = torch.tensor([[Cmd.E, 0, 0], [Cmd.MOVE, 0, 0], [Cmd.FLASH, 0, 0]])
    active = torch.tensor([True, True, False])
    selected = torch.tensor([True, False, False])
    logits = make_logits(3)
    zero = torch.zeros(3)
    legal = obs["legal_cmd"]
    magnet = logs(ActionLogits(*(torch.zeros_like(head) for head in logits)), legal)
    args = (logits, zero, None, logits, action, obs, zero, zero, None, None, None, None,
            active, selected, cfg, (0., 0., 0.))
    loss, metrics = objective(*args, magnet=magnet)
    warmup_loss, _ = objective(*args)
    assert warmup_loss == 0

    def kl_to_uniform(log_probs):
        return (log_probs.exp() * (log_probs + math.log(log_probs.shape[-1]))).sum(-1)

    cmd, direction, distance = logs(logits, legal)
    expected = (kl_to_uniform(cmd)[:2].mean(),
                (cmd.exp() * obs["uses_dir"] * kl_to_uniform(direction)).sum(-1)[:2].mean(),
                kl_to_uniform(distance)[0] / 2)
    torch.testing.assert_close(loss, cfg.entropy_floor * sum(w * kl for w, kl in zip(floor_weights, expected)))
    torch.testing.assert_close(metrics["magnet_dist"], expected[2])
    torch.testing.assert_close(metrics["entropy_dist"], math.log(NUM_DISTS) / 2 - expected[2])


@pytest.mark.parametrize("head", [None, "cmd", "move", "skill", "dist", "unavailable"])
def test_entropy_hinge_penalizes_only_active_heads_below_target(head):
    cfg = Recipe(beta=0., value_weight=0.)
    obs = synthetic_obs(3)
    action = torch.tensor([[Cmd.E, 0, 0], [Cmd.MOVE, 0, 0], [Cmd.E, 0, 0]])
    active = torch.tensor([True, True, False])
    zero = torch.zeros(3)
    cmd, direction, distance = (torch.zeros_like(x) for x in make_logits(3))
    skill = obs["uses_dir"][0].clone()
    skill[Cmd.MOVE] = False
    if head == "cmd":
        cmd[:, Cmd.MOVE] = 9.
    elif head == "move":
        direction[:, Cmd.MOVE, 0] = 9.
    elif head == "skill":
        direction[:, skill, 0] = 9.
    elif head in ("dist", "unavailable"):
        distance[:, 0] = 9.
        if head == "unavailable":
            direction[..., 0] = 9.
            obs["uses_dist"].zero_()
            obs["uses_dir"].zero_()
    logits = ActionLogits(*(x.requires_grad_() for x in (cmd, direction, distance)))
    magnet = logs(ActionLogits(*(torch.zeros_like(x) for x in logits)), obs["legal_cmd"])
    args = (logits, zero, None, logits, action, obs, zero, zero, None, None, None, None,
            active, active, cfg, (0., 0., 0.))
    loss, metrics = objective(*args, magnet=magnet)
    _, warmup = objective(*args)
    assert warmup["entropy_barrier"] == 0
    gradients = torch.autograd.grad(loss, logits)
    log_cmd, log_dir, log_dist = logs(logits, obs["legal_cmd"])
    restoring = [torch.zeros_like(x, dtype=torch.bool) for x in logits]
    expected = 0.
    if head == "cmd":
        restoring[0][:2] = True
        expected = (cfg.target_ent_cmd - entropy(log_cmd[0])).square()
        assert (gradients[0][:2, Cmd.MOVE] > 0).all()
    elif head == "move":
        restoring[1][:2, Cmd.MOVE] = True
        expected = (cfg.target_ent_move - entropy(log_dir[0, Cmd.MOVE])).square() / NUM_CMDS
        assert (gradients[1][:2, Cmd.MOVE, 0] > 0).all()
    elif head == "skill":
        restoring[1][:2, skill] = True
        expected = (cfg.target_ent_skill - entropy(log_dir[0, Cmd.Q])).square() * int(skill.sum()) / NUM_CMDS
        assert (gradients[1][:2, skill, 0] > 0).all()
    elif head == "dist":
        restoring[2][0] = True
        expected = (cfg.target_ent_dist - entropy(log_dist[0])).square() / 2
        assert gradients[2][0, 0] > 0
    assert metrics["entropy_barrier"].item() == pytest.approx(float(expected.detach()) if torch.is_tensor(expected) else expected)
    torch.testing.assert_close(loss, cfg.entropy_barrier * metrics["entropy_barrier"])
    for gradient, mask in zip(gradients, restoring):
        assert torch.count_nonzero(gradient[~mask]) == 0
        assert torch.count_nonzero(gradient[mask]) == mask.sum()


def test_action_diagnostics_count_only_learner_active_heads_and_spell_distances():
    obs = synthetic_obs(8)
    action = torch.tensor([[Cmd.NOOP, 0, 0], [Cmd.MOVE, 2, 0], [Cmd.E, 0, 0], [Cmd.E, 1, 4],
                           [Cmd.E, 3, 1], [Cmd.FLASH, 2, 2], [Cmd.FLASH, 5, 1], [Cmd.E, 0, 0]])
    obs["uses_dir"][7, Cmd.E] = obs["uses_dist"][7, Cmd.E] = False
    logits = ActionLogits(*(torch.zeros_like(head) for head in make_logits(8)))
    logits.direction[1, Cmd.MOVE, 0] = math.log(NUM_DIRS - 1)
    logits.direction[2, Cmd.E, 0] = 100.
    logits.distance[2, 0] = 100.
    rollout = SimpleNamespace(obs=obs, actions=action, logits=logits,
                              learner=torch.tensor([True, True, True, True, False, True, False, True]))
    metrics = Trainer.action_diagnostics(rollout)
    move_entropy = math.log(2) + .5 * math.log(NUM_DIRS - 1)
    skill_entropy = 2 * math.log(NUM_DIRS) / 3
    assert metrics["cond_entropy_dir"] == pytest.approx((move_entropy + 3 * skill_entropy) / 4)
    assert metrics["cond_entropy_move_dir"] == pytest.approx(move_entropy)
    assert metrics["cond_entropy_skill_dir"] == pytest.approx(skill_entropy)
    assert metrics["cond_entropy_dist"] == pytest.approx(2 * math.log(NUM_DISTS) / 3)
    assert metrics["e_dist_mean"] == metrics["flash_dist_mean"] == .5
    assert metrics["e_dist_hist"] == [1, 0, 0, 0, 1]
    rollout.learner[1] = False
    assert Trainer.action_diagnostics(rollout)["cond_entropy_move_dir"] is None
    rollout.learner[2:] = False
    rollout.learner[1] = True
    assert Trainer.action_diagnostics(rollout)["cond_entropy_skill_dir"] is None
    rollout.learner[1] = False
    assert Trainer.action_diagnostics(rollout) == dict(cond_entropy_dir=None, cond_entropy_move_dir=None,
        cond_entropy_skill_dir=None, cond_entropy_dist=None, e_dist_mean=None, flash_dist_mean=None,
        e_dist_hist=[0] * NUM_DISTS)


def test_training_checkpoint_rejects_invalid_or_mismatched_recipe():
    cfg = Recipe(envs=1, width=8, entity_dim=16, threads=1, privileged_critic=False)
    trainer = Trainer(cfg, load_spec(limit=.4), "cpu", 5)
    state = trainer.state()
    for config in (None, {}, state["config"] | {"timeout_value": -.5},
                   state["config"] | {"kill_time_bonus": "0.1"}, state["config"] | {"extra": 0}):
        with pytest.raises(ValueError, match="recipe"):
            trainer.restore(state | {"config": config})
    with pytest.raises(ValueError, match="must match"):
        trainer.restore(state | {"config": state["config"] | {"timeout_value": 0.0}})


@pytest.mark.parametrize("privileged_critic", [False, True])
def test_checkpoint_packs_live_prefixes(tmp_path, privileged_critic):
    cfg = Recipe(envs=4, width=12, critic_width=10, entity_dim=16, threads=1, privileged_critic=privileged_critic)
    spec = load_spec(limit=4.)
    trainer = Trainer(cfg, spec, "cpu", 19)
    trainer.age[:] = [0, 0, 0, 0, 1, 3, 7, trainer.prefix["global_feat"].shape[1]]
    buffers = {"prefix": trainer.prefix}
    if privileged_critic:
        buffers["prefix_priv"] = trainer.prefix_priv
    for buffer in buffers.values():
        for field in buffer.values():
            field.fill_(1)
            for seat, age in zip(field, trainer.age):
                seat[:age].zero_()
                if field.is_floating_point():
                    seat[:age].uniform_(-1., 1.)

    packed = trainer.state()
    for name, buffer in buffers.items():
        assert name not in packed
        assert packed[f"{name}_packed"].keys() == buffer.keys()
        for field in packed[f"{name}_packed"].values():
            assert field.dtype == torch.uint8 and field.ndim == 1
    assert ("prefix_priv_packed" in packed) == privileged_critic
    assert not any(name.startswith("prefix") for name in trainer.policy_payload())

    path = tmp_path / "compressed.pt"
    save(path, packed)
    restored = Trainer(cfg, spec, "cpu", 19)
    restored.restore(torch.load(path, weights_only=True, mmap=True))
    np.testing.assert_array_equal(restored.age, trainer.age)
    for name, buffer in buffers.items():
        actual = getattr(restored, name)
        for key, field in buffer.items():
            for seat, age in enumerate(trainer.age):
                torch.testing.assert_close(actual[key][seat, :age], field[seat, :age], atol=0, rtol=0)
    encoded = packed["prefix_packed"] | {"fighter_feat": packed["prefix_packed"]["fighter_feat"][:-1]}
    with pytest.raises(ValueError, match="compressed"):
        restored.restore(packed | {"prefix_packed": encoded})


def test_pfsp_preserves_milestones_and_prioritizes_losing_matches():
    cfg = Recipe(envs=2, width=8, entity_dim=16, threads=1, historical=0., pool_size=1, snapshot_every=1,
                 archive_every=2, archive_size=2, privileged_critic=False)
    trainer = Trainer(cfg, load_spec(limit=.4), "cpu", 123)
    trainer.assignment[:, 0] = 0
    for update in range(1, 6):
        trainer.update = update
        trainer.snapshot()
    assert trainer.eligible_opponents() == [2, 4, 5]
    assert set(trainer.pool) == {0, 2, 4, 5}
    assert not trainer.active_models
    assert all(tensor.device.type == "cpu" for weights in trainer.pool.values() for tensor in weights.values())
    trainer.assignment[:] = [(2, -1), (-1, 5)]
    for _ in range(70):
        trainer.record_results(np.array([True, True]), np.array([1., 1.]))
    assert len(trainer.pfsp_outcomes[2]) == 64
    assert trainer.win_rate(2) < .5 < trainer.win_rate(5)
    probabilities = trainer.pfsp_weights([2, 4, 5])
    assert probabilities[0] > probabilities[1] > probabilities[2] > 0
    np.testing.assert_allclose(probabilities.sum(), 1.)
    trainer.refresh_active_roster()
    assert set(trainer.pool) == {2, 4, 5}


@pytest.mark.parametrize("size", [0, 1, 2, 8])
def test_stratified_archive_preserves_endpoints_and_balances_gaps(size):
    cfg = Recipe(envs=1, width=8, entity_dim=8, threads=1, historical=0., pool_size=1, snapshot_every=1,
                 archive_every=1, archive_size=size, privileged_critic=False)
    trainer = Trainer(cfg, load_spec(limit=.25), "cpu", 123)
    for update in range(1, 221):
        trainer.update = update
        trainer.snapshot()
        assert len(trainer.archive) == min(size, update)
        assert trainer.archive == sorted(set(trainer.archive))
        if size:
            assert trainer.archive[-1] == update
        if size >= 2:
            assert trainer.archive[0] == 1
        if update == 20:
            previous = trainer.archive.copy()
            trainer.pfsp_outcomes[update].append(.5)
            trainer.snapshot()
            assert trainer.archive == previous and list(trainer.pfsp_outcomes[update]) == [.5]
    if size == 8:
        gaps = np.diff(trainer.archive)
        assert gaps.min() >= 15 and gaps.max() <= 50


@pytest.mark.parametrize("device", DEVICES)
def test_active_opponent_roster_covers_archive_and_resumes_exactly(tmp_path, device):
    cfg = Recipe(envs=4, width=8, entity_dim=8, threads=1, chunk=2, chunks=1, minibatch=4, historical=1.,
                 pool_size=1, snapshot_every=1, archive_every=1, archive_size=8, active_opponents=2,
                 privileged_critic=False, magnet_mode="uniform")
    trainer = Trainer(cfg, load_spec(limit=.25), device, 123)
    for update in range(1, 13):
        trainer.update = update
        trainer.snapshot()
    assert trainer.active_roster == [0] and 0 not in trainer.eligible_opponents()
    previous = trainer.assignment.copy()
    trainer.collect()
    np.testing.assert_array_equal(trainer.assignment, previous)
    assert set(trainer.active_models) == {0}
    seen = set()
    for _ in range(31):
        rollout = trainer.collect()
        roster = set(trainer.active_roster)
        assert len(roster) == cfg.active_opponents
        if rollout.done.any():
            assigned = set(trainer.assignment.ravel()) - {-1}
            assert assigned <= roster and set(trainer.active_models) <= roster
            seen.update(assigned)
    assert seen == set(trainer.eligible_opponents())
    trainer.collect()
    clone = checkpoint_clone(trainer, tmp_path/"training.pt")
    assert clone.active_roster == trainer.active_roster and clone.archive == trainer.archive
    assert_same_update(trainer, clone)
    assert clone.active_roster == trainer.active_roster and clone.pfsp_outcomes == trainer.pfsp_outcomes
    np.testing.assert_array_equal(clone.assignment, trainer.assignment)


@pytest.mark.parametrize("device", DEVICES)
def test_mix_rev_uses_fresh_snapshots_and_rehydrates_only_entering_models(tmp_path, device):
    cfg = Recipe(envs=2, width=8, entity_dim=8, threads=1, chunk=1, chunks=1, minibatch=4, historical=0.,
                 pool_size=2, snapshot_every=2, archive_size=0, magnet_warmup=2, privileged_critic=False)
    spec = load_spec(limit=.7)
    trainer = Trainer(cfg, spec, device, 42)
    fallback = Trainer(replace(cfg, magnet_warmup=0), spec, device, 42)
    assert fallback.magnet_ready and fallback.magnet_keys == [0]
    torch.testing.assert_close(fallback.magnet_window[0].state_dict(), fallback.pool[0], check_device=False)
    metrics, _ = trainer.train_step()
    assert not trainer.magnet_ready and metrics["magnet_active"] == metrics["entropy_barrier"] == 0
    trainer.train_step()
    assert trainer.magnet_keys == [2] and trainer.magnet_ready
    retained, = trainer.magnet_window
    assert_rehydrated(trainer, retained, trainer.h_mag_window[0])
    with mock.patch.object(retained, "rehydrate", side_effect=AssertionError("retained magnet rehydrated")):
        with mock.patch("ataraxos.trainer.mix_magnets", wraps=mix_magnets) as mix:
            trainer.train_step()
            assert mix.call_args.kwargs == {"reverse": False}
        trainer.train_step()
    assert trainer.magnet_keys == [2, 4] and trainer.magnet_window[0] is retained
    assert_rehydrated(trainer, trainer.magnet_window[1], trainer.h_mag_window[1])
    clone = checkpoint_clone(trainer, tmp_path/"training.pt")
    assert clone.magnet_keys == trainer.magnet_keys
    for source, restored in zip(trainer.magnet_window, clone.magnet_window, strict=True):
        torch.testing.assert_close(source.state_dict(), restored.state_dict(), atol=0, rtol=0)
    assert_same_update(trainer, clone)

    trainer.update = 6
    trainer.snapshot()
    trainer.refresh_active_roster()
    assert trainer.eligible_opponents() == [4, 6] and 2 in trainer.pool and 2 in trainer.pfsp_outcomes
    trainer.refresh(capture_magnet=True)
    assert trainer.magnet_keys == [4, 6]
    assert 2 not in trainer.pool and 2 not in trainer.pfsp_outcomes


def test_desired_mix_keys_selects_proportional_spans_with_recent_tiebreaks():
    cfg = Recipe(envs=1, width=8, entity_dim=8, threads=1, historical=0., privileged_critic=False,
                 magnet_spans="0.50, 0.75,0.9")
    assert parse_spans(cfg.magnet_spans) == (.5, .75, .9)
    trainer = Trainer(cfg, load_spec(limit=.25), "cpu", 42)
    assert trainer.desired_mix_keys() == []
    for update, expected in [(50, [50]), (100, [50, 100]), (150, [100, 150]), (200, [100, 150, 200]),
                             (250, [150, 200, 250]), (300, [150, 250])]:
        trainer.update = update
        trainer.snapshot()
        assert trainer.desired_mix_keys() == expected


def test_cross_champion_training_step():
    cfg = Recipe(envs=3, width=12, critic_width=10, entity_dim=16, threads=1, chunk=4, chunks=2, minibatch=4)
    specs = [load_champion(name, limit=.35) for name in ("ahri", "jayce")]
    trainer = Trainer(cfg, specs, "cpu", 123)
    metrics, combat = trainer.train_step()
    assert metrics["priv_value_bce"] > 0 and metrics["magnet_ema_kl"] >= -1e-6
    assert_finite_metrics(metrics)
    assert len(combat) > 0
    payload = trainer.policy_payload()
    assert payload["champions"] == ["ahri", "jayce"] and payload["version"] == CHECKPOINT_VERSION
    assert "critic" not in payload and "magnet" not in payload


def test_seat_spell_counts_survive_checkpoint_and_reset():
    spec = load_spec(limit=2)
    batch = Batch(spec, 1, mirror=False)
    noop = np.zeros((1, 2, 3), dtype=np.int32)
    cast = noop.copy()
    cast[0, 0, 0] = Cmd.Q
    done, _, _, seats = batch.advance(cast, seat_stats=True)
    assert not done[0] and not seats.any()

    resumed = Batch(spec, 1, mirror=False)
    resumed.restore(batch.state())
    cast = noop.copy()
    cast[0, 1, 0] = Cmd.W
    resumed.advance(cast)
    for _ in range(12):
        resumed.advance(noop)
    cast = noop.copy()
    cast[0, 0, 0] = Cmd.R
    resumed.advance(cast)
    for _ in range(20):
        done, _, totals, seats = resumed.advance(noop, seat_stats=True)
        if done[0]:
            break
    assert done[0]
    np.testing.assert_array_equal(seats[0, :, SEAT_METRICS.index("q_cast")], [1, 0])
    np.testing.assert_array_equal(seats[0, :, SEAT_METRICS.index("w_cast")], [0, 1])
    np.testing.assert_array_equal(seats[0, :, SEAT_METRICS.index("r_cast")], [1, 0])
    assert totals[0, METRICS.index("q1_cast")] == 1
    assert totals[0, METRICS.index("w_cast")] == 1
    assert totals[0, METRICS.index("r_cast")] == 1
    for _ in range(35):
        done, _, _, seats = resumed.advance(noop, seat_stats=True)
        if done[0]:
            break
    assert done[0]
    assert not seats[0, :, :SEAT_METRICS.index("complete")].any()


def test_roster_attributes_attack_and_kill_to_the_acting_champion(monkeypatch):
    cfg = Recipe(envs=1, width=12, critic_width=10, entity_dim=16, threads=1, chunk=4, chunks=2, minibatch=4,
                 kill_time_bonus=.1, historical=0.)
    arena = {"spawn_min": 140, "spawn_max": 140, "limit": 2}
    specs = [load_spec(**arena), load_champion("darius", **arena)]
    specs[1]["stats"].update(hp=40, hp_growth=0, armor=0, armor_growth=0)
    trainer = Trainer(cfg, specs, "cpu", 123)
    obs = trainer.batch.observe()
    aatrox = int((obs["fighter_cats"][0, :, 0, FIELDS["fighter_cats"]["champion_id"]] == 0).argmax())
    attack = torch.zeros((2, 3), dtype=torch.int32)
    attack[aatrox, 0] = Cmd.ATTACK
    orders = itertools.chain([attack], itertools.repeat(torch.zeros_like(attack)))
    def scripted(net, trunk, obs, generator):
        action = next(orders)[None]
        return action, net.action_logits(trunk, action)
    monkeypatch.setattr(Policy, "sample", scripted)

    rollout = trainer.collect()
    winners = rollout.roster["champions"]["aatrox"]
    losers = rollout.roster["champions"]["darius"]
    assert (winners["aa_hits"], winners["passive_hits"], winners["kills"]) == (1, 1, 1)
    assert (losers["aa_hits"], losers["passive_hits"], losers["kills"]) == (0, 0, 0)
    assert winners["combat_games"] == losers["combat_games"] == 1
    assert rollout.tactics[0, METRICS.index("aa_hit")] == 1
    assert rollout.tactics[0, METRICS.index("kill")] == 1
    assert winners["cross_wins"] == 1.0 and losers["cross_wins"] == 0.0
    duration = rollout.tactics[0, METRICS.index("duration")]
    assert rollout.target[rollout.done[:, aatrox], aatrox].item() == pytest.approx(1.0 - .1 * duration / 2.)
    assert rollout.target[rollout.done[:, 1 - aatrox], 1 - aatrox].item() == 0.0


def test_timeout_rewards_change_rollout_targets_and_preserve_match_results(monkeypatch):
    cfg = Recipe(envs=1, width=8, entity_dim=16, threads=1, chunk=4, chunks=1, historical=0., privileged_critic=False,
                 timeout_value=0.0, kill_time_bonus=.1)
    trainer = Trainer(cfg, load_spec(limit=.25), "cpu", 5)
    trainer.assignment[0, 0] = 0
    def noop(net, trunk, obs, generator):
        action = torch.zeros((*trunk.shape[:-1], 3), dtype=torch.int32)
        return action, net.action_logits(trunk, action)
    monkeypatch.setattr(Policy, "sample", noop)

    rollout = trainer.collect()
    assert rollout.done.sum() == 2
    np.testing.assert_array_equal(rollout.target[rollout.done].numpy(), [0., 0.])
    aatrox = rollout.roster["champions"]["aatrox"]
    assert aatrox["games"] == 2 and aatrox["wins"] == 1.0
    assert list(trainer.pfsp_outcomes[0]) == [.5]


def test_full_roster_training_and_public_bots():
    cfg = Recipe(envs=96, width=12, critic_width=10, entity_dim=16, threads=2, chunk=3, chunks=2, minibatch=32)
    specs = [load_champion(name, limit=.35) for name in CHAMPIONS]
    trainer = Trainer(cfg, specs, "cpu", 24)
    def champion_ids(batch):
        return batch.observe()["fighter_cats"][..., 0, FIELDS["fighter_cats"]["champion_id"]]

    assert set(champion_ids(trainer.batch).ravel()) == set(range(len(CHAMPIONS)))
    openings = paired_openings(specs, 8, np.random.default_rng(44), 2)
    sample = Batch(specs, len(openings), mirror=False)
    sample.seeds(openings.tolist())
    assert set(champion_ids(sample).ravel()) == set(range(len(CHAMPIONS)))
    np.testing.assert_array_equal(openings, paired_openings(specs, 8, np.random.default_rng(44), 2))

    for turn in range(12):
        obs = trainer.batch.observe()
        result = []
        for seat in (0, 1):
            seeds = np.arange(cfg.envs)
            public = select_obs(obs, (slice(None), seat))
            bot = actions("AggressiveQE", public, seeds, turn)
            assert public["legal_cmd"][seeds, bot[:, 0]].all()
            np.testing.assert_array_equal(bot, actions("AggressiveQE", public, seeds, turn))
            result.append(bot)
        trainer.batch.advance(np.stack(result, axis=1))

    metrics, combat = trainer.train_step()
    assert_finite_metrics(metrics)
    assert len(combat)
    assert trainer.policy_payload()["champions"] == list(CHAMPIONS)


def test_indefinite_run_sigint_and_auto_resume(tmp_path):
    run_path = tmp_path/"run"
    metrics = run_path/"logs"/"metrics.jsonl"
    command = [sys.executable, "-m", "ataraxos", "--updates", "0", "--auto-resume", "--out", str(run_path)]
    env = os.environ | {"MPLCONFIGDIR": str(tmp_path/"mpl")}

    def until_update(options, minimum, tag):
        log = tmp_path/f"{tag}.log"
        with log.open("w", encoding="utf-8") as stdout, subprocess.Popen(
                command + options, cwd=ROOT, env=env, stdout=stdout, stderr=subprocess.STDOUT) as process:
            timeout = time.monotonic() + 40
            try:
                while process.poll() is None and time.monotonic() < timeout:
                    recent = rows(metrics)
                    if recent and recent[-1]["update"] >= minimum:
                        break
                    time.sleep(.02)
                else:
                    pytest.fail(f"Trainer did not reach update {minimum}: {log.read_text()}")
                process.send_signal(signal.SIGINT)
                assert process.wait(timeout=30) == 0, log.read_text()
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=10)
        output = log.read_text()
        assert "收到 Ctrl+C" in output
        startup = next(json.loads(line) for line in output.splitlines() if line.startswith('{"run":'))
        state = torch.load(run_path/"training.pt", map_location="cpu", weights_only=True)
        assert state["update"] >= minimum
        assert (run_path/"snapshots"/f"policy-{state['update']:05d}.pt").is_file()
        assert (run_path/"plots"/"dashboard.png").is_file()
        return startup, state

    initial = ["--device", "cpu", "--champions", "aatrox", "--limit", ".25", "--eval-pairs", "1",
               "--seed", "31", "--envs", "4", "--set", "width=12", "--set", "critic_width=12",
               "--set", "entity_dim=16", "--set", "chunk=4", "--set", "chunks=2", "--set", "minibatch=4", "--set", "threads=1"]
    startup, first = until_update(initial, 2, "initial")
    assert not startup["resume"]
    override = ["--champions", "zed", "--envs", "5", "--seed", "66", "--set", "width=20",
                "--eval-pairs", "0", "--device", "cuda:999"]
    startup, resumed = until_update(override, first["update"] + 1, "resume")
    assert startup["resume"] and startup["auto_resume"] and startup["update"] == first["update"]
    for key in ("spec", "config", "seed", "panel", "device"):
        assert resumed[key] == first[key]
    assert [row["update"] for row in rows(metrics)] == list(range(1, resumed["update"] + 1))


def test_scripts_evaluation_replay_and_pose_sources():
    cfg = Recipe(envs=4,width=16,entity_dim=16, threads=1,privileged_critic=False)
    spec = load_spec(limit=.25)
    trainer = Trainer(cfg,spec,"cpu",22)
    obs = select_obs(trainer.batch.observe(), (slice(None), 0))
    for name in BOTS:
        a = actions(name, obs, np.arange(4), 2)
        np.testing.assert_array_equal(a,actions(name, obs, np.arange(4), 2))
        assert obs["legal_cmd"][np.arange(4),a[:,0]].all()
    panel = evaluate(trainer.ema,{0:trainer.ema},{0:1000},spec,pairs=2,seed=44,device="cpu")
    assert all(p["games"] == 4 for p in panel["bots"].values())
    assert len(panel["historical"][0]) == 4
    assert wilson(.5,4)[0] < .5 < wilson(.5,4)[1]
    for opponent in (None, "Random"):
        rec = replay(trainer.ema,spec,seed=4,device="cpu",opponent=opponent)
        assert [f["tick"] for f in rec["frames"]] == list(range(9))
        assert rec["frames"][-1]["done"]
        assert abs(sum(rec["frames"][1]["policy"][0]["cmd"])-1) < 1e-6


def test_empirical_population_nash_for_nontransitive_pool():
    from ataraxos.population import empirical

    rows = [
        {"update": 0, "historical": {}},
        {"update": 1, "historical": {0: [1.0]}},
        {"update": 2, "historical": {"0": [0.0], "1": [1.0]}},
    ]
    result = empirical(rows)
    assert result["updates"] == [0, 1, 2]
    assert result["weights"] == pytest.approx([1/3]*3)
    assert result["restricted_gap"] == pytest.approx(0)
    assert result["last_ema_best_response_advantage"] == .5


def test_eval_opponent_selection_keeps_history_anchors_and_recent_updates():
    eligible = list(range(0, 1400, 100))
    assert select_eval_opponents(eligible) == [0, 200, 400, 700, 900, 1100, 1200, 1300]
    assert select_eval_opponents([100, 0, 100]) == [0, 100]
    assert select_eval_opponents(eligible, anchors=1, recent=2) == [0, 1200, 1300]
    assert select_eval_opponents(eligible, anchors=0, recent=2) == [1200, 1300]
    assert select_eval_opponents(eligible, anchors=2, recent=0) == [0, 1300]
    assert select_eval_opponents([]) == []


def test_global_elo_balances_cycles_and_refits_prior_nodes():
    evaluations = [
        {"update": 10, "historical": {"0": [1.] * 30, "5": []}},
        {"update": 20, "historical": {0: [0.] * 30, 10: [1.] * 30}},
        {"update": 30, "historical": {}},
    ]
    partial = global_elo(evaluations[:1])
    assert partial[0] == 1000 and partial[10] > 1200
    ratings = global_elo(evaluations)
    assert ratings == pytest.approx(dict.fromkeys([0, 5, 10, 20, 30], 1000.))
    assert global_elo(list(reversed(evaluations))) == ratings
    assert global_elo([]) == {}
    assert global_elo([{"update": 0}]) == {0: 1000.}

    repeated = [
        {"update": 0, "historical": {1: [1., .5]}},
        {"update": 1, "historical": {"0": [1., .5]}},
    ]
    assert global_elo(repeated) == pytest.approx({0: 1000., 1: 1000.})


@pytest.mark.parametrize("champions", [["aatrox"], ["aatrox", "ahri"]], ids=["single", "multi"])
def test_monitoring_renders_old_and_new_metrics(tmp_path, monkeypatch, champions):
    from PIL import Image

    multi = len(champions) > 1
    config = dict(algo="ripo_factored", kl_target_low=.003, kl_target_high=.012 if not multi else 0., grad_clip=1.)
    if multi:
        config.update(magnet_mode="emagnet_fwd", magnet_ema=.9994, magnet_warmup=5)
        magnet_status = "emagnet_fwd (ema=0.9994, warmup=5)"
    else:
        config.update(magnet_mode="mix_rev", magnet_spans="0.5,0.75,0.9", magnet_warmup=50)
        magnet_status = "mix_rev (spans=0.5,0.75,0.9, warmup=50)"
    write_json(tmp_path/"run.json", {"config": config, "champions": champions})
    cmd_counts = [30, 60, 15, 10, 5, 4, 3, 2]
    roster = {"cmd_counts": cmd_counts, "matchups": [[0, CHAMPIONS.index(champions[-1]), 5, 3.]],
              "champions": {name: dict(cmd_counts=cmd_counts, steps=sum(cmd_counts), games=5, wins=3,
                                       cross_games=5, cross_wins=3., distance=1600., entropy_cmd=.8,
                                       value_bce=.58, kills=2, kill_games=5) for name in champions}}
    for i in range(25):
        tactics = dict(games=3, kill_rate=.75, timeout_rate=.25, duration=26., distance=310., tail_distance=280.,
                       qe=2., qflash=.8, aa_hit=6., passive_hit=3., q_cast=12., w_cast=4., r_cast=1., r_time=18., r_hp=.4,
                       e_early_share=.28, e_late_share=.32, e_defense_share=.3, e_other_share=.1, w_hit=.55, w_pull=.45,
                       flash_offense_share=.4, flash_defense_share=.6)
        tactics.update({f"q{q}_{key}": .8 - .1*q - offset for q in (1, 2, 3)
                        for key, offset in (("hit", 0.), ("sweet", .3))})
        train = dict(update=i + 1, elapsed=(i + 1)*180., loss=.39 + .03*math.sin(i), policy_loss=-.057,
                     tactics=tactics if i else {"games": 0}, roster=roster, value_bce=.58, priv_value_bce=.54,
                     aux_belief=1.2, aux_hp=.024, anchor_kl=.008, magnet_ema_kl=.032,
                     magnet_cmd=.017, magnet_dir=.013, magnet_dist=.002, entropy_cmd=.8, entropy_dir=.2,
                     entropy_dist=.005, clip_move=.04, clip_skill=.02, lr=.00032 - i*1e-6, grad_norm=1.4,
                     pfsp_min_wr=.35, sample_s=3050, train_s=25430)
        if i >= 5:
            train.update(cond_entropy_dir=2.9, cond_entropy_dist=1.3, e_dist_mean=.2 + i*.024,
                         flash_dist_mean=.7 if i % 3 else None, e_dist_hist=[1, 2, 4, 5, 3],
                         lr_scale=1.15, magnet_active=1, pfsp_mean_wr=.52, cuda_peak_allocated_mib=8192.)
        if not multi and i >= 12:
            train.update(cond_entropy_move_dir=2.1 if i > 12 else None, cond_entropy_skill_dir=2.6)
        append(tmp_path/"logs"/"metrics.jsonl", train)
        evaluate_row = dict(update=i, elo=1000 + i, bots={"Random": dict(games=10, wins=7),
                                                         "Empty": dict(games=0, wins=0)})
        if i:
            evaluate_row.update(historical={str(i - 1): [1., .5, 0., 1.]},
                                population=dict(restricted_gap=.01, last_ema_best_response_advantage=.03))
        if i == 24:
            evaluate_row.update(hist_mean_score=.4375, hist_min_score=.25, global_elo=321.)
            evaluate_row["historical"]["1"] = [0., .5]
        if i >= 5:
            evaluate_row["by_champion"] = {name: dict(bot_games=10, bot_score=.7, hist_score=.625)
                                           for name in champions}
        append(tmp_path/"logs"/"evaluation.jsonl", evaluate_row)

    plots = {}
    save_figure = monitoring.save

    def inspect(fig, folder, name):
        plots[name] = {ax.get_title(loc="left"): ax for ax in fig.axes if ax.get_title(loc="left")}
        assert any("第 25 轮" in text.get_text() and magnet_status in text.get_text()
                   for subfigure in fig.subfigs for text in subfigure.texts)
        for ax in fig.axes:
            for line in ax.lines:
                assert np.isfinite(line.get_xdata()).all() and np.isfinite(line.get_ydata()).all()
        save_figure(fig, folder, name)

    monkeypatch.setattr(monitoring, "save", inspect)
    monitoring.render(tmp_path)
    expected = {"dashboard.png", "tactics.png", "evaluation.png"}
    if multi:
        expected.add("roster.png")
    assert plots.keys() == expected
    dashboard = plots["dashboard.png"]
    anchor = dashboard["锚定 KL" if multi else "锚定 KL 与目标区间"]
    assert len(dashboard) == 12 and bool(anchor.patches) != multi
    loss_lines = dashboard["总损失与策略损失"].lines
    assert loss_lines[0].get_alpha() == .22 and loss_lines[0].get_linewidth() == .9
    assert loss_lines[1].get_linewidth() == 1.9 and "总损失" in loss_lines[1].get_label()
    entropy_lines = dashboard["条件策略熵（虚线为均匀上限）"].lines
    ceilings = [line.get_ydata()[0] for line in entropy_lines if line.get_linestyle() == "--"]
    assert ceilings == [math.log(size) for size in (NUM_CMDS, NUM_DIRS, NUM_DISTS)]
    entropy_series = {line.get_label().split("  ")[0]: line for line in entropy_lines if not line.get_label().startswith("_")}
    assert f"指令 ln {NUM_CMDS}" in entropy_series and f"距离 ln {NUM_DISTS}" in entropy_series
    legacy = entropy_series[f"方向 ln {NUM_DIRS}"]
    np.testing.assert_array_equal(legacy.get_xdata(), np.arange(6, 26 if multi else 13))
    if not multi:
        move, skill = (entropy_series[f"{label} ln {NUM_DIRS}"] for label in ("移动方向", "技能方向"))
        np.testing.assert_array_equal(move.get_xdata(), np.arange(14, 26))
        np.testing.assert_array_equal(skill.get_xdata(), np.arange(13, 26))
        np.testing.assert_allclose(move.get_ydata(), 2.1)
        np.testing.assert_allclose(skill.get_ydata(), 2.6)
    evaluation = plots["evaluation.png"]
    assert len(evaluation) == (5 if multi else 4)
    refit = evaluation["全局 BT Elo"].lines[0]
    np.testing.assert_array_equal(refit.get_xdata(), np.arange(25))
    ratings = global_elo(rows(tmp_path/"logs"/"evaluation.jsonl"))
    np.testing.assert_allclose(refit.get_ydata(), list(ratings.values()))
    assert refit.get_ydata()[0] == 1000 and refit.get_ydata()[-1] != 321.
    historic = evaluation["EMA 对历史快照的得分率"]
    assert any("平均历史得分  43.8%" in line.get_label() for line in historic.lines)
    assert any("最差历史得分  25.0%" in line.get_label() for line in historic.lines)
    assert any("最难快照 · 第 1 轮 · 得分 25.0%" in text.get_text() for text in historic.texts)
    if multi:
        assert len(plots["evaluation.png"]["各英雄对脚本评测得分率（最新节点）"].patches) == len(champions)
    else:
        assert len(plots["tactics.png"]) == 12
        assert "Q 命中率" in plots["tactics.png"] and "Q 甜点率" in plots["tactics.png"]
        assert len(plots["tactics.png"]["E / 闪现距离（五档归一化）"].lines) >= 2
    for name in expected:
        with Image.open(tmp_path/"plots"/name) as image:
            assert image.format == "PNG" and image.width > 1000 and image.height > 700
            assert all(lo < hi for lo, hi in image.convert("RGB").getextrema())


def test_monitoring_renders_multi_champion_placeholders_before_first_metrics(tmp_path):
    write_json(tmp_path/"run.json", {"champions": ["aatrox", "ahri"]})
    monitoring.render(tmp_path)
    assert {file.name for file in (tmp_path/"plots").glob("*.png")} == {
        "dashboard.png", "tactics.png", "evaluation.png", "roster.png"}


def test_default_1500_round_schedule_reaches_the_tail_on_the_last_update():
    from ataraxos.run import parser

    args = parser().parse_args([])
    cfg = Recipe(magnet_mode="uniform")
    assert args.out.name == "mirror-v5"
    assert args.updates == cfg.anneal == 1500
    assert args.eval_every == cfg.snapshot_every == 50
    start_lr, start_magnets = cfg.schedule(0)
    end_lr, end_magnets = cfg.schedule(args.updates-1)
    assert start_lr == cfg.lr
    assert start_magnets == pytest.approx([cfg.alpha,cfg.alpha_dir,cfg.alpha_dist])
    assert end_lr == pytest.approx(cfg.lr_floor*cfg.lr)
    assert end_magnets == (cfg.alpha_tail,)*3
    small = replace(cfg, alpha=0., alpha_dir=.0005)
    assert small.schedule(args.updates - 1)[1] == (0., .0005, cfg.alpha_tail)
    adaptive = Recipe()
    assert adaptive.magnet_mode == "mix_rev"
    assert adaptive.magnet_spans == "0.5,0.75,0.9" and adaptive.magnet_ema == .9997
    assert (adaptive.archive_every, adaptive.archive_size, adaptive.active_opponents, adaptive.historical) == (100, 64, 6, .4)
    assert (adaptive.entropy_floor, adaptive.entropy_barrier) == (0., .5)
    assert adaptive.schedule(adaptive.magnet_warmup - 1)[1] == cfg.schedule(adaptive.magnet_warmup - 1)[1]
    assert adaptive.schedule(adaptive.magnet_warmup)[1] == adaptive.schedule(args.updates-1)[1]
    assert adaptive.schedule(adaptive.magnet_warmup)[1][0] == adaptive.magnet_weight
