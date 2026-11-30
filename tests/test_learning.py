import itertools
import json
import os
import signal
import subprocess
import sys
import time

import numpy as np
import pytest
import torch

from ataraxos.arena import (ACTION_FIELDS, Batch, CHAMPIONS, Cmd, FIELDS, MAX_ENTITIES, METRICS, NUM_CMDS,
                            NUM_DIRS, NUM_DISTS, NUM_ENTITY_KINDS, OBS_SHAPES, ROOT, SEAT_METRICS,
                            load_champion, load_spec, select_obs)
from ataraxos.artifacts import rows, save
from ataraxos.bots import BOTS, actions
from ataraxos.evaluation import evaluate, load_model, paired_openings, replay, wilson
from ataraxos.learning import Recipe, clipped_surrogate, lambda_returns, segments
from ataraxos.policy import ActionLogits, Policy, PrivilegedCritic, divergence, logs, logp, logp_heads, reset_hidden
from ataraxos.trainer import CHECKPOINT_VERSION, Trainer, terminal_rewards

torch.set_num_threads(1)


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


@pytest.mark.parametrize("version", [1, 2, 3])
def test_old_policy_and_training_versions_are_rejected(version):
    cfg = Recipe(width=8, entity_dim=8, envs=1, privileged_critic=False, magnet_mode="uniform")
    trainer = Trainer(cfg, load_spec(limit=.4), "cpu", 5)
    with pytest.raises(ValueError, match="Unsupported"):
        load_model(trainer.policy_payload() | {"version": version}, "cpu")
    with pytest.raises(ValueError, match="incompatible"):
        trainer.restore(trainer.state() | {"version": version})


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device unavailable"))])
def test_training_checkpoint_serializes_exactly_and_log_metrics_finite(tmp_path, device):
    cfg = Recipe(envs=4, width=16, layers=2, entity_dim=16, chunk=4, chunks=2, minibatch=4, threads=1,
                 historical=.8, snapshot_every=1, pool_size=1, critic_width=16, archive_every=1, archive_size=2)
    spec = load_spec(limit=.4)
    trainer = Trainer(cfg, spec, device, 5)
    metrics, tactics = trainer.train_step()
    assert all(np.isfinite(x) for x in metrics.values())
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
    for key in x.keys() - {"sample_s", "train_s", "sample_seconds", "train_seconds", "cuda_peak_allocated_mib", "cuda_reserved_mib"}:
        assert x[key] == y[key]
    for name in ("net", "ema", "magnet", "critic"):
        for a, b in zip(getattr(trainer, name).parameters(), getattr(restored, name).parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert trainer.pfsp_outcomes == restored.pfsp_outcomes
    assert trainer.eligible_opponents() == restored.eligible_opponents()
    np.testing.assert_array_equal(trainer.assignment, restored.assignment)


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
    trainer.prune_pool()
    assert set(trainer.pool) == {2, 4, 5}


def test_cross_champion_training_step():
    cfg = Recipe(envs=3, width=12, critic_width=10, entity_dim=16, threads=1, chunk=4, chunks=2, minibatch=4)
    specs = [load_champion(name, limit=.35) for name in ("ahri", "jayce")]
    trainer = Trainer(cfg, specs, "cpu", 123)
    metrics, combat = trainer.train_step()
    assert metrics["priv_value_bce"] > 0 and metrics["magnet_ema_kl"] >= -1e-6
    assert all(np.isfinite(values) for values in metrics.values()) and len(combat) > 0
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
    assert all(np.isfinite(v) for v in metrics.values()) and len(combat)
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


def test_default_1500_round_schedule_reaches_the_tail_on_the_last_update():
    from ataraxos.run import parser

    args = parser().parse_args([])
    cfg = Recipe(magnet_mode="uniform")
    assert args.updates == cfg.anneal == 1500
    assert args.eval_every == cfg.snapshot_every == 50
    start_lr, start_magnets = cfg.schedule(0)
    end_lr, end_magnets = cfg.schedule(args.updates-1)
    assert start_lr == cfg.lr
    assert start_magnets == pytest.approx([cfg.alpha,cfg.alpha_dir,cfg.alpha_dist])
    assert end_lr == pytest.approx(cfg.lr_floor*cfg.lr)
    assert end_magnets == (cfg.alpha_tail,)*3
    adaptive = Recipe()
    assert adaptive.schedule(0)[1] == adaptive.schedule(args.updates-1)[1]
    assert adaptive.schedule(0)[1][0] == adaptive.magnet_weight
