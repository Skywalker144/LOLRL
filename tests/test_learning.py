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

from ataraxos.arena import Batch, CHAMPIONS, Cmd, FIELDS, METRICS, OBS_SIZE, ROOT, SEAT_METRICS, load_champion, load_spec
from ataraxos.artifacts import rows, save
from ataraxos.bots import BOTS, actions
from ataraxos.evaluation import evaluate, load_model, paired_openings, replay, wilson
from ataraxos.learning import Recipe, clipped_surrogate, lambda_returns, segments
from ataraxos.policy import (DISTANCE, DIRECTION, Factorized, LOGITS, Policy, PrivilegedCritic,
                             divergence, logs, reset_hidden)
from ataraxos.trainer import Trainer, terminal_rewards

torch.set_num_threads(1)


def test_factorized_probabilities_and_exact_double_kl():
    torch.manual_seed(4)
    legal = torch.tensor([True, True, False, True, False, True, True, True])
    a = logs(torch.randn(LOGITS), legal)
    b = logs(torch.randn(LOGITS), legal)
    u = logs(torch.zeros(LOGITS), legal)
    actions = [(c, d, s) for c in range(8) if legal[c]
               for d, s in itertools.product(range(16 if c in DIRECTION else 1),
                                             range(2 if c in DISTANCE else 1))]
    action = torch.tensor(actions)
    widen = lambda distribution: tuple(x.expand(len(action), *x.shape) for x in distribution)
    factor = Factorized("cpu")
    pa, pb, pu = (factor.logp(widen(dist), action) for dist in (a,b,u))
    anchor, magnets, ent = divergence(a,b,legal)
    assert pa.exp().sum().item() == pytest.approx(1, abs=1e-6)
    assert anchor.item() == pytest.approx((pa.exp() * (pa-pb)).sum().item(), abs=1e-6)
    assert sum(magnets).item() == pytest.approx((pa.exp() * (pa-pu)).sum().item(), abs=1e-6)
    assert sum(ent).item() == pytest.approx(-(pa.exp() * pa).sum().item(), abs=1e-6)
    _, forward, _ = divergence(a, b, legal, b, "emagnet_fwd")
    _, reverse, _ = divergence(a, b, legal, b, "emagnet_rev")
    assert sum(forward).item() == pytest.approx((pb.exp() * (pb - pa)).sum().item(), abs=1e-6)
    assert sum(reverse).item() == pytest.approx((pa.exp() * (pa - pb)).sum().item(), abs=1e-6)
    restricted = torch.zeros((100,8),dtype=torch.bool)
    restricted[:,0] = True
    assert not factor.sample(torch.randn(100, LOGITS), restricted).any()


def test_factored_ripo_gradient_at_reference_and_independent_clipping():
    torch.manual_seed(17)
    factor = Factorized("cpu")
    legal = torch.ones((4, 8), dtype=torch.bool)
    actions = torch.tensor([[2, 0, 0], [3, 1, 0], [5, 2, 1], [7, 15, 1]])
    advantage = torch.tensor([.5, -.2, -.8, 1.7])
    proposal = torch.randn(4, LOGITS, requires_grad=True)
    current = logs(proposal, legal)
    old = logs(proposal.detach(), legal)
    joint, _ = clipped_surrogate(current, old, actions, advantage, factor, Recipe(algo="ripo"))
    factored, _ = clipped_surrogate(current, old, actions, advantage, factor, Recipe())
    torch.testing.assert_close(torch.autograd.grad(joint.sum(), proposal, retain_graph=True)[0],
                               torch.autograd.grad(factored.sum(), proposal)[0])

    proposal = torch.zeros_like(proposal)
    # Choose the first direction and distance for an E cast. Raise each
    # selected logit enough that its ratio crosses its own clipping radius.
    proposal[:, [5, 8 + 16 * DIRECTION.index(5), 8 + 16 * len(DIRECTION) + 2 * DISTANCE.index(5)]] = 9.
    actions[:] = torch.tensor([5, 0, 0])
    cfg = Recipe(delta=.01)
    factored, clipped = clipped_surrogate(logs(proposal, legal), logs(torch.zeros_like(proposal), legal), actions,
                                          torch.ones(4), factor, cfg)
    expected = sum(1. + (2 * cfg.delta * choices) ** .5 for choices in (8, 16, 2))
    torch.testing.assert_close(factored, torch.full((4,), expected))
    assert clipped.bool().all()
    actions[:] = torch.tensor([2, 0, 0])
    current = logs(proposal, legal)
    old = logs(torch.zeros_like(proposal), legal)
    factored, _ = clipped_surrogate(current, old, actions, torch.ones(4), factor, cfg)
    joint, _ = clipped_surrogate(current, old, actions, torch.ones(4), factor, Recipe(algo="ripo"))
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


def test_gru_chunk_shuffle_and_per_seat_reset():
    torch.manual_seed(42)
    model = Policy(width=16, layers=2)
    t, s = 12, 3
    obs = torch.randn(t,s,OBS_SIZE)
    done = np.zeros((t,s),dtype=bool)
    done[1,0] = done[4,1] = done[3,2] = done[6,2] = done[11,0] = True
    h = model.initial(s,"cpu")
    h0, frames = [], []
    for i in range(t):
        if i % 4 == 0:
            h0.append(h)
        _, v, _, h = model(obs[i:i+1],h)
        frames.append(v[0])
        h = reset_hidden(h,torch.from_numpy(done[i]))
        assert torch.count_nonzero(h[:,done[i]]) == 0
    grids = [(chunk, seat) for seat in (2,1,0) for chunk in (1,0,2)]
    tt, ss, valid, starts = segments(grids,done,4)
    cached = torch.stack(h0)[starts.clip(min=0),:,ss].transpose(0,1)
    cached = reset_hidden(cached,torch.from_numpy(starts < 0))
    _, out, _, _ = model(obs[tt,ss], cached)
    torch.testing.assert_close(out[valid], torch.stack(frames)[tt,ss][valid])
    independent = torch.cat([model(obs[:j,i:i+1], model.initial(1,"cpu"))[-1]
                             for i,j in enumerate((7,5,9))], dim=1)
    packed = model.rehydrate(obs[:9], torch.tensor([7,5,9]))
    torch.testing.assert_close(packed, independent)


def test_privileged_critic_learns_from_immediate_input_and_rehydrates():
    torch.manual_seed(23)
    critic = PrivilegedCritic(width=12)
    obs = torch.zeros(4, 5, OBS_SIZE)
    immediate = torch.randn_like(obs)
    target = (immediate[..., 0] > 0).float()
    h = critic.initial(5, "cpu")
    optimizer = torch.optim.Adam(critic.parameters(), lr=.02)
    losses = []
    for _ in range(35):
        pred, hidden = critic(obs, immediate, h)
        assert pred.shape == (4, 5) and hidden.shape == (1, 5, 12)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(pred, target)
        losses.append(loss.item())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    assert losses[-1] < losses[0] * .2
    lengths = torch.tensor([1, 4, 3, 2, 4])
    expected = torch.cat([critic(obs[:n, i:i+1], immediate[:n, i:i+1], h[:, i:i+1])[1]
                          for i, n in enumerate(lengths)], dim=1)
    torch.testing.assert_close(critic.rehydrate(obs, immediate, lengths), expected)


@pytest.mark.parametrize("version,width", [(1, 117), (2, 395)])
def test_legacy_policy_loader_uses_unchanged_observation_prefix(version, width):
    legacy = Policy(width=12, obs_size=width)
    payload = {"version": version, "kind": "mirror-policy", "ema": legacy.state_dict(),
               "config": {"width": 12, "layers": 1, "auxiliary_weight": .1, "aim_bias": 1.1}}
    model = load_model(payload, "cpu")
    obs = torch.randn(2, 3, max(OBS_SIZE, width + 8))
    hidden = legacy.initial(3, "cpu")
    for restored, original in zip(model(obs, hidden), legacy(obs[..., :width], hidden)):
        torch.testing.assert_close(restored, original, atol=0, rtol=0)


@pytest.mark.parametrize("legacy_metadata", [False, True])
def test_training_checkpoint_serializes_exactly_and_log_metrics_finite(tmp_path, legacy_metadata):
    cfg = Recipe(envs=4, width=16, layers=1, chunk=4, chunks=2, minibatch=4, threads=1,
                 historical=.8, snapshot_every=1, pool_size=1, critic_width=16, archive_every=1, archive_size=2)
    spec = load_spec(limit=.4)
    saved_spec = {k:v for k,v in spec.items() if not legacy_metadata or k != "champion"}
    trainer = Trainer(cfg, saved_spec, "cpu", 5)
    metrics, tactics = trainer.train_step()
    assert all(np.isfinite(x) for x in metrics.values())
    assert len(tactics) > 0
    assert trainer.grad_steps == 4
    # Updated EMA parameters must see the episode prefix in their own GRU space.
    for i, age in enumerate(trainer.age):
        if age:
            prefix = trainer.prefix[i:i+1, :age].transpose(0, 1)
            aligned = trainer.magnet.rehydrate(prefix, torch.tensor([age]))
            torch.testing.assert_close(trainer.h_mag[:, i:i+1], aligned)
    path = tmp_path/"training.pt"
    state = trainer.state()
    if legacy_metadata:
        del state["config"]["timeout_value"], state["config"]["kill_time_bonus"]
    save(path, state)
    restored = Trainer(cfg,spec,"cpu",5)
    restored.restore(torch.load(path,weights_only=True))
    for a,b in zip(trainer.batch.observe(),restored.batch.observe()):
        np.testing.assert_array_equal(a,b)
    x, a = trainer.train_step()
    y, b = restored.train_step()
    np.testing.assert_array_equal(a,b)
    for key in x.keys() - {"sample_s","train_s","sample_seconds","train_seconds"}:
        assert x[key] == y[key]
    for name in ("net", "ema", "magnet", "critic"):
        for a, b in zip(getattr(trainer, name).parameters(), getattr(restored, name).parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert trainer.pfsp_outcomes == restored.pfsp_outcomes
    assert trainer.eligible_opponents() == restored.eligible_opponents()
    np.testing.assert_array_equal(trainer.assignment, restored.assignment)


def test_training_checkpoint_rejects_invalid_or_mismatched_recipe():
    cfg = Recipe(envs=1, width=8, threads=1, privileged_critic=False)
    trainer = Trainer(cfg, load_spec(limit=.4), "cpu", 5)
    state = trainer.state()
    for config in (None, {}, state["config"] | {"timeout_value": -.5},
                   state["config"] | {"kill_time_bonus": "0.1"}, state["config"] | {"extra": 0}):
        with pytest.raises(ValueError, match="recipe"):
            trainer.restore(state | {"config": config})
    with pytest.raises(ValueError, match="must match"):
        trainer.restore(state | {"config": state["config"] | {"timeout_value": 0.0}})


@pytest.mark.parametrize("privileged_critic", [False, True])
def test_checkpoint_packs_live_prefixes_and_reads_legacy_dense(tmp_path, privileged_critic):
    cfg = Recipe(envs=4, width=12, critic_width=10, threads=1, privileged_critic=privileged_critic)
    spec = load_spec(limit=4.)
    trainer = Trainer(cfg, spec, "cpu", 19)
    trainer.age[:] = [0, 0, 0, 0, 1, 3, 7, trainer.prefix.shape[1]]
    buffers = {"prefix": trainer.prefix}
    if privileged_critic:
        buffers["prefix_priv"] = trainer.prefix_priv
    for buffer in buffers.values():
        buffer.fill_(2.)
        for seat, age in zip(buffer, trainer.age):
            seat[:age].zero_()
            seat[:age, :32].uniform_(-1., 1.)

    packed = trainer.state()
    compressed = trainer.state(compress_prefixes=True)
    dense = dict(packed)
    stop = int(trainer.age.max())
    for name, buffer in buffers.items():
        assert name not in packed
        rows = dense.pop(f"{name}_packed")
        assert rows.shape == (int(trainer.age.sum()), OBS_SIZE)
        expected = torch.cat([seat[:age] for seat, age in zip(buffer, trainer.age)])
        torch.testing.assert_close(rows, expected.bfloat16(), atol=0, rtol=0)
        assert compressed[f"{name}_packed"].dtype == torch.uint8
        dense[name] = buffer[:, :stop].clone()
    assert ("prefix_priv_packed" in packed) == privileged_critic
    assert not any(name.startswith("prefix") for name in trainer.policy_payload())

    for name, state in (("packed", packed), ("compressed", compressed), ("dense", dense)):
        path = tmp_path / f"{name}.pt"
        save(path, state)
        restored = Trainer(cfg, spec, "cpu", 19)
        restored.restore(torch.load(path, weights_only=True, mmap=True))
        np.testing.assert_array_equal(restored.age, trainer.age)
        for key, buffer in buffers.items():
            actual = getattr(restored, key)
            for seat, age in enumerate(trainer.age):
                expected = buffer[seat, :age]
                if name != "dense":
                    expected = expected.bfloat16().float()
                    assert torch.count_nonzero(actual[seat, age:]) == 0
                torch.testing.assert_close(actual[seat, :age], expected, atol=0, rtol=0)
    assert ((tmp_path / "compressed.pt").stat().st_size < (tmp_path / "packed.pt").stat().st_size <
            (tmp_path / "dense.pt").stat().st_size)


def test_pfsp_preserves_milestones_and_prioritizes_losing_matches():
    cfg = Recipe(envs=2, width=8, threads=1, historical=0., pool_size=1, snapshot_every=1,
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
    cfg = Recipe(envs=3, width=12, critic_width=10, threads=1, chunk=4, chunks=2, minibatch=4)
    specs = [load_champion(name, limit=.35) for name in ("ahri", "jayce")]
    trainer = Trainer(cfg, specs, "cpu", 123)
    metrics, combat = trainer.train_step()
    assert metrics["priv_value_bce"] > 0 and metrics["magnet_ema_kl"] >= -1e-6
    assert all(np.isfinite(values) for values in metrics.values()) and len(combat) > 0
    payload = trainer.policy_payload()
    assert payload["champions"] == ["ahri", "jayce"] and payload["obs_size"] == OBS_SIZE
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
    cfg = Recipe(envs=1, width=12, critic_width=10, threads=1, chunk=4, chunks=2, minibatch=4,
                 kill_time_bonus=.1)
    arena = {"spawn_min": 140, "spawn_max": 140, "limit": 2}
    specs = [load_spec(**arena), load_champion("darius", **arena)]
    specs[1]["stats"].update(hp=40, hp_growth=0, armor=0, armor_growth=0)
    trainer = Trainer(cfg, specs, "cpu", 123)
    obs, _ = trainer.batch.observe()
    aatrox = int(obs[0, :, FIELDS["own_champion_aatrox"]].argmax())
    attack = torch.zeros((2, 3), dtype=torch.int32)
    attack[aatrox, 0] = Cmd.ATTACK
    orders = itertools.chain([attack], itertools.repeat(torch.zeros_like(attack)))
    monkeypatch.setattr(trainer.policy, "sample", lambda *args: next(orders))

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
    cfg = Recipe(envs=1, width=8, threads=1, chunk=4, chunks=1, historical=0., privileged_critic=False,
                 timeout_value=0.0, kill_time_bonus=.1)
    trainer = Trainer(cfg, load_spec(limit=.25), "cpu", 5)
    trainer.assignment[0, 0] = 0
    monkeypatch.setattr(trainer.policy, "sample", lambda *args: torch.zeros((2, 3), dtype=torch.int32))

    rollout = trainer.collect()
    assert rollout.done.sum() == 2
    np.testing.assert_array_equal(rollout.target[rollout.done].numpy(), [0., 0.])
    aatrox = rollout.roster["champions"]["aatrox"]
    assert aatrox["games"] == 2 and aatrox["wins"] == 1.0
    assert list(trainer.pfsp_outcomes[0]) == [.5]


def test_full_roster_training_and_public_bots():
    cfg = Recipe(envs=96, width=12, critic_width=10, threads=2, chunk=3, chunks=2, minibatch=32)
    specs = [load_champion(name, limit=.35) for name in CHAMPIONS]
    trainer = Trainer(cfg, specs, "cpu", 24)
    obs, legal = trainer.batch.observe()
    slots = [FIELDS[f"own_champion_{name}"] for name in CHAMPIONS]
    assert (obs[:, :, slots].sum(axis=2) == 1).all()
    assert (obs[:, :, slots].sum(axis=(0, 1)) > 0).all()
    openings = paired_openings(specs, 8, np.random.default_rng(44), 2)
    sample = Batch(specs, len(openings), mirror=False)
    sample.seeds(openings.tolist())
    assert (sample.observe()[0][:, :, slots].sum(axis=(0, 1)) > 0).all()
    np.testing.assert_array_equal(openings, paired_openings(specs, 8, np.random.default_rng(44), 2))

    for turn in range(12):
        obs, legal = trainer.batch.observe()
        result = []
        for seat in (0, 1):
            seeds = np.arange(cfg.envs)
            bot = actions("AggressiveQE", obs[:, seat], legal[:, seat], seeds, turn)
            assert legal[seeds, seat, bot[:, 0]].all()
            np.testing.assert_array_equal(bot, actions("AggressiveQE", obs[:, seat], legal[:, seat], seeds, turn))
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
               "--set", "chunk=4", "--set", "chunks=2", "--set", "minibatch=4", "--set", "threads=1"]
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
    cfg = Recipe(envs=4,width=16,threads=1,privileged_critic=False)
    spec = load_spec(limit=.25)
    trainer = Trainer(cfg,spec,"cpu",22)
    obs, mask = trainer.batch.observe()
    for name in BOTS:
        a = actions(name,obs[:,0],mask[:,0],np.arange(4),2)
        np.testing.assert_array_equal(a,actions(name,obs[:,0],mask[:,0],np.arange(4),2))
        assert mask[np.arange(4),0,a[:,0]].all()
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
