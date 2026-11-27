import itertools

import numpy as np
import pytest
import torch

from ataraxos.arena import OBS_SIZE, load_spec
from ataraxos.artifacts import save
from ataraxos.bots import BOTS, actions
from ataraxos.evaluation import evaluate, replay, wilson
from ataraxos.learning import Recipe, lambda_returns, segments
from ataraxos.policy import DISTANCE, DIRECTION, Factorized, LOGITS, Policy, divergence, logs, reset_hidden
from ataraxos.trainer import Trainer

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
    restricted = torch.zeros((100,8),dtype=torch.bool)
    restricted[:,0] = True
    assert not factor.sample(torch.randn(100, LOGITS), restricted).any()


def test_undiscounted_returns_respect_draw_termination_and_bootstrap():
    v = np.array([[.1,.1], [.1,.2], [.1,.3], [.1,.4], [.1,.5]], np.float32)
    s = np.array([[1,0], [1,0], [.5,0], [0,.5]], np.float32)
    d = np.array([[0,0], [1,0], [1,0], [0,0]], bool)
    result = lambda_returns(v,s,d,1)
    np.testing.assert_allclose(result, [[1,.5],[1,.5],[.5,.5],[.1,.5]])
    np.testing.assert_allclose(lambda_returns(v,s,d,0), [[.1,.2],[1,.3],[.5,.4],[.1,.5]])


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


def test_training_checkpoint_serializes_exactly_and_log_metrics_finite(tmp_path):
    cfg = Recipe(envs=4, width=16, layers=1, chunk=4, chunks=2, minibatch=4, threads=1,
                 historical=.8, snapshot_every=1, pool_size=1)
    spec = load_spec(limit=.4)
    trainer = Trainer(cfg, spec, "cpu", 5)
    metrics, tactics = trainer.train_step()
    assert all(np.isfinite(x) for x in metrics.values())
    assert len(tactics) > 0
    assert trainer.grad_steps == 4
    path = tmp_path/"training.pt"
    save(path,trainer.state())
    restored = Trainer(cfg,spec,"cpu",5)
    restored.restore(torch.load(path,weights_only=True))
    for a,b in zip(trainer.batch.observe(),restored.batch.observe()):
        np.testing.assert_array_equal(a,b)
    x, a = trainer.train_step()
    y, b = restored.train_step()
    np.testing.assert_array_equal(a,b)
    for key in x.keys() - {"sample_s","train_s","sample_seconds","train_seconds"}:
        assert x[key] == y[key]
    for a,b in zip(trainer.net.parameters(),restored.net.parameters()):
        torch.testing.assert_close(a,b,rtol=0,atol=0)


def test_scripts_evaluation_replay_and_pose_sources():
    cfg = Recipe(envs=4,width=16,threads=1)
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
    cfg = Recipe()
    assert args.updates == cfg.anneal == 1500
    assert args.eval_every == cfg.snapshot_every == 50
    start_lr, start_magnets = cfg.schedule(0)
    end_lr, end_magnets = cfg.schedule(args.updates-1)
    assert start_lr == cfg.lr
    assert start_magnets == pytest.approx([cfg.alpha,cfg.alpha_dir,cfg.alpha_dist])
    assert end_lr == pytest.approx(cfg.lr_floor*cfg.lr)
    assert end_magnets == (cfg.alpha_tail,)*3
