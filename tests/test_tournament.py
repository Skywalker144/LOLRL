import json
import sys

import numpy as np
import pytest
import torch

from ataraxos.arena import Batch, CHAMPIONS, Cmd, Duel, FIELDS, OBS_SIZE, load_champion
from ataraxos.artifacts import save
from ataraxos.bots import BOTS, actions
from ataraxos.evaluation import load_model
from ataraxos.policy import Policy
from ataraxos.tournament import Entrant, bradley_terry, champion_pairings, checkpoint_path, main, round_robin


def test_rank_fit_uncertain_when_tied_and_ordered_by_results():
    games = np.full((3, 3), 16)
    np.fill_diagonal(games, 0)
    assert bradley_terry(games*.5, games) == pytest.approx([1000]*3)
    scores = np.array([[0, 12, 16], [4, 0, 12], [0, 4, 0]])
    ratings = bradley_terry(scores, games)
    assert ratings[0] > ratings[1] > ratings[2]
    assert ratings.mean() == pytest.approx(1000)


def test_champion_scripts_are_deterministic_and_legal_for_mixed_batches():
    batch = Batch([load_champion(key, limit=.5) for key in CHAMPIONS], 64, seed=21, threads=1)
    seeds = np.arange(64)
    for turn in range(12):
        obs, mask = batch.observe()
        orders = np.empty((64, 2, 3), dtype=np.int32)
        for side in range(2):
            for bot in BOTS:
                chosen = actions(bot, obs[:, side], mask[:, side], seeds, turn)
                np.testing.assert_array_equal(chosen, actions(bot, obs[:, side], mask[:, side], seeds, turn))
                assert mask[seeds, side, chosen[:, 0]].all()
            orders[:, side] = actions("AggressiveQE", obs[:, side], mask[:, side], seeds, turn)
        batch.advance(orders)


def test_aatrox_script_observation_prefix_is_supported():
    batch = Batch(load_champion("aatrox"), 4, seed=81, threads=1)
    for turn in range(20):
        obs, mask = batch.observe()
        orders = np.empty((4, 2, 3), dtype=np.int32)
        for side in range(2):
            for bot in BOTS:
                selected = actions(bot, obs[:, side], mask[:, side], np.arange(4), turn)
                legacy = actions(bot, obs[:, side, :117], mask[:, side], np.arange(4), turn)
                np.testing.assert_array_equal(selected, legacy)
            orders[:, side] = selected
        batch.advance(orders)


def test_spell_script_repositions_live_returning_orb():
    duel = Duel((load_champion("ahri"), load_champion("darius")), 1)
    duel.scenario(((-500, 0), (100, 0)), (1000, 1000))
    bystander = (Cmd.NOOP, 0, 0)
    duel.advance(((Cmd.Q, 1, 0), bystander), ticks=1)
    for _ in range(40):
        obs, mask = duel.observe(0)
        if any(obs[FIELDS[f"own_projectile_{i}_returning"]] for i in range(8)):
            break
        duel.advance((bystander, bystander), ticks=1)
    else:
        pytest.fail("Returning orb did not enter the public own-object slots")
    command = actions("AggressiveQE", obs, mask, [1], turn=0)[0]
    assert command[0] == Cmd.R
    duel.advance((command.tolist(), bystander), ticks=1)
    for _ in range(40):
        if any(event["type"] == "true_dmg" for event in duel.snapshot()["events"]):
            break
        duel.advance((bystander, bystander), ticks=1)
    else:
        pytest.fail("Redirected return path did not hit the opponent")


def test_cannon_script_casts_through_live_gate():
    duel = Duel((load_champion("jayce"), load_champion("darius")), 1)
    duel.scenario(((-420, 0), (420, 0)), (1000, 1000))
    bystander = (Cmd.NOOP, 0, 0)
    for turn, expected in enumerate((Cmd.E, Cmd.Q)):
        obs, mask = duel.observe(0)
        command = actions("AggressiveQE", obs, mask, [1], turn=turn)[0]
        assert command[0] == expected
        duel.advance((command.tolist(), bystander), ticks=1)
    for _ in range(35):
        if any(m["kind"] == "jayce_q" and m["accelerated"] for m in duel.snapshot()["missiles"]):
            break
        duel.advance((bystander, bystander), ticks=1)
    else:
        pytest.fail("Cannon projectile did not accelerate through the gate")


def test_explicit_cross_matchup_respects_champion_eligibility():
    roster = ("darius", "camille")
    mixed = Entrant("mixed", roster)
    solo = Entrant("solo", ("darius",))
    assert champion_pairings(mixed, mixed, roster, cross_only=True) == [("darius", "camille"), ("camille", "darius")]
    assert champion_pairings(mixed, solo, roster, cross_only=True) == [("camille", "darius")]
    with pytest.raises(ValueError, match="No eligible matchup"):
        champion_pairings(solo, solo, roster, cross_only=True)


def test_cross_champion_round_robin_keeps_same_openings_and_reports_zero_sum():
    roster = ("darius", "camille")
    specs = {key: load_champion(key, limit=.4) for key in roster}
    competitors = [Entrant("axe", ("darius",), bot="AggressiveQE"),
                   Entrant("hook", ("camille",), bot="KiteAndAA")]
    settings = dict(pairs=3, seed=11, device="cpu", threads=1, temperature=0.)
    report = round_robin(competitors, roster, specs, **settings)
    assert round_robin(competitors, roster, specs, **settings) == report
    assert report["games"] == [[0, 6], [6, 0]]
    match = report["matches"][0]
    assert match["champions"] == list(roster)
    assert match["wins"]+match["draws"]+match["losses"] == 6
    assert len(match["seat0"]) == len(match["seat1"]) == len(report["opening_seeds"]) == 3
    assert report["scores"][0][1]+report["scores"][1][0] == 1
    assert report["wins"][0][1]+report["wins"][1][0]+report["draws"][0][1] == 6
    assert report["win_rates"][0][1] == match["wins"]/6
    assert sum(report["nash_support"]) == pytest.approx(1.)
    assert report["max_exploitability"] == pytest.approx(0.)


def test_directory_checkpoints_legacy_inference_and_output(tmp_path, monkeypatch):
    model = Policy(width=8, obs_size=117)
    spec = load_champion("aatrox", limit=.25)
    spec.pop("champion")
    config = dict(width=8, layers=1, auxiliary_weight=.1, aim_bias=1.1, bf16=False, algo="ppo")
    for update in (3, 12):
        path = tmp_path/"ppo"/"snapshots"/f"policy-{update:05d}.pt"
        save(path, dict(kind="mirror-policy", version=1, update=update, ema=model.state_dict(), config=config, spec=spec))
    assert checkpoint_path(tmp_path/"ppo").stem == "policy-00012"
    selected = checkpoint_path(tmp_path/"ppo", 3)
    assert selected.stem == "policy-00003"
    loaded = load_model(torch.load(selected, weights_only=True), "cpu")
    obs = torch.randn(1, 2, OBS_SIZE)
    h = loaded.initial(2, "cpu")
    torch.testing.assert_close(loaded(obs, h)[0], model(obs[..., :117], h)[0], rtol=0, atol=0)

    out = tmp_path/"results"
    monkeypatch.setattr(sys, "argv", ["tournament", str(tmp_path/"ppo"), "--round", "3", "--bots", "Random",
                                    "--pairs", "2", "--out", str(out), "--temperature", "0"])
    main()
    report = json.loads((out/"tournament.json").read_text())
    assert report["players"][0]["magnet_mode"] == "uniform"
    assert report["champions"] == ["aatrox"]
    assert report["games"][0][1] == 4
    assert (out/"heatmap.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
