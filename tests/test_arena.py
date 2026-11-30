import math

import numpy as np
import pytest

from ataraxos import _arena
from ataraxos.arena import Batch, Cmd, Duel, ENTITY_KINDS, FIELDS, METRICS, NUM_DIRS, NUM_DISTS, load_spec

N = (Cmd.NOOP, 0, 0)
MX = (Cmd.MOVE, 0, 0)


def duel(distance=500, hp=(1100.3, 1100.3), *, spec=None):
    game = Duel(spec or load_spec())
    game.scenario(((0, 0), (distance, 0)), hp)
    return game


def advance(g, a=N, b=N, ticks=1):
    g.advance((a, b), ticks=ticks)
    return g.snapshot()


def stat(g, name):
    return g.stats()[METRICS.index(name)]


def field(o, name):
    side, _, key = name.partition("_")
    if side in ("own", "enemy"):
        group = "fighter_cats" if key in FIELDS["fighter_cats"] else "fighter_feat"
        return o[group][int(side == "enemy"), FIELDS[group][key]]
    return o["global_feat"][FIELDS["global_feat"][name]]


def test_stats_and_spawn():
    s = load_spec()
    a = _arena.attributes(s)
    assert a["hp"] == pytest.approx(1100.3)
    assert a["hp5"] == pytest.approx(4.975)
    assert a["ad"] == pytest.approx(79.75)
    assert a["armor"] == pytest.approx(56.96)
    assert a["mr"] == pytest.approx(40.0975)
    assert a["as"] == pytest.approx(0.71528625)
    assert a["windup"] == pytest.approx(0.19737)
    for seed in range(10):
        frame = Duel(s, seed).snapshot()
        p, q = [np.array(x["pos"]) for x in frame["players"]]
        assert frame["radius"] == 1000
        assert np.array_equal(p, -q)
        assert 650 <= np.linalg.norm(p-q) <= 950


@pytest.mark.parametrize("stage,x,y,expected", [
    (1, 475, 90, 2), (1, 474.99, 90, 1), (1, 690, 0, 1),
    (1, 690.01, 0, 0), (1, 625, 155, 1), (1, 625, 155.01, 0),
    (1, 675, 140, 0), (2, 475, 250, 2), (2, 355, 200, 2),
    (2, 354.99, 200, 1), (2, -165, 0, 1), (2, -165.01, 0, 0),
    (3, 380, 0, 2), (3, 380.01, 0, 1), (3, 500, 0, 1), (3, 500.01, 0, 0),
])
def test_q_geometry(stage, x, y, expected):
    assert _arena.q_hit(load_spec(), stage, x, y) == expected


def test_q_full_circle_variant():
    s = load_spec()
    s["q"]["circle_all"] = True
    assert _arena.q_hit(s, 3, 565, 0) == 1
    assert _arena.q_hit(s, 3, 445, 0) == 2
    assert _arena.q_hit(s, 1, 410, 0) == 2


def test_q_dash_and_flash_translate_locked_direction():
    for cmd, distance, shift, dx in [(Cmd.E, 800, 300, 0), (Cmd.FLASH, 900, 400, 0),
                                     (Cmd.E, 850, 300, 4)]:
        g = duel(distance)
        if dx:
            g.scenario(((0, 0), (500, 300)), (1100.3, 1100.3))
            g.advance(((Cmd.Q, 625, 0), N), points=(True, False), ticks=4)
            g.advance(((Cmd.E, 0, 300), N), points=(True, False), ticks=14)
        else:
            advance(g, (Cmd.Q, 0, 0), ticks=4)
            snap = advance(g, (cmd, 0, NUM_DISTS-1), ticks=14)
            assert snap["players"][0]["pos"][0] == pytest.approx(shift)
        assert stat(g, "q1_sweet") == 1
        assert stat(g, "qe" if cmd == Cmd.E else "qflash") == 1


def test_q_e_flash_combo_and_w_flash_origin():
    g = duel(930)
    advance(g, (Cmd.Q, 0, 0), ticks=2)
    advance(g, (Cmd.E, 0, 1), ticks=2)
    advance(g, (Cmd.FLASH, 0, 2), ticks=14)
    assert stat(g, "qe") == stat(g, "qflash") == stat(g, "q1_sweet") == 1
    g = duel(930)
    advance(g, (Cmd.W, 0, 0), ticks=2)
    state = advance(g, (Cmd.FLASH, 0, NUM_DISTS-1), ticks=6)
    assert state["missiles"][0]["pos"] == pytest.approx((400, 0))
    assert advance(g, ticks=10)["tethers"]


def test_q_recast_window_and_cd_start():
    g = duel(550)
    first = advance(g, (Cmd.Q, 0, 0), ticks=18)["players"][0]
    assert first["q_stage"] == 2
    assert first["q_window"] == pytest.approx(3.4)
    assert first["q_cd"] == 0
    assert not g.observe(0)["legal_cmd"][Cmd.Q]
    assert advance(g, ticks=102)["players"][0]["q_cd"] == pytest.approx(10)
    assert not g.observe(0)["legal_cmd"][Cmd.Q]
    advance(g, ticks=300)
    assert g.observe(0)["legal_cmd"][Cmd.Q]
    g = duel(400)
    for _ in range(2):
        advance(g, (Cmd.Q, 0, 0), ticks=30)
    assert advance(g, (Cmd.Q, 0, 0), ticks=17)["players"][0]["q_cd"] == 0
    assert advance(g)["players"][0]["q_cd"] == pytest.approx(10)


def test_w_hit_speed_slow_pull_damage_and_escape():
    g = duel(500)
    start = advance(g, (Cmd.W, 0, 0), ticks=8)
    assert start["missiles"][0]["pos"] == (0, 0)
    assert advance(g)["missiles"][0]["pos"] == (60, 0)
    hit = advance(g, ticks=5)
    assert hit["tethers"][0]["left"] == pytest.approx(1.5)
    impact = (30 + .4*79.75)*100/156.96
    assert hit["players"][1]["hp"] == pytest.approx(1100.3 - impact + .995/30)
    assert hit["players"][1]["ms"] == pytest.approx(345*.75)
    advance(g, b=(Cmd.MOVE, NUM_DIRS//4, 0), ticks=14)
    g.advance((N, (Cmd.STOP, 0, 0)), points=(False,True), ticks=30)
    assert stat(g, "w_pull") == 0
    state = advance(g)
    assert state["players"][1]["pull"]
    assert stat(g, "w_pull") == 1
    assert sum(g.observe(1)["legal_cmd"]) == 1
    assert advance(g, ticks=15)["players"][1]["pos"] == pytest.approx((500,0))

    for cmd in [Cmd.MOVE, Cmd.FLASH, Cmd.E]:
        g = duel(500)
        advance(g, (Cmd.W, 0, 0), ticks=14)
        snap = advance(g, b=(cmd, NUM_DIRS//4, NUM_DISTS-1), ticks=30)
        assert not snap["tethers"]
        assert stat(g, "w_escape") == 1
        assert stat(g, "w_pull") == 0
    g = duel(900)
    assert advance(g, (Cmd.W, 0, 0), ticks=25)["tethers"]
    g = duel(935)
    g.scenario(((-70, 0), (935, 0)), (1100.3, 1100.3))
    assert not advance(g, (Cmd.W, 0, 0), ticks=25)["tethers"]


def chained(spec=None):
    game = Duel(spec or load_spec())
    game.scenario(((-500,0),(0,0)), (1100.3,1100.3))
    snap = advance(game,(Cmd.W,0,0),ticks=14)
    assert snap["events"][0]["type"] == "w_hit"
    return game, snap["tethers"][0]


@pytest.mark.parametrize("x,y,inside", [
    (-115,0,True), (-115.01,0,False),
    (0,110+150*115/821.5,True), (0,110+150*115/821.5+.01,False),
    (706.5,0,True), (706.51,0,False),
    (-115,-110,True), (-115,110,True), (-115,-110.01,False), (-115,110.01,False),
    (706.5,-260,True), (706.5,260,True), (706.5,-260.01,False), (706.5,260.01,False),
])
def test_w_trapezoid_center_boundary(x, y, inside):
    game, tether = chained()
    np.testing.assert_allclose(tether["poly"], [(-115,-110),(706.5,-260),(706.5,260),(-115,110)])
    assert tether["progress"] == 0
    game.advance((N,(Cmd.FLASH,x,y)), points=(False,True), ticks=1)
    if math.hypot(x,y) > 400:
        game.advance((N,(Cmd.E,x,y)), points=(False,True), ticks=12)
        game.advance((N,(Cmd.MOVE,x,y)), points=(False,True), ticks=1)
        waited = 14
    else:
        waited = 1
    if inside:
        assert game.snapshot()["tethers"][0]["progress"] == pytest.approx(waited/45)
    final = advance(game,ticks=45-waited)
    assert stat(game,"w_escape") == int(not inside)
    assert stat(game,"w_pull") == int(inside)
    if inside:
        event = next(e for e in final["events"] if e["type"] == "w_pull")
        assert event["pos"] == pytest.approx((x,y))
        assert event["to"] == pytest.approx((0,0))
        assert event["damage"] > 0


def test_w_lateral_escape_and_legacy_rectangle():
    new, _ = chained()
    new.advance((N,(Cmd.MOVE,0,500)), points=(False,True), ticks=16)
    assert stat(new,"w_escape") == 1
    assert new.snapshot()["events"][0]["type"] == "w_escape"
    legacy = load_spec()
    legacy["w"].pop("tether_near_half_width")
    legacy["w"].pop("tether_far_half_width")
    legacy["w"].update(tether_half_width=175,tether_back=175)
    old, tether = chained(legacy)
    assert tether["poly"] == [(-175,-175),(706.5,-175),(706.5,175),(-175,175)]
    old.advance((N,(Cmd.MOVE,0,500)), points=(False,True), ticks=16)
    assert stat(old,"w_escape") == 0
    new, _ = chained()
    new.advance((N,(Cmd.MOVE,935,0)), points=(False,True), ticks=45)
    assert stat(new,"w_pull") == 1


def test_combat_events_are_tick_local_and_use_post_mitigation_numbers():
    game = duel(250,hp=(800,1100.3))
    pre = advance(game,(Cmd.ATTACK,0,0),ticks=8)
    p = pre["players"][0]
    assert p["aa_empowered"] and 0 < p["aa_windup"] < p["aa_windup_total"]
    assert not pre["events"]
    snap = advance(game)
    passive, heal = snap["events"]
    assert passive["type"] == "passive_hit"
    assert passive["seat"] == 0 and passive["target"] == (250,0)
    assert passive["physical"] == pytest.approx(79.75*100/156.96)
    assert passive["magic"] == pytest.approx(passive["passive_heal"])
    assert heal["type"] == "heal"
    assert heal["amount"] == pytest.approx(.16*(passive["physical"]+passive["magic"])+passive["passive_heal"])
    assert snap["players"][0]["aa_swing"]["empowered"]
    assert snap["players"][0]["aa_swing"]["left"] == pytest.approx(.32)
    assert not advance(game)["events"]
    advance(game,ticks=33)
    snap = advance(game,(Cmd.ATTACK,0,0),ticks=9)
    normal = snap["events"][0]
    assert normal["type"] == "aa_hit" and normal["physical"] > 0 and normal["magic"] == 0
    assert not snap["players"][0]["aa_swing"]["empowered"]

    game = duel(550,hp=(800,1100.3))
    impact, heal = advance(game,(Cmd.Q,0,0),ticks=18)["events"]
    assert impact["type"] == "q_impact" and impact["stage"] == 1
    assert impact["hit"] and impact["sweet"] and impact["pos"] == (550,0)
    assert impact["damage"] == pytest.approx((40+.75*79.75)*1.75*100/156.96)
    assert heal["amount"] == pytest.approx(.16*impact["damage"])
    assert advance(game,(Cmd.E,0,0))["events"][0]["type"] == "e_cast"
    flash = advance(game,(Cmd.FLASH,0,0))["events"][0]
    assert flash["type"] == "flash_cast" and flash["from"] != flash["to"]
    assert advance(game,(Cmd.R,0,0),ticks=8)["events"][0]["type"] == "r_cast"


def test_passive_aa_range_damage_healing_and_reduction():
    g = duel(354, hp=(800, 1100.3))
    assert g.observe(0)["legal_cmd"][Cmd.ATTACK]
    hp = advance(g, (Cmd.ATTACK, 0, 0), ticks=8)["players"][1]["hp"]
    assert hp == pytest.approx(1100.3)
    snap = advance(g)
    p, b = snap["players"]
    a = _arena.attributes(load_spec())
    magic = a["passive_damage"]*a["hp"]*100/(100+a["mr"])
    damage = a["ad"]*100/(100+a["armor"])+magic
    assert b["hp"] == pytest.approx(1100.3 - damage + .995/30)
    assert p["hp"] == pytest.approx(800 + .995*.3 + .16*damage + magic)
    assert p["passive_cd"] == pytest.approx(a["passive_cd"]-2)
    assert p["aa_range"] == 305
    assert not g.observe(0)["legal_cmd"][Cmd.ATTACK]
    g = duel(500)
    g.scenario(((0,0),(500,0)), (800,1100.3))
    advance(g, (Cmd.ATTACK,0,0), ticks=9)
    assert stat(g,"passive_hit") == 0


def test_other_hits_reduce_passive_and_r_amps_ad_healing():
    g = duel(330, hp=(700, 1100.3))
    advance(g, (Cmd.ATTACK, 0, 0), ticks=9)
    p = advance(g, (Cmd.R, 0, 0), ticks=8)["players"][0]
    assert p["ad"] == pytest.approx(79.75 * 1.2)
    assert p["ms_bonus"] == pytest.approx(.6)
    assert advance(g, ticks=15)["players"][0]["ms_bonus"] == pytest.approx(.6*.9**2)
    before = g.snapshot()["players"][0]
    end = advance(g, (Cmd.Q, 0, 0), ticks=18)["players"][0]
    dmg = (40+.75*79.75*1.2)*100/156.96
    assert end["hp"] - before["hp"] == pytest.approx(.16 * 1.5 * dmg + .995*.6)
    assert before["passive_cd"] - end["passive_cd"] == pytest.approx(2.6)
    advance(g, ticks=300)
    assert g.snapshot()["players"][0]["ms_bonus"] == 0


def test_attack_move_and_e_attack_reset():
    g = duel(310)
    advance(g, (Cmd.ATTACK, 0, 0), ticks=4)
    assert advance(g, MX, ticks=6)["players"][0]["pos"][0] > 0
    assert stat(g, "aa_hit") == 0
    advance(g, (Cmd.ATTACK, 0, 0), ticks=9)
    assert stat(g, "aa_hit") == 1
    advance(g, (Cmd.MOVE, 4, 0), ticks=1)
    assert not g.observe(0)["legal_cmd"][Cmd.ATTACK]
    advance(g, (Cmd.E, 0, 0), ticks=6)
    assert g.observe(0)["legal_cmd"][Cmd.ATTACK]
    advance(g, (Cmd.ATTACK, 0, 0), ticks=9)
    assert stat(g, "aa_hit") == 2


def test_point_attack_move_engages_in_range_and_keeps_its_ground_destination():
    g = duel(620)
    g.advance(((Cmd.ATTACK_MOVE, 525, 0), N), points=(True, False), ticks=25)
    assert g.snapshot()["players"][0]["aa_windup"] > 0
    first = advance(g, ticks=9)
    assert first["players"][1]["hp"] < 1100.3
    assert stat(g, "passive_hit") == 1

    # A ground order short of attack range stops where it was clicked.
    g = duel(620)
    g.advance(((Cmd.ATTACK_MOVE, 100, 0), N), points=(True, False), ticks=90)
    assert g.snapshot()["players"][0]["pos"] == pytest.approx((100, 0))
    assert stat(g, "aa_hit") == 0


@pytest.mark.parametrize("cmd", range(1,8))
def test_delay_is_bitwise_through_enemy_command(cmd):
    g, h = duel(340), duel(340)
    advance(h, b=(cmd, 0, 0))
    advance(g)
    for _ in range(6):
        a, b = g.observe(0), h.observe(0)
        for key in a:
            assert a[key].tobytes() == b[key].tobytes(), key
        advance(g)
        advance(h)
    a, b = g.observe(0), h.observe(0)
    assert any(a[key].tobytes() != b[key].tobytes() for key in a)


def test_own_live_enemy_history_and_whole_episode_mirror():
    g = duel(800)
    o = g.observe(0)
    advance(g, (Cmd.MOVE, 3, 0), (Cmd.W, 0, 0), 3)
    n = g.observe(0)
    m = g.observe(0, mirror=True)
    assert field(n,"enemy_cast_cmd") == field(o,"enemy_cast_cmd") == 0
    assert field(n,"own_vy") != 0
    for name in ("own_vy", "center_y", "last_dy", "move_dy"):
        assert field(n,name) == -field(m,name)
    assert field(n,"distance") == field(m,"distance")
    advance(g, ticks=10)
    assert field(g.observe(0),"enemy_cast_cmd") == Cmd.W
    advance(g, ticks=1)
    o = g.observe(0)
    active = o["entity_cats"][o["entity_mask"]]
    assert [1, ENTITY_KINDS["projectile:aatrox_w"], 1] in active.tolist()


def test_timeouts_kills_double_kills_and_boundary():
    for hp, expected in [((800,900),0), ((1000,800),1), ((800,800),.5)]:
        g = duel(850,hp,spec=load_spec(limit=1))
        assert field(g.observe(0),"time_left") == 1
        s = advance(g,ticks=30)
        assert s["done"] and not s["kill"] and s["score"] == expected
        assert field(g.observe(0),"time_left") == 0
    for hp, expected in [((800,1),1), ((1,800),0), ((1,1),.5)]:
        g = duel(230,hp)
        s = advance(g,(Cmd.ATTACK,0,0),(Cmd.ATTACK,0,0),ticks=9)
        assert s["done"] and s["kill"] and s["score"] == expected
    g = duel(1)
    g.scenario(((800,0),(930,0)), (1000,1000))
    s = advance(g,(Cmd.FLASH,0,1),ticks=2)
    assert all(math.hypot(*a["pos"]) <= 935+1e-8 for a in s["players"])


def test_batch_matches_duel_and_round_trips_exactly():
    spec = load_spec(limit=.3)
    g, h = Batch(spec, 70, 44, 2, False), Duel(spec, 44)
    a = np.zeros((70,2,3),dtype=np.int32)
    a[:,:,:] = (Cmd.W,0,0)
    for _ in range(3):
        batch_obs, scalar = g.observe(), h.observe(0)
        for key in scalar:
            np.testing.assert_array_equal(batch_obs[key][0, 0], scalar[key])
        g.advance(a)
        advance(h,(Cmd.W,0,0),(Cmd.W,0,0),ticks=2)
    restored = Batch(spec,70,12,2,True)
    restored.restore(g.state())
    for _ in range(8):
        current, clone = g.observe(), restored.observe()
        for key in current:
            np.testing.assert_array_equal(current[key], clone[key])
        for x,y in zip(g.advance(a),restored.advance(a)):
            np.testing.assert_array_equal(x,y)


def test_checked_body_selection_attack_and_displacement_limits():
    g = duel(355)
    p = g.snapshot()["players"][0]
    assert p["body"] == p["radius"] == 65
    assert p["select_radius"] == 135
    assert p["aa_range"] == 355 and g.observe(0)["legal_cmd"][Cmd.ATTACK]
    assert not duel(355.01).observe(0)["legal_cmd"][Cmd.ATTACK]
    g = duel(305)
    advance(g,(Cmd.ATTACK,0,0),ticks=44)
    assert g.snapshot()["players"][0]["aa_range"] == 305
    assert g.observe(0)["legal_cmd"][Cmd.ATTACK]
    active_r = advance(g,(Cmd.R,0,0),ticks=8)["players"][0]
    assert active_r["body"] == 68.25
    assert active_r["aa_range"] == 308.25
    assert _arena.q_hit(load_spec(),2,540,0) == 1
    assert _arena.q_hit(load_spec(),2,540.01,0) == 0
    for cmd,target,expected in ((Cmd.E,1,75),(Cmd.E,1000,300),(Cmd.FLASH,1000,400)):
        g = duel(820)
        g.advance(((cmd,target,0),N),points=(True,False),ticks=12)
        assert g.snapshot()["players"][0]["pos"] == pytest.approx((expected,0))


def test_structured_native_shapes_and_entity_capacity(tmp_path):
    import os
    import subprocess
    from ataraxos.arena import OBS_SHAPES, ROOT

    game = duel()
    actor, critic = game.observe(0), game.observe_privileged(0)
    assert critic.keys() - actor.keys() == {"privileged_feat", "belief_target", "belief_cast"}
    for key, value in critic.items():
        assert value.shape == OBS_SHAPES[key] and value.flags.c_contiguous
        expected = (np.bool_ if key in ("entity_mask", "legal_cmd", "uses_dir", "uses_dist")
                    else np.uint8 if key.endswith("_cats") or key == "belief_cast" else np.float32)
        assert value.dtype == expected
        assert np.isfinite(value).all()
    for key in ("entity_mask", "entity_feat", "entity_cats"):
        assert not actor[key].any()

    exe = tmp_path / "native_observation"
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O1", "-I", str(ROOT/"cpp"),
                    str(ROOT/"tests"/"native_observation.cpp"), str(ROOT/"cpp"/"arena.cpp"),
                    "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


@pytest.mark.parametrize("slot", range(NUM_DISTS))
def test_aatrox_e_and_flash_distance_bins(slot):
    for cmd, expected, ticks in ((Cmd.E, 75 + slot * 56.25, 15), (Cmd.FLASH, 80 + slot * 80, 1)):
        game = duel(900)
        obs = game.observe(0)
        assert obs["uses_dist"][cmd] and obs["uses_dir"][cmd]
        frame = advance(game, (cmd, 0, slot), ticks=ticks)
        assert frame["players"][0]["pos"] == pytest.approx((expected, 0))
        assert field(game.observe(0), "last_dist") == pytest.approx(slot / (NUM_DISTS-1))


@pytest.mark.parametrize("direction", range(NUM_DIRS))
def test_32_directions_are_equally_spaced_and_mirror_consistent(direction):
    phase = math.tau * direction / NUM_DIRS
    mirrored = (NUM_DIRS-direction) % NUM_DIRS
    first, second = duel(900), duel(900)
    a = advance(first, (Cmd.FLASH, direction, 0))["players"][0]["pos"]
    b = advance(second, (Cmd.FLASH, mirrored, 0))["players"][0]["pos"]
    assert a == pytest.approx((80*math.cos(phase), 80*math.sin(phase)))
    assert a == pytest.approx((b[0], -b[1]))
    f = FIELDS["global_feat"]
    ordinary = first.observe(0)["global_feat"]
    reflected = second.observe(0, mirror=True)["global_feat"]
    np.testing.assert_allclose(ordinary[[f["last_dx"],f["last_dy"]]],
                               reflected[[f["last_dx"],f["last_dy"]]], atol=1e-7)


def test_belief_targets_use_the_delayed_mirrored_basis():
    game = duel(520)
    original = np.asarray(game.snapshot()["players"][1]["pos"])
    frame = advance(game, (Cmd.MOVE, NUM_DIRS//4, 0), (Cmd.MOVE, 3*NUM_DIRS//4, 0), ticks=5)
    own, enemy = frame["players"]
    delta = original - own["pos"]
    x = delta / np.linalg.norm(delta)
    y = np.array([-x[1], x[0]])
    residual = (np.asarray(enemy["pos"]) - original) / 300
    velocity = np.asarray(enemy["velocity"]) / load_spec()["stats"]["speed"]
    instant = np.asarray(enemy["pos"]) - own["pos"]
    instant /= np.linalg.norm(instant)
    assert abs(instant @ y) > .04
    for mirror in (False, True):
        basis = np.stack((x, -y if mirror else y))
        target = game.observe_privileged(0, mirror=mirror)
        np.testing.assert_allclose(target["belief_target"], np.r_[basis @ residual, basis @ velocity], atol=2e-7)
        assert target["belief_cast"][0] == Cmd.NOOP
    advance(game, b=(Cmd.W, 0, 0))
    assert game.observe_privileged(0)["belief_cast"][0] == Cmd.W
    assert field(game.observe(0), "enemy_cast_cmd") == Cmd.NOOP
