import pytest

from ataraxos.arena import Cmd, Duel, FIELDS, NUM_DISTS, load_champion


NOOP = (Cmd.NOOP, 0, 0)


def duel(champion, distance, *, customize=None, origin=0):
    spec = load_champion(champion)
    if customize:
        customize(spec)
    game = Duel((spec, load_champion("ahri")))
    game.scenario(((origin, 0), (origin + distance, 0)), (5000, 5000))
    return game


def steps(game, ticks=1, first=NOOP, second=NOOP, points=(False, False)):
    game.advance((first, second), points=points, ticks=1)
    history = [game.snapshot()]
    for _ in range(ticks - 1):
        game.continue_tick()
        history.append(game.snapshot())
    return history


def step(game, ticks=1, **actions):
    return steps(game, ticks, **actions)[-1]


def objects(frame, kind):
    return [obj for obj in frame["objects"] if obj["kind"] == kind and obj["seat"] == 0]


def impacts(history, kind):
    return [event for frame in history for event in frame["events"] if event.get("kind") == kind]


def test_hwei_book_opens_while_moving_and_cancels_without_cost():
    game = duel("hwei", 1750, origin=-875)
    before = step(game, first=(Cmd.MOVE, 0, 0))["players"][0]
    opened = step(game, first=(Cmd.Q, 0, 0))["players"][0]
    assert opened["hwei_book"] == 1
    assert opened["q_cd"] == 0
    assert opened["resource"] == before["resource"]
    assert opened["pos"][0] > before["pos"][0]

    cancelled = step(game, first=(Cmd.R, 0, 0))["players"][0]
    assert cancelled["hwei_book"] == 0
    assert cancelled["q_cd"] == cancelled["r_cd"] == 0
    assert cancelled["resource"] == before["resource"]

    step(game, first=(Cmd.Q, 0, 0))
    lightning = step(game, 17, first=(Cmd.W, 875, 0), points=(True, False))
    assert lightning["players"][0]["hwei_book"] == 0
    assert 7 < lightning["players"][0]["q_cd"] < 8
    assert lightning["players"][0]["resource"] < before["resource"] - 98
    circle, = objects(lightning, "hwei_qw")
    assert circle["pos"] == pytest.approx((875, 0))
    assert circle["radius"] == 225
    assert circle["activate"] == pytest.approx(.4333, abs=1/30)
    assert not game.observe(0)["legal_cmd"][Cmd.Q]
    hit, = impacts(steps(game, 33), "hwei_qw")
    assert hit["hit"]


def test_hwei_fear_signature_and_root_have_distinct_effects():
    game = duel("hwei", 320)
    step(game, first=(Cmd.E, 0, 0))
    feared = step(game, 16, first=(Cmd.Q, 0, 0))
    assert feared["players"][1]["fear"] > .8
    assert feared["players"][0]["mark_kind"] == "hwei_signature"
    assert not game.observe_privileged(1)["legal_cmd"][Cmd.Q]
    step(game, first=(Cmd.Q, 0, 0))
    history = steps(game, 56, first=(Cmd.Q, 0, 0))
    assert history[0]["players"][1]["pos"][0] > feared["players"][1]["pos"][0]
    assert any(objects(frame, "hwei_signature") for frame in history)
    strike, = impacts(history, "hwei_signature")
    assert strike["hit"]
    assert history[-1]["players"][0]["mark_kind"] == ""

    game = duel("hwei", 500)
    step(game, first=(Cmd.E, 0, 0))
    history = steps(game, 51, first=(Cmd.W, 500, 0), points=(True, False))
    assert any(objects(frame, "hwei_ew") for frame in history)
    assert any(frame["players"][1]["root"] > 1 for frame in history)
    mask = game.observe_privileged(1)["legal_cmd"]
    assert not mask[Cmd.MOVE] and not mask[Cmd.FLASH]
    assert mask[Cmd.ATTACK] and mask[Cmd.Q]


def test_hwei_w_tools_share_cooldown_and_support_movement_shield_or_mana():
    game = duel("hwei", 700)
    step(game, first=(Cmd.MOVE, 0, 0))
    step(game, first=(Cmd.W, 0, 0))
    current = step(game, 14, first=(Cmd.Q, 0, 0))
    trail, = objects(current, "hwei_wq")
    assert trail["to"][0] - trail["pos"][0] == pytest.approx(1200)
    assert current["players"][0]["ms_bonus"] == pytest.approx(.30)

    game = duel("hwei", 600)
    step(game, first=(Cmd.W, 0, 0))
    shield = step(game, 45, first=(Cmd.W, 0, 0), points=(True, False))
    assert shield["players"][0]["shield_all"] > 40
    assert objects(shield, "hwei_ww")[0]["radius"] == 350

    game = duel("hwei", 400)
    step(game, first=(Cmd.W, 0, 0))
    lights = step(game, first=(Cmd.E, 0, 0))["players"][0]
    assert game.observe(0)["fighter_feat"][0, FIELDS["fighter_feat"]["w_charges"]] > 0
    hit = step(game, 18, first=(Cmd.ATTACK, 0, 0))
    assert hit["players"][0]["resource"] > lights["resource"] + 40
    assert hit["players"][1]["hp"] < hit["players"][1]["hp_max"]
    assert not game.observe(0)["legal_cmd"][Cmd.W]


def test_hwei_ultimate_follows_target_grows_and_detonates_once():
    game = duel("hwei", 380)
    history = steps(game, 122, first=(Cmd.R, 0, 0))
    whirlpools = [obj for frame in history for obj in objects(frame, "hwei_r")]
    assert whirlpools[0]["radius"] == pytest.approx(150)
    assert 490 < whirlpools[-1]["radius"] < 500
    assert not objects(history[-1], "hwei_r")
    hits = impacts(history, "hwei_r")
    assert [(hit["stage"], hit["hit"]) for hit in hits] == [(1, True), (2, True)]
    assert history[-1]["players"][1]["hp"] < history[0]["players"][1]["hp"] - 140


def test_hwei_qe_front_deals_initial_burst_before_trail_ticks():
    game = duel("hwei", 500)
    step(game, first=(Cmd.Q, 0, 0))
    history = steps(game, 42, first=(Cmd.E, 1200, 0), points=(True, False))
    trail = next(objects(frame, "hwei_qe")[0] for frame in history if objects(frame, "hwei_qe"))
    assert trail["radius"] == 112.5
    assert trail["to"][0] - trail["pos"][0] == pytest.approx(1200)

    hp = [frame["players"][1]["hp"] for frame in history]
    first = next(i for i in range(1, len(hp)) if hp[i] < hp[i - 1])
    assert hp[first - 1] - hp[first] == pytest.approx(50 / (1 + .35135), abs=.04)
    assert hp[-1] < hp[first] - 15
    assert history[-1]["players"][1]["slow"] > 0


@pytest.mark.parametrize(("target", "dodge", "hit"), [
    ((500, 350), False, True),
    ((500, 350), True, False),
    ((720, 394), False, False),
])
def test_hwei_ee_warns_before_biting_and_respects_rectangle_corners(target, dodge, hit):
    game = duel("hwei", 500)
    game.scenario(((0, 0), target), (5000, 5000))
    step(game, first=(Cmd.E, 0, 0))
    preparing = steps(game, 12, first=(Cmd.E, 500, 0), points=(True, False))
    warning, = objects(preparing[-1], "hwei_ee")
    assert warning["activate"] == pytest.approx(.2167, abs=1/30)
    assert warning["dir"] == pytest.approx((1, 0))
    assert warning["radius"] == 340 and warning["inner_radius"] == 170
    assert warning["shape"] == "rectangle"
    assert tuple(warning["poly"]) == ((330, -340), (670, -340), (670, 340), (330, 340))
    assert not impacts(preparing, "hwei_ee")

    movement = (Cmd.MOVE, 500, 700) if dodge else NOOP
    aftermath = steps(game, 21, second=movement, points=(False, True))
    bite, = impacts(aftermath, "hwei_ee")
    assert bite["hit"] == hit
    assert bite["castZone"]["poly"] == warning["poly"]
    assert not objects(aftermath[-1], "hwei_ee")
    target_after = aftermath[-1]["players"][1]
    assert (target_after["hp"] < target_after["hp_max"]) == hit


def test_syndra_moving_q_and_w_sphere_recast():
    game = duel("syndra", 700)
    assert not game.observe(0)["legal_cmd"][Cmd.W]
    before = step(game, first=(Cmd.MOVE, 0, 0))["players"][0]["pos"][0]
    q = step(game, first=(Cmd.Q, 160, 0), points=(True, False))
    sphere, = objects(q, "syndra_sphere")
    assert sphere["stage"] == 1
    assert sphere["radius"] == 210
    assert sphere["activate"] == pytest.approx(.6, abs=1/30)
    assert q["players"][0]["pos"][0] > before

    ready = step(game, 19, first=(Cmd.STOP, 0, 0), points=(True, False))
    sphere, = objects(ready, "syndra_sphere")
    assert sphere["stage"] == 0 and sphere["left"] > 5.9
    assert game.observe(0)["legal_cmd"][Cmd.W]
    held = step(game, first=(Cmd.W, 0, 0))
    assert objects(held, "syndra_sphere")[0]["stage"] == 2
    assert game.observe(0)["legal_cmd"][Cmd.W]
    history = steps(game, 26, first=(Cmd.W, 700, 0), points=(True, False))
    thrown, = impacts(history, "syndra_w")
    assert thrown["hit"]
    hit = history[-1]
    assert hit["players"][1]["slow"] > 1
    assert hit["players"][0]["w_cd"] > 12
    assert objects(hit, "syndra_sphere")[0]["left"] > 5.5


def test_syndra_e_sphere_stuns_past_cone_and_ultimate_caps_at_seven():
    game = duel("syndra", 900)
    step(game, 20, first=(Cmd.Q, 320, 0), points=(True, False))
    assert not game.observe(0)["legal_cmd"][Cmd.R]
    pushed = steps(game, 21, first=(Cmd.E, 0, 0))
    direct, = [hit for hit in impacts(pushed, "syndra_e") if hit["type"] == "skill_impact"]
    assert not direct["hit"]
    assert any(hit["hit"] for hit in impacts(pushed, "syndra_e") if hit["type"] == "projectile_impact")
    assert pushed[-1]["players"][1]["stun"] > 1

    game = duel("syndra", 520, customize=lambda spec: spec["q"].update(cooldown=.1, cost=0))
    for _ in range(9):
        step(game, 4, first=(Cmd.Q, 100, 400), points=(True, False))
    settled = step(game, 20)
    assert len(objects(settled, "syndra_sphere")) == 7
    volley = steps(game, 51, first=(Cmd.R, 0, 0))
    hits = impacts(volley, "syndra_r")
    assert [hit["stage"] for hit in hits if hit["type"] == "skill_impact"] == [7]
    assert sum(hit["hit"] for hit in hits if hit["type"] == "projectile_impact") == 7
    assert len(objects(volley[-1], "syndra_sphere")) == 7
    assert volley[-1]["players"][0]["passive_cd"] == 0


@pytest.mark.parametrize(("enemy", "hit"), [((740, 0), True), ((515, 320), True), ((770, 0), False)])
def test_syndra_e_uses_target_radius_and_exposes_cone(enemy, hit):
    game = duel("syndra", 500)
    game.scenario(((0, 0), enemy), (5000, 5000))
    history = steps(game, 10, first=(Cmd.E, 0, 0))
    cone, = [zone for zone in history[0]["zones"] if zone["kind"] == "syndra_e"]
    assert cone["radius"] == 700
    assert cone["angle"] == pytest.approx(.9773843811)
    impact, = impacts(history, "syndra_e")
    assert impact["hit"] == hit
    assert impact["castZone"]["range"] == cone["range"]
    assert impact["castZone"]["angle"] == cone["angle"]


@pytest.mark.parametrize(("wait", "restore"), [(0, 40), (121, 0)])
def test_syndra_passive_restores_mana_once_on_two_spells_within_window(wait, restore):
    game = duel("syndra", 500, customize=lambda spec: spec["resource"].update(regen=0))
    first = step(game, 20, first=(Cmd.Q, 500, 0), points=(True, False))["players"][0]
    assert first["resource"] == first["resource_max"] - 50
    assert first["passive_cd"] == 0
    if wait:
        step(game, wait)
    second = step(game, 9, first=(Cmd.E, 0, 0))["players"][0]
    assert second["resource"] == first["resource"] - 60 + restore
    assert (second["passive_cd"] > 7.9) == bool(restore)


def test_ekko_gear_returns_and_normal_attack_completes_resonance():
    game = duel("ekko", 170)
    history = steps(game, 68, first=(Cmd.Q, 0, 0))
    zone, = next(objects(frame, "ekko_q") for frame in history if objects(frame, "ekko_q"))
    assert zone["left"] == pytest.approx(1.75)
    assert zone["radius"] == pytest.approx(160)
    hits = impacts(history, "ekko_q")
    assert [hit["stage"] for hit in hits] == [1, 2]
    assert [hit["amount"] for hit in hits] == [110, 90]
    assert history[-1]["players"][0]["stacks"] == 2

    combo = steps(game, 11, first=(Cmd.ATTACK, 0, 0))
    assert combo[-1]["players"][0]["stacks"] == 0
    assert combo[-1]["players"][0]["ms_bonus"] == pytest.approx(.6)
    assert 3.7 < combo[-1]["players"][0]["passive_cd"] <= 4
    assert len(impacts(combo, "ekko_passive")) == 1
    assert step(game, 65)["players"][0]["ms_bonus"] == pytest.approx(.6)
    assert step(game, 15)["players"][0]["ms_bonus"] == 0


def test_ekko_w_arms_before_entering_and_e_extends_attack_range():
    game = duel("ekko", 500)
    active = step(game, 92, first=(Cmd.W, 500, 0), points=(True, False))
    circle, = objects(active, "ekko_w")
    assert circle["radius"] == 375 and circle["activate"] == 0
    assert active["players"][0]["shield_all"] == 0
    assert active["players"][1]["slow"] > 0
    triggered = step(game, 14, first=(Cmd.MOVE, 0, 0))
    assert triggered["players"][0]["shield_all"] == 100
    assert triggered["players"][1]["stun"] > 2.05
    assert not objects(triggered, "ekko_w")

    game = duel("ekko", 1550, origin=-800)
    distant = step(game, 2, first=(Cmd.W, 750, 0), points=(True, False))
    assert objects(distant, "ekko_w")[0]["pos"] == pytest.approx((750, 0))

    game = duel("ekko", 725)
    assert not game.observe(0)["legal_cmd"][Cmd.ATTACK]
    rolled = step(game, 10, first=(Cmd.E, 700, 0), points=(True, False))
    player = rolled["players"][0]
    assert player["pos"][0] == pytest.approx(325)
    assert player["aa_edge_range"] - player["body"] == 425
    assert game.observe(0)["legal_cmd"][Cmd.ATTACK]
    landed = step(game, 12, first=(Cmd.ATTACK, 0, 0))
    assert landed["players"][0]["pos"][0] == pytest.approx(655)
    assert landed["players"][0]["aa_edge_range"] - landed["players"][0]["body"] == 125
    assert landed["players"][1]["hp"] < landed["players"][1]["hp_max"]


def test_ekko_rewinds_exact_frame_and_heals_damage_taken():
    game = duel("ekko", 1020, origin=-500)
    recorded = step(game, 30, first=(Cmd.MOVE, 0, 0))
    step(game, first=(Cmd.FLASH, 400, 0), points=(True, False))
    step(game, 25, second=(Cmd.ATTACK, 0, 0))
    stop = (Cmd.STOP, 0, 0)
    before = step(game, 94, first=stop, points=(True, False))
    assert before["tick"] - recorded["tick"] == 120
    player = before["players"][0]
    assert player["ekko_echo"] == pytest.approx(recorded["players"][0]["pos"])
    assert player["ekko_4s_heal"] > 30
    assert player["pos"] != player["ekko_echo"]

    history = steps(game, 16, first=(Cmd.R, 0, 0))
    assert history[0]["players"][0]["untargetable"] > .45
    rewound = history[-1]["players"][0]
    assert rewound["pos"] == pytest.approx(recorded["players"][0]["pos"])
    assert rewound["untargetable"] == 0
    restored = [event["amount"] for frame in history for event in frame["events"] if event["type"] == "heal"]
    expected = min(player["hp_max"] - player["hp"], 100 * (1 + 3 * player["ekko_4s_heal"] / player["hp_max"]))
    assert restored == pytest.approx([expected], abs=1.5)


def test_ekko_w_detonates_along_r_rewind_path():
    game = duel("ekko", 900, origin=-600)
    # Record 4s trail near x=-600, move+flash right to x=+150, place W at (-300, 0) >375u away, arm W, then R across it.
    step(game, 20, first=(Cmd.STOP, -600, 0), points=(True, False))
    step(game, first=(Cmd.FLASH, -200, 0), points=(True, False))
    step(game, 32, first=(Cmd.MOVE, 150, 0), points=(True, False))
    step(game, 100, first=(Cmd.W, -300, 0), points=(True, False))
    assert objects(game.snapshot(), "ekko_w")
    rewound = steps(game, 18, first=(Cmd.R, 0, 0))
    assert any(frame["players"][0]["shield_all"] == 100 for frame in rewound)
    assert not objects(rewound[-1], "ekko_w")


def test_syndra_e_knockback_distance_and_no_double_damage():
    game = duel("syndra", 350)
    before = step(game, 20, first=(Cmd.Q, 200, 0), points=(True, False))
    history = steps(game, 25, first=(Cmd.E, 500, 0), points=(True, False))
    # Even if both wave and sphere touch the enemy, E damage is only dealt once, plus stun from sphere.
    dmg_taken = before["players"][1]["hp"] - history[-1]["players"][1]["hp"]
    assert 35 < dmg_taken < 55
    assert any(f["players"][1]["stun"] > 1.0 for f in history)
    assert history[-1]["players"][1]["pos"][0] > 700


def test_hwei_qw_isolated_ee_slow_decay_and_ww_instant_shield():
    qw_low = duel("hwei", 600)
    qw_low.scenario(((0, 0), (600, 0)), (5000, 200))
    step(qw_low, first=(Cmd.Q, 0, 0))
    res_low = steps(qw_low, 36, first=(Cmd.W, 600, 0), points=(True, False))
    hit, = impacts(res_low, "hwei_qw")
    assert hit["hit"]
    dmg_low = 200 - res_low[-1]["players"][1]["hp"]
    assert dmg_low > 170

    # Hwei WW grants initial 50 shield on cast start (before 0.3s cast ends).
    ww_game = duel("hwei", 600)
    step(ww_game, first=(Cmd.W, 0, 0))
    started = step(ww_game, first=(Cmd.W, 0, 0), points=(True, False))
    assert started["players"][0]["shield_all"] == pytest.approx(50)


@pytest.mark.parametrize("slot", range(NUM_DISTS))
def test_syndra_q_and_held_w_use_chosen_ground_distance(slot):
    game = duel("syndra", 750, origin=-200)
    game.advance(((Cmd.Q, 0, slot), (Cmd.NOOP, 0, 0)), ticks=19)
    q = next(obj for obj in game.snapshot()["objects"] if obj["kind"] == "syndra_sphere")
    origin = game.snapshot()["players"][0]["pos"][0]
    assert q["pos"] == pytest.approx([origin + 800*slot/(NUM_DISTS-1), 0])
    assert not game.observe(0)["uses_dir"][Cmd.W]
    game.advance(((Cmd.W, 0, 0), (Cmd.NOOP, 0, 0)), ticks=1)
    o = game.observe(0)
    assert o["uses_dist"][Cmd.W] and o["uses_dir"][Cmd.W]
    game.advance(((Cmd.W, 0, slot), (Cmd.NOOP, 0, 0)), ticks=1)
    w = next(obj for obj in game.snapshot()["objects"] if obj["kind"] == "syndra_sphere")
    assert w["pos"] == pytest.approx([origin + 950*slot/(NUM_DISTS-1), 0])


@pytest.mark.parametrize("slot", (0, 2, 4))
def test_hwei_ww_ground_distance_and_book_action_masks(slot):
    game = duel("hwei", 750)
    game.advance(((Cmd.W, 0, 0), (Cmd.NOOP, 0, 0)), ticks=1)
    obs = game.observe(0)
    assert obs["uses_dir"][Cmd.Q] and obs["uses_dir"][Cmd.W] and obs["uses_dist"][Cmd.W]
    assert not obs["uses_dir"][Cmd.E] and not obs["uses_dir"][Cmd.R]
    assert not obs["uses_dist"][Cmd.E] and not obs["uses_dist"][Cmd.R]
    origin = game.snapshot()["players"][0]["pos"][0]
    game.advance(((Cmd.W, 0, slot), (Cmd.NOOP, 0, 0)), ticks=1)
    pool = next(obj for obj in game.snapshot()["objects"] if obj["kind"] == "hwei_ww")
    assert pool["pos"] == pytest.approx([origin + 650*slot/(NUM_DISTS-1), 0])
    assert game.observe(0)["uses_dir"][Cmd.R]


@pytest.mark.parametrize("slot", range(NUM_DISTS))
def test_ekko_e_uses_five_dash_lengths(slot):
    game = duel("ekko", 900)
    game.advance(((Cmd.E, 0, slot), NOOP), ticks=16)
    player = game.snapshot()["players"][0]
    assert player["pos"] == pytest.approx([325*(.4 + .15*slot), 0])
