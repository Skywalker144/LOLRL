import math

import numpy as np
import pytest

from ataraxos import _arena
from ataraxos.arena import Batch, CHAMPIONS, Cmd, Duel, FIELDS, NUM_DIRS, OBS_SHAPES, load_champion


NOOP = (Cmd.NOOP, 0, 0)


def action(command, direction=0, distance=0):
    return command, direction, distance


def scenario(first, second, distance=400, *, hp=(5000, 5000), positions=None):
    game = Duel((load_champion(first), load_champion(second)))
    game.scenario(positions or ((0, 0), (distance, 0)), hp)
    return game


def frames(game, count, first=NOOP, second=NOOP):
    for step in range(count):
        if step:
            game.continue_tick()
        else:
            game.advance((first, second), ticks=1)
        yield game.snapshot()


def tick(game, count=1, first=NOOP, second=NOOP):
    return list(frames(game, count, first, second))[-1]


def events(history, kind):
    return [event for frame in history for event in frame["events"] if event["type"] == kind]


@pytest.mark.parametrize("champion,attributes,geometry,resource,cooldowns", [
    ("darius", (1102.3, 13.7525, 83.75, 57.54, 40.0975, .6496875),
     (340, 175, 65, 25.7666, 120), ("mana", 492.1, 7.9825), (6.5, 5, 26, 120)),
    ("renekton", (1098.45, 10.9625, 85.3925, 55.54, 36.0975, .737235625),
     (345, 125, 80, 50, 125), ("fury", 100, 4), (7, 16, 16, 120)),
    ("camille", (1041.05, 11.66, 83.01, 52.775, 40.0975, .707595),
     (340, 125, 65, 35, 100), ("mana", 580.4, 11.1125), (7, 12, 16, 140)),
    ("ahri", (1000.8, 4.87, 64.85, 37.59, 35.135, .7223125),
     (330, 550, 65, 35, 100), ("mana", 516.75, 11.16), (7, 9, 12, 140)),
    ("jayce", (1020.55, 8.37, 75.7875, 41.75, 35.135, .735973),
     (335, 500, 65, 35, 120), ("mana", 552.75, 9.16), (8, 13, 16, 6)),
])
def test_patch_2623_level_six_attributes_resources_and_cooldowns(champion, attributes, geometry, resource, cooldowns):
    spec = load_champion(champion)
    assert (spec["patch"], spec["client_version"], spec["level"]) == ("26.23", "16.23", 6)
    assert spec["ranks"] == {"q": 3, "w": 1, "e": 2 if champion == "jayce" else 1, "r": 1}
    native = _arena.attributes(spec)
    assert tuple(native[key] for key in ("hp", "hp5", "ad", "armor", "mr", "as")) == pytest.approx(attributes)
    game = Duel(spec)
    player = game.snapshot()["players"][0]
    assert (player["ms"], player["attack_range_base"], player["radius"],
            spec["stats"]["pathing_radius"], player["select_radius"]) == pytest.approx(geometry)
    assert player["resource_type"] == resource[0]
    assert (player["resource_max"], spec["resource"]["regen"]) == pytest.approx(resource[1:])
    assert player["resource"] == (resource[1] if resource[0] == "mana" else 0)
    assert tuple(player["timings"][key] for key in "qwer") == cooldowns
    if champion == "jayce":
        hammer = tick(game, first=action(Cmd.R))["players"][0]
        assert hammer["attack_range_base"] == 125
        assert tuple(hammer["timings"][key] for key in "qwer") == (12, 10, 18, 6)


def test_darius_outer_q_can_translate_and_heals_only_at_the_edge():
    outer = scenario("darius", "aatrox", 430, hp=(700, 5000))
    begin = tick(outer, first=action(Cmd.Q))
    assert begin["zones"][0]["kind"] == "darius_q"
    moved = tick(outer, 2, first=action(Cmd.MOVE))
    assert moved["players"][0]["pos"][0] > 0
    tick(outer, first=action(Cmd.FLASH, 0, 0))
    # Move away again while the cast winds up and land the blade from the outside.
    tick(outer, 15, first=action(Cmd.MOVE, 8))
    outer.advance(((Cmd.STOP, 0, 0), NOOP), points=(True, False), ticks=4)
    hit = outer.snapshot()
    assert hit["players"][0]["stacks"] == 1
    assert hit["players"][0]["hp"] > 750

    inner = scenario("darius", "aatrox", 200, hp=(700, 5000))
    inner_history = list(frames(inner, 23, first=action(Cmd.Q)))
    inner_hit = inner_history[-1]
    assert inner_hit["players"][0]["stacks"] == 0
    assert not events(inner_history, "heal")
    assert inner_hit["players"][1]["hp"] > hit["players"][1]["hp"]


def test_darius_auto_reset_pull_bloodrage_and_true_hit():
    game = scenario("darius", "aatrox", 370)
    hooked = tick(game, 8, first=action(Cmd.E))
    assert hooked["players"][1]["cc"] > 0
    pulled = tick(game, 10)
    assert pulled["players"][1]["pos"][0] < 180
    initial_ad = pulled["players"][0]["ad"]
    tick(game, 10, first=action(Cmd.ATTACK))
    assert not game.observe(0)["legal_cmd"][Cmd.ATTACK]
    tick(game, first=action(Cmd.W))
    assert game.observe(0)["legal_cmd"][Cmd.ATTACK]
    cycle = math.ceil(30/pulled["players"][0]["attack_speed"])
    streak = list(frames(game, cycle, action(Cmd.ATTACK)))
    for _ in range(2):
        streak += list(frames(game, cycle, action(Cmd.ATTACK)))
    streak += list(frames(game, 10, action(Cmd.ATTACK)))
    assert events(streak, "bloodrage")
    ready = game.snapshot()["players"][0]
    assert ready["stacks"] == 5
    assert ready["ad"] == pytest.approx(initial_ad+55)
    finisher = events(frames(game, 12, action(Cmd.R)), "true_dmg")
    assert finisher[0]["amount"] == pytest.approx(2*(125+.75*(ready["ad"]-initial_ad)))


@pytest.mark.parametrize("distance,angle,expected", [(500, 31, True), (590, 27, True), (598, 30, False)])
def test_darius_pull_intersects_the_target_circle_at_finite_cone_edges(distance, angle, expected):
    theta = math.radians(angle)
    game = scenario("darius", "aatrox", positions=((0, 0), (distance*math.cos(theta), distance*math.sin(theta))))
    game.advance(((Cmd.E, 900, 0), NOOP), points=(True, False), ticks=1)
    zone = next(z for z in game.snapshot()["zones"] if z["kind"] == "darius_e")
    assert (zone["range"], zone["angle"], zone["dir"]) == (535, pytest.approx(math.radians(50)), (1, 0))
    result = events(frames(game, 8), "skill_impact")[0]
    assert result["hit"] == expected
    assert result["castZone"]["range"] == 535


def test_darius_single_bleed_is_four_ticks_and_uses_bonus_ad():
    game = scenario("darius", "ahri", 220)
    attack = list(frames(game, 10, action(Cmd.ATTACK)))
    hit = next(f for f in attack if events([f], "aa_hit"))
    assert attack[-1]["tick"] < hit["tick"] + 37
    armor = _arena.attributes(load_champion("ahri"))["armor"]
    hp5 = _arena.attributes(load_champion("ahri"))["hp5"]
    hp = lambda f: f["players"][1]["hp"]
    later = list(frames(game, hit["tick"]+150-attack[-1]["tick"]))
    bleed = [(hp(attack[-1])-hp(f)+(f["tick"]-attack[-1]["tick"])*hp5/150) for f in later]
    assert bleed[-1] == pytest.approx(18*100/(100+armor*.8))
    assert sum(after-before > 1 for before, after in zip(bleed, bleed[1:])) == 4


@pytest.mark.parametrize("hp,expected", [(5000, 5), (415, 7.5)])
def test_fury_generation_from_hits(hp, expected):
    game = scenario("renekton", "camille", 220, hp=(hp, 5000))
    hit = tick(game, 10, first=action(Cmd.ATTACK))
    assert hit["players"][0]["resource"] == pytest.approx(expected)
    assert tick(game, 400)["players"][0]["resource"] < expected


def test_renekton_ultimate_shield_break_and_stun():
    game = scenario("renekton", "camille", 220)
    plain = game.snapshot()["players"][0]
    storm = tick(game, 8, first=action(Cmd.R))
    enlarged = storm["players"][0]
    assert enlarged["hp_max"] == pytest.approx(plain["hp_max"]+300)
    assert enlarged["hp"] == pytest.approx(plain["hp"]+300)
    assert enlarged["body"] > plain["body"]
    assert enlarged["aa_edge_range"] > plain["aa_edge_range"]+25
    assert enlarged["resource"] == 20 and storm["zones"][0]["kind"] == "renekton_storm"
    awake = tick(game, 183)
    assert awake["players"][0]["resource"] >= 50
    assert awake["players"][1]["hp"] < plain["hp"]

    shielded = tick(game, 10, second=action(Cmd.ATTACK))
    assert shielded["players"][1]["shield_magic"] > 0
    charging = tick(game, first=action(Cmd.W))
    assert charging["players"][0]["resource"] >= 50
    swing = list(frames(game, 16, action(Cmd.ATTACK)))
    assert swing[-1]["players"][0]["resource"] < 10
    break_frame = next(f for f in swing if any(e["type"] == "shield_break" for e in f["events"]))
    final_events = break_frame["events"]
    break_index = next(i for i, event in enumerate(final_events) if event["type"] == "shield_break")
    absorbed = sum(e["amount"] for e in final_events[:break_index] if e["type"] == "shield_absorb")
    break_pos = swing.index(break_frame)
    prev_shield = (shielded if break_pos == 0 else swing[break_pos - 1])["players"][1]["shield_magic"]
    ward_left = prev_shield - absorbed
    assert ward_left > 0
    assert final_events[break_index]["amount"] == pytest.approx(ward_left)
    assert len(events(swing, "aa_hit")) == 3
    assert swing[-1]["players"][1]["shield_magic"] == 0
    assert break_frame["players"][1]["stun"] == pytest.approx(1.5)


def test_renekton_second_dash_spends_fury_and_shreds_armor():
    game = scenario("renekton", "aatrox", 375)
    tick(game, 200, first=action(Cmd.R))
    spell = load_champion("renekton")["e"]
    frames_to_land = math.ceil(30*spell["range"]/spell["speed"])
    first = tick(game, frames_to_land, first=action(Cmd.E, 0, 1))
    assert first["players"][0]["e_recast"] > 3
    assert game.observe(0)["legal_cmd"][Cmd.E]
    second = list(frames(game, frames_to_land, action(Cmd.E, 0, 1)))
    assert events(second, "armor_shred")[0]["amount"] == .25
    assert second[-1]["players"][1]["armor_shred"] > 3
    assert first["players"][0]["resource"]-second[-1]["players"][0]["resource"] >= 45


def test_renekton_fury_sweep_more_damage_and_healing():
    plain = scenario("renekton", "aatrox", 300, hp=(600, 5000))
    before = plain.snapshot()
    normal = tick(plain, 4, first=action(Cmd.Q))
    normal_damage = before["players"][1]["hp"]-normal["players"][1]["hp"]
    assert normal["players"][0]["resource"] == 10

    fury = scenario("renekton", "aatrox", 300, hp=(600, 5000))
    former = tick(fury, 195, first=action(Cmd.R))
    stronger = tick(fury, 4, first=action(Cmd.Q))
    assert former["players"][1]["hp"]-stronger["players"][1]["hp"] == pytest.approx(1.5*normal_damage, abs=.5)
    assert stronger["players"][0]["hp"]-former["players"][0]["hp"] > 2*(normal["players"][0]["hp"]-600)
    assert former["players"][0]["resource"]-stronger["players"][0]["resource"] >= 47.5


@pytest.mark.parametrize("ultimate,distance,expected", [(False, 464, True), (False, 466, False), (True, 544, True)])
def test_renekton_q_uses_spell_radius_plus_target_body(ultimate, distance, expected):
    game = scenario("renekton", "aatrox", distance)
    if ultimate:
        tick(game, 8, first=action(Cmd.R))
    history = list(frames(game, 4, action(Cmd.Q)))
    radius = 480 if ultimate else 400
    assert next(z for z in history[0]["zones"] if z["kind"] == "renekton_q")["radius"] == radius
    impact = next(e for e in events(history, "skill_impact") if e["kind"] == "renekton_q")
    assert impact["hit"] == expected
    assert impact["castZone"]["radius"] == radius


@pytest.mark.parametrize("enemy,shield", [("darius", "shield_phys"), ("ahri", "shield_magic")])
def test_camille_adaptive_shield_and_charged_q2(enemy, shield):
    game = scenario("camille", enemy, 230)
    tick(game, first=action(Cmd.Q))
    landed = tick(game, 9, first=action(Cmd.ATTACK))["players"][0]
    assert landed[shield] == pytest.approx(landed["hp_max"]*.10)
    assert landed["ms_bonus"] == pytest.approx(.30)
    assert 13.9 < landed["passive_cd"] <= 14
    assert not landed["q2_ready"]
    assert not tick(game, 43)["players"][0]["q2_ready"]
    assert tick(game, 3)["players"][0]["q2_ready"]
    tick(game, first=action(Cmd.Q))
    impact = list(frames(game, 10, action(Cmd.ATTACK)))
    assert events(impact, "true_dmg")[0]["amount"] == pytest.approx(.60*(1+2*.30)*landed["ad"])
    assert not impact[-1]["players"][0]["q2_ready"]


def test_camille_wall_intersection_then_wall_jump():
    game = scenario("camille", "darius", positions=((-700, 0), (-240, 0)))
    line = tick(game, first=action(Cmd.E, NUM_DIRS//2))["zones"][0]
    assert line["kind"] == "camille_hook"
    assert line["to"] == pytest.approx((-1000, 0), abs=1e-8)
    wall = tick(game, 5)["players"][0]
    assert wall["pos"] == pytest.approx((-935, 0), abs=1e-8)
    assert wall["wall_hang"] > 0
    assert not game.observe_privileged(0)["legal_cmd"][Cmd.MOVE]
    leap = list(frames(game, 24, action(Cmd.E)))
    assert events(leap, "stun")[0]["amount"] == .75
    assert leap[-1]["players"][0]["wall_hang"] == 0


def test_camille_mobile_sweep_applies_an_outer_only_slow_and_heal():
    outer = scenario("camille", "ahri", 550, hp=(700, 5000))
    tick(outer, first=action(Cmd.W))
    assert outer.observe(0)["legal_cmd"][Cmd.MOVE]
    assert tick(outer, 5, first=action(Cmd.MOVE))["players"][0]["pos"][0] > 0
    outer.advance(((Cmd.STOP, 0, 0), NOOP), points=(True, False), ticks=32)
    edge = outer.snapshot()
    assert edge["players"][1]["slow"] > 0
    assert edge["players"][0]["hp"] > 700+30
    inner = scenario("camille", "ahri", 200, hp=(700, 5000))
    inner_history = list(frames(inner, 31, first=action(Cmd.W)))
    middle = inner_history[-1]
    assert middle["players"][1]["slow"] == 0
    assert not events(inner_history, "heal")


def test_camille_untargetable_leap_and_hexagonal_cage():
    game = scenario("camille", "ahri", 350)
    tick(game, first=action(Cmd.R), second=action(Cmd.ATTACK))
    assert game.snapshot()["players"][0]["untargetable"] > 0
    assert not game.observe_privileged(1)["legal_cmd"][Cmd.ATTACK]
    landing = tick(game, 17)
    assert landing["players"][0]["hp"] == landing["players"][0]["hp_max"]
    cage = next(z for z in landing["zones"] if z["kind"] == "camille_cage")
    for command in ((Cmd.FLASH, 900, 450), (Cmd.R, 940, 450), (Cmd.MOVE, 950, 450)):
        game.advance((NOOP, command), points=(False, True), ticks=5)
        position = np.subtract(game.snapshot()["players"][1]["pos"], cage["pos"])
        normal = np.arange(6)*math.tau/6+math.pi/6
        sides = np.stack((np.cos(normal), np.sin(normal)), axis=-1)
        assert (sides @ position).max() <= cage["radius"]*math.cos(math.pi/6)+1e-8
    game.advance(((Cmd.FLASH, -900, 0), NOOP), points=(True, False), ticks=1)
    assert not any(z["kind"] == "camille_cage" for z in game.snapshot()["zones"])


def test_ahri_projectiles_return_to_current_position_and_apply_true_damage():
    game = scenario("ahri", "aatrox", 500)
    orb = list(frames(game, 48, action(Cmd.Q)))
    impacts = [e for e in events(orb, "projectile_impact") if e["kind"] == "ahri_q"]
    assert [i["stage"] for i in impacts] == [1, 2]
    assert events(orb, "true_dmg")[0]["amount"] == load_champion("ahri")["q"]["damage"]

    game = scenario("ahri", "aatrox", positions=((-650, 0), (-50, 0)))
    returned = tick(game, 28, first=action(Cmd.Q))["missiles"][0]
    assert returned["returning"]
    game.advance(((Cmd.FLASH, -650, 400), NOOP), points=(True, False), ticks=1)
    moved = game.snapshot()
    orb = moved["missiles"][0]
    assert orb["returning"] and orb["to"] == moved["players"][0]["pos"] and orb["dir"][1] > 0


@pytest.mark.parametrize("spell,kind,width,lateral,expected", [
    (Cmd.Q, "ahri_q", 100, 155, True), (Cmd.Q, "ahri_q", 100, 166, False),
    (Cmd.E, "ahri_e", 60, 120, True), (Cmd.E, "ahri_e", 60, 126, False),
])
def test_ahri_projectile_half_width_plus_body(spell, kind, width, lateral, expected):
    game = scenario("ahri", "aatrox", positions=((-450, 0), (475, lateral)))
    game.advance(((spell, 935, 0), NOOP), points=(True, False), ticks=8)
    assert game.snapshot()["missiles"][0]["width"] == width
    impacts = [e for e in events(frames(game, 30), "projectile_impact") if e["kind"] == kind and not e["sweet"]]
    assert bool(impacts) == expected


def test_ahri_r_moves_for_several_ticks_before_firing_the_bolt():
    game = scenario("ahri", "aatrox", 800)
    beginning = tick(game, first=action(Cmd.R))
    assert 0 < beginning["players"][0]["pos"][0] < 500
    assert beginning["players"][0]["dash"]
    assert not beginning["missiles"]
    landing = tick(game, 9)
    assert landing["players"][0]["pos"][0] == 500
    assert not landing["players"][0]["dash"]
    assert any(m["kind"] == "ahri_r" and m["from"] == (500, 0) for m in landing["missiles"])


def test_ahri_ranged_auto_charm_and_three_dash_charges():
    game = scenario("ahri", "aatrox", 500)
    fire = tick(game, 9, first=action(Cmd.ATTACK))
    assert fire["missiles"][0]["kind"] == "ranged_aa"
    assert fire["players"][1]["hp"] == fire["players"][1]["hp_max"]
    assert tick(game, 12)["players"][1]["hp"] < fire["players"][1]["hp"]
    charmed = next(frame for frame in frames(game, 25, action(Cmd.E)) if events([frame], "charm"))
    assert charmed["players"][1]["charm"] == pytest.approx(1.2)
    assert not game.observe(1)["legal_cmd"][Cmd.FLASH]
    after = tick(game, second=action(Cmd.FLASH, 8, 1))
    assert after["players"][1]["pos"][0] < charmed["players"][1]["pos"][0]
    assert not after["players"][1]["flash_used"]

    game = scenario("ahri", "darius", 500)
    assert tick(game, first=action(Cmd.R, 8))["players"][0]["r_charges"] == 2
    assert not game.observe(0)["legal_cmd"][Cmd.R]
    tick(game, 29)
    assert tick(game, first=action(Cmd.R, 4))["players"][0]["r_charges"] == 1
    tick(game, 29)
    assert tick(game, first=action(Cmd.R, 12))["players"][0]["r_charges"] == 0
    assert not game.observe(0)["legal_cmd"][Cmd.R]


def test_ahri_orbiting_spirits_acquire_targets_and_mana_regenerates():
    game = scenario("ahri", "aatrox", 760)
    start = game.snapshot()["players"][0]
    cast = tick(game, first=action(Cmd.W))
    assert sum(m["kind"] == "ahri_w" for m in cast["missiles"]) == 3
    assert cast["players"][0]["ms"] > start["ms"]
    assert 29 < start["resource"]-cast["players"][0]["resource"] <= 30
    moved = list(frames(game, 40, action(Cmd.MOVE)))
    impacts = [row for row in events(moved,"projectile_impact") if row["kind"] == "ahri_w"]
    assert len(impacts) == 3
    assert moved[-1]["players"][0]["resource"] > cast["players"][0]["resource"]
    assert moved[-1]["players"][0]["stacks"] == 0


def test_ahri_fox_fire_extends_acquisition_after_a_landed_auto():
    plain = scenario("ahri", "aatrox", 650)
    assert not events(frames(plain, 38, action(Cmd.W)), "projectile_impact")
    tracked = scenario("ahri", "aatrox", 650)
    before = tick(tracked, 25, action(Cmd.ATTACK))
    history = list(frames(tracked, 38, action(Cmd.W)))
    impacts = [e for e in events(history, "projectile_impact") if e["kind"] == "ahri_w"]
    stats = _arena.attributes(load_champion("aatrox"))
    assert len(impacts) == 3
    damage = before["players"][1]["hp"] - history[-1]["players"][1]["hp"] + 38*stats["hp5"]/150
    assert damage == pytest.approx(40*(1+2*.4)*100/(100+stats["mr"]))


def test_jayce_independent_cooldowns_gate_and_hammer_knockback():
    game = scenario("jayce", "ahri", positions=((-450, 0), (470, 0)))
    gate = tick(game, first=action(Cmd.E, 0, 2))["zones"][0]
    assert gate["kind"] == "jayce_gate"
    assert gate["pos"] == (-125.0, 0)
    flight = list(frames(game, 31, action(Cmd.Q)))
    normal = [m for f in flight for m in f["missiles"] if m["kind"] == "jayce_q" and not m["accelerated"]]
    boosted = [m for f in flight for m in f["missiles"] if m["kind"] == "jayce_q" and m["accelerated"]]
    assert normal and boosted
    assert (normal[0]["radius"], boosted[0]["radius"]) == (170, 250)
    assert normal[0]["width"] == boosted[0]["width"] == 70
    assert boosted[1]["pos"][0] - boosted[0]["pos"][0] == pytest.approx(2350/30)
    assert boosted[0]["to"][0] > normal[0]["to"][0]+500
    switch = tick(game, first=action(Cmd.R))["players"][0]
    assert switch["form"] == 1
    assert switch["q_cd"] == switch["e_cd"] == 0
    assert switch["alt_cds"]["q"] > 0 and switch["alt_cds"]["e"] > 0
    assert switch["attack_range_base"] == 125

    duel = scenario("jayce", "ahri", 200)
    tick(duel, first=action(Cmd.R))
    pulse = list(frames(duel, 21, action(Cmd.E)))
    assert events(pulse, "knockback")
    assert pulse[-1]["players"][1]["pos"][0] == pytest.approx(800)


def test_jayce_hammer_restores_mana_and_grants_twelve_resists():
    hammer = scenario("jayce", "ahri", 180)
    tick(hammer, first=action(Cmd.R))
    cast = tick(hammer, first=action(Cmd.W))
    hit = tick(hammer, 9, first=action(Cmd.ATTACK))
    regen = load_champion("jayce")["resource"]["regen"]
    assert hit["players"][0]["resource"] - cast["players"][0]["resource"] == pytest.approx(15 + 9*regen/150)

    def attack_on(form):
        game = scenario("jayce", "ahri", 275)
        if form:
            tick(game, first=action(Cmd.R))
        impacts = events(frames(game, 24, second=action(Cmd.ATTACK)), "aa_hit")
        return impacts[0]["physical"]

    armor = _arena.attributes(load_champion("jayce"))["armor"]
    assert attack_on(True)/attack_on(False) == pytest.approx((100+armor)/(100+armor+12))


def test_jayce_rapid_cannon_attacks_and_hammer_field():
    game = scenario("jayce", "ahri", 420)
    altered = tick(game, first=action(Cmd.W))["players"][0]
    assert altered["w_charges"] == 3 and altered["attack_speed"] == 2.5
    for charges in (2, 1, 0):
        shots = list(frames(game, 12, action(Cmd.ATTACK)))
        assert shots[-1]["players"][0]["w_charges"] == charges
    assert shots[-1]["players"][0]["attack_speed"] < 1
    tick(game, first=action(Cmd.R))
    slam = list(frames(game, 16, action(Cmd.Q)))
    assert any(e["kind"] == "jayce_hammer_q" and e["hit"] for e in events(slam, "skill_impact"))
    assert slam[-1]["players"][1]["slow"] > 0
    lightning = tick(game, 20, first=action(Cmd.W))
    assert any(zone["kind"] == "jayce_field" for zone in lightning["zones"])
    assert lightning["players"][1]["hp"] < slam[-1]["players"][1]["hp"]


def test_batch_cross_champion_sampler_symmetry_and_privileged_delay():
    specs = [load_champion(name, limit=.4) for name in CHAMPIONS]
    pair = (specs[4], specs[5])
    fixed = Batch(pair, 1, seed=21, mirror=False, swap=False)
    mirrored = Batch(pair[::-1], 1, seed=21, mirror=False, swap=False)
    obs, swapped = fixed.observe(), mirrored.observe()
    for key, array in obs.items():
        assert array.shape == (1, 2, *OBS_SHAPES[key])
        np.testing.assert_array_equal(array[:, 0], swapped[key][:, 1])
        np.testing.assert_array_equal(array[:, 1], swapped[key][:, 0])
    both = np.array([[NOOP, action(Cmd.Q)]], dtype=np.int32)
    fixed.advance(both)
    mirrored.advance(both[:, ::-1].copy())
    actor, critic = fixed.observe(), fixed.observe_privileged()
    cast = FIELDS["fighter_cats"]["cast_cmd"]
    age = FIELDS["global_feat"]["enemy_age"]
    assert actor["fighter_cats"][0, 0, 1, cast] == Cmd.NOOP
    assert critic["fighter_cats"][0, 0, 1, cast] == Cmd.Q
    assert critic["global_feat"][0, 0, age] == 0
    assert actor["global_feat"][0, 0, age] > 0
    swapped = mirrored.observe_privileged()
    for key in critic:
        np.testing.assert_array_equal(critic[key][:, 0], swapped[key][:, 1])

    group = Batch(specs, 64, seed=612, threads=2)
    assignments = group.observe()["fighter_cats"][..., 0, FIELDS["fighter_cats"]["champion_id"]]
    assert set(assignments.ravel()) == set(range(len(CHAMPIONS)))
    assert (assignments[:, 0] == assignments[:, 1]).any()
    group.advance(np.zeros((64, 2, 3), dtype=np.int32))
    restored = Batch(specs, 64, seed=14, threads=2)
    restored.restore(group.state())
    for privileged in (False, True):
        current = group.observe_privileged() if privileged else group.observe()
        clone = restored.observe_privileged() if privileged else restored.observe()
        for key in current:
            np.testing.assert_array_equal(current[key], clone[key])
    for _ in range(8):
        inputs = np.broadcast_to(action(Cmd.Q), (64, 2, 3)).astype(np.int32)
        for before, after in zip(group.advance(inputs), restored.advance(inputs)):
            np.testing.assert_array_equal(before, after)


def test_aa_leash_and_uncancellable_windups():
    # Walking slightly outside attack range during windup still completes via 300u leash.
    kited = scenario("darius", "ahri", 300)
    kited.advance((action(Cmd.ATTACK), action(Cmd.MOVE, 0, 0)), ticks=2)
    miss_or_hit = list(frames(kited, 12, NOOP, action(Cmd.MOVE, 0, 0)))
    assert len(events(miss_or_hit, "aa_hit")) == 1

    # Flashing >300u past leash cancels normal AA and refunds cooldown.
    escaped = scenario("aatrox", "ahri", 300)
    tick(escaped, 2, first=action(Cmd.ATTACK))
    escaped.advance((NOOP, (Cmd.FLASH, 900, 0)), points=(False, True), ticks=10)
    snap = escaped.snapshot()
    assert snap["players"][1]["hp"] == snap["players"][1]["hp_max"]
    assert snap["players"][0]["aa_cd"] == 0

    # Uncancellable windups (Camille Q, Darius W, Akali P) finish despite >300u flash or stun.
    camille = scenario("camille", "ahri", 230)
    tick(camille, first=action(Cmd.Q))
    tick(camille, 2, first=action(Cmd.ATTACK))
    camille.advance((NOOP, (Cmd.FLASH, 900, 0)), points=(False, True), ticks=1)
    assert events(frames(camille, 12), "aa_hit")

    darius = scenario("darius", "irelia", 260)
    tick(darius, first=action(Cmd.W))
    tick(darius, 2, first=action(Cmd.ATTACK))
    darius.advance((NOOP, (Cmd.E, 0, -50)), points=(False, True), ticks=1)
    darius.advance((NOOP, (Cmd.E, 0, 50)), points=(False, True), ticks=14)
    assert darius.snapshot()["players"][1]["hp"] < darius.snapshot()["players"][1]["hp_max"] - 70
    assert darius.snapshot()["players"][0]["stacks"] == 1


def test_aatrox_passive_uses_target_max_hp():
    # Aatrox passive uses target max HP, not Aatrox's own max HP.
    low = scenario("aatrox", "syndra", 350, hp=(1100.3, 978.0))
    high = scenario("aatrox", "renekton", 350, hp=(1100.3, 1398.45))
    tick(high, 8, second=action(Cmd.R))
    e_low, = events(frames(low, 12, action(Cmd.ATTACK)), "passive_hit")
    e_high, = events(frames(high, 12, action(Cmd.ATTACK)), "passive_hit")
    # Convert post-mitigation magic back to raw to verify it scales with target hp_max.
    raw_low = e_low["magic"] * (100 + _arena.attributes(load_champion("syndra"))["mr"]) / 100
    raw_high = e_high["magic"] * (100 + _arena.attributes(load_champion("renekton"))["mr"]) / 100
    assert raw_high > raw_low * 1.35


def test_jayce_hammer_e_roots_and_locks_q():
    game = scenario("jayce", "ahri", 365)  # edge distance = 365 - 65 - 65 = 235 <= 240
    tick(game, first=action(Cmd.R))
    assert game.observe(0)["legal_cmd"][Cmd.E]
    casting = tick(game, 2, first=action(Cmd.E))
    assert casting["players"][1]["root"] > 0
    assert not game.observe(1)["legal_cmd"][Cmd.MOVE]
    landed = tick(game, 10)
    assert landed["players"][0]["q_cd"] == pytest.approx(0.4 - 4/30, abs=1/30)
    assert landed["players"][0]["alt_cds"]["q"] == pytest.approx(0.4 - 4/30, abs=1/30)
    assert landed["players"][1]["hp"] < landed["players"][1]["hp_max"] - 75


def test_renekton_w_quick_windup_15x_empowered_and_r_cancel():
    game = scenario("renekton", "aatrox", 220)
    tick(game, 200, first=action(Cmd.R))
    before = game.snapshot()
    assert before["players"][0]["resource"] >= 50
    tick(game, first=action(Cmd.W))
    # Fury not consumed until W connects; W strikes in 0.2s (6 ticks).
    assert game.snapshot()["players"][0]["resource"] >= 50
    strike = list(frames(game, 8, action(Cmd.ATTACK)))
    assert len(events(strike, "aa_hit")) == 3
    assert strike[-1]["players"][0]["resource"] < before["players"][0]["resource"] - 40
    # During 0.325s post-W self-lock, MOVE is blocked until R or lock expiry.
    assert not game.observe(0)["legal_cmd"][Cmd.MOVE]


@pytest.mark.parametrize("name,direction,distance", [
    ("aatrox", "qwe", "e"), ("darius", "e", ""), ("renekton", "e", ""), ("camille", "we", ""),
    ("ahri", "qer", ""), ("jayce", "qe", "e"), ("akali", "qwe", "w"), ("hwei", "r", ""),
    ("syndra", "qe", "q"), ("irelia", "wer", "e"), ("ekko", "qwe", "we"),
    ("talon", "we", ""), ("zed", "qw", "w"),
])
def test_native_initial_action_parameters_for_every_champion(name, direction, distance):
    game = scenario(name, "aatrox")
    seen = game.observe(0)
    assert set(np.flatnonzero(seen["uses_dir"])) == {Cmd.MOVE, Cmd.FLASH, *(Cmd[c.upper()] for c in direction)}
    assert set(np.flatnonzero(seen["uses_dist"])) == {Cmd.FLASH, *(Cmd[c.upper()] for c in distance)}


@pytest.mark.parametrize("slot,expected", tuple(enumerate((100, 200, 325, 485, 650))))
def test_jayce_gate_bins_and_form_masks(slot, expected):
    game = scenario("jayce", "aatrox", positions=((-500, 0), (440, 0)))
    gate = tick(game, first=action(Cmd.E, 0, slot))["zones"][0]
    assert gate["pos"] == pytest.approx((-500 + expected, 0))
    tick(game, first=action(Cmd.R))
    obs = game.observe(0)
    assert not obs["uses_dir"][Cmd.Q:Cmd.FLASH].any()
    assert not obs["uses_dist"][Cmd.Q:Cmd.FLASH].any()


def test_ahri_r_zero_direction_is_forward_after_moving_backwards():
    game = scenario("ahri", "aatrox", positions=((0, 0), (550, 0)))
    backwards = tick(game, first=action(Cmd.MOVE, NUM_DIRS//2))
    assert backwards["players"][0]["pos"][0] < 0
    forward = tick(game, first=action(Cmd.R, 0))
    assert forward["players"][0]["pos"][0] > backwards["players"][0]["pos"][0]
