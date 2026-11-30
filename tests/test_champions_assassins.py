import math

import pytest

from ataraxos.arena import Cmd, Duel, ENTITY_KINDS, FIELDS, NUM_DIRS, NUM_DISTS, load_champion


NOOP = (Cmd.NOOP, 0, 0)


def duel(champion, distance, *, origin=0, height=0, opponent="ahri", health=1000):
    game = Duel((load_champion(champion), load_champion(opponent)))
    game.scenario(((origin, 0), (origin + distance, height)), (1000, health))
    return game


def advance(game, ticks=1, first=NOOP, second=NOOP):
    game.advance((first, second), points=(True, True), ticks=1)
    trail = [game.snapshot()]
    for _ in range(ticks - 1):
        game.continue_tick()
        trail.append(game.snapshot())
    return trail


def events(trail, kind):
    return [event for frame in trail for event in frame["events"] if event.get("kind") == kind]


def objects(frame, kind):
    return [obj for obj in frame["objects"] if obj["kind"] == kind and obj["seat"] == 0]


def ahri_stat(stat):
    stats = load_champion("ahri")["stats"]
    return stats[stat] + 3.95 * stats[f"{stat}_growth"]


def ahri_damage(trail, kind, stage=1):
    index = next(i for i, frame in enumerate(trail) if any(
        event.get("kind") == kind and event["hit"] and event["stage"] == stage
        for event in frame["events"]
    ))
    before, after = trail[index - 1:index + 1]
    regen = ahri_stat("hp5") * (after["t"] - before["t"]) / 5
    return before["players"][1]["hp"] - after["players"][1]["hp"] + regen


@pytest.mark.parametrize(("champion", "cost"), (("akali", 90), ("zed", 65)))
def test_energy_cost_and_ten_per_second_regeneration(champion, cost):
    game = duel(champion, 430)
    start = advance(game, first=(Cmd.Q, 430, 0))[-1]["players"][0]
    assert start["resource_type"] == "energy"
    assert start["resource_max"] == 200
    assert start["resource"] == pytest.approx(200 - cost + 10/30)
    recovered = advance(game, 30)[-1]["players"][0]
    assert recovered["resource"] - start["resource"] == pytest.approx(10)


def test_akali_smoke_loses_direct_targeting_and_hides_actual_position():
    game = duel("akali", 200)
    smoke = advance(game, first=(Cmd.W, 0, 0))[-1]
    assert not smoke["players"][0]["visible"]
    assert objects(smoke, "akali_smoke")[0]["radius"] == 350
    moving = advance(game, 24, first=(Cmd.MOVE, 0, 175))[-1]
    assert moving["players"][0]["pos"] == pytest.approx([0, 175])

    standard = game.observe(1)
    privileged = game.observe_privileged(1)
    assert standard["fighter_cats"][1, FIELDS["fighter_cats"]["visible"]] == 0
    assert privileged["fighter_cats"][1, FIELDS["fighter_cats"]["visible"]] == 1
    assert standard["global_feat"][FIELDS["global_feat"]["distance"]] == pytest.approx(.2)
    assert privileged["global_feat"][FIELDS["global_feat"]["distance"]] == pytest.approx((200**2 + 175**2)**.5/1000)
    assert not standard["legal_cmd"][Cmd.ATTACK] and not privileged["legal_cmd"][Cmd.ATTACK]

    history = advance(game, 21, second=(Cmd.Q, 0, 175))
    assert history[-1]["players"][0]["hp"] < moving["players"][0]["hp"]
    assert not history[-1]["players"][0]["visible"]


def test_akali_smoke_can_be_cast_at_350_and_restores_100_energy():
    game = duel("akali", 500)
    spent = advance(game, 8, first=(Cmd.Q, -550, 0))[-1]
    smoke = advance(game, first=(Cmd.W, 550, 0))[-1]
    assert spent["players"][0]["resource"] < 120
    assert smoke["players"][0]["resource"] == 200
    assert smoke["players"][0]["ms_bonus"] == pytest.approx(.30 * (1 - 1/60))
    assert objects(smoke, "akali_smoke")[0]["pos"] == pytest.approx([250, 0])


def test_akali_mark_backflip_and_followup_dash():
    game = duel("akali", 420)
    first = advance(game, 27, first=(Cmd.E, 420, 0))
    hit = first[-1]
    raw = 70 + hit["players"][0]["ad"]
    mitigation = 100 / (100 + ahri_stat("mr"))
    assert ahri_damage(first, "akali_e") == pytest.approx(.30 * raw * mitigation)
    assert hit["players"][0]["pos"][0] == pytest.approx(-400)
    assert hit["players"][0]["mark_kind"] == "akali_e"
    assert hit["players"][0]["mark_left"] > 2
    observed = game.observe(0)
    assert observed["legal_cmd"][Cmd.E] and not observed["uses_dir"][Cmd.E]
    follow = advance(game, 26, first=(Cmd.E, 420, 0), second=(Cmd.MOVE, 420, 400))
    impact, = events(follow, "akali_e")
    assert impact["hit"] and impact["stage"] == 2
    assert any(frame["players"][0]["dash"] for frame in follow)
    assert ahri_damage(follow, "akali_e", 2) == pytest.approx(.70 * raw * mitigation)
    assert impact["pos"][1] > 100
    assert follow[-1]["players"][0]["mark_kind"] == ""
    assert follow[-1]["players"][0]["pos"][0] > 300


def test_akali_q_cone_geometry_and_itemless_passive():
    edge = duel("akali", 470, height=200)
    swing = advance(edge, 9, first=(Cmd.Q, 500, 0))
    cone, = [zone for zone in swing[0]["zones"] if zone["kind"] == "akali_q"]
    assert cone["range"] == 500
    assert cone["angle"] == pytest.approx(.785398)
    hit, = events(swing, "akali_q")
    assert hit["hit"] and hit["castZone"]["inner_radius"] == 380

    game = duel("akali", 430)
    strike = advance(game, 7, first=(Cmd.Q, 430, 0))[-1]
    assert strike["players"][0]["ms_bonus"] == pytest.approx(.40)
    assert objects(strike, "akali_ring")[0]["radius"] == 500
    advance(game, 18, first=(Cmd.MOVE, -250, 0))
    before = advance(game, 25, first=(Cmd.MOVE, 105, 0))[-1]
    swing = advance(game, 12, first=(Cmd.ATTACK, 430, 0))
    empowered, = [event for frame in swing for event in frame["events"] if event["type"] == "aa_hit"]
    assert empowered["magic"] == pytest.approx(50 * 100 / (100 + ahri_stat("mr")))
    assert swing[-1]["players"][0]["resource"] == pytest.approx(before["players"][0]["resource"] + 4)


def test_akali_ultimate_dashes_on_both_casts_and_uses_missing_health():
    game = duel("akali", 500, health=290)
    first = advance(game, 25, first=(Cmd.R, 500, 0))
    assert any(frame["players"][0]["dash"] and 0 < frame["players"][0]["pos"][0] < 750 for frame in first)
    assert first[-1]["players"][0]["pos"] == pytest.approx([750, 0])
    mitigation = 100 / (100 + ahri_stat("mr"))
    assert ahri_damage(first, "akali_r") == pytest.approx(110 * mitigation)
    advance(game, 70)
    assert game.observe(0)["legal_cmd"][Cmd.R]
    before = game.snapshot()
    second = advance(game, 14, first=(Cmd.R, 500, 0))
    assert second[0]["players"][0]["dash"]
    assert second[0]["players"][0]["pos"][0] == pytest.approx(750 - 3000 / 30)
    assert ahri_damage([before] + second, "akali_r", 2) == pytest.approx(210 * mitigation)


def test_concealment_immediately_masks_an_attached_effect_and_targeting():
    game = duel("hwei", 500, opponent="akali")
    attached = advance(game, 30, first=(Cmd.R, 500, 0))[-1]
    assert objects(attached, "hwei_r")
    assert game.observe(0)["legal_cmd"][Cmd.ATTACK]
    advance(game, second=(Cmd.MOVE, 500, 180))
    hidden = advance(game, second=(Cmd.W, 500, 0))[-1]
    assert not hidden["players"][1]["visible"] and objects(hidden, "hwei_r")

    actual = game.observe_privileged(0)
    delayed = game.observe(0)
    assert actual["fighter_cats"][1, FIELDS["fighter_cats"]["visible"]] == 1
    assert ENTITY_KINDS["world_object:hwei_r"] in actual["entity_cats"][:, 1]
    assert delayed["fighter_cats"][1, FIELDS["fighter_cats"]["visible"]] == 0
    assert ENTITY_KINDS["world_object:hwei_r"] not in delayed["entity_cats"][:, 1]
    assert not game.observe(0)["legal_cmd"][Cmd.ATTACK]


@pytest.mark.parametrize("opponent", ("ekko", "zed"))
def test_ultimate_untargetability_immediately_masks_direct_attacks(opponent):
    game = duel("hwei", 230, opponent=opponent)
    assert game.observe(0)["legal_cmd"][Cmd.ATTACK]
    phased = advance(game, second=(Cmd.R, 0, 0))[-1]
    assert phased["players"][1]["untargetable"] > 0
    observed = game.observe(0)
    assert observed["fighter_cats"][1, FIELDS["fighter_cats"]["visible"]] == 1
    assert not game.observe(0)["legal_cmd"][Cmd.ATTACK]


def test_irelia_blades_stun_mark_then_q_resets():
    game = duel("irelia", 430)
    one = advance(game, first=(Cmd.E, 430, -100))[-1]
    blade, = objects(one, "irelia_blade")
    assert blade["pos"] == pytest.approx([430, -100])
    assert blade["left"] > 3.4
    assert not game.observe(0)["legal_cmd"][Cmd.E]
    advance(game, 5)
    assert game.observe(0)["legal_cmd"][Cmd.E]
    advance(game, first=(Cmd.MOVE, 0, 100))
    second = advance(game, 11, first=(Cmd.E, 430, 100))
    assert second[0]["players"][0]["cast"] == Cmd.NOOP
    assert second[0]["players"][0]["pos"][1] > 0
    assert second[5]["players"][1]["stun"] == 0
    two = second[-1]
    assert two["players"][1]["stun"] > .55
    assert two["players"][0]["mark_kind"] == "irelia"
    assert two["players"][0]["mark_left"] > 4.8
    chase = advance(game, 16, first=(Cmd.Q, 430, 0))
    dash = chase[-1]
    impact, = events(chase, "irelia_q")
    assert impact["hit"]
    expected_q = (45 + .80 * dash["players"][0]["ad"]) * 100 / (100 + ahri_stat("armor"))
    assert ahri_damage(chase, "irelia_q") == pytest.approx(expected_q)
    assert dash["players"][0]["mark_kind"] == ""
    assert dash["players"][0]["q_cd"] <= .2
    assert dash["players"][0]["stacks"] == 2


def test_irelia_q_lands_at_the_moving_target():
    game = duel("irelia", 590)
    chase = advance(game, 16, first=(Cmd.Q, 590, 0), second=(Cmd.MOVE, 590, 300))
    impact, = events(chase, "irelia_q")
    assert impact["hit"] and impact["pos"][1] > 75
    hit = next(frame for frame in chase if events([frame], "irelia_q"))
    assert math.dist(*(player["pos"] for player in hit["players"])) == pytest.approx(100, abs=15)


@pytest.mark.parametrize(("champion", "kind"), (("hwei", "hwei_r"), ("irelia", "irelia_r")))
def test_projectile_ultimate_aims_forward_after_disengaging(champion, kind):
    game = duel(champion, 500)
    game.advance(((Cmd.MOVE, NUM_DIRS//2, 0), NOOP), ticks=1)
    assert game.snapshot()["players"][0]["pos"][0] < 0
    game.advance(((Cmd.R, 0, 0), NOOP), ticks=1)
    assert any(event["hit"] for event in events(advance(game, 40), kind))


def test_irelia_channel_ignores_charm_and_reduces_magic_damage():
    def attacked(channel):
        game = duel("irelia", 390)
        first = (Cmd.W, 390, 0) if channel else NOOP
        history = advance(game, 21, first=first, second=(Cmd.E, 0, 0))
        final = history[-1]["players"][0]
        return final, game

    plain, _ = attacked(False)
    charging, game = attacked(True)
    assert plain["charm"] > 0 and charging["charm"] == 0
    assert 1000 - charging["hp"] == pytest.approx(.75*(1000 - plain["hp"]), abs=.6)
    assert charging["channel"] > .7
    assert not game.observe(0)["legal_cmd"][Cmd.MOVE]
    assert game.observe(0)["legal_cmd"][Cmd.W]
    assert advance(game, 3, first=(Cmd.W, 390, 0))[-1]["players"][0]["channel"] == 0


@pytest.mark.parametrize(("offset", "hits"), ((175, True), (190, False)))
def test_irelia_w_hits_at_official_half_width_and_caps_charge_at_three_quarters(offset, hits):
    game = duel("irelia", 450, height=offset)
    charging = advance(game, 23, first=(Cmd.W, 775, 0))[-1]
    zone, = [zone for zone in charging["zones"] if zone["kind"] == "irelia_w"]
    assert zone["half_width"] == 120 and zone["range"] == 775
    release = [charging] + advance(game, 9, first=(Cmd.W, 775, 0))
    impact, = events(release, "irelia_w")
    assert impact["hit"] == hits
    if hits:
        expected = (30 + 1.2 * charging["players"][0]["ad"]) * 100 / (100 + ahri_stat("armor"))
        assert ahri_damage(release, "irelia_w") == pytest.approx(expected)


def test_talon_return_knife_and_targeted_q_build_bleed():
    game = duel("talon", 415)
    history = advance(game, 49, first=(Cmd.W, 415, 0))
    assert {hit["stage"] for hit in events(history, "talon_w")} == {1, 2}
    assert history[-1]["players"][0]["stacks"] == 2
    return_hit = next(frame for frame in history if any(event["stage"] == 2 for event in events([frame], "talon_w")))
    assert history[-1]["players"][1]["slow"] == pytest.approx(1 - (history[-1]["t"] - return_hit["t"]))
    gap_close = advance(game, 12, first=(Cmd.Q, 415, 0))[-1]
    assert gap_close["players"][0]["stacks"] == 3
    assert gap_close["players"][0]["pos"][0] > 300
    bleed = advance(game, 40, first=(Cmd.ATTACK, 415, 0))[-1]
    assert bleed["players"][0]["stacks"] == 0
    assert bleed["players"][1]["hp"] < gap_close["players"][1]["hp"] - 70


def test_talon_w_fan_projectiles_wait_then_return_at_patch_speed():
    game = duel("talon", 400, height=200)
    history = advance(game, 50, first=(Cmd.W, 650, 0))

    def knives(frame):
        return [shot for shot in frame["missiles"] if shot["kind"] == "talon_w"]

    launch, flight = map(knives, history[7:9])
    angles = [math.degrees(math.atan2(y, x)) for x, y in (shot["dir"] for shot in launch)]
    assert angles == pytest.approx([-11, 0, 11])
    assert [shot["width"] for shot in launch] == [75, 75, 75]
    assert math.dist(launch[1]["pos"], flight[1]["pos"]) == pytest.approx(2571 / 30)
    edge = next(frame for frame in history if knives(frame) and knives(frame)[1]["left"] == 0)
    returning = next(frame for frame in history if any(shot["returning"] for shot in knives(frame)))
    assert returning["t"] - edge["t"] == pytest.approx(.7)
    assert math.dist(knives(edge)[1]["pos"], knives(returning)[1]["pos"]) == pytest.approx(3000 / 30)
    mitigation = 100 / (100 + ahri_stat("armor"))
    assert ahri_damage(history, "talon_w", 1) == pytest.approx(50 * mitigation)
    assert ahri_damage(history, "talon_w", 2) == pytest.approx(60 * mitigation)


def test_talon_wall_and_ultimate_are_stateful():
    game = duel("talon", -700, origin=790)
    assert game.observe(0)["legal_cmd"][Cmd.E]
    dash = advance(game, 42, first=(Cmd.E, 400, 0))[-1]
    assert dash["players"][0]["pos"][0] == pytest.approx(340)
    assert not game.observe(0)["legal_cmd"][Cmd.E]
    blades = advance(game, first=(Cmd.R, 390, 0))[-1]
    assert not blades["players"][0]["visible"]
    assert objects(blades, "talon_blades")[0]["radius"] == 550
    assert not game.observe(0)["legal_cmd"][Cmd.R]
    advance(game, 30)
    assert game.observe(0)["legal_cmd"][Cmd.R]
    recall = advance(game, 8, first=(Cmd.R, 390, 0))[-1]
    assert recall["players"][0]["visible"]
    assert recall["players"][0]["stacks"] == 2
    assert not game.observe(0)["legal_cmd"][Cmd.R]


def test_talon_ultimate_return_sweeps_from_the_cast_origin():
    game = duel("talon", -300)
    advance(game, first=(Cmd.R, -300, 0))
    retreated = advance(game, 42, first=(Cmd.MOVE, 600, 0))[-1]
    assert retreated["players"][0]["pos"][0] > 500
    follow = advance(game, 12, first=(Cmd.R, -300, 0))
    assert not events(follow[:1], "talon_r_return")
    impact, = events(follow, "talon_r_return")
    assert impact["hit"]


def test_zed_echoes_aim_and_mark_then_swaps_and_detonates():
    game = duel("zed", 505)
    placed = advance(game, first=(Cmd.W, 220, 0))[-1]
    shadow, = objects(placed, "zed_shadow_w")
    assert shadow["pos"] == pytest.approx([2500 / 30, 0])
    assert shadow["to"] == pytest.approx([325, 0])
    assert shadow["left"] == pytest.approx(5.25 - 1/30)
    observed = game.observe(0)
    assert not observed["legal_cmd"][Cmd.W]
    assert not observed["uses_dir"][Cmd.W] and not observed["uses_dist"][Cmd.W]
    blades = advance(game, 22, first=(Cmd.Q, 505, 0))
    assert len(events(blades, "zed_q")) == 2
    assert blades[-1]["players"][0]["resource"] > placed["players"][0]["resource"] - 30
    swap = advance(game, first=(Cmd.W, 505, 0))[-1]
    assert swap["players"][0]["pos"] == pytest.approx([325, 0])
    assert objects(swap, "zed_shadow_w")[0]["pos"] == pytest.approx([0, 0])
    r_start = advance(game, 30, first=(Cmd.R, 505, 0))
    emergence = next(frame for frame in r_start if events([frame], "zed_r"))
    appears = r_start[-1]
    assert appears["players"][0]["pos"][0] > 505
    assert appears["players"][0]["mark_kind"] == "zed_r"
    assert objects(appears, "zed_shadow_r")[0]["left"] == pytest.approx(9.0 - 30/30)
    slash = advance(game, 2, first=(Cmd.E, 505, 0))[-1]
    assert slash["players"][0]["mark_damage"] == pytest.approx(70)
    assert not game.observe(0)["legal_cmd"][Cmd.R]
    locked = advance(game, first=(Cmd.R, 505, 0))[-1]
    assert locked["players"][0]["pos"][0] > 505
    advance(game, emergence["tick"] + 14 - locked["tick"])
    assert not game.observe(0)["legal_cmd"][Cmd.R]
    unlocked = advance(game)[-1]
    assert unlocked["t"] - emergence["t"] == pytest.approx(.5)
    assert game.observe(0)["legal_cmd"][Cmd.R]
    reversed_swap = advance(game, first=(Cmd.R, 505, 0))[-1]
    assert reversed_swap["players"][0]["pos"] == pytest.approx([325, 0])
    expired = [reversed_swap] + advance(game, 92)
    burst, = events(expired, "zed_r_burst")
    assert burst["hit"] and burst["amount"] == pytest.approx(slash["players"][0]["ad"] + .25 * 70)
    assert ahri_damage(expired, "zed_r_burst", 2) == pytest.approx(burst["amount"] * 100 / (100 + ahri_stat("armor")))
    assert expired[-1]["players"][0]["mark_kind"] == ""


@pytest.mark.parametrize(("distance", "shadow_at", "slow", "refund"), ((505, 170, .20, 0), (378, 50, .30, 3)))
def test_zed_slash_uses_body_radii_and_overlapping_shadow_slow(distance, shadow_at, slow, refund):
    game = duel("zed", distance)
    before = advance(game, 3, first=(Cmd.W, shadow_at, 0))[-1]
    slash = advance(game, first=(Cmd.E, distance, 0))[-1]
    impact, = events([slash], "zed_e")
    assert impact["hit"]
    assert slash["players"][1]["ms"] == pytest.approx(before["players"][1]["ms"] * (1 - slow))
    assert before["players"][0]["w_cd"] - slash["players"][0]["w_cd"] == pytest.approx(refund + 1/30)


def test_zed_multi_shuriken_deals_full_damage_each():
    game = duel("zed", 500)
    advance(game, 5, first=(Cmd.W, 325, 0))
    before = game.snapshot()
    cast = advance(game, 22, first=(Cmd.Q, 500, 0))
    hits = events(cast, "zed_q")
    assert len(hits) == 2
    dmg = before["players"][1]["hp"] - cast[-1]["players"][1]["hp"] + ahri_stat("hp5") * 22 / 150
    expected = 2 * 160 * 100 / (100 + ahri_stat("armor"))
    assert dmg == pytest.approx(expected, abs=.5)


def test_talon_melee_q_edge_range_and_w_900_reach():
    melee = duel("talon", 295)  # center 295 <= 170 + 65 + 65 = 300 -> close-range melee crit!
    trail = advance(melee, 10, first=(Cmd.Q, 295, 0))
    impact, = events(trail, "talon_q")
    assert impact["hit"] and impact["stage"] == 2
    assert ahri_damage(trail, "talon_q", stage=2) == pytest.approx(105 * 1.5 * 100 / (100 + ahri_stat("armor")))

    ranged_w = duel("talon", 920)  # center blade reaches 900 + 65 body = 965
    w_trail = advance(ranged_w, 18, first=(Cmd.W, 920, 0))
    assert events(w_trail, "talon_w")


@pytest.mark.parametrize("slot", range(NUM_DISTS))
def test_smoke_and_shadow_distance_bins(slot):
    for champion, cast, kind, expected in (
        ("akali", Cmd.W, "akali_smoke", 350*slot/(NUM_DISTS-1)),
        ("zed", Cmd.W, "zed_shadow_w", 325 + 325*slot/(NUM_DISTS-1)),
    ):
        game = duel(champion, 850)
        assert game.observe(0)["uses_dist"][cast]
        game.advance(((cast, 0, slot), NOOP), ticks=1)
        entity, = objects(game.snapshot(), kind)
        location = entity["to"] if champion == "zed" else entity["pos"]
        assert location == pytest.approx([expected, 0])


def test_akali_r2_zero_direction_does_not_follow_last_move():
    game = duel("akali", 500)
    assert not game.observe(0)["uses_dir"][Cmd.R]
    advance(game, 90, first=(Cmd.R, 500, 0))
    observed = game.observe(0)
    assert observed["legal_cmd"][Cmd.R] and observed["uses_dir"][Cmd.R]
    game.advance(((Cmd.MOVE, NUM_DIRS//2, 0), NOOP), ticks=1)
    before = game.snapshot()["players"][0]["pos"][0]
    game.advance(((Cmd.R, 0, 0), NOOP), ticks=1)
    assert game.snapshot()["players"][0]["pos"][0] < before


@pytest.mark.parametrize("slot,fraction", tuple(enumerate((.15, .35, .55, .78, 1.))))
def test_irelia_e_uses_the_distance_bins_on_both_casts(slot, fraction):
    game = duel("irelia", 850)
    assert game.observe(0)["uses_dist"][Cmd.E]
    game.advance(((Cmd.E, 0, slot), NOOP), ticks=6)
    first, = objects(game.snapshot(), "irelia_blade")
    assert first["pos"] == pytest.approx([775*fraction,0])
    obs = game.observe(0)
    assert obs["legal_cmd"][Cmd.E] and obs["uses_dist"][Cmd.E]
    game.advance(((Cmd.E, NUM_DIRS//4, slot), NOOP), ticks=1)
    followup, = objects(game.snapshot(), "irelia_blade")
    assert followup["to"] == pytest.approx([0,775*fraction])
