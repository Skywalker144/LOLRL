"""Deterministic scripts using only each seat's policy observation and mask."""
import numpy as np

from .arena import Cmd, FIELDS

BOTS = ("Random", "AggressiveQE", "ReactiveCounter", "WStarter", "KiteAndAA")
SPECIALISTS = ("darius", "renekton", "camille", "ahri", "jayce",
               "akali", "hwei", "syndra", "irelia", "ekko", "talon", "zed")
ANGLES = np.arange(16) * (2*np.pi/16)
DIRECTIONS = np.stack((np.cos(ANGLES), np.sin(ANGLES)), axis=-1)


def actions(name, obs, legal, seeds, turn, radius=1000.):
    obs = np.atleast_2d(obs)
    legal = np.atleast_2d(legal)
    n = len(obs)
    result = np.zeros((n, 3), dtype=np.int32)

    # Identical decisions for identical seed, turn, and public input.
    seeds = np.broadcast_to(np.asarray(seeds, dtype=np.uint64), (n,))
    key = seeds * 0x9e3779b1 + np.uint64(turn) * 0x85ebca6b
    key ^= key >> 12
    key *= 0xc2b2ae35
    if name == "Random":
        pick = (key % legal.sum(axis=1).astype(np.uint64)).astype(np.int32)
        result[:, 0] = ((legal.cumsum(1) > pick[:, None]) & legal).argmax(1)
        result[:, 1] = np.where(np.isin(result[:, 0], [1, 3, 4, 5, 7]), (key >> 16) % 16, 0)
        result[:, 2] = np.where(np.isin(result[:, 0], [5, 7]), (key >> 20) % 2, 0)
        return result
    if name not in BOTS:
        raise ValueError(name)

    specialist = np.zeros(n, dtype=bool)
    for champion in SPECIALISTS:
        field = FIELDS.get(f"own_champion_{champion}")
        if field is None or field >= obs.shape[1]:
            continue
        rows = obs[:, field] > .5
        if rows.any():
            result[rows] = specialist_actions(champion, name, obs[rows], legal[rows], key[rows], radius)
            specialist |= rows
    if not specialist.any():
        return aatrox_actions(name, obs, legal, key, radius)
    legacy = ~specialist
    if legacy.any():
        result[legacy] = aatrox_actions(name, obs[legacy], legal[legacy], key[legacy], radius)
    return result


def aatrox_actions(name, obs, legal, key, radius):
    result = np.zeros((len(obs), 3), dtype=np.int32)

    def f(name):
        return obs[:, FIELDS[name]]

    def use(cmd, condition=True, angle=0, length=0):
        apply = (result[:, 0] == Cmd.NOOP) & legal[:, cmd] & condition
        result[apply, 0] = cmd
        result[:, 1] = np.where(apply, angle, result[:, 1])
        result[:, 2] = np.where(apply, length, result[:, 2])

    d = f("distance") * radius
    stage = np.rint(f("own_q_stage") * 2).astype(int)
    sweet = np.array([550., 420., 200.])[stage]
    cast = np.rint(f("own_cast") * 7).astype(int)
    enemy_cast = np.rint(f("enemy_cast") * 7).astype(int)
    winding = f("own_aa_windup") > 0
    sign = np.where(key % 2, 4, 12)
    angle = np.rint(np.arctan2(f("enemy_vy") * 55, d + f("enemy_vx") * 55) * 16 / (2 * np.pi)).astype(int) % 16
    aim = np.arctan2(f("own_aim_y"), f("own_aim_x"))
    adjust = d - sweet
    use(Cmd.E, (cast == Cmd.Q) & (f("own_cast_left") > .17) & (np.abs(adjust) > 100) & (np.abs(aim) < .55),
        np.where(adjust > 0, 0, 8), np.abs(adjust) > 220)
    under_q = (enemy_cast == Cmd.Q) & (f("enemy_cast_left") > .06) & (d < 600)
    tethered = f("enemy_tether") > 0
    defend = (under_q & (name in ("ReactiveCounter", "KiteAndAA"))) | tethered
    use(Cmd.E, defend & (cast != Cmd.Q), sign, 1)
    use(Cmd.FLASH, defend & (f("own_hp") < .38), sign, 1)

    ready = ~winding & (cast == Cmd.NOOP)
    if name == "WStarter":
        use(Cmd.W, ready & (d < 790), angle)
    use(Cmd.R, ready & (d < 420) & (f("own_hp") < (.97 if name == "AggressiveQE" else .81)))
    if name == "KiteAndAA":
        use(Cmd.ATTACK, ready)
    engage_q = (np.abs(adjust) < np.array([125., 108., 110.])[stage]) | (
        (f("own_e_cd") < 1e-5) & (adjust > 100) & (adjust < 315))
    if name == "ReactiveCounter":
        engage_q &= (enemy_cast != Cmd.Q) | (f("enemy_cast_left") < .17)
    if name == "KiteAndAA":
        engage_q &= (d > 360) | (stage > 0)
    use(Cmd.Q, ready & engage_q, angle)
    use(Cmd.ATTACK, ready)
    use(Cmd.W, ready & (d > 300) & (d < 740), angle)
    movement = np.where(adjust > 30, 0, np.where(adjust < -60, 8, sign))
    if name == "KiteAndAA":
        movement = np.where(d > 320, 0, np.where(d < 235, 8, sign))
    elif name == "ReactiveCounter":
        movement = np.where(under_q, sign, movement)
    else:
        movement = np.where(d < 300, 0, movement)
    use(Cmd.MOVE, ~winding, movement)
    return result


def projectile_fields(obs, side, *names):
    return tuple(obs[:, [FIELDS[f"{side}_projectile_{i}_{name}"] for i in range(8)]] for name in names)


def incoming_skill(obs, radius):
    kind, x, y, dx, dy, width = projectile_fields(obs, "enemy", "kind", "x", "y", "dx", "dy", "radius")
    danger = np.isin(np.rint(7*kind), (1, 2, 4, 6))
    closing = -(x*dx + y*dy)
    return np.any(danger & (closing > 0) & (closing < 300/radius) & (abs(x*dy-y*dx) < width + 70/radius), axis=1)


def pivot_orb(obs, target, radius):
    kind, x, y, turning = projectile_fields(obs, "own", "kind", "x", "y", "returning")
    returning = (np.rint(7*kind) == 2) & (turning > .5)
    active = returning.any(axis=1)
    turns = np.zeros(len(obs), dtype=np.int32)
    pivot = np.zeros_like(active)
    if not active.any():
        return pivot, turns
    rows = np.flatnonzero(active)
    slot = returning[rows].argmax(axis=1)
    orb = radius*np.stack((x[rows, slot], y[rows, slot]), axis=-1)[:, None, :]
    to_enemy = target[rows, None, :] - orb

    def error(end):
        path = end-orb
        projection = (to_enemy*path).sum(-1) / np.maximum((path*path).sum(-1), 1e-7)
        delta = to_enemy-np.clip(projection, 0, 1)[..., None]*path
        return np.linalg.norm(delta, axis=-1)

    center = radius*obs[rows][:, [FIELDS["center_x"], FIELDS["center_y"]]][:, None, :]
    radial = 500*DIRECTIONS[None, :, :] - center
    clipped = center + radial*np.minimum(1., (radius-65)/np.maximum(np.linalg.norm(radial, axis=-1, keepdims=True), 1e-7))
    candidate = error(clipped)
    # A zero direction follows the active move in the native dash handler.
    moving = np.any(obs[rows][:, [FIELDS[name] for name in ("move_dx", "move_dy", "move_x", "move_y")]], axis=1)
    candidate[moving, 0] = np.inf
    best = candidate.argmin(axis=1)
    turns[rows] = best
    pivot[rows] = (error(0.)[:, 0] > 100) & (candidate[np.arange(len(rows)), best] < 85)
    return pivot, turns


def aim_through_gate(obs, target, radius):
    gate = radius*obs[:, [FIELDS["own_gate_x"], FIELDS["own_gate_y"]]]
    normal = obs[:, [FIELDS["own_gate_dx"], FIELDS["own_gate_dy"]]]
    denom = normal @ DIRECTIONS.T
    travel = np.divide((gate*normal).sum(-1)[:, None], denom, where=abs(denom) > 1e-6,
                       out=np.full_like(denom, -1.))
    offset = travel[..., None]*DIRECTIONS - gate[:, None, :]
    crosses = (travel >= 0) & (travel <= 1050) & (np.linalg.norm(offset, axis=-1) <= 172)
    forward = target @ DIRECTIONS.T
    error = abs(target[:, :1]*DIRECTIONS[:, 1] - target[:, 1:]*DIRECTIONS[:, 0])
    boosted = crosses & (forward > 0) & (error <= 230) & (obs[:, FIELDS["own_gate"]] > .5)[:, None]
    return boosted.any(axis=1), np.where(boosted, error, np.inf).argmin(axis=1)


def specialist_actions(champion, name, obs, legal, key, radius):
    result = np.zeros((len(obs), 3), dtype=np.int32)

    def f(name, default=0.):
        index = FIELDS.get(name, obs.shape[1])
        return obs[:, index] if index < obs.shape[1] else np.full(len(obs), default)

    def use(cmd, condition, angle=0, length=0):
        rows = (result[:, 0] == Cmd.NOOP) & legal[:, cmd] & condition
        result[rows, 0] = cmd
        result[:, 1] = np.where(rows, angle, result[:, 1])
        result[:, 2] = np.where(rows, length, result[:, 2])

    def direction(x, y):
        return np.rint(np.arctan2(y, x) * 16 / (2 * np.pi)).astype(int) % 16

    d = f("distance") * radius
    own_hp, enemy_hp = f("own_hp"), f("enemy_hp")
    cast, enemy_cast = np.rint(7*f("own_cast")), np.rint(7*f("enemy_cast"))
    ready = (cast == Cmd.NOOP) & (f("own_aa_windup") == 0)
    can_hit = ready & (f("enemy_untargetable") == 0)
    threat = (enemy_cast != Cmd.NOOP) & (f("enemy_cast_left") > .06) & (d < 575)
    if champion in ("ahri", "camille"):
        threat |= incoming_skill(obs, radius)
    defensive = name in ("ReactiveCounter", "KiteAndAA")
    lateral = np.where(key % 2, 4, 12)
    target = np.stack((d + f("enemy_vx")*85, f("enemy_vy")*85), axis=-1)
    aim = direction(target[:, 0], target[:, 1])
    range_aa = f("seat_own_attack_range") * radius
    spacing = range_aa*.85

    if champion == "darius":
        stacks = f("own_stacks")
        use(Cmd.R, can_hit & (d < 460) & (enemy_hp < .16 + stacks*.22))
        use(Cmd.W, can_hit & (d < range_aa + 20) & ((f("own_aa_cd") > .15) | (f("enemy_cc") > 0)))
        use(Cmd.E, can_hit & (d < 530) & ((d > range_aa + 40) | threat), aim)
        use(Cmd.Q, can_hit & (d > 260) & (d < 455), aim)
        use(Cmd.ATTACK, can_hit)
        chase = f("own_buff_left") > 0
        spacing = np.where(cast == Cmd.Q, 355, np.where((d < 290) | chase, range_aa*.8, 355))
    elif champion == "renekton":
        fury = f("own_empowered_fury") > .5
        e2 = f("own_e_recast") > 0
        use(Cmd.R, ready & (own_hp < .55) & (d < 650))
        use(Cmd.W, can_hit & (d < range_aa + 35) & (fury | (f("own_aa_cd") > .20)))
        use(Cmd.ATTACK, can_hit & fury & (d < range_aa))
        use(Cmd.Q, can_hit & (d < 320) & ((d > range_aa) | (f("own_aa_cd") > .12)))
        use(Cmd.E, can_hit & e2 & (defensive | (own_hp < .32)) & (d < 330), np.where(own_hp < .32, 8, lateral), 1)
        use(Cmd.E, can_hit & ~e2 & (d > range_aa) & (d < 505), aim, 1)
        use(Cmd.E, can_hit & e2 & fury & (d < 450), aim, 1)
    elif champion == "camille":
        q_window = f("own_q_window") > 0
        use(Cmd.R, can_hit & (d < 460) & (threat | (enemy_hp < .30)))
        use(Cmd.E, can_hit & (f("own_wall_hang") > 0) & (d < 810), aim, 1)
        near_wall = f("boundary") * radius < 655
        wall = direction(-f("center_x"), -f("center_y"))
        use(Cmd.E, can_hit & near_wall & (f("own_e_recast") == 0) & (d > 380) & (d < 650), wall, 1)
        use(Cmd.Q, can_hit & (d < range_aa + 35) & (~q_window | (f("own_q2_ready") > 0)))
        use(Cmd.W, can_hit & (d > 340) & (d < 625), aim)
        spacing = np.where(cast == Cmd.W, 460, range_aa*.85)
    elif champion == "ahri":
        dash_charges = f("own_r_charges")
        pivot, orb_aim = pivot_orb(obs, target, radius)
        finish = (dash_charges > 0) & (d > 690) & (d < 1050) & (enemy_hp < .45)
        use(Cmd.R, ready & (threat | pivot | finish), np.where(threat, lateral, np.where(pivot, orb_aim, aim)))
        use(Cmd.E, can_hit & (d < 930), aim, 1)
        use(Cmd.Q, can_hit & (d < 830), aim)
        use(Cmd.W, can_hit & (d < 675) & ((f("enemy_charm") > 0) | (d < 490) | (name == "WStarter")))
        use(Cmd.ATTACK, can_hit & ((d > 420) | (f("enemy_charm") > 0)))
        spacing = 540
    elif champion == "jayce":
        hammer = f("own_form") > .5
        gate = f("own_gate") > 0
        boosted, gate_aim = aim_through_gate(obs, target, radius)
        close = (d < 300) | ((d < 590) & (enemy_hp < .25))
        use(Cmd.R, ready & ((~hammer & close) | (hammer & (d > 630))))
        use(Cmd.W, can_hit & (d < np.where(hammer, 340, range_aa)) & (hammer | (f("own_w_charges") == 0)))
        use(Cmd.E, can_hit & ~hammer & ~gate & (d < 1320) & (d > 390) & (f("own_q_cd") < .10), aim, 0)
        use(Cmd.Q, can_hit & (d < np.where(hammer, 590, np.where(boosted, 1520, 995))),
            np.where(~hammer & boosted, gate_aim, aim))
        use(Cmd.E, can_hit & hammer & (d < 245) & (defensive | threat | (own_hp < .35) | (f("own_w_cd") > .7)), aim)
        spacing = np.where(hammer, range_aa*.85, 485)
    else:
        visible = f("enemy_visible", 1.) > .5
        can_hit &= visible
        pressured = threat | (visible & (d < 380) & (own_hp < .65))
        disabled = ((f("enemy_cc") + f("enemy_stun") + f("enemy_charm") + f("enemy_fear")
                     + f("enemy_root") + f("enemy_pull")) > 0)
        e2 = f("own_e_recast") > 0
        marked = f("own_mark_left") > 0
        if champion == "akali":
            reenter = f("own_r_charges") > 0
            empowered = range_aa > 320
            use(Cmd.E, can_hit & (marked | e2), aim, 1)
            use(Cmd.R, can_hit & (d < np.where(reenter, 745, 640)) & (enemy_hp < .62), aim)
            use(Cmd.W, ready & (pressured | ((f("own_resource") < .44) & (d < 620))))
            use(Cmd.ATTACK, can_hit & empowered)
            use(Cmd.Q, can_hit & (d < 530), aim)
            use(Cmd.E, can_hit & (d > 300) & (d < 790), aim, 1)
            spacing = np.where(empowered, range_aa*.8, 445)
            use(Cmd.MOVE, ready & visible & ~empowered & (d < 475) & (f("own_q_cd") > .6), 8)
        elif champion == "hwei":
            book = np.rint(f("own_hwei_book")).astype(int)
            opened = book == 0
            disaster, serenity, torment = book == 1, book == 2, book == 3
            use(Cmd.W, serenity & pressured, 8)
            use(Cmd.E, serenity & ~pressured, aim)
            use(Cmd.Q, serenity, aim)
            use(Cmd.W, disaster & can_hit & (d < 1340) & ((d > 780) | disabled | (enemy_hp < .3)), aim)
            use(Cmd.Q, disaster & can_hit & (d < 780), aim)
            use(Cmd.E, disaster & can_hit & (d < 820), aim, 1)
            use(Cmd.Q, torment & can_hit & (d < 800), aim)
            use(Cmd.W, torment & can_hit & (d < 895), aim)
            use(Cmd.E, torment & can_hit & (d < 800), aim, 1)
            use(Cmd.R, ~opened)
            use(Cmd.R, opened & can_hit & (d < 1240) & (disabled | (enemy_hp < .65)))
            use(Cmd.W, opened & ready & (pressured | (f("own_resource") < .36)))
            use(Cmd.E, opened & can_hit & (d < 880), aim, 1)
            use(Cmd.Q, opened & can_hit & (d < 1310), aim)
            spacing = 640
        elif champion == "syndra":
            held = f("own_w_charges") > 0
            sphere = np.logical_or.reduce([f(f"own_world_object_{i}_kind") > 0 for i in range(4)])
            use(Cmd.R, can_hit & (d < 665) & (enemy_hp < np.where(sphere, .53, .33)))
            use(Cmd.W, can_hit & held & (d < 930), aim)
            use(Cmd.E, can_hit & sphere & (f("own_q_cd") < .9) & (d < 1125), aim, 1)
            use(Cmd.Q, can_hit & (d < 785), aim)
            use(Cmd.E, can_hit & pressured & (d < 685), aim, 1)
            use(Cmd.W, can_hit & sphere & (d < 900), aim)
            spacing = 655
        elif champion == "irelia":
            channel = f("own_channel")
            use(Cmd.W, (channel > 0) & (channel < .55), aim)
            use(Cmd.Q, can_hit & marked & (d < 595), aim)
            use(Cmd.E, can_hit & e2 & (d < 765), aim, 1)
            use(Cmd.R, can_hit & (d < 970) & ~marked & ((d > 420) | (enemy_hp < .6)))
            use(Cmd.W, can_hit & pressured & (d < 740), aim)
            use(Cmd.E, can_hit & (d > 260) & (d < 735), aim, 0)
            use(Cmd.Q, can_hit & (d > range_aa) & (d < 580), aim)
        elif champion == "ekko":
            rewind = f("own_ekko_4s_heal") > .035
            use(Cmd.R, ready & (own_hp < np.where(rewind, .43, .22)))
            use(Cmd.ATTACK, can_hit & e2)
            use(Cmd.W, can_hit & (d < 920) & ((d < 470) | disabled), aim)
            use(Cmd.Q, can_hit & (d < 990), aim)
            use(Cmd.E, can_hit & ~e2 & (d > range_aa) & (d < 680), aim, 1)
        elif champion == "talon":
            stealth = f("own_stealth") > 0
            near_wall = f("boundary") * radius < 250
            use(Cmd.R, can_hit & (d < 520) & ((~stealth & (pressured | (enemy_hp < .6)))
                                             | (stealth & (enemy_hp < .25))))
            use(Cmd.W, can_hit & (d < 645) & ~stealth, aim)
            use(Cmd.Q, can_hit & (d < 565), aim)
            use(Cmd.E, ready & near_wall & ((d > 590) | (pressured & (own_hp < .4))),
                np.where(own_hp < .4, lateral, aim), 1)
        else:  # Zed
            shadow = (f("own_w_charges") > 0) | (f("own_w_cd") > .2)
            death_mark = f("own_r_charges") > 0
            use(Cmd.R, can_hit & (d < 610) & ~death_mark & (enemy_hp < .67))
            use(Cmd.R, ready & death_mark & (own_hp < .27))
            use(Cmd.W, can_hit & ~shadow & (d > 380) & (d < 920), aim)
            use(Cmd.E, can_hit & (d < np.where(shadow, 570, 285)), aim)
            use(Cmd.Q, can_hit & (d < 910), aim)
            use(Cmd.W, ready & shadow & ((pressured & (own_hp < .32)) | (visible & (enemy_hp < .24) & (d > 375))), aim)
        use(Cmd.MOVE, ~visible & ready, lateral)

    use(Cmd.FLASH, ready & threat & (own_hp < .28), lateral, 1)
    use(Cmd.ATTACK, can_hit)
    move = np.where(d > spacing + 55, 0, np.where(d < spacing - 60, 8, lateral))
    use(Cmd.MOVE, f("own_aa_windup") == 0, np.where(threat & defensive, lateral, move))
    return result
