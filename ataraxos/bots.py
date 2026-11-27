"""Deterministic scripts using only each seat's policy observation and mask."""
import numpy as np

from .arena import Cmd, FIELDS

BOTS = ("Random", "AggressiveQE", "ReactiveCounter", "WStarter", "KiteAndAA")


def actions(name, obs, legal, seeds, turn, radius=1000.):
    obs = np.atleast_2d(obs)
    legal = np.atleast_2d(legal)
    n = len(obs)
    result = np.zeros((n, 3), dtype=np.int32)

    def f(name):
        return obs[:, FIELDS[name]]

    def use(cmd, condition=True, angle=0, length=0):
        apply = (result[:, 0] == Cmd.NOOP) & legal[:, cmd] & condition
        result[apply, 0] = cmd
        result[:, 1] = np.where(apply, angle, result[:, 1])
        result[:, 2] = np.where(apply, length, result[:, 2])

    # Identical decisions for identical seed, turn, and public input.
    key = np.asarray(seeds, dtype=np.uint64) * 0x9e3779b1 + np.uint64(turn) * 0x85ebca6b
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
