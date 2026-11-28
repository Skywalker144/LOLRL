"""Configuration and Python entry points for the native arena."""

from enum import IntEnum
import json
from pathlib import Path

from . import _arena

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "spec" / "aatrox_lv6.json"
CHAMPIONS = ("aatrox", "darius", "renekton", "camille", "ahri", "jayce",
             "akali", "hwei", "syndra", "irelia", "ekko", "talon", "zed")
CHAMPION_SPECS = SPEC.parent / "champions"
Batch, Duel = _arena.Batch, _arena.Duel
OBS_SIZE = _arena.OBS_SIZE
POLICY_PREFIX_SIZES = frozenset({_arena.LEGACY_OBS_SIZE, getattr(_arena, "ROSTER6_OBS_SIZE", 395), OBS_SIZE})
FIELDS = {name: i for i, name in enumerate(_arena.OBS_NAMES)}
METRICS = tuple(_arena.METRIC_NAMES)
SEAT_METRICS = tuple(_arena.SEAT_METRIC_NAMES)


class Cmd(IntEnum):
    NOOP, MOVE, ATTACK, Q, W, E, R, FLASH, STOP, CHASE, ATTACK_MOVE = range(11)


def load_spec(path=SPEC, **arena):
    with open(path, encoding="utf-8") as file:
        spec = json.load(file)
    spec["arena"].update(arena)
    return spec


def load_champion(champion, **arena):
    if champion not in CHAMPIONS:
        raise ValueError(f"Unknown champion: {champion}")
    return load_spec(CHAMPION_SPECS / f"{champion}.json", **arena)


def parse_champions(value):
    if isinstance(value, str):
        if value.strip().lower() == "all":
            return CHAMPIONS
        value = value.split(",")
    names = tuple(name.strip().lower() for name in value)
    if not names or any(name not in CHAMPIONS for name in names):
        raise ValueError(f"Expected champion IDs from {', '.join(CHAMPIONS)}, or all")
    return names


def spec_champions(spec):
    specs = (spec,) if isinstance(spec, dict) else spec
    return tuple(dict.fromkeys(item.get("champion", "aatrox") for item in specs))
