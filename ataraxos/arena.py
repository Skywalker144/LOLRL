"""Configuration and Python entry points for the native arena."""

from enum import IntEnum
import json
from pathlib import Path

from . import _arena

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "spec" / "aatrox_lv6.json"
Batch, Duel = _arena.Batch, _arena.Duel
OBS_SIZE = _arena.OBS_SIZE
FIELDS = {name: i for i, name in enumerate(_arena.OBS_NAMES)}
METRICS = tuple(_arena.METRIC_NAMES)


class Cmd(IntEnum):
    NOOP, MOVE, ATTACK, Q, W, E, R, FLASH, STOP, CHASE, ATTACK_MOVE = range(11)


def load_spec(path=SPEC, **arena):
    with open(path, encoding="utf-8") as file:
        spec = json.load(file)
    spec["arena"].update(arena)
    return spec
