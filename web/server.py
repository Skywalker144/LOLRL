"""Local HTTP catalogue and real-time WebSocket sessions."""
import argparse
import asyncio
from collections import OrderedDict, deque
import json
import math
import os
from pathlib import Path
import secrets
import time
from urllib.parse import urlsplit

from aiohttp import WSMsgType, web
import torch

from ataraxos.arena import Cmd, Duel, ROOT, SPEC, load_spec
from ataraxos.artifacts import write_json
from ataraxos.bots import BOTS, actions
from ataraxos.evaluation import NOOP, Pilot, load_model

STATIC = Path(__file__).resolve().parent / "static"
HUMAN = {name: int(cmd) for name, cmd in {
    "move": Cmd.MOVE, "attack": Cmd.CHASE, "stop": Cmd.STOP, "q": Cmd.Q, "w": Cmd.W,
    "e": Cmd.E, "r": Cmd.R, "flash": Cmd.FLASH, "attack_move": Cmd.ATTACK_MOVE,
}.items()}
MOVEMENT = (Cmd.MOVE, Cmd.CHASE, Cmd.STOP, Cmd.ATTACK_MOVE)


class Catalogue:
    def __init__(self, root, device, spec_path):
        self.spec_path = spec_path
        self.root = Path(root).resolve()
        self.device = torch.device(device)
        self.cache = OrderedDict()

    def files(self, pattern, replay=False):
        found = {}
        for path in self.root.rglob(pattern):
            rel = path.relative_to(self.root)
            if (path.is_file() and path.resolve().is_relative_to(self.root)
                    and not any(part.startswith(".") for part in rel.parts)
                    and (not replay or "replays" in rel.parts)):
                found[rel.as_posix()] = path
        return dict(sorted(found.items(), key=lambda row: row[1].stat().st_mtime_ns, reverse=True))

    def overview(self):
        opponents = [dict(id=f"bot/{name}", name=name, kind="script") for name in BOTS]
        opponents += [dict(id=p, name=p, kind="checkpoint") for p in self.files("*.pt")]
        return dict(opponents=opponents, replays=list(self.files("*.json", True)))

    def read_model(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        return load_model(state, self.device), state["spec"], state["config"]["bf16"]

    async def rival(self, key):
        if key in {f"bot/{name}" for name in BOTS}:
            return key.split("/", 1)[1], load_spec(self.spec_path), False
        path = self.files("*.pt").get(key)
        if path is None:
            raise ValueError("找不到该检查点")
        token = (path, path.stat().st_mtime_ns)
        if token not in self.cache:
            self.cache[token] = await asyncio.to_thread(self.read_model, path)
            while len(self.cache) > 6:
                self.cache.popitem(last=False)
        return self.cache[token]


def number(value, low, high):
    v = float(value)
    if not math.isfinite(v) or v < low or v > high:
        raise ValueError("输入超出范围")
    return v


class Match:
    def __init__(self, spec, rival, device, seed, temperature, speed, bf16, label):
        self.spec = spec
        self.seed = seed
        self.speed = speed
        self.rival = rival
        self.label = label
        self.game = Duel(spec, seed)
        self.pilot = None if isinstance(rival, str) else Pilot(rival, device, seed+1, temperature, bf16)
        self.queue = deque(maxlen=24)
        self.frames = [self.game.snapshot()]
        self.policy = None

    def queue_input(self, data):
        cmd = HUMAN[data["cmd"]]
        radius = self.spec["arena"]["radius"]
        x, y = (number(data.get(key, 0), -4*radius, 4*radius) for key in ("x", "y"))
        if cmd in MOVEMENT:
            self.queue = deque((a for a in self.queue if a[0] not in MOVEMENT), maxlen=24)
        self.queue.append((cmd, x, y))

    def tick(self):
        arena = self.spec["arena"]
        tick = self.frames[-1]["tick"]
        decision = tick % arena["decision_ticks"] == 0
        enemy = NOOP
        if decision:
            obs, mask = self.game.observe(1)
            if self.pilot:
                enemy, self.policy = self.pilot.command(obs, mask)
            else:
                enemy = actions(self.rival, obs, mask, [self.seed], tick//arena["decision_ticks"],
                                arena["radius"])[0].tolist()
                self.policy = dict(action=enemy, win=None, cmd=[int(enemy[0] == j) for j in range(8)],
                                   dir=None, dist=None)
        human = self.queue.popleft() if self.queue else None
        self.game.advance((human or NOOP, enemy), points=(True, False), ticks=1, apply=(human is not None, decision))
        frame = self.game.snapshot()
        frame["policy"] = [None, self.policy]
        self.frames.append(frame)
        return frame

    def recording(self):
        return dict(version=1, mode="human", patch=self.spec["patch"], hz=self.spec["arena"]["hz"],
                    seed=self.seed, participants=["玩家", self.label], frames=list(self.frames))


def create_app(root, device, spec_path=SPEC):
    catalog = Catalogue(root, device, spec_path)

    async def index(request):
        return web.FileResponse(STATIC / "index.html")

    async def list_files(request):
        return web.json_response(catalog.overview())

    async def get_replay(request):
        path = catalog.files("*.json", True).get(request.query.get("id"))
        if path is None:
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def socket(request):
        origin = request.headers.get("Origin")
        if origin and urlsplit(origin).netloc != request.host:
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=4096)
        await ws.prepare(request)
        match = None
        deadline = 0.
        while not ws.closed:
            live = match and not match.frames[-1]["done"]
            timeout = max(.0001, deadline-time.monotonic()) if live else None
            try:
                msg = await ws.receive(timeout=timeout)
            except asyncio.TimeoutError:
                frame = match.tick()
                now = time.monotonic()
                interval = 1/(match.spec["arena"]["hz"]*match.speed)
                deadline = max(deadline+interval, now-interval)
                await ws.send_json({"type": "frame", "frame": frame})
                continue
            if msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR):
                break
            if msg.type != WSMsgType.TEXT:
                continue
            try:
                data = json.loads(msg.data)
                mode = data["type"]
                if mode == "start":
                    key = data.get("opponent", "bot/AggressiveQE")
                    model, spec, bf16 = await catalog.rival(key)
                    temperature = number(data.get("temperature", .7), 0, 2)
                    speed = number(data.get("speed", 1), .5, 1)
                    seed = int(data["seed"]) if "seed" in data else secrets.randbits(32)
                    if not 0 <= seed < 2**32:
                        raise ValueError("种子超出范围")
                    match = Match(spec, model, catalog.device, seed, temperature, speed, bf16, key)
                    deadline = time.monotonic() + 1/(speed*spec["arena"]["hz"])
                    await ws.send_json({"type": "start", "frame": match.frames[0], "seed": seed,
                                        "delay_ms": round(1000*spec["arena"]["delay_ticks"]/spec["arena"]["hz"])})
                elif mode == "input" and live:
                    match.queue_input(data)
                elif mode == "save" and match:
                    name = f"human/replays/duel-{time.time_ns()}.json"
                    await asyncio.to_thread(write_json, catalog.root/name, match.recording())
                    await ws.send_json({"type": "saved", "id": name})
                else:
                    raise ValueError("当前没有可操作的对局")
            except (ValueError, TypeError, KeyError, RuntimeError, OSError) as err:
                await ws.send_json({"type": "error", "message": str(err)})
        return ws

    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/api/catalog", list_files)
    app.router.add_get("/api/replay", get_replay)
    app.router.add_get("/ws", socket)
    app.router.add_static("/static", STATIC)
    return app


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.getenv("PORT", "8765")))
    p.add_argument("--device", default=os.getenv("DEVICE", "cpu"))
    p.add_argument("--runs", default=os.getenv("RUNS_DIR", str(ROOT/"runs")))
    p.add_argument("--spec", type=Path, default=Path(os.getenv("ARENA_SPEC", str(SPEC))))
    args = p.parse_args()
    torch.set_num_threads(1)
    web.run_app(create_app(args.runs,args.device,args.spec), host=args.host, port=args.port, access_log=None)


if __name__ == "__main__":
    main()
