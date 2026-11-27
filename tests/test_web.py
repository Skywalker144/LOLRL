"""HTTP, WebSocket and browser smoke tests for a running scripts/web.sh instance."""
import asyncio
from copy import deepcopy
import json
import math
from pathlib import Path
import os

import pytest
import torch

from ataraxos.arena import Cmd, Duel, load_spec
from ataraxos.artifacts import save, write_json
from ataraxos.learning import Recipe
from ataraxos.trainer import Trainer

URL = os.getenv("LOLRL_TEST_URL")
RUNS = os.getenv("LOLRL_TEST_RUNS")
pytestmark = pytest.mark.skipif(not (URL and RUNS), reason="requires local smoke-test server")


@pytest.fixture(scope="module")
def checkpoint():
    torch.set_num_threads(1)
    trainer = Trainer(Recipe(width=16, envs=1), load_spec(), "cpu", 42)
    with torch.no_grad():
        trainer.ema.actor.weight.zero_()
        trainer.ema.actor.bias.zero_()
        trainer.ema.actor.bias[0] = 99
    dest = Path(RUNS)/"smoke"/"policy.pt"
    save(dest, trainer.policy_payload())
    yield "smoke/policy.pt"
    dest.unlink(missing_ok=True)


def test_http_ws_protocol(checkpoint):
    aiohttp = pytest.importorskip("aiohttp")

    async def task():
        async with aiohttp.ClientSession() as session:
            async with session.get(URL + "/api/catalog") as resp:
                catalog = await resp.json()
                assert {o["id"] for o in catalog["opponents"]} >= {"bot/Random", checkpoint}
            async with session.ws_connect(URL + "/ws", timeout=aiohttp.ClientWSTimeout(ws_close=5)) as ws:
                await ws.send_json(dict(type="start", opponent=checkpoint, temperature=0, seed=42))
                start = await ws.receive_json(timeout=5)
                assert start["type"] == "start" and start["delay_ms"] == 200
                frame = start["frame"]
                assert frame["radius"] == 1000
                target = frame["players"][1]["pos"]

                async def command(name):
                    await ws.send_json(dict(type="input", cmd=name, x=target[0], y=target[1]))

                async def frame_where(predicate):
                    for _ in range(40):
                        msg = await ws.receive_json(timeout=4)
                        assert msg["type"] == "frame", msg
                        frame = msg["frame"]
                        if predicate(frame["players"][0]):
                            return frame
                    pytest.fail("Condition not seen in WebSocket frames")

                await command("move")
                await frame_where(lambda p: p["velocity"] != [0,0])
                await command("q")
                await frame_where(lambda p: p.get("q_zone"))
                await command("e")
                await frame_where(lambda p: p["dash"] and p.get("q_zone"))
                await command("flash")
                await frame_where(lambda p: p["flash_used"] and p.get("q_zone"))
                await asyncio.sleep(.65)
                await command("w")
                await frame_where(lambda p: p["w_cd"] > 0)
                await asyncio.sleep(.32)
                await command("r")
                await frame_where(lambda p: p["r_left"] > 0)
                await ws.send_json(dict(type="save"))
                for _ in range(40):
                    msg = await ws.receive_json(timeout=5)
                    if msg["type"] == "saved":
                        key = msg["id"]
                        break
                else:
                    pytest.fail("Replay save acknowledgement missing")
                async with session.get(URL + "/api/replay", params={"id":key}) as resp:
                    replay = await resp.json()
                    assert replay["frames"][-1]["players"][0]["r_left"] > 0
                    assert replay["frames"][-1]["policy"][1]["win"] is not None
                    assert all(f["tick"] == i for i,f in enumerate(replay["frames"]))
                await ws.send_json(dict(type="start", opponent=checkpoint, temperature=0, seed=42))
                for _ in range(40):
                    msg = await ws.receive_json(timeout=5)
                    if msg["type"] == "start":
                        assert msg["frame"] == start["frame"]
                        break
                else:
                    pytest.fail("Restart acknowledgement missing")
                (Path(RUNS)/key).unlink()

    asyncio.run(task())


def test_chromium_live_controls_and_replay(checkpoint):
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1360, "height": 940})
        errors, commands, frames = [], [], []
        page.on("pageerror", lambda err: errors.append(str(err)))

        def capture(ws):
            import json
            ws.on("framesent", lambda packet: commands.append(json.loads(packet)))
            ws.on("framereceived", lambda packet: frames.append(json.loads(packet)))

        page.on("websocket", capture)
        page.goto(URL)
        page.locator("#opponent").select_option(checkpoint)
        page.locator("#temperature").select_option("0")
        page.locator("#speed").select_option(".5")
        page.locator("#start").click()
        page.wait_for_function("document.getElementById('start').textContent === '重新开局'")
        page.wait_for_function("document.fullscreenElement?.id === 'battle'")
        assert page.locator(".ability:not(.utility) kbd").all_inner_texts() == ["Q","W","E","R"]
        arena = page.locator("#arena")
        arena.click(button="right", position={"x": 420, "y": 170})
        page.keyboard.press("q")
        page.wait_for_timeout(190)
        page.keyboard.press("e")
        page.wait_for_timeout(180)
        page.keyboard.press("f")
        page.wait_for_timeout(1400)
        page.keyboard.press("w")
        page.locator('[data-ability="W"].cooling').wait_for()
        page.wait_for_timeout(600)
        page.keyboard.press("r")
        page.wait_for_timeout(620)
        page.keyboard.press("s")
        assert {a["cmd"] for a in commands if a["type"] == "input"} >= {"move","q","e","flash","w","r","stop"}
        own = [msg["frame"]["players"][0] for msg in frames if msg["type"] == "frame"]
        assert any(f["dash"] and f.get("q_zone") for f in own)
        assert any(f["flash_used"] and f.get("q_zone") for f in own)
        assert any(f["w_cd"] > 0 for f in own)
        assert any(f["r_left"] > 0 for f in own)
        page.screenshot(path="/tmp/lolrl-live.png")
        page.locator("#fullscreen").click()
        page.wait_for_function("!document.fullscreenElement")
        page.locator("#save").click()
        page.get_by_text("回放已保存", exact=False).wait_for()
        page.locator("#replayTab").click()
        page.locator("#load").click()
        page.wait_for_function("Number(document.getElementById('scrub').max)>15")
        page.locator("#next").click()
        assert page.locator("#scrub").input_value() == "1"
        page.locator("#scrub").evaluate("(e)=>{e.value=12; e.dispatchEvent(new Event('input'))}")
        assert page.locator("#frameTime").inner_text() == "0.40 s"
        page.locator("#play").click()
        page.wait_for_timeout(300)
        page.locator("#play").click()
        assert int(page.locator("#scrub").input_value()) > 12
        page.locator("#global").click()
        assert page.locator("#global").get_attribute("aria-pressed") == "true"
        assert not errors
        browser.close()


def test_chromium_fullscreen_camera_and_attack_move(checkpoint):
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1360, "height": 940})
        page.add_init_script("""{
          const send = WebSocket.prototype.send;
          WebSocket.prototype.send = function(message) {
            const data = JSON.parse(message);
            if (data.type === "start") data.seed = 44;
            return send.call(this, JSON.stringify(data));
          };
        }""")
        commands, frames = [], []
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))

        def capture(ws):
            ws.on("framesent", lambda packet: commands.append(json.loads(packet)))
            ws.on("framereceived", lambda packet: frames.append(json.loads(packet)))

        page.on("websocket", capture)
        page.goto(URL)
        page.locator("#opponent").select_option(checkpoint)
        page.locator("#temperature").select_option("0")
        page.locator("#start").click()
        page.wait_for_function("document.fullscreenElement?.id === 'battle'")
        page.wait_for_function("document.getElementById('start').textContent === '重新开局'")
        initial = next(msg["frame"] for msg in frames if msg["type"] == "start")
        own, enemy = initial["players"]
        box = page.locator("#arena").bounding_box()
        cx, cy = box["x"]+box["width"]/2, box["y"]+box["height"]/2
        dock = page.locator("#liveCamera").bounding_box()
        assert abs(dock["y"]+dock["height"]-box["y"]-box["height"]) < 2

        def stop_at(x, y):
            page.mouse.move(x,y)
            page.keyboard.press("s")
            page.wait_for_timeout(30)
            cmd = commands[-1]
            assert cmd["cmd"] == "stop"
            return cmd["x"],cmd["y"]

        initial_center = stop_at(cx,cy)
        assert initial_center == pytest.approx(own["pos"],abs=3)
        page.mouse.move(box["x"]+box["width"]-2,cy)
        page.wait_for_timeout(360)
        assert stop_at(cx,cy)[0] > initial_center[0]+100
        page.keyboard.down("Space")
        assert page.locator("#cameraStatus").inner_text() == "视角跟随中"
        page.mouse.move(box["x"]+box["width"]-2,cy)
        page.wait_for_timeout(220)
        assert stop_at(cx,cy) == pytest.approx(own["pos"],abs=3)
        page.keyboard.up("Space")
        assert page.locator("#cameraStatus").inner_text() == "自由视角"
        page.mouse.wheel(0,900)
        assert page.locator("#viewScale").inner_text() == "视野高 1280 码"
        page.mouse.wheel(0,-200)
        page.wait_for_function("document.getElementById('viewScale').textContent !== '视野高 1280 码'")
        height = float(page.locator("#viewScale").inner_text().split()[1])
        assert stop_at(cx+100,cy)[0] == pytest.approx(own["pos"][0]+100*height/box["height"],abs=3)
        page.mouse.wheel(0,900)
        page.wait_for_function("document.getElementById('viewScale').textContent === '视野高 1280 码'")

        page.locator("#cam56").click()
        assert page.locator("#cam56").get_attribute("aria-pressed") == "true"
        assert stop_at(cx,cy) == pytest.approx(own["pos"],abs=3)
        sine, cosine = math.sin(math.radians(56)), math.cos(math.radians(56))
        tangent = math.tan(math.radians(20))
        focal, eye = box["height"]/(2*tangent), (2250*9/16)/(2*tangent)

        def project(x,y):
            dx,dy = x-own["pos"][0], y-own["pos"][1]
            depth = eye-cosine*dy
            return cx+focal*dx/depth, cy+focal*sine*dy/depth

        target = [a+.72*(b-a) for a,b in zip(own["pos"],enemy["pos"])]
        tx, ty = project(*target)
        assert stop_at(tx,ty) == pytest.approx(target,abs=2)
        page.keyboard.press("a")
        page.locator("#arena.attack-aim").wait_for()
        page.mouse.click(tx,ty)
        page.locator("#arena.attack-aim").wait_for(state="detached")
        assert commands[-1]["cmd"] == "attack_move"
        assert (commands[-1]["x"],commands[-1]["y"]) == pytest.approx(target,abs=2)
        page.locator('[data-ability="P"].cooling').wait_for(timeout=4500)
        assert any(msg["type"] == "frame" and msg["frame"]["players"][1]["hp"] < initial["hp_max"]
                   for msg in frames)
        page.screenshot(path="/tmp/lolrl-perspective.png")
        page.keyboard.press("v")
        assert page.locator("#cam2d").get_attribute("aria-pressed") == "true"
        page.keyboard.press("v")
        page.reload()
        assert page.locator("#cam56").get_attribute("aria-pressed") == "true"
        assert not errors
        browser.close()


@pytest.fixture
def combat_replays(checkpoint):
    game = Duel(load_spec())
    game.scenario(((0,0),(550,0)), (800,1100.3))
    frames = [game.snapshot()]
    noop = (Cmd.NOOP,0,0)

    def step(action, ticks):
        game.advance((action,noop),points=(True,False),ticks=1)
        frames.append(game.snapshot())
        for _ in range(ticks-1):
            game.continue_tick()
            frames.append(game.snapshot())

    step((Cmd.Q,550,0),22)
    step((Cmd.W,550,0),23)
    step((Cmd.E,300,0),15)
    step((Cmd.ATTACK,550,0),44)
    step((Cmd.ATTACK,550,0),12)
    step((Cmd.R,0,0),12)
    step((Cmd.FLASH,400,300),20)
    record = dict(version=1,hz=30,participants=["甲","乙"],frames=frames)
    times = {}
    for frame in frames:
        for event in frame["events"]:
            times.setdefault(event["type"],frame["tick"]+2)
    legacy = deepcopy(record)
    for f in legacy["frames"]:
        for key in ("events","timings"):
            f.pop(key)
        for unit in f["players"]:
            for key in ("aa_windup_total","aa_swing","aa_empowered","select_radius","radius"):
                unit.pop(key,None)
        for chain in f["tethers"]:
            chain.pop("progress")
    no_events = deepcopy(record)
    for f in no_events["frames"]:
        f["events"] = []
    names = ["events.json","no-events.json","legacy.json"]
    paths = [Path(RUNS)/"smoke"/"replays"/name for name in names]
    for path,data in zip(paths,(record,no_events,legacy)):
        write_json(path,data)
    yield [f"smoke/replays/{name}" for name in names],times
    for path in paths:
        path.unlink()


def test_chromium_replay_effect_pixels_and_legacy_projection(combat_replays):
    playwright = pytest.importorskip("playwright.sync_api")
    files, times = combat_replays
    requested = ["aa_hit","passive_hit","q_impact","w_hit","w_pull","e_cast","r_cast","flash_cast","heal"]
    assert set(requested) <= times.keys()
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(args=["--no-sandbox"])
        page = browser.new_page(viewport={"width":1440,"height":900})
        errors, external = [], []
        page.on("pageerror",lambda err: errors.append(str(err)))
        page.on("request",lambda req: external.append(req.url) if not req.url.startswith(URL) else None)
        page.goto(URL)
        page.locator("#replayTab").click()

        def load(path):
            page.locator("#replays").select_option(path)
            with page.expect_response(lambda r: "/api/replay?" in r.url) as response:
                page.locator("#load").click()
            assert response.value.ok
            page.wait_for_function("Number(document.getElementById('scrub').max)>120")
            page.wait_for_timeout(60)

        def pixels(frame):
            page.locator("#scrub").evaluate(
                "(el,t)=>{el.value=t; el.dispatchEvent(new Event('input'));}",frame)
            return page.locator("#arena").evaluate("""canvas => {
                const data=canvas.getContext("2d").getImageData(0,0,canvas.width,canvas.height).data;
                let hash=1;
                for(let i=0;i<data.length;i+=12) hash=Math.imul(hash ^ data[i] ^ data[i+1]<<8 ^ data[i+2]<<16,16777619);
                return hash;
            }""")

        page.locator("#cam56").click()
        load(files[0])
        active = {kind:pixels(times[kind]) for kind in requested}
        load(files[1])
        for kind in requested:
            assert active[kind] != pixels(times[kind]), kind
        load(files[2])
        base = pixels(times["q_impact"])
        page.keyboard.press("v")
        assert page.locator("#cam2d").get_attribute("aria-pressed") == "true"
        assert base != pixels(times["q_impact"])
        assert not errors and not external
        browser.close()
