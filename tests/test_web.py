"""HTTP, WebSocket and browser smoke tests for a running scripts/web.sh instance."""
import asyncio
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
import json
import math
from pathlib import Path
import os
import shutil
from urllib.parse import urlsplit

import pytest
import torch

from ataraxos.arena import CHAMPIONS, Cmd, Duel, load_champion, load_spec
from ataraxos.artifacts import save, write_json
from ataraxos.learning import Recipe
from ataraxos.policy import Policy
from ataraxos.trainer import CHECKPOINT_VERSION, Trainer

URL = os.getenv("LOLRL_TEST_URL")
RUNS = os.getenv("LOLRL_TEST_RUNS")
ASSETS = os.getenv("LOLRL_TEST_ASSETS")
SCREENSHOTS = Path(os.environ.get("LOLRL_TEST_SCREENSHOTS", "/tmp/lolrl-web-screenshots"))
CHROMIUM_ARGS = ["--no-sandbox", "--enable-unsafe-swiftshader", "--use-gl=angle", "--use-angle=swiftshader"]
pytestmark = pytest.mark.skipif(not (URL and RUNS), reason="requires local smoke-test server")
HERO_NAMES = {
    "aatrox": ("亚托克斯", "Aatrox"), "darius": ("德莱厄斯", "Darius"),
    "renekton": ("雷克顿", "Renekton"), "camille": ("卡蜜尔", "Camille"),
    "ahri": ("阿狸", "Ahri"), "jayce": ("杰斯", "Jayce"),
    "akali": ("阿卡丽", "Akali"), "hwei": ("异画师", "Hwei"), "syndra": ("辛德拉", "Syndra"),
    "irelia": ("艾瑞莉娅", "Irelia"), "ekko": ("艾克", "Ekko"), "talon": ("泰隆", "Talon"), "zed": ("劫", "Zed"),
}
HERO_SKILLS = {
    "aatrox": ("赐死剑气", "暗裔利刃", "恶火束链", "暗影冲决", "大灭", "闪现"),
    "darius": ("出血", "大杀四方", "致残打击", "无情铁手", "诺克萨斯断头台", "闪现"),
    "renekton": ("怒之领域", "暴君狂击", "冷酷捕猎", "横冲直撞", "终极统治", "闪现"),
    "camille": ("适应性防御", "精准礼仪", "战术横扫", "钩索", "海克斯最后通牒", "闪现"),
    "ahri": ("摄魂夺魄", "欺诈宝珠", "妖异狐火", "魅惑妖术", "灵魄突袭", "闪现"),
    "jayce": ("海克斯电容", "电能震荡", "超能电荷", "加速之门", "墨丘利之锤", "闪现"),
    "akali": ("我流忍法！潜龙印", "我流奥义！寒影", "我流奥义！霞阵", "我流奥义！隼舞", "我流秘奥义！表里杀缭乱", "闪现"),
    "hwei": ("落款", "主题：灾", "主题：靖", "主题：悚", "焚心绚华绘", "闪现"),
    "syndra": ("卓尔不凡", "暗黑法球", "驱使念力", "弱者退散", "能量倾泻", "闪现"),
    "irelia": ("艾欧尼亚热诚", "利刃冲击", "距破之舞", "比翼双刃", "先锋之刃", "闪现"),
    "ekko": ("Z型驱动共振", "时间卷曲器", "时光交错", "相位俯冲", "时空断裂", "闪现"),
    "talon": ("刀锋之末", "诺克萨斯式外交", "斩草除根", "刺客之道", "暗影突袭", "闪现"),
    "zed": ("影忍法！灭魂劫", "影奥义！诸刃", "影奥义！分身", "影奥义！鬼斩", "禁奥义！瞬狱影杀阵", "闪现"),
}


def observe_browser(page):
    errors, external = [], []
    host = urlsplit(URL).netloc

    def request(url):
        if url.startswith("data:"):
            return
        origin = urlsplit(url.removeprefix("blob:"))
        if origin.netloc != host:
            external.append(url)

    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
    page.on("request", lambda evt: request(evt.url))
    page.on("websocket", lambda evt: request(evt.url))
    return errors, external


def screenshot(page, name):
    SCREENSHOTS.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=SCREENSHOTS/name)


def webgl_pixels(canvas):
    return canvas.evaluate("""canvas => {
        const gl = canvas.getContext("webgl2");
        if (gl.isContextLost()) throw Error("Lost WebGL context");
        const data = new Uint8Array(canvas.width*canvas.height*4);
        gl.readPixels(0,0,canvas.width,canvas.height,gl.RGBA,gl.UNSIGNED_BYTE,data);
        let hash = 1;
        for (let i=0;i<data.length;i+=12)
            hash=Math.imul(hash ^ data[i] ^ data[i+1]<<8 ^ data[i+2]<<16,16777619);
        return hash;
    }""")


@pytest.fixture(scope="module")
def checkpoint():
    torch.set_num_threads(1)
    trainer = Trainer(Recipe(width=16, entity_dim=16, envs=1), load_spec(), "cpu", 42)
    with torch.no_grad():
        trainer.ema.actor.command.weight.zero_()
        trainer.ema.actor.command.bias.zero_()
        trainer.ema.actor.command.bias[0] = 99
    dest = Path(RUNS)/"smoke"/"policy.pt"
    save(dest, trainer.policy_payload())
    yield "smoke/policy.pt"
    dest.unlink(missing_ok=True)


def test_http_ws_protocol(checkpoint):
    aiohttp = pytest.importorskip("aiohttp")

    async def task():
        async with aiohttp.ClientSession() as session:
            async with session.get(URL + "/") as resp:
                assert resp.headers["Cache-Control"] == "no-cache"
            style = URL + "/static/style.css"
            async with session.get(style) as resp:
                assert resp.headers["Cache-Control"] == "no-cache"
                tag = resp.headers["ETag"]
            async with session.get(style,headers={"If-None-Match":tag}) as resp:
                assert resp.status == 304 and resp.headers["Cache-Control"] == "no-cache"
            async with session.get(URL + "/api/catalog") as resp:
                catalog = await resp.json()
                assert {o["id"] for o in catalog["opponents"]} >= {"bot/Random", checkpoint}
            async with session.get(URL + "/api/champion-assets/missing") as resp:
                assert resp.ok and not (await resp.json())["available"]
            async with session.ws_connect(URL + "/ws", timeout=aiohttp.ClientWSTimeout(ws_close=5)) as ws:
                await ws.send_json(dict(type="start", opponent=checkpoint, temperature=0, seed=42))
                start = await ws.receive_json(timeout=5)
                assert start["type"] == "start" and start["delay_ms"] == 200
                frame = start["frame"]
                assert frame["radius"] == 1000
                assert frame["champion"] == "aatrox"
                assert {(p["champion"],p["aa_edge_range"],p["aa_range"]) for p in frame["players"]} == {
                    ("aatrox",290,355)
                }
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
                    policy = replay["frames"][-1]["policy"][1]
                    assert 0 <= policy["win"] <= 1
                    assert policy["dir"] is None and policy["dist"] is None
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


@pytest.fixture
def jayce_checkpoint(checkpoint):
    cfg = Recipe(width=16, entity_dim=16)
    model = Policy(cfg.width, cfg.layers, cfg.auxiliary_weight>0, cfg.aim_bias, cfg.entity_dim)
    with torch.no_grad():
        model.actor.command.weight.zero_()
        model.actor.command.bias.zero_()
        model.actor.command.bias[0] = 99
    key = "smoke/jayce-policy.pt"
    path = Path(RUNS)/key
    save(path, dict(version=CHECKPOINT_VERSION, kind="mirror-policy", update=0,
                    ema=model.state_dict(), config=asdict(cfg), spec=load_champion("jayce"), champions=["jayce"]))
    yield key
    path.unlink(missing_ok=True)


def test_multichampion_catalog_and_socket(jayce_checkpoint):
    aiohttp = pytest.importorskip("aiohttp")

    async def task():
        async with aiohttp.ClientSession() as session:
            async with session.get(URL + "/api/catalog") as resp:
                catalog = await resp.json()
                assert {unit["id"]: (unit["name"], unit["name_en"]) for unit in catalog["champions"]} == HERO_NAMES
                assert all(unit["description"] and unit["name"] and unit["name_en"] for unit in catalog["champions"])
                assert next(o for o in catalog["opponents"] if o["id"]==jayce_checkpoint)["champions"] == ["jayce"]

            async def start(own, enemy, rival="bot/Random"):
                async with session.ws_connect(URL + "/ws") as ws:
                    await ws.send_json(dict(type="start", opponent=rival, seed=79,
                                            player_champion=own, opponent_champion=enemy))
                    return await ws.receive_json(timeout=5)

            for own, enemy in (("darius", "camille"), ("ahri", "jayce")):
                msg = await start(own, enemy)
                assert msg["type"]=="start" and msg["delay_ms"]==200, msg
                players = msg["frame"]["players"]
                assert [p["champion"] for p in players]==[own, enemy]
                assert all(p["resource_type"]=="mana" and p["resource"]==p["resource_max"] for p in players)
                assert players[0]["hp_max"] != players[1]["hp_max"]
            for own, enemy in (("akali","hwei"),("syndra","irelia"),("ekko","talon"),("zed","akali")):
                msg = await start(own,enemy)
                assert msg["type"]=="start" and msg["delay_ms"]==200, msg
                assert [p["champion"] for p in msg["frame"]["players"]] == [own,enemy]
                assert msg["frame"]["objects"] == []
                assert msg["frame"]["players"][0]["resource_type"] == ("energy" if own in {"akali","zed"} else "mana")
            msg = await start("ahri", None, jayce_checkpoint)
            assert msg["type"]=="start" and msg["frame"]["players"][1]["champion"]=="jayce", msg
            msg = await start("ahri", "darius", jayce_checkpoint)
            assert msg["type"]=="error" and "检查点" in msg["message"]
            msg = await start("unknown", "aatrox")
            assert msg["type"]=="error" and "未知" in msg["message"]

    asyncio.run(task())


def test_chromium_champion_selection_resource_and_form(jayce_checkpoint):
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(args=CHROMIUM_ARGS)
        page = browser.new_page(viewport={"width":1440,"height":900})
        errors, external = observe_browser(page)
        page.goto(URL)
        page.locator("#opponent").select_option(jayce_checkpoint)
        enemy = page.get_by_label("对手英雄", exact=True)
        assert enemy.input_value()=="jayce" and enemy.is_disabled()
        own = page.get_by_label("己方英雄", exact=True)
        assert own.locator("option").count()==len(CHAMPIONS)==13
        own.select_option("jayce")
        page.locator("#opponent").select_option("smoke/policy.pt")
        assert enemy.input_value()=="aatrox" and enemy.is_disabled()
        page.locator("#temperature").select_option("0")
        page.locator("#start").click()
        mana = page.get_by_role("meter", name="法力", exact=True)
        mana.wait_for()
        before = int(mana.get_attribute("aria-valuenow"))
        assert before==math.floor(float(mana.get_attribute("aria-valuemax")))>0
        q = page.locator("#abilityQ")
        for key, skill in zip("PQWERF", HERO_SKILLS["jayce"]):
            assert page.locator(f".ability[data-ability={key}]").get_attribute("title").startswith(skill)
        assert tuple(page.locator(".ability-name").all_text_contents()) == HERO_SKILLS["jayce"]
        screenshot(page,"labels-jayce-cannon.png")
        old_icon = q.locator("img").get_attribute("src")
        page.keyboard.press("q")
        page.wait_for_function("v => Number(document.getElementById('hudResource').getAttribute('aria-valuenow')) < v", arg=before)
        page.wait_for_function("() => !document.getElementById('abilityQ').classList.contains('active')")
        page.keyboard.press("r")
        page.wait_for_function("() => document.getElementById('hudBuff').textContent.startsWith('墨丘利之锤')")
        hammer = ("海克斯电容", "苍穹之跃", "闪电领域", "雷霆一击", "墨丘利之炮", "闪现")
        for key, skill in zip("PQWERF", hammer):
            assert page.locator(f".ability[data-ability={key}]").get_attribute("title").startswith(skill)
        assert tuple(page.locator(".ability-name").all_text_contents()) == hammer
        assert q.locator("img").get_attribute("src")!=old_icon
        assert float(q.locator(".alt-cd").inner_text())>0
        screenshot(page,"labels-jayce-hammer.png")
        assert not errors and not external, (errors,external)
        browser.close()


def test_chromium_champion_and_ability_labels(checkpoint):
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(args=CHROMIUM_ARGS)
        page = browser.new_page(viewport={"width":1440,"height":1000})
        errors, external = observe_browser(page)
        page.goto(URL)
        page.locator("#opponent").select_option(checkpoint)
        page.locator("#temperature").select_option("0")
        for champion in CHAMPIONS:
            if champion == "jayce":
                continue
            name = HERO_NAMES[champion][0]
            page.evaluate("() => document.fullscreenElement && document.exitFullscreen()")
            page.locator("#playerChampion").select_option(champion)
            page.locator("#start").click()
            page.wait_for_function("name => document.getElementById('portrait').alt === name && !document.getElementById('save').disabled",arg=name)
            for key, skill in zip("PQWERF", HERO_SKILLS[champion]):
                assert page.locator(f".ability[data-ability={key}]").get_attribute("title").startswith(skill)
            assert tuple(page.locator(".ability-name").all_text_contents()) == HERO_SKILLS[champion]
            if champion in {"darius","renekton","camille","ahri"}:
                icons = [image.get_attribute("src") for image in page.locator(".ability img").all()]
                assert len(set(icons)) == 6 and all(icon.startswith("data:image/svg+xml,") for icon in icons)
            if champion in {"akali","zed"}:
                resource = page.locator("#hudResource")
                assert resource.get_attribute("aria-label") == "能量"
                assert resource.get_attribute("aria-valuemax") == "200"
            if champion == "hwei":
                first_ability = page.locator("#abilityQ + .ability-name")
                for key,skills in [("q",("没骨火","攒聚雷","连皴山")),("w",("飞染","渲浓","宿墨")),
                                   ("e",("阴沉变意","滞涩幽瞳","双钩血喉"))]:
                    page.keyboard.press(key)
                    first_ability.filter(has_text=skills[0]).wait_for()
                    assert tuple(page.locator(".ability-name").all_text_contents())[1:5] == (*skills,"笔洗")
                    page.keyboard.press("r")
                    first_ability.filter(has_text="主题：灾").wait_for()
        assert not errors and not external, (errors,external)
        browser.close()


def test_chromium_avoids_stale_assets_and_defaults_to_latest_weights(checkpoint):
    playwright = pytest.importorskip("playwright.sync_api")
    latest = Path(RUNS)/checkpoint
    older = latest.with_name("old-policy.pt")
    older.write_bytes(latest.read_bytes())
    timestamp = latest.stat().st_mtime_ns-1_000_000_000
    os.utime(older,ns=(timestamp,timestamp))
    try:
        with playwright.sync_playwright() as p:
            browser = p.chromium.launch(args=CHROMIUM_ARGS)
            page = browser.new_page()
            errors, external = observe_browser(page)
            old_requests = []

            def stale(route):
                url = route.request.url
                old_requests.append(url)
                if url.endswith(".css"):
                    route.fulfill(content_type="text/css",body=".hud-stats { display: block }")
                else:
                    route.fulfill(content_type="text/javascript",body="throw Error('stale 2D script');")

            for asset in ("style.css","app.js","scene.js","camera.js","animation.js","effects.js","fighter.js"):
                page.route(f"{URL}/static/{asset}",stale)
            page.goto(URL)
            page.wait_for_function("() => document.querySelector('#connection').textContent==='已连接'")
            opponent = page.locator("#opponent")
            page.wait_for_function("() => !document.querySelector('#start').disabled")
            assert opponent.input_value() == checkpoint
            assert opponent.locator("option").all_text_contents().count("smoke/old-policy.pt") == 1
            assert page.locator(".hud-stats").evaluate("el => getComputedStyle(el).display") == "flex"
            assert not old_requests and not errors and not external, (old_requests,errors,external)

            def without_weights(route):
                response = route.fetch()
                catalog = response.json()
                catalog["opponents"] = [o for o in catalog["opponents"] if o["kind"]=="script"]
                route.fulfill(response=response,json=catalog)

            page.route("**/api/catalog",without_weights)
            page.reload()
            page.get_by_role("option",name="未找到训练权重 · 可手选脚本对手").wait_for(state="attached")
            assert opponent.input_value() == ""
            assert page.locator("#start").is_disabled()
            opponent.select_option("bot/Random")
            assert page.locator("#start").is_enabled()
            page.locator("#replayTab").click()
            page.locator("#liveTab").click()
            assert opponent.input_value() == "bot/Random"
            assert not errors and not external, (errors,external)
            browser.close()
    finally:
        older.unlink(missing_ok=True)


def test_chromium_reports_frontend_load_failure():
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(args=CHROMIUM_ARGS)
        page = browser.new_page()
        page.route("**/static/app.js?v=*", lambda route:route.abort())
        page.goto(URL)
        page.get_by_text("竞技场加载失败，请刷新重试。").wait_for()
        assert page.locator("#start").is_disabled()
        browser.close()


def test_chromium_live_controls_and_replay(checkpoint):
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(args=CHROMIUM_ARGS)
        page = browser.new_page(viewport={"width": 1360, "height": 940})
        commands, frames = [], []
        errors, external = observe_browser(page)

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
        page.wait_for_function("() => document.getElementById('start').textContent === '重新开局'")
        page.wait_for_function("() => document.fullscreenElement?.id === 'battle'")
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
        page.locator("#fullscreen").click()
        page.wait_for_function("() => !document.fullscreenElement")
        page.locator("#save").click()
        page.get_by_text("回放已保存", exact=False).wait_for()
        page.locator("#replayTab").click()
        page.locator("#load").click()
        page.wait_for_function("() => Number(document.getElementById('scrub').max)>15")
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
        assert not errors and not external, (errors,external)
        browser.close()


def test_chromium_fullscreen_camera_and_attack_move(checkpoint):
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(args=CHROMIUM_ARGS)
        page = browser.new_page(viewport={"width": 1600, "height": 900})
        page.add_init_script("""{
          const send = WebSocket.prototype.send;
          WebSocket.prototype.send = function(message) {
            const data = JSON.parse(message);
            if (data.type === "start") data.seed = 44;
            return send.call(this, JSON.stringify(data));
          };
        }""")
        frames, sockets = [], []
        errors, external = observe_browser(page)

        def capture(ws):
            sockets.append(ws)
            ws.on("framereceived", lambda packet: frames.append(json.loads(packet)))

        page.on("websocket", capture)
        page.goto(URL)
        sine, cosine = math.sin(math.radians(56)), math.cos(math.radians(56))
        tangent = math.tan(math.radians(20))
        camera_checks = page.evaluate("""async () => {
          const {Camera} = await import('/static/camera.js');
          const camera = new Camera();
          const center = [123, -321], point = [377, -75];
          return [[1600,900],[900,1200],[1360,940]].map(([width,height])=>{
            camera.update(width,height,center,2250,[0,0]);
            const left = camera.ground(0,height/2), right = camera.ground(width,height/2);
            const position = camera.eye.position.toArray(), aspect = camera.eye.aspect;
            const projected = camera.project(point);
            camera.update(width,height,center,2250,[3,-2]);
            return {width,height,position,aspect,left,right,projected,
                    roundtrip:camera.ground(...camera.project(point))};
          });
        }""")
        for item in camera_checks:
            width, height = item["width"], item["height"]
            assert item["aspect"] == pytest.approx(width/height)
            assert item["position"] == pytest.approx([123,2250*sine,-321+2250*cosine])
            span = 2*2250*tangent*width/height
            assert item["left"] == pytest.approx([123-span/2,-321],abs=1e-5)
            assert item["right"] == pytest.approx([123+span/2,-321],abs=1e-5)
            scale = height/(2*tangent)/(2250-cosine*246)
            assert item["projected"] == pytest.approx([width/2+254*scale,height/2+sine*246*scale],abs=1e-5)
            assert item["roundtrip"] == pytest.approx([377,-75],abs=1e-5)
        models = page.evaluate("""async ids => {
          const {Group} = await import('three');
          const {Arena} = await import('/static/arena.js');
          const {Fighter} = await import('/static/fighter.js');
          const {championFor} = await import('/static/champions/registry.js');
          const arena = new Arena(new Group(),()=>{});
          arena.setRadius(1000);
          const heights = ids.map(id=>{
            const fighter = new Fighter(0,new Group(),()=>{});
            fighter.setChampion(championFor({champion:id}));
            const y = fighter.headPosition()[2];
            fighter.anchor.scale.setScalar(1.23);
            return [y,fighter.headPosition()[2]];
          });
          return {heights,repeat:arena.material.map.repeat.x,bump:arena.material.bumpMap.repeat.x};
        }""",list(CHAMPIONS))
        for (base,scaled), expected in zip(models["heights"],[172,168,162,155,145,158]):
            assert base == pytest.approx(expected,abs=.01)
            assert scaled == pytest.approx(expected*1.23,abs=.01)
        assert 320 <= 2126/models["repeat"] <= 360
        assert models["repeat"] == pytest.approx(models["bump"])
        page.locator("#opponent").select_option(checkpoint)
        page.locator("#temperature").select_option("0")
        page.locator("#start").click()
        page.wait_for_function("() => document.fullscreenElement?.id === 'battle'")
        page.wait_for_function("() => document.getElementById('start').textContent === '重新开局'")
        initial = next(msg["frame"] for msg in frames if msg["type"] == "start")
        own, enemy = initial["players"]
        canvas = page.locator("#arena")
        assert canvas.get_attribute("data-pitch") == "56"
        assert canvas.get_attribute("data-fov") == "40"
        page.get_by_text("视距 2250 · 横向 2912 码",exact=True).wait_for()
        assert page.locator("#cam2d, #cam56").count() == 0
        assert canvas.evaluate("c => c.getContext('webgl2')?.getContextAttributes().preserveDrawingBuffer")
        box = canvas.bounding_box()
        cx, cy = box["x"]+box["width"]/2, box["y"]+box["height"]/2
        dock = page.locator("#liveCamera").bounding_box()
        assert abs(dock["y"]+dock["height"]-box["y"]-box["height"]) < 2

        def order(action):
            with sockets[-1].expect_event("framesent", predicate=lambda data: json.loads(data)["type"]=="input") as sent:
                action()
            return json.loads(sent.value)

        def stop_at(x,y):
            page.mouse.move(x,y)
            cmd = order(lambda: page.keyboard.press("s"))
            assert cmd["cmd"] == "stop"
            return cmd["x"],cmd["y"]

        page.evaluate("""async center => {
          const {WorldEffects} = await import('/static/world-effects.js');
          const stroke = WorldEffects.prototype.stroke;
          window.aimRings = [];
          WorldEffects.prototype.stroke = function(points,color,alpha,width,closed,dashes) {
            if (points.length > 24) {
              const radii = points.map(([x,y])=>Math.hypot(x-center[0],y-center[1]));
              for (const radius of [240,290]) {
                if (radii.every(r=>Math.abs(r-radius)<1e-5)) {
                  const entry = {radius,dashed:Boolean(dashes?.length)};
                  if (!window.aimRings.some(r=>r.radius===radius && r.dashed===entry.dashed))
                    window.aimRings.push(entry);
                }
              }
            }
            return stroke.apply(this,arguments);
          };
        }""", list(own["pos"]))
        page.mouse.move(cx,cy)
        assert page.locator("#stat-range").inner_text() == "175 (+50)"
        page.keyboard.press("a")
        page.wait_for_function("() => window.aimRings.length>=2")
        assert {(r["radius"],r["dashed"]) for r in page.evaluate("window.aimRings")} >= {(240,True),(290,False)}
        screenshot(page,"scale-01-aatrox-aim.png")

        initial_center = stop_at(cx,cy)
        assert initial_center == pytest.approx(own["pos"],abs=3)
        page.mouse.move(box["x"]+box["width"]-2,cy)
        page.wait_for_timeout(550)
        assert stop_at(cx,cy)[0] > initial_center[0]+75
        page.keyboard.down("Space")
        assert page.locator("#cameraStatus").inner_text() == "视角跟随中"
        assert stop_at(cx,cy) == pytest.approx(own["pos"],abs=3)
        page.keyboard.up("Space")
        assert page.locator("#cameraStatus").inner_text() == "自由视角"
        page.mouse.wheel(0,-1500)
        min_span = 2*1150*tangent*box["width"]/box["height"]
        page.get_by_text(f"视距 1150 · 横向 {round(min_span)} 码",exact=True).wait_for()
        assert stop_at(cx+100,cy) == pytest.approx([own["pos"][0]+min_span*100/box["width"],own["pos"][1]],abs=3)
        page.mouse.wheel(0,1500)
        max_span = 2*2320*tangent*box["width"]/box["height"]
        page.get_by_text(f"视距 2320 · 横向 {round(max_span)} 码",exact=True).wait_for()

        focal = box["height"]/(2*tangent)
        eye = 2320

        def project(x,y):
            dx,dy = x-own["pos"][0], y-own["pos"][1]
            depth = eye-cosine*dy
            return cx+focal*dx/depth, cy+focal*sine*dy/depth

        delta = [a-b for a,b in zip(own["pos"],enemy["pos"])]
        distance = math.hypot(*delta)
        point = [a+275*b/distance for a,b in zip(enemy["pos"],delta)]
        tx,ty = project(*point)
        assert stop_at(tx,ty) == pytest.approx(point,abs=3)
        second_point = [own["pos"][0]+110,own["pos"][1]-180]
        assert stop_at(*project(*second_point)) == pytest.approx(second_point,abs=3)
        screenshot(page,"01-duel.png")

        page.keyboard.press("a")
        canvas.wait_for()
        assert "attack-aim" in canvas.get_attribute("class")
        assert canvas.get_attribute("data-target") == "highlighted"
        page.mouse.move(tx,ty)
        page.wait_for_function("() => document.querySelector('#arena').dataset.target === 'locked'")
        screenshot(page,"02-attack-aim.png")
        cmd = order(lambda: page.mouse.click(tx,ty))
        assert "attack-aim" not in (canvas.get_attribute("class") or "")
        assert cmd["cmd"] == "attack"
        assert (cmd["x"],cmd["y"]) == pytest.approx(point,abs=3)
        page.locator('[data-ability="P"].cooling').wait_for(timeout=10000)
        assert page.locator("#stat-range").inner_text() == "175"
        assert any(msg["type"] == "frame" and msg["frame"]["players"][1]["hp"] < initial["hp_max"]
                   for msg in frames)

        far = own["pos"]
        fx,fy = project(*far)
        page.mouse.move(fx,fy)
        page.keyboard.press("a")
        assert canvas.get_attribute("data-target") == "highlighted"
        cmd = order(lambda: page.mouse.click(fx,fy))
        assert cmd["cmd"] == "attack_move"
        assert (cmd["x"],cmd["y"]) == pytest.approx(far,abs=3)

        page.locator("#quickAttack").check()
        page.mouse.move(tx,ty)
        assert order(lambda: page.keyboard.press("a"))["cmd"] == "attack"
        assert "attack-aim" not in (canvas.get_attribute("class") or "")
        page.mouse.move(fx,fy)
        assert order(lambda: page.keyboard.press("a"))["cmd"] == "attack_move"
        page.reload()
        page.locator("#startupNotice").wait_for(state="hidden")
        assert page.locator("#quickAttack").is_checked()
        assert not errors and not external, (errors,external)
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
        for key in ("events","timings","zones"):
            f.pop(key)
        f.pop("champion")
        for unit in f["players"]:
            for key in ("aa_windup_total","aa_swing","aa_empowered","select_radius","radius","aa_edge_range","champion",
                        "hp_max","timings","resource","resource_type","resource_max","shield_all","shield_phys","shield_magic",
                        "form","alt_cds","stacks","buff_active","buff_left","q2_ready","untargetable","wall_hang","cage",
                        "charm","stun","knockback","w_charges","r_charges","e_recast","attack_range_base","armor_shred"):
                unit.pop(key,None)
        for chain in f["tethers"]:
            chain.pop("progress")
        for missile in f["missiles"]:
            for key in ("kind","slot","radius","returning","accelerated","from","to","left"):
                missile.pop(key,None)
    no_events = deepcopy(record)
    for f in no_events["frames"]:
        f["events"] = []
    no_swings = deepcopy(no_events)
    for frame in no_swings["frames"]:
        for unit in frame["players"]:
            unit.pop("aa_swing",None)
    names = ["events.json","no-events.json","legacy.json","no-swings.json"]
    paths = [Path(RUNS)/"smoke"/"replays"/name for name in names]
    for path,data in zip(paths,(record,no_events,legacy,no_swings)):
        write_json(path,data)
    yield [f"smoke/replays/{name}" for name in names],times
    for path in paths:
        path.unlink()


def test_chromium_webgl_effect_pixels_and_legacy_replay(combat_replays):
    playwright = pytest.importorskip("playwright.sync_api")
    files, times = combat_replays
    requested = ["aa_hit","passive_hit","q_impact","w_hit","w_pull","e_cast","r_cast","flash_cast","heal"]
    assert set(requested) <= times.keys()
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(args=CHROMIUM_ARGS)
        page = browser.new_page(viewport={"width":1440,"height":900})
        errors, external = observe_browser(page)
        page.goto(URL)
        page.locator("#replayTab").click()

        def load(path):
            page.locator("#replays").select_option(path)
            with page.expect_response(lambda r: "/api/replay?" in r.url) as response:
                page.locator("#load").click()
            assert response.value.ok
            page.wait_for_function("() => Number(document.getElementById('scrub').max)>120")
            page.wait_for_timeout(60)

        def pixels(frame):
            page.locator("#scrub").evaluate(
                "(el,t)=>{el.value=t; el.dispatchEvent(new Event('input'));}",frame)
            return webgl_pixels(page.locator("#arena"))

        load(files[0])
        active = {kind:pixels(times[kind]) for kind in requested}
        pixels(times["q_impact"])
        screenshot(page,"03-airborne.png")
        load(files[1])
        for kind in requested:
            assert active[kind] != pixels(times[kind]), kind
        swings = {kind:pixels(times[kind]) for kind in ("aa_hit","passive_hit")}
        load(files[3])
        for kind,value in swings.items():
            assert pixels(times[kind]) != value, kind
        load(files[2])
        assert pixels(times["q_impact"]-4) != pixels(times["q_impact"])
        page.locator("#play").click()
        page.wait_for_function("() => Number(document.querySelector('#scrub').value)>30")
        page.locator("#play").click()
        assert not errors and not external, (errors,external)
        browser.close()


def capture_combat(heroes,positions,phases):
    game = Duel(tuple(load_champion(cid) for cid in heroes), seed=127)
    units = game.snapshot()["players"]
    game.scenario(positions,tuple(unit["hp_max"] for unit in units))
    frames = [game.snapshot()]
    for player, enemy, ticks in phases:
        game.advance((player,enemy),points=(True,True),ticks=1)
        frames.append(game.snapshot())
        for _ in range(ticks-1):
            game.continue_tick()
            frames.append(game.snapshot())
    return dict(version=1,hz=30,champions=heroes,participants=["蓝方","红方"],frames=frames)


@pytest.fixture
def multichampion_replays():
    noop = (Cmd.NOOP,0,0)
    projectiles = capture_combat(("ahri","jayce"),((-450,0),(450,0)),[
        (noop,(Cmd.E,200,0),2),
        ((Cmd.Q,450,0),(Cmd.Q,-450,0),23),
        ((Cmd.E,450,0),noop,32),
    ])
    cage = capture_combat(("camille","darius"),((-690,0),(-260,0)),[
        ((Cmd.E,-1000,0),noop,14),
        ((Cmd.E,-260,0),noop,20),
        ((Cmd.R,-260,0),noop,30),
        ((Cmd.ATTACK,-260,0),(Cmd.Q,-610,0),23),
    ])
    storm = capture_combat(("renekton","aatrox"),((-140,0),(490,0)),[
        ((Cmd.R,0,0),noop,205),
        ((Cmd.FLASH,190,0),(Cmd.Q,190,0),23),
    ])

    fixtures = []
    for label,replay in (("gate",projectiles),("cage",cage),("storm",storm)):
        bare = deepcopy(replay)
        for f in bare["frames"]:
            f["zones"] = []
            f["missiles"] = [shot for shot in f["missiles"] if shot.get("kind")=="aatrox_w"]
        for suffix,record in (("",replay),("-bare",bare)):
            path = f"smoke/replays/{label}{suffix}.json"
            write_json(Path(RUNS)/path,record)
            fixtures.append(path)
    try:
        yield fixtures,projectiles,cage,storm
    finally:
        for path in fixtures:
            (Path(RUNS)/path).unlink(missing_ok=True)


def test_chromium_multichampion_effects_and_screenshots(multichampion_replays):
    playwright = pytest.importorskip("playwright.sync_api")
    paths,projectiles,cage,storm = multichampion_replays

    def zone(frame,kind):
        return any(z["kind"]==kind for z in frame["zones"])

    def find(replay,predicate):
        tick = next((frame["tick"] for frame in replay["frames"] if predicate(frame)), None)
        assert tick is not None, replay["champions"]
        return tick

    gate_tick = find(projectiles,lambda f: f["tick"]>=18 and zone(f,"jayce_gate")
                     and any(m["kind"]=="jayce_q" and m["accelerated"] for m in f["missiles"])
                     and any(m["kind"]=="ahri_q" for m in f["missiles"]))
    hook_tick = find(cage,lambda f: f["tick"]>=3 and zone(f,"camille_hook"))
    cage_tick = find(cage,lambda f: f["tick"]>=71 and zone(f,"camille_cage") and zone(f,"darius_q")
                     and f["players"][0]["shield_phys"]>0)
    rage_tick = find(storm,lambda f: f["tick"]>=210 and zone(f,"renekton_storm")
                     and f["players"][0]["resource"]>=50)
    cases = [
        (paths[:2],[(gate_tick,"scale-03-ahri-vs-jayce.png")]),
        (paths[2:4],[(hook_tick,"cross-02-ring-hook.png"),(cage_tick,"cross-03-cage-and-cleave.png")]),
        (paths[4:6],[(rage_tick,"cross-04-overload-and-sword.png")]),
    ]

    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(args=CHROMIUM_ARGS)
        page = browser.new_page(viewport={"width":1440,"height":980})
        errors, external = observe_browser(page)
        page.goto(URL)
        page.locator("#replayTab").click()
        page.locator("#arena").hover()
        page.mouse.wheel(0,-250)
        page.wait_for_timeout(700)

        def load(path):
            page.locator("#replays").select_option(path)
            with page.expect_response(lambda r: "/api/replay?" in r.url) as response:
                page.locator("#load").click()
            assert response.value.ok
            page.wait_for_function("() => +document.getElementById('scrub').max>0 && +document.getElementById('scrub').value===0")

        def pixels(tick):
            page.locator("#scrub").evaluate("(el,t)=>{el.value=t; el.dispatchEvent(new Event('input'));}",tick)
            return webgl_pixels(page.locator("#arena"))

        for (path,bare),sample in cases:
            load(path)
            visible = {}
            for tick,name in sample:
                visible[tick] = pixels(tick)
                screenshot(page,name)
            if path.endswith("cage.json"):
                assert page.locator('.fighter[data-seat="0"] .shield-physical').is_visible()
            if path.endswith("storm.json"):
                assert int(page.get_by_role("meter",name="怒气").get_attribute("aria-valuenow"))>=50
                assert page.locator(".resource[data-kind=fury]").evaluate("el => el.classList.contains('charged')")
            load(bare)
            for tick,name in sample:
                assert visible[tick]!=pixels(tick), name
        assert not errors and not external, (errors,external)
        browser.close()


def test_chromium_cast_meshes_match_arena_geometry():
    playwright = pytest.importorskip("playwright.sync_api")
    noop = (Cmd.NOOP,0,0)
    hit = capture_combat(("darius","aatrox"),((-240,0),(160,0)),[((Cmd.Q,160,0),noop,25)])
    miss = capture_combat(("darius","aatrox"),((-240,0),(270,0)),[((Cmd.Q,270,0),noop,25)])
    sweep = capture_combat(("camille","aatrox"),((-310,0),(170,0)),[((Cmd.W,170,0),noop,38)])
    cage = capture_combat(("camille","aatrox"),((-210,0),(170,0)),[((Cmd.R,170,0),noop,23)])
    fury = capture_combat(("renekton","aatrox"),((-150,0),(170,0)),[
        ((Cmd.R,0,0),noop,10), ((Cmd.Q,170,0),noop,14),
    ])
    regular = capture_combat(("renekton","aatrox"),((-150,0),(165,0)),[((Cmd.Q,165,0),noop,14)])
    blast = capture_combat(("jayce","aatrox"),((-450,0),(450,0)),[
        ((Cmd.E,-110,0),noop,2), ((Cmd.Q,450,0),noop,45),
    ])
    field = capture_combat(("jayce","aatrox"),((-150,0),(110,0)),[
        ((Cmd.R,0,0),noop,2), ((Cmd.W,0,0),noop,10),
    ])

    def select(replay,source,kind):
        for frame in replay["frames"]:
            item = next((item for item in frame[source] if item.get("kind")==kind),None)
            if item is not None:
                return frame,item
        pytest.fail(f"No native {kind} in {source}")

    def mesh_case(replay,source,kind,outer,inner=None):
        frame,item = select(replay,source,kind)
        center = item["pos"] if source=="zones" or kind=="jayce_q" else item["from"]
        return dict(frames=replay["frames"],source=source,kind=kind,t=frame["t"],center=center,
                    outer=item["amount"] if outer is None else outer,inner=inner)

    impact_frame,event = select(hit,"events","darius_q")
    assert event["hit"] and event["sweet"] and event["pos"] != event["from"]
    assert not select(miss,"events","darius_q")[1]["hit"]
    assert select(blast,"events","jayce_q")[1]["sweet"]
    checks = [mesh_case(hit,"zones","darius_q",460), mesh_case(hit,"events","darius_q",460,240),
              mesh_case(miss,"events","darius_q",460,240), mesh_case(sweep,"events","camille_w",650),
              mesh_case(regular,"events","renekton_q",400), mesh_case(fury,"events","renekton_q",480),
              mesh_case(blast,"events","jayce_q",None), mesh_case(cage,"zones","camille_cage",425),
              mesh_case(field,"zones","jayce_field",350), mesh_case(fury,"zones","renekton_storm",375)]
    path = "smoke/replays/scale-darius.json"
    replay_file = Path(RUNS)/path
    write_json(replay_file,hit)
    try:
        with playwright.sync_playwright() as p:
            browser = p.chromium.launch(args=CHROMIUM_ARGS)
            page = browser.new_page(viewport={"width":1600,"height":900})
            errors, external = observe_browser(page)
            page.goto(URL)
            spans = page.evaluate("""async checks => {
              const {Group,Vector3} = await import('three');
              const {sampleFrames} = await import('/static/animation.js');
              const {drawChampionEffects,WorldEffects} = await import('/static/world-effects.js');
              const ground = new WorldEffects(new Group()), air = new WorldEffects(new Group());
              const eye = new Vector3(0,1865,1258);
              return checks.map(({frames,source,kind,t,center})=>{
                const frame = sampleFrames(frames,t);
                const zones = source==='zones' ? frame.zones.filter(z=>z.kind===kind) : [];
                const effects = source==='events' ? frame.effects.filter(e=>e.kind===kind) : [];
                ground.begin(eye); air.begin(eye);
                const players = frame.players.map(unit=>({...unit,hp:0}));
                drawChampionEffects(ground,air,{...frame,zones,effects,players,missiles:[]});
                const radii = [];
                for (const fx of [ground,air]) {
                  for (let i=0;i<fx.count;i++) {
                    radii.push(Math.hypot(fx.pos.getX(i)-center[0],fx.pos.getZ(i)-center[1]));
                  }
                }
                return {min:Math.min(...radii),max:Math.max(...radii),count:radii.length};
              });
            }""", checks)
            for check, measured in zip(checks,spans):
                assert measured["count"]>0, (check["kind"],check["source"])
                assert measured["max"] == pytest.approx(check["outer"],abs=.02), check["kind"]
                if check["inner"] is not None:
                    assert measured["min"] == pytest.approx(check["inner"],abs=.02), check["kind"]

            page.locator("#replayTab").click()
            page.locator("#replays").select_option(path)
            with page.expect_response(lambda r: "/api/replay?" in r.url) as response:
                page.locator("#load").click()
            assert response.value.ok
            page.wait_for_function("() => +document.getElementById('scrub').max>0")
            page.locator("#scrub").evaluate("(el,t)=>{el.value=t; el.dispatchEvent(new Event('input'));}",impact_frame["tick"])
            screenshot(page,"scale-02-darius-q-impact.png")
            assert not errors and not external, (errors,external)
            browser.close()
    finally:
        replay_file.unlink()


def test_chromium_roster_objects_and_new_projectile_meshes():
    playwright = pytest.importorskip("playwright.sync_api")
    noop = (Cmd.NOOP,0,0)
    positions = ((-440,0),(440,0))
    smoke = capture_combat(("hwei","akali"),positions,[(noop,(Cmd.W,440,0),12)])
    shadow = capture_combat(("zed","aatrox"),positions,[
        ((Cmd.W,-30,0),noop,20), ((Cmd.Q,440,0),noop,18),
    ])
    sphere = capture_combat(("syndra","aatrox"),positions,[((Cmd.Q,30,0),noop,24)])
    blades = capture_combat(("irelia","aatrox"),positions,[
        ((Cmd.E,-220,-110),noop,6), ((Cmd.E,130,110),noop,22),
    ])
    field = capture_combat(("ekko","aatrox"),positions,[((Cmd.W,0,0),noop,24)])
    ring = capture_combat(("talon","aatrox"),positions,[((Cmd.R,440,0),noop,24)])
    fire = capture_combat(("hwei","aatrox"),positions,[
        ((Cmd.Q,440,0),noop,2), ((Cmd.Q,440,0),noop,24),
    ])
    lava = capture_combat(("hwei","aatrox"),positions,[
        ((Cmd.Q,440,0),noop,2), ((Cmd.E,440,0),noop,24),
    ])

    def find(replay,source,kind,accept=lambda item: True):
        for frame in replay["frames"]:
            item = next((obj for obj in frame[source] if obj["kind"]==kind and accept(obj)),None)
            if item is not None:
                return frame,item
        pytest.fail(f"No native {kind} in {source}")

    cases = []
    for replay,kind in ((smoke,"akali_smoke"),(shadow,"zed_shadow_w"),(sphere,"syndra_sphere"),
                        (blades,"irelia_blade"),(field,"ekko_w"),(ring,"talon_blades"),(lava,"hwei_qe")):
        accept = (lambda item: item["stage"]==2) if kind=="irelia_blade" else (lambda item: True)
        frame,item = find(replay,"objects",kind,accept)
        cases.append(dict(frame=frame,source="objects",item=item))
    for replay,kind in ((shadow,"zed_q"),(fire,"hwei_qq")):
        frame,item = find(replay,"missiles",kind)
        cases.append(dict(frame=frame,source="missiles",item=item))
    _,projectile = find(fire,"missiles","hwei_qq")
    cases.append(dict(frame=fire["frames"][0],source="missiles",item={**projectile,"kind":"future_missile"}))

    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(args=CHROMIUM_ARGS)
        page = browser.new_page()
        errors, external = observe_browser(page)
        page.goto(URL)
        captures = page.evaluate("""async cases => {
          const {Group,Vector3} = await import('three');
          const {sampleFrames} = await import('/static/animation.js');
          const {targetsEnemy} = await import('/static/controls.js');
          const {drawChampionEffects,WorldEffects} = await import('/static/world-effects.js');
          const ground = new WorldEffects(new Group()), air = new WorldEffects(new Group());
          const eye = new Vector3(0,1865,1258);
          return cases.map(({frame,source,item})=>{
            const raw = {...frame,objects:[],missiles:[],zones:[],events:[],[source]:[item]};
            const sampled = sampleFrames([raw],raw.t);
            const players = sampled.players.map(unit=>({...unit,hp:0}));
            ground.begin(eye); air.begin(eye);
            drawChampionEffects(ground,air,{...sampled,players});
            const radii = Array.from({length:ground.count},(_,i)=>Math.hypot(
              ground.pos.getX(i)-item.pos[0],ground.pos.getZ(i)-item.pos[1]));
            const ends = Array.from({length:air.count},(_,i)=>Math.hypot(
              air.pos.getX(i)-item.to[0],air.pos.getZ(i)-item.to[1]));
            const opponent = sampled.players[1];
            return {ground:ground.count,air:air.count,outer:Math.max(...radii),
                    end:Math.min(...ends),targetable:targetsEnemy(opponent.pos,opponent,true)};
          });
        }""", cases)
        for case,capture in zip(cases,captures):
            item = case["item"]
            kind = item["kind"]
            if case["source"]=="missiles":
                assert capture["air"]>0 and capture["ground"]==0, kind
            else:
                assert capture["ground"]>0, kind
            if kind in {"akali_smoke","ekko_w","talon_blades","syndra_sphere"}:
                assert capture["outer"] == pytest.approx(item["radius"],abs=.02), kind
            if kind=="akali_smoke":
                assert case["frame"]["players"][1]["visible"] is False and not capture["targetable"]
            if kind=="irelia_blade":
                assert math.dist(item["pos"],item["to"])>200 and capture["end"]<15
        assert not errors and not external, (errors,external)
        browser.close()


@pytest.mark.skipif(not ASSETS, reason="requires an isolated --assets directory")
def test_chromium_assets_for_each_registered_champion(tmp_path):
    from scripts.fetch_lol_assets import main
    from test_assets import synthetic_bundle

    playwright = pytest.importorskip("playwright.sync_api")
    source = synthetic_bundle(tmp_path/"raw")
    stage = tmp_path/"converted"
    main(["--source",str(source),"--champion","test","--out",str(stage),"--python-only"])
    model = (stage/"test"/"model.glb").read_bytes()
    icon = (stage/"test"/"portrait.png").read_bytes()
    root = Path(ASSETS)/"champions"
    root.mkdir(parents=True,exist_ok=True)
    with ExitStack() as cleanup, playwright.sync_playwright() as p:
        for champion in CHAMPIONS:
            folder = root/champion
            folder.mkdir()
            cleanup.callback(shutil.rmtree, folder)
            (folder/"model.glb").write_bytes(model)
            (folder/"portrait.png").write_bytes(icon)
            (folder/"q.png").write_bytes(icon)
        jayce = root/"jayce"
        (jayce/"hammer_q.png").write_bytes(icon)
        (jayce/"return-icon.png").write_bytes(icon)
        (jayce/"manifest.json").write_text(json.dumps({"animations":{"idle":"original_idle"},
                                                     "icons":{"hammer_q":"return-icon.png","q":"absent.png"}}))

        browser = p.chromium.launch(args=CHROMIUM_ARGS)
        page = browser.new_page()
        errors, external = observe_browser(page)
        metadata_paths = set()
        page.on("request",lambda request: metadata_paths.add(urlsplit(request.url).path))
        page.goto(URL)
        results = page.evaluate("""async ids => {
          const {championAssets,championModel} = await import('/static/champions/registry.js');
          return await Promise.all(ids.map(async id => {
            const meta = await championAssets(id);
            const imported = await championModel(id);
            const images = await Promise.all(Object.values(meta.icons ?? {}).map(async url => {
              const image = new Image();
              image.src = url;
              await image.decode();
              return image.naturalWidth;
            }));
            return {meta,clips:imported?.data?.animations.map(clip=>clip.name),images};
          }));
        }""", list(CHAMPIONS))
        for champion, result in zip(CHAMPIONS,results):
            base = f"/assets/champions/{champion}"
            assert f"/api/champion-assets/{champion}" in metadata_paths
            meta = result["meta"]
            assert meta["available"] and meta["model"] == f"{base}/model.glb"
            assert meta["icons"]["portrait"] == f"{base}/portrait.png"
            assert meta["icons"]["q"] == f"{base}/q.png"
            assert result["clips"] == ["original_idle"] and all(result["images"])
        jayce_result = results[CHAMPIONS.index("jayce")]
        assert jayce_result["meta"]["icons"]["hammer_q"] == "/assets/champions/jayce/return-icon.png"
        installed = page.evaluate("""async () => {
          const {Group} = await import('three');
          const {Fighter} = await import('/static/fighter.js');
          const {championFor} = await import('/static/champions/registry.js');
          return await new Promise(resolve => {
            const timeout = setTimeout(() => resolve(null), 3000);
            const fighter = new Fighter(0, new Group(), () => {
              clearTimeout(timeout);
              resolve({idle:fighter.clips.actions.get('idle')?.getClip().name,
                       height:fighter.headPosition()[2]});
            });
            fighter.setChampion(championFor({champion:'jayce'}));
          });
        }""")
        assert installed["idle"] == "original_idle"
        assert installed["height"] == pytest.approx(158,abs=.01)
        assert page.request.get(f"{URL}/api/champion-assets/missing-assets").json()["available"] is False
        assert not errors and not external, (errors,external)
        browser.close()


@pytest.mark.skipif(not ASSETS, reason="requires an isolated --assets directory")
def test_chromium_offline_asset_bundle(tmp_path):
    from tempfile import TemporaryDirectory

    from scripts.fetch_lol_assets import main
    from test_assets import synthetic_bundle

    playwright = pytest.importorskip("playwright.sync_api")
    champion = "asset_fixture"
    root = Path(ASSETS)/"champions"
    root.mkdir(parents=True,exist_ok=True)
    source = synthetic_bundle(tmp_path/"raw")
    stage = tmp_path/"converted"
    main(["--source",str(source),"--champion",champion,"--out",str(stage),"--python-only"])
    game = Duel(load_spec())
    game.scenario(((-180,0),(250,0)), (1100.3,1100.3))
    frame = game.snapshot()
    direct = dict(version=1,hz=30,frames=[frame],participants=["甲","乙"])
    imported = deepcopy(direct)
    imported["frames"][0]["players"][0]["champion"] = champion
    replay_dir = Path(RUNS)/"assets"/"replays"
    replay_dir.mkdir(parents=True,exist_ok=True)
    paths = [replay_dir/"original.json",replay_dir/"imported.json"]
    try:
        with TemporaryDirectory(prefix="pack-",dir=ASSETS) as folder:
            # The authorized synthetic bundle is fetched over HTTP and installed into the asset directory.
            location = Path(folder)
            (location/"model.glb").write_bytes((stage/champion/"model.glb").read_bytes())
            (location/"portrait.png").write_bytes((stage/champion/"portrait.png").read_bytes())
            (location/"source.json").write_text(json.dumps(dict(model="model.glb",icons={"portrait":"portrait.png"})))
            main(["--source",f"{URL}/assets/{location.name}/source.json","--champion",champion,"--out",str(root)])
        for path,record in zip(paths,(direct,imported)):
            write_json(path,record)
        with playwright.sync_playwright() as p:
            browser = p.chromium.launch(args=CHROMIUM_ARGS)
            page = browser.new_page(viewport={"width":1360,"height":900})
            errors, external = observe_browser(page)
            page.goto(URL)
            manifest = page.request.get(f"{URL}/api/champion-assets/{champion}").json()
            assert manifest["available"] and manifest["animations"] == {"idle":"original_idle"}
            assert page.request.get(URL+manifest["icons"]["portrait"]).ok
            page.locator("#replayTab").click()

            def load(name):
                page.locator("#replays").select_option(f"assets/replays/{name}.json")
                with page.expect_response(lambda r: "/api/replay?" in r.url):
                    page.locator("#load").click()
                page.wait_for_function("() => document.querySelectorAll('#fighters .fighter').length===2")

            load("original")
            canvas = page.locator("#arena")
            baseline = webgl_pixels(canvas)
            with page.expect_response(lambda r: r.url.endswith(manifest["model"])) as response:
                load("imported")
            assert response.value.ok
            names = page.evaluate(f"""async () => {{
              const {{championModel}} = await import("/static/champions/registry.js");
              const asset = await championModel({json.dumps(champion)});
              return asset?.data?.animations.map(clip=>clip.name);
            }}""")
            assert names == ["original_idle"]
            assert webgl_pixels(canvas) != baseline
            assert not errors and not external, (errors,external)
            browser.close()
    finally:
        for name in ["model.glb","manifest.json","portrait.png"]:
            (root/champion/name).unlink(missing_ok=True)
        if (root/champion).exists():
            (root/champion).rmdir()
        for path in paths:
            path.unlink(missing_ok=True)
