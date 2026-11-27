import {Scene, drawChart} from "./scene.js";
import {MAX_VIEW, MIN_VIEW} from "./camera.js";
import {sampleFrames} from "./animation.js";

const $ = (id) => document.getElementById(id);
const scene = new Scene($("arena"));
const labels = ["空闲","移动","普攻","Q","W","E","R","闪现"];
const abilityTiles = [...document.querySelectorAll("[data-ability]")];
const battle = $("battle");
let mode = "live", camera = true, socket, pendingStart, state, replay, shown;
let liveFrames = [], frameIndex = 0, playing = false, playTime = 0, prevTime = 0;
let cursor, marker, axes, cameraTime = 0;
let attackAim = false, spaceHeld = false, viewHeight = MAX_VIEW, replayView = MAX_VIEW;
let perspective = false, liveReceived = 0, liveTime = 0, liveSpeed = 1;
try { perspective = localStorage.getItem("lolrl.camera") === "56"; } catch {}
const pct = (value) => typeof value === "number" ? `${Math.round(100*value)}%` : "–";
const setNotice = (text) => { $("notice").textContent = text; };
const active = () => mode === "live" && state && !state.done && socket?.readyState === WebSocket.OPEN;
const full = () => document.fullscreenElement === battle || battle.classList.contains("immersive");

function fullscreenChanged() {
  $("fullscreen").textContent = full() ? "退出全屏" : "全屏";
  cursor = null;
  spaceHeld = false;
  cameraStatus();
  setAttackAim(false);
  draw();
}

async function requestFull() {
  if (full()) return;
  try {
    await battle.requestFullscreen();
  } catch {
    battle.classList.add("immersive");
    fullscreenChanged();
  }
}

function setViewHeight(value) {
  viewHeight = Math.max(MIN_VIEW,Math.min(MAX_VIEW,Math.round(value)));
  $("viewScale").textContent = perspective
    ? `56° · 缩放 ${Math.round(MAX_VIEW/viewHeight*100)}%`
    : `视野高 ${viewHeight} 码`;
}

function setProjection(isPerspective) {
  perspective = isPerspective;
  try { localStorage.setItem("lolrl.camera",isPerspective ? "56" : "2d"); } catch {}
  for(const [id,on] of [["cam2d",!perspective],["cam56",perspective]]) {
    $(id).classList.toggle("active",on);
    $(id).setAttribute("aria-pressed",String(on));
  }
  setViewHeight(viewHeight);
  drawArena();
}

function cameraStatus() {
  $("cameraStatus").textContent = spaceHeld ? "视角跟随中" : "自由视角";
}

function setAttackAim(on) {
  if (attackAim === on) return;
  attackAim = on;
  $("arena").classList.toggle("attack-aim",on);
  const hint = $("attackHint");
  hint.classList.toggle("aiming",on);
  const key = document.createElement("kbd");
  key.textContent = "A";
  hint.replaceChildren(key,on ? " · 左键确认攻击移动" : " 后左键攻击移动");
  drawArena();
}

function options(select, entries, empty) {
  const existing = select.value;
  select.replaceChildren();
  if (!entries.length) select.add(new Option(empty, ""));
  for (const [value,name] of entries) select.add(new Option(name,value));
  if ([...select.options].some((o) => o.value === existing)) select.value = existing;
}

async function catalogue() {
  const response = await fetch("/api/catalog");
  if (!response.ok) throw Error("对局列表加载失败");
  const data = await response.json();
  const first = !$("opponent").options.length;
  options($("opponent"),data.opponents.map((o)=>[o.id,o.name]),"没有对手");
  if (first) $("opponent").value = "bot/AggressiveQE";
  options($("replays"),data.replays.map((id)=>[id,id]),"暂无回放");
  $("load").disabled = !data.replays.length;
}
function send(data) {
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(data));
}
function connect() {
  if (socket && socket.readyState <= WebSocket.OPEN) return;
  socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  socket.addEventListener("open", () => {
    $("connection").textContent = "已连接";
    $("light").classList.add("connected");
    if (pendingStart) { send(pendingStart); pendingStart = null; }
  });
  socket.addEventListener("close", () => {
    $("connection").textContent = "连接已断开";
    $("light").classList.remove("connected");
    $("start").disabled = false;
    $("save").disabled = true;
    setAttackAim(false);
  });
  socket.addEventListener("message", ({data}) => {
    const msg = JSON.parse(data);
    if (msg.type === "error") {
      setNotice(msg.message);
      $("start").disabled = false;
    } else if (msg.type === "start") {
      liveFrames = [msg.frame];
      liveTime = msg.frame.t;
      liveReceived = performance.now();
      $("delay").textContent = `${msg.delay_ms} ms 延迟`;
      $("start").disabled = false;
      $("start").textContent = "重新开局";
      $("save").disabled = false;
      $("fullscreen").disabled = false;
      marker = null;
      scene.centerOn(msg.frame.players[0].pos);
      setAttackAim(false);
      if (mode === "live") updateFrame(msg.frame);
      $("arena").focus({preventScroll:true});
    } else if (msg.type === "frame") {
      liveFrames.push(msg.frame);
      liveReceived = performance.now();
      if (mode === "live") updateFrame(msg.frame);
    } else if (msg.type === "saved") {
      setNotice(`回放已保存 · ${msg.id.split("/").at(-1)}`);
      catalogue().catch((e)=>setNotice(e.message));
    }
  });
}
function switchMode(next) {
  setAttackAim(false);
  spaceHeld = false;
  cursor = null;
  cameraStatus();
  mode = next;
  playing = false;
  $("play").textContent = "播放";
  const live = next === "live";
  for (const [id,show] of [["liveSetup",live],["liveCamera",live],["fullscreen",live],
                          ["replaySetup",!live],["timeline",!live],["replayCamera",!live]]) {
    $(id).hidden = !show;
  }
  $("heading").textContent = live ? "镜像对决" : "回放浏览";
  $("subtitle").textContent = live ? "右键走位，A 后左键攻击移动，Q W E R F 智能施法。" : "拖动时间轴查看逐帧状态与 AI 策略。";
  for (const [id,on] of [["liveTab",live],["replayTab",!live]]) {
    $(id).classList.toggle("active",on); $(id).setAttribute("aria-pressed",on);
  }
  setNotice("");
  if (live) updateFrame(liveFrames.at(-1));
  else { seek(frameIndex); catalogue().catch((e)=>setNotice(e.message)); }
  drawArena();
}

function setCamera(follow) {
  camera = follow;
  $("focus").classList.toggle("active",follow); $("focus").setAttribute("aria-pressed",follow);
  $("global").classList.toggle("active",!follow); $("global").setAttribute("aria-pressed",!follow);
  draw();
}
function drawArena(at = performance.now()) {
  const frames = mode === "live" ? liveFrames : replay?.frames ?? [];
  let time = playing ? playTime : state?.t ?? 0;
  if (mode === "live" && frames.length) {
    const last = frames.at(-1), previous = frames.at(-2);
    const step = previous ? last.t-previous.t : 1/30;
    const delayed = last.t-1.5*step+(at-liveReceived)/1000*liveSpeed;
    liveTime = Math.max(liveTime,Math.min(last.t,delayed));
    time = liveTime;
  }
  shown = sampleFrames(frames,time);
  scene.draw(shown,mode,{
    follow: mode === "live" ? spaceHeld : camera, viewHeight: mode === "live" ? viewHeight : replayView, perspective,
    ghost: $("ghost").checked, marker: mode === "live" ? marker : null, attackAim,
  });
}
function draw() {
  drawArena();
  renderChart();
}
function renderChart() {
  if (mode === "live" && full()) return;
  axes = drawChart($("chart"),mode === "live" ? liveFrames : replay?.frames || [],
                   mode === "live" ? liveFrames.length-1 : frameIndex,mode);
}
function element(tag, cls, text="") {
  const node = document.createElement(tag); node.className = cls; node.textContent = text; return node;
}
function qCooldown(p) {
  return p.q_cd || Math.max(p.cast === 3 ? p.cast_left : 0,p.q_recast);
}
function cooldownText(time) {
  if (!Number.isFinite(time)) return "用尽";
  if (time <= .01) return "就绪";
  return time >= 10 ? String(Math.ceil(time)) : (Math.ceil(time*10)/10).toFixed(1);
}
function updateHud(frame) {
  const p = frame?.players[0];
  const times = p && [qCooldown(p),p.w_cd,p.e_cd,p.r_cd,p.flash_used ? Infinity : p.flash_cd,p.passive_cd];
  const t = frame?.timings;
  const total = [p?.q_cd > 0 ? (t?.q ?? 10) : (t?.q_recast ?? 1), t?.w ?? 18, t?.e ?? 9,
                 t?.r ?? 120, t?.f ?? 300, t?.p ?? 18.47];
  abilityTiles.forEach((tile,i) => {
    const left = times?.[i];
    const ready = Boolean(p && left <= .01);
    const text = p ? cooldownText(left) : "–";
    tile.classList.toggle("ready",ready);
    tile.classList.toggle("cooling",Boolean(p && left > .01));
    tile.classList.toggle("used",Boolean(p && i === 4 && p.flash_used));
    tile.classList.toggle("active",Boolean(p && (p.cast === i+3 && i < 4 || i === 3 && p.r_left > 0)));
    tile.style.setProperty("--cooldown-angle",`${p ? Math.min(360,left/total[i]*360) : 0}deg`);
    tile.querySelector(".ability-state").textContent = text;
  });
  $("qStage").textContent = p?.q_stage > 1 ? String(p.q_stage) : "";
  abilityTiles[0].dataset.stage = p?.q_stage ?? 1;
  const ratio = p ? 100*p.hp/frame.hp_max : 0;
  $("hudFill").style.width = `${ratio}%`;
  $("hudHealth").setAttribute("aria-valuenow",String(Math.round(ratio)));
  $("hudHp").textContent = p ? `${Math.ceil(p.hp)} / ${Math.ceil(frame.hp_max)}` : "–";
}
function fighterPanel(p,i,max) {
  const f = element("div","fighter");
  f.dataset.seat = i;
  const name = element("div","fighter-name");
  name.append(element("span","",mode === "live" ? "对手" : `席位 ${i+1}`),element("span","",`${Math.ceil(p.hp)} / ${Math.ceil(max)}`));
  const hp = element("div","hp"), fill = element("span","");
  fill.style.width = pct(p.hp/max);
  hp.append(fill);
  const cds = element("div","spells");
  const spells = [["P",p.passive_cd],[`Q${p.q_stage}`,qCooldown(p)],
                   ["W",p.w_cd],["E",p.e_cd],["R",p.r_cd],["F",p.flash_used ? Infinity : p.flash_cd]];
  for (const [label, time] of spells) {
    const txt = cooldownText(time);
    cds.append(element("span",`spell ${time <= .01 ? "ready" : ""}`,`${label} ${txt}`));
  }
  const effects = [p.cc && "击飞",p.slow && "减速",p.pull && "拉回",p.r_left && `R ${p.r_left.toFixed(1)}s`].filter(Boolean);
  f.append(name,hp,cds,element("div","effect",effects.join(" · ")));
  return f;
}
function updateFrame(frame) {
  state = frame;
  if (mode === "live") updateHud(frame);
  if (frame?.done) setAttackAim(false);
  const names = mode === "replay" ? replay?.participants : ["玩家",$("opponent").selectedOptions[0]?.text || "AI"];
  $("seat0").textContent = names?.[0] || "席位 1";
  $("seat1").textContent = names?.[1] || "席位 2";
  if (frame) {
    const second = Math.max(0,Math.ceil(frame.limit-frame.t));
    $("clock").textContent = `${String(Math.floor(second/60)).padStart(2,"0")}:${String(second%60).padStart(2,"0")}`;
    $("radius").textContent = frame.radius;
    const visible = mode === "live" ? [1] : [0,1];
    $("fighters").replaceChildren(...visible.map((i)=>fighterPanel(frame.players[i],i,frame.hp_max)));
  } else {
    $("clock").textContent = "01:00";
    $("fighters").replaceChildren();
  }
  $("result").hidden = !frame?.done;
  if (frame?.done) {
    const winner = frame.score === .5 ? "平局" : `${names?.[frame.score === 1 ? 0 : 1]}获胜`;
    $("result").textContent = `${winner} · ${frame.kill ? "击杀结算" : "限时血量结算"}`;
  }
  const ai = frame?.policy?.[1] || frame?.policy?.[0];
  $("intentValue").textContent = ai ? labels[ai.action[0]] : "–";
  $("trendValue").textContent = frame?.policy ? frame.policy.map((p,i)=>`席位 ${i+1} ${pct(p?.win)}`).join(" · ") : "–";
  $("intentBars").replaceChildren();
  if (ai?.cmd) {
    ai.cmd.forEach((p,i) => {
      const row = element("div","prob");
      const meter = document.createElement("meter"); meter.min = 0; meter.max = 1; meter.value = p;
      row.append(element("span","",labels[i]),meter,element("span","",pct(p)));
      $("intentBars").append(row);
    });
  } else {
    $("intentBars").append(element("p","","对局开始后显示动作概率。"));
  }
  renderChart();
}
function issue(cmd, at) {
  if (!active()) return;
  const [x,y] = at ?? (cursor ? scene.point(...cursor) : state.players[0].pos);
  send({type:"input",cmd,x,y});
}
battle.addEventListener("pointermove",(e) => { cursor = [e.clientX,e.clientY]; });
battle.addEventListener("pointerleave",() => { cursor = null; });
function aimClick(e, attackMove) {
  $("arena").focus({preventScroll:true});
  cursor = [e.clientX,e.clientY];
  const point = scene.point(...cursor);
  const other = (shown ?? state).players[1];
  const hit = Math.hypot(point[0]-other.pos[0],point[1]-other.pos[1]) <= (other.select_radius ?? other.body);
  issue(hit ? "attack" : attackMove ? "attack_move" : "move",point);
  marker = {point, attack: attackMove || hit, until:performance.now()+480};
  setAttackAim(false);
  drawArena();
}
$("arena").addEventListener("contextmenu",(e) => {
  e.preventDefault();
  if (active()) aimClick(e,false);
});
$("arena").addEventListener("click",(e) => {
  if (e.button === 0 && active() && attackAim) aimClick(e,true);
});
$("arena").addEventListener("wheel",(e) => {
  if (mode === "replay" && !camera) return;
  e.preventDefault();
  if (mode === "live") setViewHeight(viewHeight*Math.exp(e.deltaY*.001));
  else replayView = Math.max(MIN_VIEW,Math.min(MAX_VIEW,Math.round(replayView*Math.exp(e.deltaY*.001))));
  draw();
},{passive:false});
document.addEventListener("keydown",(e) => {
  if (e.repeat) {
    if (e.code === "Space" && spaceHeld) e.preventDefault();
    return;
  }
  const focus = document.activeElement?.tagName;
  if (["INPUT","SELECT","TEXTAREA"].includes(focus)) return;
  if (e.code === "KeyV") {
    e.preventDefault();
    setProjection(!perspective);
    return;
  }
  if (focus === "BUTTON") return;
  if (mode === "live") {
    const key = e.key.toLowerCase();
    if (e.code === "Space" && active()) {
      e.preventDefault();
      spaceHeld = true;
      cameraStatus();
      drawArena();
    } else if (key === "a" && active()) {
      e.preventDefault();
      setAttackAim(true);
    } else if (e.key === "Escape") {
      setAttackAim(false);
      if (battle.classList.contains("immersive")) {
        battle.classList.remove("immersive");
        fullscreenChanged();
      }
    } else {
      const cmd = {q:"q",w:"w",e:"e",r:"r",f:"flash",s:"stop"}[key];
      if (cmd) { e.preventDefault(); setAttackAim(false); issue(cmd); }
    }
  } else if (replay) {
    if (e.code === "Space") { e.preventDefault(); togglePlay(); }
    if (e.key === "ArrowLeft") { e.preventDefault(); seek(frameIndex-1); }
    if (e.key === "ArrowRight") { e.preventDefault(); seek(frameIndex+1); }
  }
});
document.addEventListener("keyup",(e) => {
  if (e.code === "Space" && spaceHeld) {
    e.preventDefault();
    spaceHeld = false;
    cameraStatus();
  }
});
window.addEventListener("blur",() => {
  cursor = null;
  spaceHeld = false;
  cameraStatus();
  setAttackAim(false);
});
document.addEventListener("fullscreenchange",fullscreenChanged);

function seek(index, fromPlayback = false) {
  frameIndex = Math.max(0,Math.min(replay ? replay.frames.length-1 : 0,index));
  $("scrub").value = frameIndex;
  $("frameTime").textContent = `${(replay?.frames[frameIndex]?.t || 0).toFixed(2)} s`;
  updateFrame(replay?.frames[frameIndex]);
  if (!fromPlayback) {
    playTime = state?.t ?? 0;
    prevTime = performance.now();
    drawArena();
  }
}
function togglePlay() {
  if (!replay) return;
  playing = !playing;
  if (playing && frameIndex === replay.frames.length-1) seek(0);
  prevTime = performance.now(); playTime = replay.frames[frameIndex].t;
  $("play").textContent = playing ? "暂停" : "播放";
}
function animate(t) {
  const seconds = Math.min(.05,(t-cameraTime)/1000);
  cameraTime = t;
  if (active() && !spaceHeld && cursor && seconds)
    scene.pan(cursor,(full() ? battle : $("arena")).getBoundingClientRect(),seconds,state.radius,viewHeight);
  if (playing && replay && mode === "replay") {
    playTime += (t-prevTime)/1000 * Number($("replaySpeed").value);
    prevTime = t;
    const next = Math.min(replay.frames.length-1,Math.floor(playTime*replay.hz+1e-6));
    if (next !== frameIndex) seek(next,true);
    if (next === replay.frames.length-1) togglePlay();
  }
  if (marker && t >= marker.until) marker = null;
  if (mode === "live" ? state : replay && playing) drawArena(t);
  requestAnimationFrame(animate);
}
$("start").onclick = () => {
  if (!$("opponent").value) return;
  const message = {type:"start",opponent:$("opponent").value,temperature:Number($("temperature").value),
                   speed:Number($("speed").value)};
  $("start").disabled = true;
  $("fullscreen").disabled = false;
  liveSpeed = message.speed;
  requestFull();
  setNotice("");
  if (socket?.readyState === WebSocket.OPEN) send(message);
  else { pendingStart = message; connect(); }
};
$("save").onclick = () => send({type:"save"});
$("liveTab").onclick = () => switchMode("live");
$("replayTab").onclick = () => switchMode("replay");
$("focus").onclick = () => setCamera(true);
$("global").onclick = () => setCamera(false);
$("cam2d").onclick = () => { setProjection(false); $("arena").focus({preventScroll:true}); };
$("cam56").onclick = () => { setProjection(true); $("arena").focus({preventScroll:true}); };
$("fullscreen").onclick = () => {
  if (document.fullscreenElement === battle) document.exitFullscreen();
  else if (battle.classList.contains("immersive")) {
    battle.classList.remove("immersive");
    fullscreenChanged();
  } else {
    requestFull();
    $("arena").focus({preventScroll:true});
  }
};
$("ghost").onchange = () => { $("arena").focus({preventScroll:true}); draw(); };
$("refresh").onclick = () => catalogue().catch((e)=>setNotice(e.message));
$("load").onclick = async () => {
  if (!$("replays").value) return;
  setNotice("");
  try {
    const response = await fetch(`/api/replay?id=${encodeURIComponent($("replays").value)}`);
    if (!response.ok) throw Error("回放加载失败");
    const file = await response.json();
    if (file.version !== 1 || !file.frames?.length) throw Error("回放格式无效");
    replay = file;
    $("scrub").max = replay.frames.length-1;
    if (playing) togglePlay();
    seek(0);
  } catch (e) { setNotice(e.message); }
};
$("scrub").oninput = () => { seek(Number($("scrub").value)); playTime = state?.t || 0; };
$("play").onclick = togglePlay;
$("back").onclick = () => { if (playing) togglePlay(); seek(frameIndex-1); };
$("next").onclick = () => { if (playing) togglePlay(); seek(frameIndex+1); };
$("chart").onclick = (e) => {
  if (mode !== "replay" || !replay || !axes) return;
  const x = e.clientX - $("chart").getBoundingClientRect().left;
  const t = Math.max(0,Math.min(1,(x-axes.left)/axes.width))*axes.duration;
  seek(Math.round(t*replay.hz));
  playTime = state.t;
};
new ResizeObserver(draw).observe($("arena"));
setProjection(perspective);
draw();
catalogue().catch((e)=>setNotice(e.message));
connect();
requestAnimationFrame(animate);
