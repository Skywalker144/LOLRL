const blend = (a,b,t) => a+(b-a)*t;
const vector = (a,b,t) => [blend(a[0],b[0],t),blend(a[1],b[1],t)];

function facing(a,b,t) {
  const delta = Math.atan2(a[0]*b[1]-a[1]*b[0],a[0]*b[0]+a[1]*b[1]);
  const angle = Math.atan2(a[1],a[0])+delta*t;
  return [Math.cos(angle),Math.sin(angle)];
}

function shape(from,to,t) {
  if (!from || !to) return from;
  if (from.poly && to.poly) {
    return {...from,poly:from.poly.map((p,i)=>vector(p,to.poly[i],t)),
            sweet:from.sweet.map((p,i)=>vector(p,to.sweet[i],t))};
  }
  return from.center && to.center ? {...from,center:vector(from.center,to.center,t)} : from;
}

function floorIndex(frames,time) {
  let lo = 0, hi = frames.length;
  while (lo+1 < hi) {
    const mid = (lo+hi)>>1;
    if (frames[mid].t <= time+1e-9) lo = mid;
    else hi = mid;
  }
  return lo;
}

export function sampleFrames(frames,time) {
  if (!frames.length) return null;
  const index = floorIndex(frames,time);
  const a = frames[index], b = frames[index+1] ?? a;
  const t = b.t > a.t ? Math.max(0,Math.min(1,(time-a.t)/(b.t-a.t))) : 0;
  const lag = Math.max(0,time-.36);
  const lagIndex = floorIndex(frames,lag);
  const past = frames[lagIndex], nextPast = frames[lagIndex+1] ?? past;
  const pastWeight = nextPast.t > past.t ? Math.min(1,(lag-past.t)/(nextPast.t-past.t)) : 0;
  const players = a.players.map((p,i)=>{
    const q = b.players[i];
    const flash = !p.flash_used && q.flash_used;
    const sameCast = p.cast && p.cast === q.cast;
    const ccContinues = p.cc > 0 && q.cc <= p.cc;
    const aaContinues = p.aa_windup > 0 && q.aa_windup <= p.aa_windup;
    const hp = blend(p.hp,q.hp,t);
    const white = Math.max(hp,blend(past.players[i].hp,nextPast.players[i].hp,pastWeight));
    return {...p,
      pos: flash ? p.pos : vector(p.pos,q.pos,t),
      face:facing(p.face,q.face,t),
      hp, white,
      cc:ccContinues ? blend(p.cc,q.cc,t) : p.cc,
      cast_left:sameCast ? blend(p.cast_left,q.cast_left,t) : p.cast_left,
      aa_windup:aaContinues ? blend(p.aa_windup,q.aa_windup,t) : p.aa_windup,
      q_zone: sameCast && p.q_stage===q.q_stage && !flash ? shape(p.q_zone,q.q_zone,t) : p.q_zone,
    };
  });
  const interpolateObjects = (key, fn) => (a[key] ?? []).map(item=>{
    const next = b[key]?.find(x=>x.seat===item.seat);
    return next ? fn(item,next) : item;
  });
  const missiles = interpolateObjects("missiles",(x,y)=>({...x,pos:vector(x.pos,y.pos,t)}));
  const tethers = interpolateObjects("tethers",(x,y)=>({...x,left:blend(x.left,y.left,t),
    progress:x.progress == null || y.progress == null ? undefined : blend(x.progress,y.progress,t)}));
  const effects = [];
  for (let k=index;k>=0 && time-frames[k].t<1.05;k--) {
    for (const event of frames[k].events ?? []) {
      effects.push({...event, age:Math.max(0,time-frames[k].t), tick:frames[k].tick});
    }
  }
  return {...a,t:time,players,missiles,tethers,effects};
}

export function jumpHeight(unit,time,airborne=.25) {
  const arc = (progress,height) => height*4*progress*(1-progress);
  if (unit.cc > 0) return arc(Math.max(0,1-unit.cc/airborne),75);
  if (unit.cast === 3 && unit.cast_time > 0) {
    return arc(1-unit.cast_left/unit.cast_time,unit.q_stage===3 ? 78 : 52);
  }
  return 0;
}

export function cameraShake(frame) {
  const event = frame.effects?.find(e=>e.type==="q_impact" && e.sweet && e.age<.18);
  if (!event) return [0,0];
  const fade = 4*(1-event.age/.18)**2;
  return [Math.sin(event.age*93)*fade,Math.sin(event.age*127)*fade*.5];
}
