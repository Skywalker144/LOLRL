import {jumpHeight} from "./animation.js";

export const TEAM = ["#8fcfff","#ff9d80"];
const SILVER = ["#3c4657","#78869a","#30384a"];
const ARMOR = ["#222839","#4a526a","#34384c"];
const BOOTS = ["#252938","#39465b","#171c2a"];

function fighterMesh(p,time,airborne) {
  const faces = [];
  const face = p.face;
  const size = p.body/(p.radius ?? 65);
  const lift = jumpHeight(p,time,airborne);
  const world = ([front,side,z])=>[
    p.pos[0]+(face[0]*front-face[1]*side)*size,
    p.pos[1]+(face[1]*front+face[0]*side)*size,
    lift+z*size,
  ];
  const polygon = (vertices,fill,stroke="#111724",alpha=1)=>faces.push({points:vertices.map(world),fill,stroke,alpha});
  function armor(bottom,top,z0,z1,colors) {
    for(let i=0;i<bottom.length;i++) {
      const j = (i+1)%bottom.length;
      polygon([[...bottom[i],z0],[...bottom[j],z0],[...top[j],z1],[...top[i],z1]],colors[i%colors.length]);
    }
    polygon(top.map(v=>[...v,z1]),colors[1]);
  }
  const stride = Math.hypot(...p.velocity)>30 && !p.dash && lift<1 ? 13*Math.sin(time*24) : 0;
  for(const side of [-1,1]) {
    const y=side*21, x=side*stride;
    armor([[x-14,y-11],[x+20,y-11],[x+25,y+9],[x-12,y+10]],
          [[x-12,y-8],[x+12,y-9],[x+16,y+8],[x-13,y+9]],8,35,BOOTS);
    armor([[-12,y-8],[16,y-9],[16,y+8],[-12,y+9]],
          [[-13,side*12-10],[15,side*12-10],[17,side*12+10],[-13,side*12+10]],31,58,ARMOR);
  }
  armor([[-19,-22],[19,-21],[25,0],[19,21],[-19,22],[-27,0]],
        [[-31,-30],[12,-29],[29,0],[12,29],[-31,30],[-36,0]],55,93,ARMOR);
  const team = p.tint;
  for(const s of [-1,1]) {
    polygon([[-34,s*25,90],[-24,s*46,88],[8,s*50,77],[19,s*31,93],[-9,s*40,105]],SILVER[1]);
    polygon([[-22,s*49,88],[11,s*49,87],[18,s*40,99],[-11,s*43,103]],"#2e3a52");
    polygon([[4,s*49,88],[15,s*40,97],[10,s*37,96],[-3,s*46,89]],team,team,.9);
  }
  armor([[-12,-12],[14,-12],[23,0],[14,12],[-12,12],[-17,0]],
        [[-11,-10],[12,-12],[21,0],[12,12],[-11,10],[-15,0]],96,120,SILVER);
  polygon([[14,-13,108],[22,0,109],[14,13,108],[18,0,104]],team,team);
  if(p.r_left>0) {
    for(const s of [-1,1]) {
      const flare = 8*Math.sin(time*5.2);
      // Three floating facets form an original articulated mantle.
      polygon([[-22,s*26,88],[-61,s*62,113],[-91,s*108,119+flare],[-68,s*53,154+flare]],
              "#9e4168","#e17f9d",.57);
      polygon([[-66,s*65,115],[-114,s*126,144+flare],[-149,s*132,87],[-105,s*93,101]],
              "#572d55","#d4789b",.64);
      polygon([[-42,s*43,94],[-93,s*78,106],[-119,s*84,62],[-77,s*54,80]],
              "#793756","#e476a6",.57);
    }
  }
  const windup = Math.min(1,p.aa_windup/(p.aa_windup_total || .276));
  const swing = p.aa_swing ? Math.max(0,Math.min(1,(time-p.aa_swing.start)/(p.aa_swing.end-p.aa_swing.start))) : null;
  const charge = p.cast===3 && p.cast_time ? 1-p.cast_left/p.cast_time : 0;
  const yaw = p.cast===3 ? -1.35+charge*.38
    : p.aa_windup>0 ? -.7-1.55*(1-windup)
    : swing == null ? -.48 : p.aa_swing.empowered ? -.12+.3*swing : -1.25+2.8*Math.min(1,swing*2.5);
  const rise = p.cast===3 ? .86+1.12*Math.sin(charge*Math.PI)
    : p.aa_windup>0 ? .40+.55*(1-windup) : swing == null ? .28 : .35-.5*Math.sin(swing*Math.PI);
  const hilt = [p.cast===3 ? 9 : 20,32,p.cast===3 ? 112 : 66];
  const blade = (length,width=0) => [
    hilt[0]+length*Math.cos(yaw)*Math.cos(rise)-width*Math.sin(yaw),
    hilt[1]+length*Math.sin(yaw)*Math.cos(rise)+width*Math.cos(yaw),
    hilt[2]+length*Math.sin(rise),
  ];
  polygon([[2,27,84],[15,38,77],blade(-2,6),blade(0,-6)],ARMOR[1]);
  polygon([blade(-12,-5),blade(12,-16),blade(22,-13),blade(17,15),blade(9,16),blade(-12,5)],
          "#d0a86e","#5e4538");
  polygon([blade(17,-10),blade(102,-15),blade(134,0),blade(103,14),blade(17,10)],
          "#a2b2c7","#2a3346");
  polygon([blade(18,0),blade(134,0),blade(103,14),blade(17,10)],"#56627a");
  polygon([blade(22,-1),blade(101,-4),blade(117,0),blade(91,4),blade(26,3)],
          p.aa_empowered ?? (p.passive_cd<=.01) ? "#ff9a73" : "#3cd1c4",
          "#404152",.94);
  if(p.aa_empowered ?? (p.passive_cd<=.01)) {
    for(let i=0;i<5;i++) {
      const offset=26+i*18, flicker=7*Math.sin(time*23+i*2.4);
      polygon([blade(offset,-9),blade(offset+3,-17-flicker),blade(offset+22,-5)],
              i%2 ? "#fe9852" : "#ba3b59","#c76851",.56+i*.055);
    }
  }
  return {faces,lift};
}

export function drawFighters(ctx,cam,frame,paint) {
  const models = frame.players.map((unit,i)=>{
    const flash = frame.effects.some(e=>e.seat===1-i && e.age<.09 &&
      (["aa_hit","passive_hit","w_hit","w_pull"].includes(e.type) || e.type==="q_impact"&&e.hit));
    return {...fighterMesh({...unit,tint:TEAM[i]},frame.t,frame.timings?.cc),unit,flash,team:TEAM[i]};
  });
  const worldFaces = [];
  for(const {faces,unit,flash} of models) {
    for(const face of faces) {
      const points = cam.polygon(face.points);
      if(points.length<3) continue;
      const depth = points.reduce((sum,p)=>sum+p[2],0)/points.length;
      worldFaces.push({...face,points,depth,flash,dead:unit.hp<=0});
    }
  }
  worldFaces.sort((a,b)=>b.depth-a.depth);
  for(const f of worldFaces) paint(f.points,f.flash?"#e4eaf7":f.fill,f.stroke,f.alpha*(f.dead ? .38 : 1),.8);
  for(const {unit,lift,team} of models) healthBar(ctx,cam,unit,lift,team,frame);
}

function healthBar(ctx,cam,p,lift,color,frame) {
  const screen = cam.project([...p.pos,lift+122]);
  if(!screen) return;
  const [x,y0,depth] = screen;
  const localScale = cam.perspective ? cam.focal/depth : cam.scale;
  const width = Math.max(49,Math.min(106,126*localScale));
  const y = cam.perspective ? y0-9 : y0-localScale*(82+lift*.32);
  const left = x-width/2;
  const size = 7;
  ctx.fillStyle="#0b1119";ctx.fillRect(left-2,y-2,width+4,size+4);
  ctx.fillStyle="#323849";ctx.fillRect(left,y,width,size);
  ctx.fillStyle="#e0e8ed";ctx.fillRect(left,y,width*(p.white??p.hp)/frame.hp_max,size);
  ctx.fillStyle=color;ctx.fillRect(left,y,width*p.hp/frame.hp_max,size);
  ctx.fillStyle="#0d1017";
  for(let hp=100;hp<frame.hp_max;hp+=100) ctx.fillRect(left+hp*width/frame.hp_max,y,hp%1000===0?2:1,size);
  const duration = p.cc>0 ? (frame.timings?.cc??.25) : (frame.timings?.tether??1.5);
  const remaining = p.cc||p.slow;
  if(remaining>0 || p.pull) {
    ctx.fillStyle="#302837";ctx.fillRect(left,y+size+4,width,3);
    ctx.fillStyle=p.cc||p.pull?"#e2b87b":"#ab99dc";
    ctx.fillRect(left,y+size+4,width*(p.pull?1:Math.min(1,remaining/duration)),3);
  }
}
