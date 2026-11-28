import {
  BufferAttribute, BufferGeometry, Color, DoubleSide, DynamicDrawUsage, Mesh,
  ShaderMaterial, Vector3,
} from "three";
import {world} from "./mesh.js";

const colorCache = new Map();
function tinted(hex,alpha=1) {
  if (!colorCache.has(hex)) colorCache.set(hex,new Color(hex));
  const {r,g,b} = colorCache.get(hex);
  return [r,g,b,alpha];
}

export class WorldEffects {
  constructor(scene,layer=10) {
    this.geometry = new BufferGeometry();
    this.mesh = new Mesh(this.geometry,new ShaderMaterial({
      transparent:true,depthWrite:false,side:DoubleSide,
      vertexShader:`
        attribute vec4 ink;
        attribute vec2 sweep;
        varying vec4 tint;
        varying vec2 charge;
        void main() {
          tint = ink;
          charge = sweep;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }`,
      fragmentShader:`
        varying vec4 tint;
        varying vec2 charge;
        void main() {
          float fill = 1.0;
          if (charge.y >= 0.0) {
            fill = (1.0 - smoothstep(charge.y - 0.04, charge.y + 0.02, charge.x));
            fill *= 0.48 + 0.52 * smoothstep(charge.y - 0.22, charge.y, charge.x);
          }
          gl_FragColor = vec4(tint.rgb, tint.a * fill);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`,
    }));
    this.mesh.renderOrder = layer;
    this.mesh.frustumCulled = false;
    scene.add(this.mesh);
    this.reserve(16384);
    this.eye = new Vector3();
  }
  reserve(capacity) {
    if (this.capacity) this.geometry.dispose();
    this.capacity = capacity;
    this.pos = new BufferAttribute(new Float32Array(capacity*3),3).setUsage(DynamicDrawUsage);
    this.ink = new BufferAttribute(new Float32Array(capacity*4),4).setUsage(DynamicDrawUsage);
    this.mask = new BufferAttribute(new Float32Array(capacity*2),2).setUsage(DynamicDrawUsage);
    this.geometry.setAttribute("position",this.pos);
    this.geometry.setAttribute("ink",this.ink);
    this.geometry.setAttribute("sweep",this.mask);
    this.count = 0;
  }
  begin(eye) {
    this.count = 0;
    this.eye.copy(eye);
  }
  finish() {
    for (const attr of [this.pos,this.ink,this.mask]) {
      attr.clearUpdateRanges();
      if (this.count) attr.addUpdateRange(0,this.count*attr.itemSize);
      attr.needsUpdate = this.count>0;
    }
    this.geometry.setDrawRange(0,this.count);
    this.mesh.visible = this.count>0;
  }
  triangle(a,b,c,inks,sweep) {
    if (this.count+3>this.capacity) {
      const {count,pos,ink,mask} = this;
      this.reserve(this.capacity*2);
      this.pos.array.set(pos.array);
      this.ink.array.set(ink.array);
      this.mask.array.set(mask.array);
      this.count = count;
    }
    for (const [j,p] of [a,b,c].entries()) {
      const i = this.count++;
      this.pos.setXYZ(i,p[0],p[2] ?? 2.1,p[1]);
      this.ink.setXYZW(i,...inks[j]);
      this.mask.setXY(i,...(sweep?.[j] ?? [0,-1]));
    }
  }
  surface(points,color,edge,alpha=1,width=2) {
    if (points.length<3 || alpha<=0) return;
    if (color) {
      const ink = tinted(color,alpha);
      for (let i=1;i<points.length-1;i++) this.triangle(points[0],points[i],points[i+1],[ink,ink,ink]);
    }
    if (edge) this.stroke(points,edge,Math.min(1,alpha*1.6),width);
  }
  boundary(points,color,alpha,width) {
    if (points.length<3 || alpha<=0 || width<=0) return;
    const next = i=>points[(i+1)%points.length];
    const winding = Math.sign(points.reduce((area,p,i)=>area+p[0]*next(i)[1]-p[1]*next(i)[0],0));
    if (!winding) return;
    const normals = points.map((p,i)=>{
      const q = next(i), x = q[0]-p[0], y = q[1]-p[1];
      const length = Math.hypot(x,y) || 1;
      return [-winding*y/length,winding*x/length];
    });
    const inner = points.map(([x,y,z],i)=>{
      const a = normals[(i+normals.length-1)%normals.length], b = normals[i];
      const move = width/Math.max(.01,1+a[0]*b[0]+a[1]*b[1]);
      return [x+move*(a[0]+b[0]),y+move*(a[1]+b[1]),z];
    });
    const ink = tinted(color,alpha);
    for (let i=0;i<points.length;i++) {
      const j = (i+1)%points.length;
      this.triangle(points[i],points[j],inner[j],[ink,ink,ink]);
      this.triangle(points[i],inner[j],inner[i],[ink,ink,ink]);
    }
  }
  sweep(points,charge,color,center) {
    const ink = tinted(color,.68);
    if (center) {
      for (let i=0;i<points.length;i++) this.triangle(center,points[i],points[(i+1)%points.length],
        [ink,ink,ink],[[0,charge],[1,charge],[1,charge]]);
    } else {
      this.triangle(points[0],points[1],points[2],[ink,ink,ink],[[0,charge],[1,charge],[1,charge]]);
      this.triangle(points[0],points[2],points[3],[ink,ink,ink],[[0,charge],[1,charge],[0,charge]]);
    }
  }
  stroke(points,color,alpha,width=2,closed=true,dashes=[]) {
    const length = points.length-(closed ? 0 : 1);
    for (let i=0;i<length;i++) {
      if (dashes.length && i%2) continue;
      this.segment(points[i],points[(i+1)%points.length],color,alpha,width);
    }
  }
  segment(from,to,color,alpha=1,width=2) {
    if (alpha<=0 || width<=0) return;
    const a = world([from[0],from[1],from[2] ?? 3]);
    const b = world([to[0],to[1],to[2] ?? 3]);
    const along = b.clone().sub(a);
    const flat = a.y<5 && b.y<5;
    const perpendicular = flat ? new Vector3(0,1,0) : this.eye.clone().sub(a);
    const side = along.cross(perpendicular).normalize().multiplyScalar(width*.5);
    const point = (v,sign)=>[v.x+sign*side.x,v.z+sign*side.z,v.y+sign*side.y];
    const ink = tinted(color,alpha);
    const p=point(a,-1),q=point(a,1),r=point(b,1),s=point(b,-1);
    this.triangle(p,q,r,[ink,ink,ink]);
    this.triangle(p,r,s,[ink,ink,ink]);
  }
  ribbon(inner,outer,hot,cool,alpha) {
    for (let i=1;i<outer.length;i++) {
      const x = i/(outer.length-1), y = (i-1)/(outer.length-1);
      const edge = tinted(hot,alpha*x), prevEdge = tinted(hot,alpha*y);
      const tail = tinted(cool,alpha*.42*x), prevTail = tinted(cool,alpha*.42*y);
      this.triangle(inner[i-1],outer[i-1],outer[i],[prevTail,prevEdge,edge]);
      this.triangle(inner[i-1],outer[i],inner[i],[prevTail,edge,tail]);
    }
  }
  dot(point,color,radius,alpha) {
    const eye = this.eye.clone().sub(world(point)).normalize();
    const right = new Vector3(0,1,0).cross(eye).normalize().multiplyScalar(radius);
    const up = eye.cross(right).normalize().multiplyScalar(radius);
    const center = world(point), ink = tinted(color,alpha), out = tinted(color,0);
    for (let i=0;i<8;i++) {
      const corner = angle=>{
        const p = center.clone().addScaledVector(right,Math.cos(angle)).addScaledVector(up,Math.sin(angle));
        return [p.x,p.z,p.y];
      };
      this.triangle(point,corner(i*Math.PI/4),corner((i+1)*Math.PI/4),[ink,out,out]);
    }
  }
}

const TAU = Math.PI*2;
const GROUND_HEIGHT = 1.25;
const BOUNDARY_STEPS = 96;
const polar = ([x,y], r, angle, height=4) => [x+Math.cos(angle)*r,y+Math.sin(angle)*r,height];
const path = (pos,r,n=42,height=4,angle=0) =>
  Array.from({length:n},(_,i)=>polar(pos,r,angle+i*TAU/n,height));
const elevated = ([x,y],height) => [x,y,height];

function annulus(g,pos,inner,outer,color,alpha,start=0,span=TAU) {
  if (!(outer>inner) || alpha<=0) return;
  const segments = Math.max(8,Math.ceil(BOUNDARY_STEPS*span/TAU));
  const band = tinted(color,alpha);
  for (let i=0;i<segments;i++) {
    const a = start+span*i/segments, b = start+span*(i+1)/segments;
    const p = polar(pos,inner,a,GROUND_HEIGHT), q = polar(pos,outer,a,GROUND_HEIGHT);
    const r = polar(pos,outer,b,GROUND_HEIGHT), s = polar(pos,inner,b,GROUND_HEIGHT);
    g.triangle(p,q,r,[band,band,band]);
    if (inner>0) g.triangle(p,r,s,[band,band,band]);
  }
}

function radialEdge(g,pos,radius,color,alpha,width,start,span) {
  annulus(g,pos,Math.max(0,radius-width),radius,color,alpha,start,span);
}

function coneShape(g,pos,dir,radius,angle,color,edgeColor,alpha,inner=0,edgeWidth=6) {
  const lead = Math.atan2(dir[1],dir[0])-angle*.5;
  if (inner>0) {
    annulus(g,pos,0,inner,color,alpha*.42,lead,angle);
    annulus(g,pos,inner,radius,color,alpha,lead,angle);
    radialEdge(g,pos,inner,edgeColor,alpha*1.4,3,lead,angle);
  } else {
    annulus(g,pos,0,radius,color,alpha,lead,angle);
  }
  radialEdge(g,pos,radius,edgeColor,Math.min(1,alpha*2.6),edgeWidth,lead,angle);
  const side = .012;
  annulus(g,pos,0,radius,edgeColor,Math.min(.9,alpha*1.9),lead,side);
  annulus(g,pos,0,radius,edgeColor,Math.min(.9,alpha*1.9),lead+angle-side,side);
}

function bolt(g,from,to,color,alpha,width,phase) {
  const distance = Math.hypot(to[0]-from[0],to[1]-from[1]);
  if (distance<=.01) return;
  const nx = (to[1]-from[1])/distance, ny = (from[0]-to[0])/distance;
  const points = Array.from({length:8},(_,i)=>{
    const t = i/7, wave = Math.sin(i*5.8+phase)*Math.sin(t*Math.PI)*.10*distance;
    return [from[0]+(to[0]-from[0])*t+nx*wave,from[1]+(to[1]-from[1])*t+ny*wave,
      from[2]+(to[2]-from[2])*t];
  });
  g.stroke(points,color,alpha,width,false);
}

function cage(g,fx,zone,time) {
  const {pos,radius} = zone;
  const corners = Array.isArray(zone.poly) && zone.poly.length===6
    ? zone.poly.map(p=>elevated(p,GROUND_HEIGHT)) : path(pos,radius,6,GROUND_HEIGHT);
  const height = 104+8*Math.sin(time*9);
  const base = tinted("#2488f5",.44), high = tinted("#5ad2ff",.14), edge = tinted("#9af0ff",.78);
  g.surface(corners,"#0e5370",null,.22);
  g.boundary(corners,"#6ee0ff",.82,4.5);
  for (const [i,a] of corners.entries()) {
    const b = corners[(i+1)%6], topA = elevated(a,height), topB = elevated(b,height);
    fx.triangle(a,b,topB,[base,base,high]);
    fx.triangle(a,topB,topA,[base,high,high]);
    const onWall = (u,h)=>[a[0]+u*(b[0]-a[0]),a[1]+u*(b[1]-a[1]),h];
    fx.triangle(topA,topB,onWall(1,height-3.5),[edge,edge,edge]);
    fx.triangle(topA,onWall(1,height-3.5),onWall(0,height-3.5),[edge,edge,edge]);
    fx.triangle(a,topA,onWall(.015,height),[edge,edge,edge]);
    fx.triangle(a,onWall(.015,height),onWall(.015,GROUND_HEIGHT),[edge,edge,edge]);
  }
  g.stroke(path(pos,radius*.80,6),"#72e5ff",.52,2.2);
}

function gate(g,fx,zone,time) {
  const {pos,dir=[1,0],radius} = zone;
  const along = Math.atan2(dir[1],dir[0])+Math.PI/2;
  const span = radius || 155;
  const a = zone.from && zone.to && Math.hypot(zone.from[0]-zone.to[0],zone.from[1]-zone.to[1])>25
    ? zone.from : polar(pos,span,along);
  const b = a===zone.from ? zone.to : polar(pos,span,along+Math.PI);
  const topA = elevated(a,122), topB = elevated(b,122);
  const base = tinted("#5a74ff",.22), high = tinted("#9be4ff",.20);
  fx.triangle(a,b,topB,[base,base,high]);
  fx.triangle(a,topB,topA,[base,high,high]);
  g.segment(a,b,"#74b4ff",.78,7);
  for (const p of [a,b]) {
    fx.segment(elevated(p,3),elevated(p,128),"#c8f0ff",.92,6.5);
    fx.dot(elevated(p,124),"#9eb0ff",26,.90);
  }
  for (let band=0;band<3;band++) {
    const height = 27+band*30+Math.sin(band*2+time*11)*10;
    bolt(fx,elevated(a,height),elevated(b,height+10),"#b5e3ff",.50+band*.12,2.2+band,time*15+band);
  }
}

function drawZone(g,fx,zone,frame) {
  const {kind,pos,dir=[1,0],radius=0,inner_radius=0} = zone;
  if (!pos) return;
  const unit = frame.players[zone.seat], time = frame.t;
  if (kind==="darius_q") {
    const charge = 1-(unit.cast_left ?? 0)/(unit.cast_time || .75);
    const inner = inner_radius || 240;
    annulus(g,pos,0,inner,"#5e2038",.20);
    annulus(g,pos,inner,radius,"#f0445e",.16+.30*charge);
    radialEdge(g,pos,inner,"#d14b68",.82,3.2);
    radialEdge(g,pos,radius,"#ffa89e",.94,4.5);
    for (let i=0;i<6;i++)
      annulus(g,pos,radius-14,radius-8,"#ff7870",.34+charge*.48,time*3.2+i*TAU/6,TAU/13);
  } else if (kind==="darius_e") {
    const angle = zone.angle || 50*Math.PI/180;
    coneShape(g,pos,dir,radius || 535,angle,"#94263b","#ff6e7c",.28,0,5);
  } else if (kind==="camille_w") {
    const angle = zone.angle || Math.PI*.39;
    const inner = inner_radius || 325;
    coneShape(g,pos,dir,radius,angle,"#62c6ff","#b8f7ff",.36,inner,4.5);
  } else if (kind==="camille_cage") {
    cage(g,fx,zone,time);
  } else if (kind==="camille_hook" && zone.from && zone.to) {
    const origin = elevated(zone.from,84), wall = elevated(zone.to,48);
    fx.segment(origin,wall,"#9fb2d8",.92,8);
    fx.segment(origin,wall,"#f2fcff",.95,3.2);
    fx.dot(wall,"#dcf0ff",28,.86);
    for (let i=0;i<6;i++) {
      const p = polar(zone.to,24,i*TAU/6+time*4,50+i*5);
      fx.segment(wall,p,"#bedcff",.70,3);
    }
  } else if (kind==="jayce_gate") {
    gate(g,fx,zone,time);
  } else if (kind==="jayce_field") {
    annulus(g,pos,0,radius,"#5e5ee0",.20);
    radialEdge(g,pos,radius,"#b2a4ff",.68,3.2);
    for (let i=0;i<7;i++) {
      const angle = i*TAU/7+time*2.6;
      bolt(fx,polar(pos,radius*.22,angle,44),polar(pos,radius*.87,angle+.18,18),
        i%2 ? "#b6a0ff" : "#8dd2ff",.78,3.2,time*28+i);
    }
  } else if (kind==="renekton_storm") {
    annulus(g,pos,0,radius,"#6f7b2c",.22);
    radialEdge(g,pos,radius,"#c9be64",.70,3.2);
    for (let i=0;i<3;i++) {
      const swirl = path(pos,radius*(.65+.13*i),35,12+i*22,time*(2.8+i*.7));
      fx.stroke(swirl,i%2 ? "#dda24a" : "#beb454",.32+i*.11,5-i*.8,true,[1]);
    }
    for (let i=0;i<24;i++) {
      const a = i*2.4+time*2.2, r = radius*(.51+.44*(i%5)/5);
      fx.dot(polar(pos,r,a,14+31*(i%7)/7),"#f4b558",14+i%4*2,.50);
    }
  }
}

const SHOTS = {
  ahri_q: ["#89fff3","#1c99ae",83,23,108],
  ahri_w: ["#d2d6ff","#5c79e6",100,13,36],
  ahri_e: ["#ffc2eb","#eb3f9b",86,21,84],
  ahri_r: ["#befff1","#3ad8b8",100,19,112],
  jayce_q: ["#c2c7ff","#5f62de",78,23,124],
  ranged_aa: ["#c2f8ff","#4ca4e6",86,11,84],
  akali_e: ["#c8ffe0","#42b688",66,15,96],
  talon_w: ["#eaf2ff","#6a93cc",64,15,108],
  zed_q: ["#ffd6e2","#bf3b62",62,18,112],
  hwei_qq: ["#ffddb0","#f26d42",73,23,118],
  hwei_eq: ["#f3c6ff","#8e4fc4",75,18,96],
  hwei_ew: ["#f5d0ff","#9856cf",75,16,78],
  hwei_r: ["#fae0ff","#a25ad6",74,24,114],
  syndra_e: ["#e8c8ff","#8e4cd8",51,23,90],
  syndra_r: ["#f2e4ff","#9c5be8",78,21,92],
  ekko_q: ["#d2fffc","#47c9c6",63,20,92],
  irelia_r: ["#ffe0ee","#d66294",72,18,120],
};

function drawShot(fx,missile,time) {
  if (!missile.kind || missile.kind==="aatrox_w" || !missile.pos) return;
  const palette = Object.hasOwn(SHOTS,missile.kind) ? SHOTS[missile.kind] : SHOTS.ranged_aa;
  const {pos,dir=[1,0],returning,accelerated} = missile;
  const [defaultHot,cool,baseHeight,width,trail] = palette;
  const sway = time*15+(missile.slot ?? 0)*TAU/3;
  const movingLamp = missile.kind==="ahri_w";
  const height = baseHeight+(movingLamp ? 21*Math.sin(sway) : 0);
  const hot = returning ? "#fff8d2" : accelerated ? "#f5f9ff" : defaultHot;
  const size = width*(accelerated ? 1.7 : returning ? 1.25 : 1);
  const length = trail*(accelerated ? 2.1 : 1);
  const a = Math.atan2(dir[1],dir[0]);
  const at = (offset,side=0)=> {
    const arc = side+(movingLamp ? 18*Math.cos(sway+offset/33) : 0);
    return [pos[0]+dir[0]*offset-dir[1]*arc,pos[1]+dir[1]*offset+dir[0]*arc,height];
  };

  // Distinct LoL projectile silhouettes
  if (missile.kind==="zed_q" || missile.kind==="akali_e") {
    // Spinning 3-blade ninja shuriken
    const spin = time*26 + (missile.slot ?? 0);
    const blades = missile.kind==="zed_q" ? 3 : 4;
    for (let i=0;i<blades;i++) {
      const ba = spin + i*TAU/blades;
      const tip = polar(pos,size*1.85,ba,height);
      const l = polar(pos,size*.55,ba-.45,height);
      const r = polar(pos,size*.55,ba+.45,height);
      fx.surface([tip,l,elevated(pos,height),r],hot,cool,.92,2);
    }
    fx.dot(at(0),cool,size*1.6,.75);
  } else if (missile.kind==="talon_w") {
    // Swept steel Noxian rake dagger
    const dagger = [at(size*1.9,0),at(-size*.5,size*.95),at(-size*1.2,0),at(-size*.5,-size*.95)];
    fx.surface(dagger,hot,cool,.95,2.2);
    fx.dot(at(0),cool,size*1.4,.55);
  } else if (missile.kind==="ekko_q") {
    // Spinning Z-Drive cyan timewinder gear
    const spin = time*18;
    const gear = path(pos,size*1.5,12,height,spin);
    fx.stroke(gear,hot,.9,3.5);
    for (let i=0;i<6;i++) {
      const ga = spin + i*TAU/6;
      fx.segment(polar(pos,size*.7,ga,height),polar(pos,size*2.0,ga,height),hot,.85,3);
    }
    fx.dot(at(0),cool,size*2.0,.85);
    fx.dot(at(0),"#ffffff",size*.85,.95);
  } else if (missile.kind==="irelia_r") {
    // Arrowhead barrage of glowing Ionian blades
    for (const side of [-2,-1,0,1,2]) {
      const off = -Math.abs(side)*18;
      const s = side*24;
      fx.segment(at(off-38,s),at(off+26,s*.82),side===0 ? "#ffffff" : hot,.9,side===0 ? 6 : 4);
      fx.dot(at(off+20,s*.84),cool,14,.7);
    }
  } else {
    fx.dot(at(0),cool,size*2.2,.96);
    fx.dot(at(0),hot,size,1);
  }

  for (let i=0;i<5;i++) {
    const p = at(-length*i/5), q = at(-length*(i+1)/5);
    const fade = 1-i/5;
    fx.segment(p,q,i<=1 ? hot : cool,fade*.82,size*.65*fade);
  }
  if (missile.kind==="ahri_e") {
    const mark = [at(18,0), at(0,18), at(-20,0), at(0,-18)];
    fx.surface(mark,"#f2569e","#ffe4f5",.92,3);
    for (const sign of [-1,1]) fx.dot(at(-14,17*sign),"#ffc8ea",12,.85);
  } else if (missile.kind==="ahri_q" || missile.kind==="jayce_q" || missile.kind==="hwei_qq" || missile.kind==="hwei_r") {
    for (let i=0;i<3;i++) {
      const angle = i*TAU/3+time*19+a;
      fx.dot(polar(pos,size*1.26,angle,height+7*Math.sin(angle)),hot,size*.32,.84);
    }
    if (accelerated) bolt(fx,at(-length*.75,30),at(14,0),"#c8dbff",.80,3.2,time*40);
  }
}

function drawWard(fx,unit,time,color,radius=91) {
  const [x,y] = unit.pos;
  const sphere = [36,67,101,135,164];
  for (const [i,height] of sphere.entries()) {
    const r = radius*Math.sin((i+1)*Math.PI/(sphere.length+1));
    const points = path([x,y],r,30,height,time*.9);
    fx.stroke(points,color,i===2 ? .38 : .25,3+i%2,true,[1]);
  }
  fx.dot([x,y,91],color,radius*.72,.19);
  for (let i=0;i<8;i++) {
    const a = i*TAU/8+time*.88;
    const ribs = sphere.map((height,k)=>polar(unit.pos,radius*Math.sin((k+1)*Math.PI/6),a,height));
    fx.stroke(ribs,color,.42,2,false);
  }
}

function drawStates(g,fx,unit,time) {
  if (unit.hp<=0) return;
  const {pos,champion,shield_all,shield_phys,shield_magic} = unit;
  if (shield_all>0) drawWard(fx,unit,time,"#e7fcff");
  if (shield_phys>0) drawWard(fx,unit,time,"#ffad70");
  if (shield_magic>0) drawWard(fx,unit,time,"#d48aff");
  if (unit.q2_ready) {
    g.stroke(path(pos,73,6,4,time*.9),"#fff4bf",.88,3);
    for (let i=0;i<4;i++) fx.dot(polar(pos,50,i*TAU/4-time*3,25+i%2*13),"#fff0b3",16,.77);
  }
  if (champion==="darius" && unit.buff_active) {
    for (const [i,r] of [87,108,126].entries()) {
      g.stroke(path(pos,r,48,4,time*(1+i*.5)),"#e7375c",.62-i*.13,8-i*2,true,i ? [1] : []);
    }
    for (let i=0;i<11;i++) {
      const a = i*2.4+time*2.1;
      fx.dot(polar(pos,57+i%4*10,a,12+i%5*19),"#fa425c",15,.48);
    }
  }
  if (champion==="jayce" && unit.w_charges>0) {
    for (let i=0;i<unit.w_charges;i++) {
      const point = polar(pos,73,i*TAU/3+time*4,76);
      fx.dot(point,"#c1cbff",19,.85);
    }
  }
  // Hwei active subject floating ink orbit
  if (champion==="hwei" && unit.hwei_book>0) {
    const bookColors = [null,"#ff784f","#68d8ff","#c678ff"];
    const bc = bookColors[unit.hwei_book];
    if (bc) {
      g.stroke(path(pos,80,40,3,time*1.8),bc,.65,3,true,[1]);
      for (let i=0;i<3;i++) fx.dot(polar(pos,62,i*TAU/3+time*3.2,86),bc,14,.85);
    }
  }
  // Irelia 4-stack Ionian Fervor golden orbit blades
  if (champion==="irelia" && unit.stacks>=4) {
    g.stroke(path(pos,82,36,3.5,time*1.5),"#ffd87a",.70,3);
    for (let i=0;i<4;i++) {
      const a = i*TAU/4+time*2.6;
      fx.segment(polar(pos,64,a,70),polar(pos,88,a+.18,96),"#ffe7a3",.86,4);
    }
  }
  // Zed active Death Mark rotating crimson X on enemy (rendered via unit.mark_kind)
  if (unit.mark_kind==="zed_r" && unit.mark_left>0) {
    // Handled relative to target in drawChampionEffects
  }
}

const IMPACT = {
  shield_break:["#ffd594",152,16], shield_absorb:["#eeccff",105,6],
  true_dmg:["#fff4d5",103,10], stun:["#fde7a5",93,6],
  charm:["#ffa0dc",100,10], knockback:["#c7deff",173,12],
  form_change:["#a7caff",109,10], bloodrage:["#fa4065",161,15],
  darius_r:["#ff3858",220,20], renekton_w:["#ff7757",147,14],
  camille_e:["#9cdfff",158,12], camille_hook:["#d8f4ff",93,9],
  ahri_r_dash:["#72ffe2",113,11], ahri_q:["#82ede3",127,9],
  jayce_hammer_e:["#afbcff",178,10],
  akali_e:["#82f5b8",135,12], akali_r:["#64f0b0",160,16],
  irelia_q:["#ffcae4",120,10], irelia_e:["#ffbae0",130,12],
  talon_q:["#d8e8ff",130,14], talon_r:["#a9c8ff",170,16], talon_r_return:["#e4f0ff",185,18],
  zed_r:["#ff4d72",175,18], zed_r_burst:["#ff2850",230,24], zed_swap:["#a8648f",110,10],
  syndra_q:["#cb8eff",195,14], syndra_w:["#d8a4ff",215,16], syndra_r:["#e4beff",150,14],
  hwei_signature:["#ec9bff",220,18], hwei_qw:["#ffbe7d",210,18], hwei_qq:["#ff8d5a",175,14], hwei_r:["#cb88ff",340,24],
  ekko_passive:["#70fff8",165,16], ekko_e:["#8afff9",130,12], ekko_w:["#9ef8ff",240,18], ekko_r:["#7cf8ff",375,24],
};

const AREA_IMPACTS = {
  darius_q:{color:"#ff586e",radius:460,inner:240},
  renekton_q:{color:"#f4af62",radius:325},
  camille_w:{color:"#8de4ff",radius:650,inner:325,angle:70*Math.PI/180},
  jayce_hammer_q:{color:"#c0bbff",radius:225},
  jayce_q:{color:"#a0beff"},
};

function drawAreaImpact(g,event,frame,area) {
  const isExplosion = event.kind==="jayce_q";
  const zone = event.castZone;
  const pos = isExplosion ? event.pos : event.from ?? zone?.pos ?? event.pos;
  const radius = isExplosion ? event.amount
    : zone?.radius ?? area.radius+(event.kind==="renekton_q" && event.ultimate ? 55 : 0);
  if (!(radius>0)) return;
  const {color} = area, fade = 1-event.age/.42;
  const inner = Math.min(radius,zone?.inner_radius ?? area.inner ?? 0);
  const angle = zone?.angle || area.angle || TAU;
  const aim = zone?.dir ?? event.castDirection ?? frame.players[event.seat]?.face ?? [1,0];
  const start = angle===TAU ? 0 : Math.atan2(aim[1],aim[0])-angle/2;
  const heavy = event.sweet || event.accelerated || event.empowered;
  const band = Math.min(radius-inner,heavy ? 11 : 7);
  if (event.kind==="camille_w") annulus(g,pos,0,inner,color,fade*.11,start,angle);
  annulus(g,pos,inner,radius,color,fade*(heavy ? .34 : .25),start,angle);
  radialEdge(g,pos,radius,color,fade*.94,band,start,angle);
  if (inner>0) annulus(g,pos,inner,inner+Math.min(3,band),color,fade*.68,start,angle);
  const count = angle===TAU ? 10 : 5;
  for (let i=0;i<count;i++) {
    const offset = (i+(event.age/.42)*.42)*angle/count;
    const width = .22*angle/count;
    const from = inner+(radius-inner)*(.43+.11*(i%4));
    annulus(g,pos,from,Math.min(radius,from+24),color,fade*.64,start+offset,width);
  }
}

function drawImpact(g,fx,event,frame) {
  if (!event.pos || event.age>.42) return;
  const area = AREA_IMPACTS[event.kind];
  if (area) {
    drawAreaImpact(g,event,frame,area);
    return;
  }
  const time = event.age/.42, fade = 1-time;
  const caster = frame.players[event.seat];
  const aim = caster?.face ?? [1,0];

  // Authentic geometric skill-shape impacts for cones, rectangles, jaws, blade-spins, and dashes!
  if (event.kind==="darius_e") {
    const origin = event.from ?? caster?.pos ?? event.pos;
    coneShape(g,origin,aim,535,50*Math.PI/180,"#b82a45","#ff8490",fade*.34,0,6);
    const a = Math.atan2(aim[1],aim[0]);
    for (let i=-2;i<=2;i++) {
      const ang = a + i*.18;
      fx.segment(polar(origin,520*(1-time*.75),ang,36),polar(origin,535*(1-time*.2),ang,36),"#ff9fa6",fade*.8,4);
    }
    return;
  }
  if (event.kind==="akali_q") {
    const origin = event.from ?? caster?.pos ?? event.pos;
    const ang = 1.05;
    coneShape(g,origin,aim,550,ang,"#329e74","#9effd0",fade*.30,400,5);
    const base = Math.atan2(aim[1],aim[0]);
    for (let i=-2;i<=2;i++) {
      const a = base + i*(ang/4.5);
      const reach = 140 + 410*Math.min(1,time*2.2);
      fx.segment(polar(origin,Math.max(40,reach-130),a,56),polar(origin,reach,a,56),"#c2ffe2",fade*.92,4.5);
    }
    return;
  }
  if (event.kind==="syndra_e") {
    const origin = event.from ?? caster?.pos ?? event.pos;
    coneShape(g,origin,aim,700,56*Math.PI/180,"#7e40cc","#e0b8ff",fade*.32,0,6);
    const sweepR = 700*Math.min(1,.18+time*1.2);
    const lead = Math.atan2(aim[1],aim[0]) - 28*Math.PI/180;
    radialEdge(g,origin,sweepR,"#f0d6ff",fade*.9,12,lead,56*Math.PI/180);
    return;
  }
  if (event.kind==="irelia_w") {
    const origin = event.from ?? caster?.pos ?? event.pos;
    const to = [origin[0]+aim[0]*775,origin[1]+aim[1]*775];
    drawStrip(g,origin,to,65,"#f0a8cc",fade*.32);
    fx.segment(elevated(origin,48),elevated(to,48),"#ffe4f2",fade*.95,10);
    return;
  }
  if (event.kind==="hwei_ee") {
    // Crushing Maw: wide jaw rectangle perpendicular to cast direction snapping shut
    const center = event.pos;
    const dir = event.from ? (() => {
      const dx = center[0]-event.from[0], dy = center[1]-event.from[1], l = Math.hypot(dx,dy) || 1;
      return [dx/l,dy/l];
    })() : aim;
    const halfDepth = 170, halfWidth = 160;
    const px = -dir[1], py = dir[0];
    const corner = (a,b)=>[center[0]+dir[0]*a+px*b,center[1]+dir[1]*a+py*b,GROUND_HEIGHT];
    const jaw = [corner(-halfDepth,-halfWidth),corner(halfDepth,-halfWidth),
                 corner(halfDepth,halfWidth),corner(-halfDepth,halfWidth)];
    g.surface(jaw,"#7f3fb8",null,fade*.34);
    g.boundary(jaw,"#e5b3ff",fade*.92,5);
    const snap = (1-Math.min(1,time*2))*halfWidth;
    fx.segment(elevated([center[0]-dir[0]*halfDepth+px*snap,center[1]-dir[1]*halfDepth+py*snap],34),
               elevated([center[0]+dir[0]*halfDepth+px*snap,center[1]+dir[1]*halfDepth+py*snap],34),"#f6d4ff",fade*.9,6);
    fx.segment(elevated([center[0]-dir[0]*halfDepth-px*snap,center[1]-dir[1]*halfDepth-py*snap],34),
               elevated([center[0]+dir[0]*halfDepth-px*snap,center[1]+dir[1]*halfDepth-py*snap],34),"#f6d4ff",fade*.9,6);
    return;
  }
  if (event.kind==="zed_e") {
    const origin = event.from ?? caster?.pos ?? event.pos;
    annulus(g,origin,0,290,"#7e2444",fade*.22);
    radialEdge(g,origin,290,"#ff5c86",fade*.92,8);
    for (let i=0;i<4;i++) {
      const a = time*9 + i*TAU/4;
      fx.stroke(path(origin,265,10,48,a),"#ffc2d4",fade*.75,4,false);
    }
    return;
  }

  const properties = IMPACT[event.type] ?? IMPACT[event.kind];
  if (!properties) return;
  const pos = event.pos;
  const [color,radius,sparks] = properties;
  const charged = event.accelerated || event.empowered || event.sweet;
  const r = radius*(.28+.72*time);
  g.stroke(path(pos,r),color,fade*.82,charged ? 12 : 6);
  g.stroke(path(pos,r*.78),color,fade*.48,3,true,[1]);
  for (let i=0;i<sparks;i++) {
    const angle = i*2.39996+frame.t*.7, speed = .25+(i%7)*.11;
    const height = 11+70*Math.sin(time*Math.PI)*(i%5+1)/5;
    fx.segment(polar(pos,r*speed,angle,height),polar(pos,(r+36)*speed,angle,height+6),
      color,fade**1.7,charged ? 4.4 : 3.2);
  }
  if (event.type==="knockback" && event.from && event.to)
    bolt(fx,elevated(event.from,24),elevated(event.to,26),color,fade*.82,5,frame.t*30);
  if ((event.kind==="ahri_r_dash" || event.kind==="akali_r" || event.kind==="ekko_r" || event.kind==="ekko_e") && event.from) {
    for (const [i,height] of [23,59,97].entries())
      bolt(fx,elevated(event.from,height),elevated(pos,height+11),color,fade*(.88-i*.12),7-i*2,frame.t*24+i);
  }
  if (event.kind==="darius_r") {
    // Noxian Guillotine vertical axe slam beam
    fx.segment(elevated(pos,0),elevated(pos,260),"#ff2e4c",fade*.95,18*fade+4);
    fx.segment(elevated(pos,0),elevated(pos,220),"#ffd4c4",fade*.90,6);
  }
  if (event.kind==="zed_r" || event.kind==="zed_r_burst") {
    // Giant glowing crimson Death Mark X
    const span = event.kind==="zed_r_burst" ? 130*(.5+time*.8) : 95;
    for (const s of [-1,1]) {
      fx.segment([pos[0]-span,pos[1]-span*s,68],[pos[0]+span,pos[1]+span*s,68],"#ff2b55",fade*.95,10);
      fx.segment([pos[0]-span,pos[1]-span*s,70],[pos[0]+span,pos[1]+span*s,70],"#ffd2dc",fade*.85,3.5);
    }
  }
  if (event.kind==="hwei_qw") {
    // Sky-rending Severing Bolt lightning pillar
    bolt(fx,elevated(pos,380),elevated(pos,8),"#fff0c2",fade*.96,11,frame.t*38);
    bolt(fx,elevated(pos,360),elevated(pos,8),"#ff9a52",fade*.78,20,frame.t*25+2);
  }
}

const objectStyles = {
  akali_ring:["#78f0a4",500], akali_smoke:["#4f7378",320],
  irelia_blade:["#f8b8d8",34], irelia_wall:["#e892be",350], talon_blades:["#a8ccff",550],
  zed_shadow_w:["#9e487a",55], zed_shadow_r:["#e03e62",55],
  hwei_signature:["#eb9eff",225], hwei_qw:["#ffad6b",200], hwei_qe:["#f5764c",150],
  hwei_wq:["#68d8ff",150], hwei_ww:["#74b4ff",300], hwei_ew:["#c88cff",300], hwei_r:["#b876ff",300],
  syndra_sphere:["#c68cff",37], ekko_w:["#7cf5f0",375], ekko_q:["#6ceef0",165], ekko_echo:["#7cf2f5",52],
};

function drawStrip(g,from,to,radius,color,alpha) {
  const dx = to[0]-from[0], dy = to[1]-from[1], length = Math.hypot(dx,dy);
  if (length<=1) return;
  const x = -dy/length*radius, y = dx/length*radius;
  const side = ([a,b],sign)=>[a+sign*x,b+sign*y,GROUND_HEIGHT];
  const strip = [side(from,1),side(to,1),side(to,-1),side(from,-1)];
  g.surface(strip,color,null,alpha);
  g.boundary(strip,color,Math.min(1,alpha*3.4),4.5);
}

function drawGhostSilhouette(fx,pos,color,coreColor,time,isShadow) {
  // Recognizable stylized 3D ghostly humanoid silhouette (replaces ugly stick+dot!)
  const bob = Math.sin(time*4.5)*5;
  const h = (z)=>elevated(pos,z+bob);
  // Cloak / torso taper
  for (let i=0;i<6;i++) {
    const a = i*TAU/6 + time*(isShadow ? 1.4 : -2.2);
    const pBot = polar(pos,28,a,6+bob*.3);
    const pMid = polar(pos,22,a+.25,64+bob);
    const pTop = polar(pos,12,a+.1,112+bob);
    fx.segment(pBot,pMid,color,.46,7);
    fx.segment(pMid,pTop,color,.52,5.5);
  }
  // Shoulders + crossed arms/weapons
  fx.segment(polar(pos,30,time*.8,94+bob),polar(pos,30,time*.8+Math.PI,94+bob),coreColor,.62,8);
  // Head & glowing core eyes
  fx.dot(h(124),color,22,.66);
  fx.dot(h(124),coreColor,11,.90);
  // Rising energy aura wisps
  for (let i=0;i<4;i++) {
    const a = time*3 + i*TAU/4;
    fx.dot(polar(pos,24,a,35+((time*50+i*28)%85)),coreColor,8,.55);
  }
}

function drawWorldObject(g,fx,item,time) {
  const style = objectStyles[item.kind];
  if (!style || !item.pos) return;
  const [color,nominal] = style;
  const radius = item.radius>0 ? item.radius : nominal;
  const {pos,kind} = item;
  const warming = item.activate>0;

  if (kind==="irelia_blade") {
    const linked = item.stage===2 && item.to;
    if (linked) {
      drawStrip(g,pos,item.to,radius,color,warming ? .13 : .28);
      fx.segment(elevated(pos,26),elevated(item.to,26),warming ? color : "#fff0f8",warming ? .62 : .96,warming ? 3.5 : 7);
    }
    for (const point of linked ? [pos,item.to] : [pos]) {
      radialEdge(g,point,24,color,.78,3.2);
      // Floating angled Ionian diamond blade
      fx.segment(elevated(point,10),elevated(point,56),"#ffe2f0",.95,5);
      fx.dot(elevated(point,34),color,15,.92);
    }
    return;
  }

  if (kind==="syndra_sphere") {
    if (warming && item.stage===1) {
      annulus(g,pos,0,radius,color,.16);
      radialEdge(g,pos,radius,color,.64,3.5);
    } else {
      radialEdge(g,pos,radius,color,.72,3);
    }
    const orbH = item.stage===2 ? 86 : 44 + Math.sin(time*5)*6;
    fx.dot(elevated(pos,orbH),"#3d136b",30,.88);
    fx.dot(elevated(pos,orbH),color,22,.96);
    fx.dot(elevated(pos,orbH),"#f7e8ff",10,.95);
    fx.stroke(path(pos,34,20,orbH,time*3.8),"#dda8ff",.62,2.5);
    return;
  }

  if (kind.startsWith("zed_shadow_") || kind==="ekko_echo") {
    const isShadow = kind.startsWith("zed_shadow_");
    const core = kind==="zed_shadow_r" ? "#ff6884" : isShadow ? "#e69ac2" : "#c8ffff";
    annulus(g,pos,0,nominal,color,.14);
    radialEdge(g,pos,nominal,core,.78,3.5);
    drawGhostSilhouette(fx,pos,color,core,time,isShadow);
    if (!isShadow) {
      // Ekko Chronobreak spinning clock hands on ground
      const hr = time*1.6, mn = time*7.5;
      fx.segment(elevated(pos,5),polar(pos,nominal*.65,hr,5),core,.85,3.5);
      fx.segment(elevated(pos,5),polar(pos,nominal*.90,mn,5),"#ffffff",.85,2.5);
    }
    return;
  }

  if ((kind==="hwei_qe" || kind==="hwei_wq") && item.to && Math.hypot(item.to[0]-pos[0],item.to[1]-pos[1])>1) {
    drawStrip(g,pos,item.to,radius,color,kind==="hwei_qe" ? .24 : .20);
    // Flowing current / molten lava streaks along strip
    const dx = item.to[0]-pos[0], dy = item.to[1]-pos[1];
    for (let k=0;k<4;k++) {
      const u = ((time*.9 + k*.25)%1);
      const v = Math.min(1,u+.18);
      fx.segment([pos[0]+dx*u,pos[1]+dy*u,10],[pos[0]+dx*v,pos[1]+dy*v,10],
        kind==="hwei_qe" ? "#ffd08a" : "#c8f4ff",.72,5);
    }
    return;
  }

  if (kind==="akali_smoke") {
    // Layered Twilight Shroud billowing cloud ring (strictly <= radius on ground!)
    annulus(g,pos,0,radius,"#192b30",.42);
    annulus(g,pos,radius*.45,radius,"#2c4e54",.26);
    radialEdge(g,pos,radius,"#78d4c4",.78,5);
    for (let i=0;i<14;i++) {
      const a = i*TAU/14 + time*.45*(i%2 ? 1 : -1);
      const r = radius*(.38 + .42*(i%3)/2);
      fx.dot(polar(pos,r,a,22+14*Math.sin(time*2+i)),i%2 ? "#2f575e" : "#1c333b",58,.46);
    }
    return;
  }

  if (kind==="ekko_w") {
    // Parallel Convergence chronosphere dome with clock hand countdown!
    annulus(g,pos,0,radius,color,warming ? .11 : .22);
    radialEdge(g,pos,radius,"#b8ffff",warming ? .55 : .88,4.5);
    const sweep = time*2.2;
    fx.segment(elevated(pos,8),polar(pos,radius*.92,sweep,8),"#c8ffff",.75,3.5);
    fx.stroke(path(pos,radius*.72,36,42,time*.8),color,warming ? .28 : .48,2.5,true,[1]);
    return;
  }

  const inner = Math.max(0,Math.min(radius-1,item.inner_radius ?? 0));
  annulus(g,pos,inner,radius,color,warming ? .12 : .20);
  radialEdge(g,pos,radius,color,warming ? .48 : .80,4.5);
  if (inner) radialEdge(g,pos,inner,color,.56,2.5);
  if (kind==="talon_blades" || kind==="irelia_wall") {
    const bladeColor = kind==="talon_blades" ? "#d8ecff" : "#ffc6e4";
    for (let i=0;i<12;i++) {
      const angle = time*(kind==="talon_blades" ? 1.2 : .5)+i*TAU/12;
      fx.segment(polar(pos,radius*.98,angle,32),polar(pos,radius*.82,angle+.08,10),bladeColor,.88,4.5);
      fx.dot(polar(pos,radius*.94,angle,24),color,14,.65);
    }
  }
  if (kind==="akali_ring") {
    for (let i=0;i<8;i++) {
      const a = time*.7 + i*TAU/8;
      fx.segment(polar(pos,radius-18,a,8),polar(pos,radius,a,8),"#c2ffda",.78,4);
    }
  }
}

export function drawChampionEffects(g,fx,frame,concealedSeat=null) {
  for (const zone of frame.zones ?? []) drawZone(g,fx,zone,frame);
  for (const missile of frame.missiles) drawShot(fx,missile,frame.t);
  for (const item of frame.objects ?? []) drawWorldObject(g,fx,item,frame.t);
  for (const [seat,unit] of frame.players.entries()) {
    if (seat===concealedSeat) continue;
    if (unit.champion==="ekko" && unit.ekko_echo && Math.hypot(unit.pos[0]-unit.ekko_echo[0],unit.pos[1]-unit.ekko_echo[1])>15) {
      drawWorldObject(g,fx,{kind:"ekko_echo",pos:unit.ekko_echo},frame.t);
      fx.segment(elevated(unit.pos,44),elevated(unit.ekko_echo,44),"#68e8f0",.26,2.5);
    }
    // Active Zed Death Mark floating crimson X above the marked victim!
    if (unit.mark_kind==="zed_r" && unit.mark_left>0) {
      const victim = frame.players[1-seat];
      if (victim && (1-seat)!==concealedSeat && victim.hp>0) {
        const pulse = 1 + .15*Math.sin(frame.t*14);
        const r = 42*pulse;
        for (const s of [-1,1]) {
          fx.segment([victim.pos[0]-r,victim.pos[1]-r*s,135],[victim.pos[0]+r,victim.pos[1]+r*s,135],"#ff2652",.92,6);
          fx.segment([victim.pos[0]-r,victim.pos[1]-r*s,137],[victim.pos[0]+r,victim.pos[1]+r*s,137],"#ffd0da",.85,2.2);
        }
      }
    }
    drawStates(g,fx,unit,frame.t);
  }
  for (const event of frame.effects) drawImpact(g,fx,event,frame);
}
