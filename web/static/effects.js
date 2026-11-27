const TAU = Math.PI*2;
const WARM = "#fa7f62", GOLD = "#ffd394", BLOOD = "#bd4567", PALE = "#e5eafc";
const GREEN = "#94f5aa", MAGIC = "#e381da";
const at = (a,b,t)=>a.map((v,i)=>v+(b[i]-v)*t);
const add = (p,x,y,z=0)=>[p[0]+x,p[1]+y,z];
const polar = (p,r,a,z=0)=>add(p,Math.cos(a)*r,Math.sin(a)*r,z);

export function circlePoints(center,r,steps=48,z=0) {
  return Array.from({length:steps},(_,i)=>polar(center,r,i*TAU/steps,z));
}

export function warning(g,shape,charge,impact=false) {
  const poly = shape.poly ?? circlePoints(shape.center,shape.radius);
  const sweet = shape.sweet ?? circlePoints(shape.center,shape.sweet_radius);
  if(impact) {
    g.surface(poly,"#a74a60",WARM,.21,1.75);
    return;
  }
  g.surface(poly,"#6d243d",BLOOD,.25,1);
  g.surface(sweet,"#ae3a54",WARM,.24+.38*charge,1.35);
  if(shape.poly) {
    const [a,b,c,d]=poly;
    g.surface([a,at(a,b,charge),at(d,c,charge),d],"#ea5663",null,.20+.16*charge);
    for(let i=0;i<poly.length;i++) {
      const p=poly[i], q=poly[(i+1)%poly.length];
      for (let j=1;j<8;j++) g.segment(at(p,q,(j-.28)/8),at(p,q,j/8),GOLD,.42,1);
    }
  } else g.surface(circlePoints(shape.center,shape.radius*Math.sqrt(charge)),WARM,null,.28);
  g.stroke(poly,"#e9727c",.65,1.45);
}

export function drawTether(g,chain,target) {
  const t = chain.progress ?? (1-chain.left/1.5);
  g.surface(chain.poly,"#6a2846","#e2687e",.25+.21*t,1.3);
  const inner = chain.poly.map(p=>at(p,chain.anchor,t*.32));
  g.stroke(inner,"#ef866e",.38+.34*t,1,true,[4,5]);
  for(const point of chain.poly) {
    g.surface(circlePoints(point,16,6),"#652d44",WARM,.72);
    g.segment(point,add(point,0,0,38),GOLD,.72,1.4);
  }
  const mid = at(chain.anchor,target,.5);
  g.segment(add(chain.anchor,0,0,8),add(mid,0,0,26*(1-t)),BLOOD,.75,3+t);
  g.segment(add(mid,0,0,26*(1-t)),add(target,0,0,30),WARM,.67+t*.28,2);
}
export function drawMissile(g,m) {
  const [x,y]=m.pos, [dx,dy]=m.dir;
  const point = (a,b,z=22)=>[x+dx*a-dy*b,y+dy*a+dx*b,z];
  for(let j=4;j>=0;j--) {
    g.segment(point(-42*j,0),point(-42*j-55,0),j<2?WARM:BLOOD,.65-j*.115,9-j);
    if(j<3) g.stroke([point(-42*j-6,14),point(-42*j-17,-14),point(-42*j-33,-14),point(-42*j-28,14)],GOLD,.7-j*.15,1.25);
  }
  g.surface([point(33,0),point(-12,-20),point(-4,0),point(-12,20)],WARM,PALE,.98,1);
}

function spark(g,pos,t,color,count,phase=0,speed=115) {
  for(let i=0;i<count;i++) {
    const angle = i*2.39996+phase;
    const radius = t*speed*(.45+(i%7)*.13);
    const point = polar(pos,radius,angle,8+50*Math.sin(Math.PI*t)*(i%5+1)/5);
    const tail = polar(pos,Math.max(0,radius-8-12*t),angle,point[2]*.85);
    g.segment(tail,point,color,(1-t)**1.5,i%3===0?2.4:1.35);
  }
}
function ring(g,pos,size,t,color,thickness=2) {
  g.stroke(circlePoints(pos,size*(.34+.66*t),40),color,(1-t)**1.5,thickness);
}
function rootStar(g,pos,t) {
  const points = Array.from({length:12},(_,i)=>polar(pos,(i%2?24:95)*(.24+t*.77),i*TAU/12,16));
  g.surface(points,GOLD,PALE,(1-t)**1.5,2);
  spark(g,pos,t,GOLD,13,.9,170);
}
function crack(g,pos,t,phase) {
  for(let i=0;i<10;i++) {
    const a = i*.628+phase;
    const p = polar(pos,47,a), q=polar(pos,124+i*8,a+.13);
    g.segment(pos,p,"#682f44",(1-t)*.65,3.6);
    g.segment(p,q,WARM,(1-t)*.45,1.4);
  }
}

export function drawEffects(g,frame) {
  for(const e of frame.effects) {
    const age=e.age, phase=e.tick*.71, pos=e.pos;
    if(e.type==="flash_cast" && age<.48) {
      rootStar(g,e.from,age/.48);
      rootStar(g,e.to,age/.48);
    }
    if(e.type==="e_cast" && age<.38) {
      const t=age/.38;
      for(let i=0;i<3;i++) {
        const p=at(e.from,e.to,Math.max(0,t-i*.16));
        g.surface(circlePoints(p,(42-i*6)*(1+t*.25),8,12+i*6),"#b24d73",WARM,.24*(1-t));
        g.segment(add(p,0,0,45+i*9),add(e.to,0,0,25),BLOOD,.35*(1-t),2+i);
      }
    }
    if(e.type==="r_cast" && age<.72) {
      ring(g,pos,222,age/.72,BLOOD,4);
      ring(g,pos,162,age/.72,GOLD,1.8);
      spark(g,pos,age/.72,WARM,18,phase,235);
    }
    if(e.type==="q_impact" && age<.65) {
      const t=age/.65;
      crack(g,pos,t,phase);
      ring(g,pos,e.stage===3?244:155,t,BLOOD,3.6);
      if(e.sweet) ring(g,pos,113,t,GOLD,3);
      spark(g,pos,t,e.sweet?GOLD:WARM,e.sweet?18:10,phase,167);
    }
    if(["w_hit","w_escape","w_pull"].includes(e.type) && age<.52) {
      const t=age/.52;
      ring(g,pos,e.type==="w_escape"?83:127,t,e.type==="w_escape"?GOLD:BLOOD,2.6);
      spark(g,pos,t,e.type==="w_escape"?GOLD:WARM,13,phase,126);
      if(e.type==="w_pull") {
        g.segment(add(pos,0,0,22),add(e.to,0,0,18),BLOOD,(1-t)*.65,8*(1-t)+1);
        g.segment(add(pos,0,0,22),add(e.to,0,0,18),WARM,(1-t)*.82,1.6);
      }
    }
    if(e.type==="passive_hit" && age<.57) {
      const t=age/.57, mid=at(e.from,e.target,.72);
      g.segment(add(e.from,0,0,54),add(e.target,0,0,36),BLOOD,(1-t)*.65,16*(1-t)+2);
      g.segment(add(mid,0,0,63),add(e.target,0,0,43),PALE,(1-t)*.73,2.6);
      ring(g,pos,154,t,BLOOD,4.8);
      spark(g,pos,t,WARM,20,phase,147);
      if(e.passive_heal>0) {
        for(let i=0;i<9;i++) {
          const u=Math.max(0,(t-i*.024)/(1-i*.024));
          const p=at(e.target,e.from,u);
          const q=add(p,Math.sin(i*1.5)*36*Math.sin(u*Math.PI),0,48+65*Math.sin(u*Math.PI));
          g.dot(q,GREEN,2.4+(i%3),1-u);
        }
      }
    }
    if(e.type==="aa_hit" && age<.35) spark(g,pos,age/.35,GOLD,11,phase,117);
  }
  for(const p of frame.players) {
    const swing=p.aa_swing;
    if(!swing || swing.empowered || frame.t-swing.start>.21) continue;
    const t=(frame.t-swing.start)/.21;
    const angle=Math.atan2(swing.dir[1],swing.dir[0])+.93-1.6*t;
    const arc=Array.from({length:15},(_,i)=>polar(p.pos,138,t*.29+angle+i*.085,55+17*Math.sin(i*.22)));
    for(let i=1;i<arc.length;i++) {
      g.segment(arc[i-1],arc[i],BLOOD,(1-t)*(i/arc.length),8);
      g.segment(arc[i-1],arc[i],PALE,(1-t)*(i/arc.length),2.4);
    }
  }
}

export function floatingNumbers(g,frame) {
  for(const e of frame.effects) {
    if(e.age>.85) continue;
    const t=e.age/.85, a=Math.min(1,(1-t)*2.2);
    const z=125+80*t;
    const physical=e.physical ?? e.damage;
    if(physical>=.5) g.number(add(e.pos,-16,-7,z),Math.round(physical),WARM,a,e.sweet?17:14);
    if(e.magic>=.5) g.number(add(e.pos,30,8,z+10),Math.round(e.magic),MAGIC,a,15);
    if(e.type==="heal" && e.amount>=.5) g.number(add(e.pos,23,16,z+20),`+${Math.round(e.amount)}`,GREEN,a,14);
  }
}

export function drawMarker(g,marker) {
  const t=Math.max(0,Math.min(1,(marker.until-performance.now())/480));
  const size=18+40*t;
  const clr=marker.attack?"#ff997e":"#9dd998";
  for(let i=0;i<(marker.attack?4:3);i++) {
    const a=i*TAU/(marker.attack?4:3)-Math.PI/2;
    if(marker.attack) g.segment(polar(marker.point,size,a),polar(marker.point,size-16,a),clr,t,2);
    else g.stroke([polar(marker.point,size,a-.28),polar(marker.point,size-12,a),polar(marker.point,size,a+.28)],clr,t,1.9,false);
  }
  if(marker.attack) g.stroke(circlePoints(marker.point,size-8,22),clr,t*.8,1);
}
