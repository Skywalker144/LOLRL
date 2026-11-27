import {Camera} from "./camera.js";
import {cameraShake,jumpHeight} from "./animation.js";
import {TEAM,drawFighters} from "./fighter.js";
import {circlePoints,drawEffects,drawMarker,drawMissile,drawTether,floatingNumbers,warning} from "./effects.js";

const TAU = 2*Math.PI;
const clamp = (x,lo,hi)=>Math.max(lo,Math.min(hi,x));

function surface(canvas) {
  const {width,height}=canvas.getBoundingClientRect(), dpr=Math.min(2,devicePixelRatio || 1);
  const w=Math.max(1,Math.round(width*dpr)), h=Math.max(1,Math.round(height*dpr));
  if(canvas.width!==w || canvas.height!==h) { canvas.width=w; canvas.height=h; }
  const ctx=canvas.getContext("2d");
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,width,height);
  return [ctx,width,height];
}

function circle(ctx,x,y,r) {
  ctx.beginPath();
  ctx.arc(x,y,r,0,TAU);
}
function path(ctx,points,closed=true) {
  ctx.beginPath();
  ctx.moveTo(points[0][0],points[0][1]);
  for(let i=1;i<points.length;i++) ctx.lineTo(points[i][0],points[i][1]);
  if(closed) ctx.closePath();
}
function line(ctx,a,b) {
  path(ctx,[a,b],false);
  ctx.stroke();
}

function drawing(ctx,cam) {
  function paint(points,fill,edge,alpha=1,width=1,closed=true,dashes=[]) {
    if(points.length<2 || alpha <= 0) return;
    path(ctx,points,closed);
    ctx.globalAlpha=alpha;
    if(fill) { ctx.fillStyle=fill; ctx.fill(); }
    if(edge) {
      ctx.strokeStyle=edge; ctx.lineWidth=width; ctx.setLineDash(dashes); ctx.stroke();
      if(dashes.length) ctx.setLineDash([]);
    }
    ctx.globalAlpha=1;
  }
  return {
    paint,
    surface:(points,fill,edge,alpha,width)=>paint(cam.polygon(points),fill,edge,alpha,width),
    stroke:(points,color,alpha,width,closed=true,dashes=[])=>paint(cam.polygon(points,closed),null,color,alpha,width,closed,dashes),
    segment:(a,b,color,alpha,width)=>paint(cam.polygon([a,b],false),null,color,alpha,width,false),
    dot(point,color,r,alpha) {
      const p=cam.project(point);
      if(!p) return;
      ctx.globalAlpha=alpha;ctx.fillStyle=color;
      circle(ctx,p[0],p[1],r);ctx.fill();
      ctx.globalAlpha=1;
    },
    number(point,text,color,alpha,size) {
      const p=cam.project(point);
      if(!p) return;
      const y=p[1]-(cam.perspective?0:point[2]*.43*cam.scale);
      ctx.globalAlpha=alpha;ctx.font=`750 ${size}px system-ui`;ctx.textAlign="center";
      ctx.strokeStyle="#161121";ctx.lineWidth=3;ctx.strokeText(text,p[0],y);
      ctx.fillStyle=color;ctx.fillText(text,p[0],y);ctx.globalAlpha=1;
    },
  };
}

function makeStone(radius) {
  const rings=[.12,.29,.47,.66,.84,.95,1], tiles=[];
  let prev=[];
  // Staggered, faceted stone courses with matching edges between adjacent rings.
  const count=28;
  rings.forEach((ratio,i)=>{
    const row=Array.from({length:count},(_,j)=>{
      const a=TAU*(j+(i%2)*.5)/count;
      const r=radius*ratio*(i===rings.length-1 ? 1 : 1+.026*Math.sin(j*4.43+i));
      return [r*Math.cos(a),r*Math.sin(a)];
    });
    if(i===0) tiles.push({points:row,shade:"#343945"});
    else for(let j=0;j<count;j++) {
      const k=(j+1)%count, color=(j*13+i*7)%5;
      const points=[prev[j], row[j], row[k],prev[k]];
      tiles.push({points,shade:(i===rings.length-1
        ? ["#44424b","#4a444f","#404653","#493f45","#51474f"]
        : ["#2e333e","#303642","#323541","#333745","#2b313d"])[color]});
    }
    prev=row;
  });
  return {tiles,boundary:circlePoints([0,0],radius,84),
    guides:[.25,.5,.75].map(t=>circlePoints([0,0],radius*t))};
}

export class Scene {
  constructor(canvas) {
    this.canvas=canvas;
    this.centerOn([0,0]);
  }
  centerOn(pos) { this.liveCenter=[...pos]; }
  point(x,y) {
    const rect=this.canvas.getBoundingClientRect();
    return this.camera?.ground(x-rect.left,y-rect.top) ?? [0,0];
  }
  pan(cursor,bounds,seconds,radius,viewHeight) {
    const x=cursor[0]-bounds.left,y=cursor[1]-bounds.top;
    if(x<0||y<0||x>bounds.width||y>bounds.height) return false;
    const edge=clamp(Math.min(bounds.width,bounds.height)*.032,15,28);
    const side=(pos,span)=>pos<edge?pos/edge-1:pos>span-edge?(pos-span+edge)/edge:0;
    const dx=side(x,bounds.width),dy=side(y,bounds.height);
    if(!dx&&!dy) return false;
    const step=Math.max(900,viewHeight*.78)*seconds/Math.max(1,Math.hypot(dx,dy));
    const [px,py]=[this.liveCenter[0]+dx*step,this.liveCenter[1]+dy*step];
    const scale=Math.max(1,Math.hypot(px,py)/radius);
    this.centerOn([px/scale,py/scale]);
    return true;
  }
  draw(frame,mode,{follow,viewHeight,perspective,ghost,marker,attackAim}) {
    const [ctx,w,h]=surface(this.canvas);
    if(w<=0||h<=0) return;
    const r=frame?.radius??1000, p=frame?.players;
    let center=[0,0], view=viewHeight;
    if(mode==="live" && p) {
      if(follow) this.centerOn(p[0].pos);
      center=this.liveCenter;
    } else if(mode==="replay" && p && follow) {
      center=[(p[0].pos[0]+p[1].pos[0])/2,(p[0].pos[1]+p[1].pos[1])/2];
    }
    this.camera=new Camera(w,h,center,view,perspective,frame?cameraShake(frame):[0,0]);
    const g=drawing(ctx,this.camera);
    ctx.fillStyle="#171b24";
    ctx.fillRect(0,0,w,h);
    if(this.floorRadius!==r) {
      this.floor=makeStone(r);
      this.floorRadius=r;
    }
    for(const tile of this.floor.tiles) g.surface(tile.points,tile.shade,"#20242f",1,1);
    for(const ring of this.floor.guides) g.stroke(ring,"#7e8394",.32,1,true,[3,6]);
    g.stroke(this.floor.boundary,"#141823",1,8);
    g.stroke(this.floor.boundary,"#90909d",.92,2.1);
    for(let i=0;i<28;i++) {
      const angle=i*TAU/28, x=Math.cos(angle),y=Math.sin(angle);
      g.stroke([[x*(r-38)-y*7,y*(r-38)+x*7],[x*(r-23),y*(r-23)],
                [x*(r-38)+y*7,y*(r-38)-x*7]],"#b6887f",.68,1.6,false);
    }
    if(frame) {
      for(const c of frame.tethers) drawTether(g,c,p[1-c.seat].pos);
      for(const m of frame.missiles) drawMissile(g,m);
      for(const [seat,unit] of p.entries()) {
        const lift=jumpHeight(unit,frame.t,frame.timings?.cc);
        g.surface(circlePoints(unit.pos,unit.body*(.95-lift*.003),28),"#0a101a",null,.55-lift*.0025);
        g.stroke(circlePoints(unit.pos,unit.body),TEAM[seat],.7,1.2);
        if(unit.q_zone) warning(g,unit.q_zone,clamp(1-unit.cast_left/unit.cast_time,0,1));
        if(unit.impact) warning(g,unit.impact,1,true);
        if(unit.w_aim) {
          const [dx,dy]=unit.w_aim;
          g.stroke([unit.pos,[unit.pos[0]+dx*450,unit.pos[1]+dy*450]],"#dc8a88",.54,1.8,false,[7,6]);
        }
        if(unit.r_left>0) {
          g.stroke(circlePoints(unit.pos,unit.body+33),"#d46b83",.58,1.4);
          for(let j=0;j<8;j++) {
            const a=j*TAU/8+frame.t*1.1;
            const [x,y]=unit.pos, d=unit.body+36;
            g.stroke([[x+Math.cos(a-.07)*d,y+Math.sin(a-.07)*d],[x+Math.cos(a)*(d+9),y+Math.sin(a)*(d+9)],
                      [x+Math.cos(a+.07)*d,y+Math.sin(a+.07)*d]],"#f6ac95",.73,1.5,false);
          }
        }
      }
      if(ghost && mode==="live")
        g.stroke(circlePoints(frame.delayed[0],p[0].body+12),TEAM[0],.58,1.7,true,[5,6]);
      if(attackAim && mode==="live")
        g.stroke(circlePoints(p[0].pos,p[0].aa_range), "#ffac8c",.79,1.65,true,[5,6]);
      drawEffects(g,frame);
      drawFighters(ctx,this.camera,frame,g.paint);
      floatingNumbers(g,frame);
    }
    if(marker) drawMarker(g,marker);
    this.minimap(ctx,w,h,r,p,mode);
  }
  minimap(ctx,w,h,r,players,mode) {
    const size=Math.min(56,Math.min(w,h)*.17), x=w-size-13;
    const y=h-size-(mode==="live"&&this.canvas.closest(":fullscreen,.immersive")?110:13);
    ctx.fillStyle="#1a1e29ea";ctx.strokeStyle="#8991a3";ctx.lineWidth=1;
    circle(ctx,x,y,size);ctx.fill();ctx.stroke();
    ctx.strokeStyle="#475163";circle(ctx,x,y,size/2);ctx.stroke();
    const [cx,cy]=this.camera.center;
    ctx.strokeStyle="#8f9aadb0";
    ctx.strokeRect(x+cx*size/r-6,y+cy*size/r-4,12,8);
    players?.forEach((p,i)=>{
      ctx.fillStyle=TEAM[i];
      circle(ctx,x+p.pos[0]*size/r,y+p.pos[1]*size/r,3.8);
      ctx.fill();
    });
  }
}

export function drawChart(canvas, frames, index, mode) {
  const [ctx,w,h] = surface(canvas);
  const left = 41, right = 15, top = 10, bottom = 18;
  const xf = Math.max(1,w-left-right), yf = h-top-bottom;
  const last = frames.at(-1);
  const duration = mode === "replay" ? last?.t || 1 : last?.limit || 60;
  const x = (t) => left + t/duration*xf;
  const y = (v) => top + (1-v)*yf;
  ctx.font = "11px ui-monospace,monospace";
  ctx.fillStyle = "#abb2bf";
  ctx.strokeStyle = "#3b4250";
  ctx.lineWidth = 1;
  ctx.textAlign = "right";
  for (const percent of [1,.5,0]) {
    ctx.fillText(`${Math.round(percent*100)}%`,left-6,y(percent)+4);
    line(ctx,[left,y(percent)],[w-right,y(percent)]);
  }
  ctx.textAlign = "center";
  for (let i=0;i<=4;i++) ctx.fillText(`${Math.round(duration*i/4)}s`,x(duration*i/4),h-1);
  for (let seat=0; seat < 2; seat++) {
    ctx.strokeStyle = TEAM[seat]; ctx.lineWidth = 1.65;
    ctx.beginPath();
    let any = false;
    for (const f of frames) {
      const win = f.policy?.[seat]?.win;
      if (typeof win !== "number") continue;
      if (!any) ctx.moveTo(x(f.t),y(win));
      else ctx.lineTo(x(f.t),y(win));
      any = true;
    }
    if (any) ctx.stroke();
  }
  const current = frames[index];
  if (current) {
    ctx.strokeStyle = "#bbc7d9"; ctx.lineWidth = 1;
    line(ctx,[x(current.t),top],[x(current.t),h-bottom]);
  }
  return {left,width:xf,duration};
}
