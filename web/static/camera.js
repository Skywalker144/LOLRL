// Camera coordinates use screen-right, screen-down and forward as their basis.
export const MIN_VIEW = 760;
export const MAX_VIEW = 1280;
const PITCH = 56*Math.PI/180;
const SIN = Math.sin(PITCH), COS = Math.cos(PITCH);
const TAN = Math.tan(20*Math.PI/180);
const NEAR = 24;
const SPAN_56 = 2250*9/16;

export class Camera {
  constructor(width, height, center, view, perspective, shake = [0,0]) {
    this.width = width;
    this.height = height;
    this.center = center;
    this.perspective = perspective;
    this.focal = height/(2*TAN);
    this.scale = height/view;
    this.distance = (view/MAX_VIEW)*SPAN_56/(2*TAN);
    this.screen = [width/2+shake[0],height/2+shake[1]];
  }
  local([x,y,z=0]) {
    const dx = x-this.center[0], dy = y-this.center[1];
    return this.perspective
      ? [dx,dy*SIN-z*COS,this.distance-dy*COS-z*SIN]
      : [dx,dy,1000-z];
  }
  projectLocal([x,y,depth]) {
    const scale = this.perspective ? this.focal/depth : this.scale;
    return [this.screen[0]+x*scale,this.screen[1]+y*scale,depth];
  }
  project(world) {
    const local = this.local(world);
    return local[2] >= NEAR ? this.projectLocal(local) : null;
  }
  polygon(points, closed=true) {
    const local = points.map(p=>this.local(p));
    if (!this.perspective) return local.map(p=>this.projectLocal(p));
    const cut = [];
    const edge = (a,b) => {
      const t = (NEAR-a[2])/(b[2]-a[2]);
      return [a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t,NEAR];
    };
    if (!closed && local[0][2] < NEAR && local[1][2] >= NEAR) cut.push(edge(local[0],local[1]));
    for (let i=0;i<local.length;i++) {
      const a = local[i], b = local[(i+1)%local.length];
      if (a[2] >= NEAR) cut.push(a);
      if ((closed || i+1<local.length) && (a[2]>=NEAR) !== (b[2]>=NEAR)) {
        if (closed || a[2] >= NEAR) cut.push(edge(a,b));
      }
    }
    return cut.map(p=>this.projectLocal(p));
  }
  ground(x,y) {
    const dx = x-this.screen[0], dy = y-this.screen[1];
    if (!this.perspective) return [this.center[0]+dx/this.scale,this.center[1]+dy/this.scale];
    const u = dx/this.focal, v = dy/this.focal;
    const along = this.distance*SIN/(SIN+v*COS);
    return [this.center[0]+along*u,this.center[1]+this.distance*COS+along*(-COS+v*SIN)];
  }
}
