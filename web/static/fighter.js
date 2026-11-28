import {AnimationMixer, Box3, Color, Group, LoopOnce, Vector3} from "three";
import {clone} from "three/addons/utils/SkeletonUtils.js";
import {championFor,championModel} from "./champions/registry.js";
import {bodyRadius} from "./controls.js";
import {clamp} from "./mesh.js";

import {TEAM} from "./overlay.js";
const WHITE = new Color(0xffebdd);
const TARGET = new Color(0xff2435);
const STEALTH_TINT = new Color(0x52e0c4);
const PHASE_TINT = new Color(0xb7f2ff);
const RAGE_TINT = new Color(0xff4258);

export function combatPose(unit,other,frame) {
  const time = frame.t;
  const swing = unit.aa_swing;
  const sequence = unit.attackSequence ?? 0;
  const charged = Boolean(swing?.empowered || (unit.aa_empowered ?? (unit.passive_cd <= .01)));
  let state = "idle", phase = 0;
  if (unit.hp <= 0) {
    state = "death";
    phase = clamp((time-(unit.deathTime ?? time))/.58);
  } else if (unit.cc > 0) {
    state = "airborne";
    phase = 1-unit.cc/Math.max(.01,unit.timings?.cc ?? frame.timings?.cc ?? .25);
  } else if (unit.knockback>0) {
    state = "airborne";
    phase = 1-unit.knockback/.48;
  } else if (unit.cast === 3 || unit.impact) {
    state = `q${unit.cast === 3 ? (unit.q_stage ?? 1) : Math.max(1,(unit.q_stage ?? 2)-1)}`;
    if (unit.cast === 3) phase = .75*(1-unit.cast_left/(unit.cast_time || .60));
    else {
      const impact = frame.effects.find(e=>e.type==="q_impact" && e.seat===unit.seat);
      if (impact) state = `q${impact.stage}`;
      phase = .97+.03*clamp((impact?.age ?? 0)/.14);
    }
  } else if (unit.cast===4 || unit.cast===6) {
    state = unit.cast===4 ? "w" : "r_cast";
    phase = 1-unit.cast_left/(unit.cast_time || .25);
  } else if (unit.dash || unit.cast===5) {
    state = "e";
    phase = unit.cast===5 ? 1-unit.cast_left/(unit.cast_time || .3) : clamp(1-(unit.trail?.left ?? .25)/.3);
  } else if (unit.aa_windup > 0 || swing) {
    state = charged ? "attack_passive" : sequence%2===0 ? "attack_1" : "attack_2";
    phase = unit.aa_windup > 0 ? 1-unit.aa_windup/(unit.aa_windup_total || .276)
      : (time-swing.start)/(swing.end-swing.start || .32);
  } else if (Math.hypot(...(unit.velocity ?? [0,0])) > 18 || unit.pull) {
    state = "run";
  }
  const target = swing?.target ?? other.pos;
  const distance = Math.hypot(target[0]-unit.pos[0],target[1]-unit.pos[1])-bodyRadius(other);
  return {unit,state,time,phase:clamp(phase),sequence,charged,distance};
}

function addRim(material,uniforms) {
  if (!material.isMeshStandardMaterial && !material.isMeshPhongMaterial) return;
  material.onBeforeCompile = shader=>{
    Object.assign(shader.uniforms,uniforms);
    shader.fragmentShader = `
      uniform vec3 rimTint;
      uniform float rimStrength;
      uniform vec3 hitTint;
      uniform float hitStrength;
      uniform float ambientLift;
    ${shader.fragmentShader}`.replace("#include <opaque_fragment>",`
      float rim = pow(1.0 - max(dot(normal, normalize(vViewPosition)), 0.0), 2.1);
      outgoingLight += diffuseColor.rgb * ambientLift;
      outgoingLight += rimTint * rim * rimStrength;
      outgoingLight = mix(outgoingLight, hitTint, hitStrength);
      #include <opaque_fragment>
    `);
  };
}

class ClipPlayer {
  constructor(root,clips,config,manifest) {
    this.mixer = new AnimationMixer(root);
    this.actions = new Map();
    const byName = new Map(clips.map(clip=>[clip.name.toLowerCase(),clip]));
    const authored = manifest.animations ?? {};
    const states = new Set([...Object.keys(config.animations),...Object.keys(authored)]);
    for (const key of states) {
      const names = config.animations[key] ?? [key];
      const choices = typeof authored[key]==="string" ? [authored[key],...names] : names;
      const clip = choices.map(name=>byName.get(name.toLowerCase())).find(Boolean);
      if (clip) this.actions.set(key,this.mixer.clipAction(clip));
    }
  }
  pose({state,time,phase,unit}) {
    const action = this.actions.get(state) ?? this.actions.get("idle");
    if (!action) return false;
    const delta = time-(this.time ?? time);
    const seek = this.time==null || delta<0 || delta>.16;
    if (seek) {
      this.mixer.stopAllAction();
      this.action = null;
    }
    if (this.action!==action) {
      action.reset().setEffectiveWeight(1).play();
      if (this.action) this.action.crossFadeTo(action,.085,false);
      this.action = action;
    }
    this.mixer.update(seek ? 0 : delta);
    const duration = action.getClip().duration;
    const loop = state==="idle" || state==="run" || !this.actions.has(state);
    if (!loop) action.setLoop(LoopOnce,1);
    action.paused = true;
    const progress = state.startsWith("attack") ? (unit.aa_windup > 0 ? phase*.43 : .43+phase*.57) : phase;
    action.time = loop ? time%duration : Math.min(duration-.00001,progress*duration);
    this.mixer.update(0);
    this.time = time;
    return this.actions.has(state);
  }
}

function fitModel(model,targetHeight,{bottom,top,offset=new Vector3(),scale}) {
  const mount = new Group(), origin = new Group();
  origin.position.copy(offset);
  origin.position.y -= bottom;
  origin.add(model);
  mount.add(origin);
  mount.scale.setScalar(Number.isFinite(scale) && scale>0 ? scale : targetHeight/Math.max(.001,top-bottom));
  return mount;
}

export class Fighter {
  constructor(seat,scene,invalidate) {
    this.seat = seat;
    this.invalidate = invalidate;
    this.anchor = new Group();
    scene.add(this.anchor);
    this.worldHead = new Vector3();
    this.uniforms = {
      rimTint:{value:new Color(TEAM[seat])},
      rimStrength:{value:.38},
      hitTint:{value:WHITE},
      hitStrength:{value:0},
      ambientLift:{value:.14},
    };
    this.materials = [];
    this.toggleNodes = new Map();
  }
  setChampion({id,config}) {
    if (this.id===id) return;
    this.id = id;
    this.toggleNodes.clear();
    if (this.model) {
      const materials = new Set(), geometry = new Set();
      this.model.traverse(part=>{
        if (part.material) for (const item of [part.material].flat()) materials.add(item);
        if (!this.imported && part.geometry) geometry.add(part.geometry);
      });
      this.model.removeFromParent();
      materials.forEach(mat=>mat.dispose());
      geometry.forEach(shape=>shape.dispose());
    }
    this.config = config;
    this.rig = config.createFallback(TEAM[this.seat]);
    const {root,head=root,feet=[root]} = this.rig;
    root.updateWorldMatrix(true,true);
    // Calibrate the standing body independently of wings, weapons, and other attachments.
    const top = new Box3().setFromObject(head,true).max.y;
    const bottom = Math.min(...feet.map(part=>new Box3().setFromObject(part,true).min.y));
    this.headNode = head;
    this.headPoint = head.worldToLocal(head.getWorldPosition(new Vector3()).setY(top));
    this.setModel(fitModel(root,config.targetHeight,{bottom,top}),false);
    championModel(id).then(asset=>{
      if (!asset || this.id!==id || this.imported) return;
      const {data,manifest} = asset;
      const model = clone(data.scene);
      const transform = manifest.transform ?? {};
      model.rotation.y = Number.isFinite(transform.yaw) ? transform.yaw : 0;
      const hiddenNames = new Set((manifest.hiddenSubmeshes ?? []).map(n=>String(n).toLowerCase()));
      this.toggleNodes.clear();
      if (hiddenNames.size) {
        model.traverse(part=>{
          const lname = (part.name ?? "").toLowerCase();
          if (hiddenNames.has(lname)) {
            part.visible = false;
            this.toggleNodes.set(lname,part);
          }
        });
      }
      const offset = Array.isArray(transform.offset) && transform.offset.length===3 && transform.offset.every(Number.isFinite)
        ? new Vector3(...transform.offset) : new Vector3();
      let mount;
      if (transform.useOrigin && Number.isFinite(transform.scale) && transform.scale>0) {
        mount = fitModel(model,config.targetHeight,{
          bottom:0,top:config.targetHeight/transform.scale,offset,scale:transform.scale,
        });
        this.headNode = mount;
        this.headPoint = new Vector3(0,config.targetHeight/transform.scale,0);
      } else {
        const bounds = new Box3().setFromObject(model);
        if (bounds.isEmpty()) return;
        const center = bounds.getCenter(new Vector3());
        const {y:bottom} = bounds.min, {y:top} = bounds.max;
        mount = fitModel(model,config.targetHeight,{
          bottom,top,offset:offset.clone().sub(new Vector3(center.x,0,center.z)),scale:transform.scale,
        });
        this.headNode = mount;
        this.headPoint = offset.setY(top-bottom+offset.y);
      }
      this.baseScale = mount.scale.x;
      this.rig.root.visible = false;
      this.setModel(mount,true);
      this.clips = new ClipPlayer(model,data.animations,config,manifest);
      this.invalidate();
    });
  }
  headPosition() {
    const p = this.headNode.localToWorld(this.worldHead.copy(this.headPoint));
    return [p.x,p.z,p.y];
  }
  setModel(model,imported) {
    if (imported) this.fallback = this.model;
    else if (this.fallback) {
      this.fallback.removeFromParent();
      const geometry = new Set(), materials = new Set();
      this.fallback.traverse(part=>{
        if (part.geometry) geometry.add(part.geometry);
        if (part.material) materials.add(part.material);
      });
      geometry.forEach(shape=>shape.dispose());
      materials.forEach(mat=>mat.dispose());
      this.fallback = null;
    }
    this.imported = imported;
    this.model = model;
    this.baseScale = model.scale.x;
    this.clips = null;
    this.materials = [];
    this.anchor.add(model);
    const copies = new Map();
    const prepare = material=>{
      if (!imported) {
        addRim(material,this.uniforms);
        this.materials.push(material);
        return material;
      }
      if (!copies.has(material)) {
        const copy = material.clone();
        if (copy.isMeshStandardMaterial) {
          copy.roughness = Math.min(copy.roughness ?? .8, .72);
          copy.metalness = Math.min(copy.metalness ?? .1, .12);
        }
        addRim(copy,this.uniforms);
        copies.set(material,copy);
        this.materials.push(copy);
      }
      return copies.get(material);
    };
    model.traverse(part=>{
      if (!part.isMesh) return;
      if (imported) part.castShadow = true;
      part.material = Array.isArray(part.material) ? part.material.map(prepare) : prepare(part.material);
    });
  }
  applyProceduralMotion(pose,unit) {
    const m = this.model, s = this.baseScale || 1;
    const t = pose.time, p = pose.phase;
    let rx = 0, ry = 0, rz = 0, py = 0, pz = 0, sx = 1, sy = 1, sz = 1;
    const hover = this.config?.hover ? Math.sin(t*3.2)*5 + 10 : 0;
    py += hover;

    if (pose.state==="death") {
      const fall = Math.min(1,p*1.4);
      const ease = fall*fall*(3-2*fall);
      rx = -Math.PI*.48*ease;
      py = -14*ease;
    } else if (pose.state==="airborne") {
      rx = -.48*Math.sin(p*Math.PI)-.16;
      rz = .22*Math.sin(p*Math.PI*2);
    } else if (pose.state==="run") {
      const stride = t*11.5;
      rx = .14 + .035*Math.sin(stride*2);
      rz = .065*Math.sin(stride);
      py += Math.abs(Math.sin(stride))*6.5;
    } else if (pose.state.startsWith("attack")) {
      const sign = pose.state==="attack_2" ? -1 : 1;
      const wind = p<.42 ? p/.42 : 1-(p-.42)/.58;
      const strike = Math.sin(Math.min(1,Math.max(0,(p-.35)/.45))*Math.PI);
      ry = sign*(-.32*wind + .56*strike);
      rx = -.10*wind + .24*strike;
      pz = strike*(pose.charged ? 26 : 16);
      sy = 1 + .05*strike;
    } else if (pose.state.startsWith("q")) {
      const surge = Math.sin(p*Math.PI);
      const heavy = pose.state==="q3" ? 1.35 : pose.state==="q2" ? 1.15 : 1;
      rx = (p<.55 ? -.18 : .28)*surge*heavy;
      ry = (pose.state==="q2" ? .45 : .22)*Math.sin(p*Math.PI*1.3);
      pz = 22*surge*heavy;
      py += (pose.state==="q3" ? 14 : 6)*surge;
    } else if (pose.state==="w") {
      const pulse = Math.sin(p*Math.PI);
      rx = -.12*pulse;
      pz = 10*pulse;
      sx = sz = 1+.04*pulse;
    } else if (pose.state==="e") {
      const dash = Math.sin(p*Math.PI);
      rx = .28*dash;
      pz = 14*dash;
      sz = 1+.08*dash;
      sx = 1-.05*dash;
    } else if (pose.state==="r_cast") {
      const rise = Math.sin(p*Math.PI);
      rx = -.22*rise;
      py += 18*rise;
      sx = sy = sz = 1+.09*rise;
    } else {
      // Idle breathing & subtle battle-ready poise
      const breath = Math.sin(t*2.6 + this.seat*1.7);
      sy = 1 + .018*breath;
      sx = sz = 1 - .008*breath;
      ry = .035*Math.sin(t*1.3 + this.seat);
    }

    // Channeling brace (Irelia W)
    if (unit.channel>0) {
      rx = -.10;
      sx = sz = 1.05;
      sy = .94;
    }

    m.rotation.set(rx,ry,rz);
    m.position.set(0,py,pz);
    m.scale.set(s*sx,s*sy,s*sz);
  }
  update(unit,other,frame,lift,aiming,locked) {
    this.setChampion(championFor(unit,frame));
    this.anchor.visible = true;
    const scale = bodyRadius(unit)/(unit.radius ?? 65);
    this.anchor.scale.setScalar(scale);
    this.anchor.position.set(unit.pos[0],lift,unit.pos[1]);
    const face = unit.aa_swing?.dir ?? unit.face ?? [1,0];
    this.anchor.rotation.y = Math.atan2(...face);

    const hit = frame.effects.find(e=>e.seat!==this.seat && e.age<.10 &&
      (["aa_hit","passive_hit","w_hit","w_pull","projectile_impact","true_dmg","shield_absorb"].includes(e.type)
        || e.type==="q_impact" && e.hit));
    this.uniforms.hitStrength.value = hit ? .72*(1-hit.age/.10) : 0;

    const stealth = unit.stealth>0 || unit.visible===false;
    const phased = unit.untargetable>0;
    const raging = (unit.champion==="darius" && unit.buff_active) || (unit.champion==="aatrox" && unit.r_left>0);
    if (aiming) {
      this.uniforms.rimTint.value.set(TARGET);
      this.uniforms.rimStrength.value = locked ? 2.5 : 1.5;
    } else if (phased) {
      this.uniforms.rimTint.value.set(PHASE_TINT);
      this.uniforms.rimStrength.value = 1.4;
    } else if (stealth) {
      this.uniforms.rimTint.value.set(STEALTH_TINT);
      this.uniforms.rimStrength.value = 1.1;
    } else if (raging) {
      this.uniforms.rimTint.value.set(RAGE_TINT);
      this.uniforms.rimStrength.value = .95+.35*Math.sin(frame.t*9);
    } else {
      this.uniforms.rimTint.value.set(TEAM[this.seat]);
      this.uniforms.rimStrength.value = .42;
    }
    this.uniforms.ambientLift.value = this.imported ? .18 : .06;

    // Opacity for stealth & untargetable phase states
    const targetOpacity = phased ? .34 : stealth ? .48 : 1;
    for (const mat of this.materials) {
      const wantTransparent = targetOpacity < .99;
      if (mat.transparent !== wantTransparent && mat.alphaMode !== "MASK") {
        mat.transparent = wantTransparent;
        mat.needsUpdate = true;
      }
      mat.opacity = targetOpacity;
    }

    // Dynamic submeshes (e.g., Aatrox Darkin Wings unfurl during World Ender R!)
    const wings = this.toggleNodes.get("wings");
    if (wings) {
      const show = unit.r_left > 0;
      wings.visible = show;
      if (show) {
        const beat = Math.sin(frame.t*7.5);
        wings.rotation.x = .08*beat;
        wings.scale.set(1+.04*beat,1,1);
      }
    }

    const pose = combatPose({...unit,seat:this.seat},other,frame);
    if (this.imported) {
      const hasClip = this.clips?.pose(pose);
      if (!hasClip) {
        this.applyProceduralMotion(pose,unit);
      } else {
        this.model.position.set(0,0,0);
        this.model.scale.setScalar(this.baseScale || 1);
        this.model.rotation.set(
          pose.state==="airborne" && !this.clips.actions.has("airborne")
            ? -.46*Math.sin(pose.phase*Math.PI)-.16 : 0,
          0, 0,
        );
      }
    } else {
      this.rig.pose(pose);
    }
  }
}
