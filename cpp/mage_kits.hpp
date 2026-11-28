// Included by arena.cpp after Game::Combat so all kits share the same damage and control queue.
namespace {
enum MageSpell { QSlot = 0, WSlot, ESlot, RSlot, QQSlot = 7, QWSlot, QESlot, WQSlot, WWSlot, WESlot, EQSlot, EWSlot, EESlot };
enum SphereStage { SphereGround, SphereForming, SphereHeld, SphereThrown };
constexpr double hwei_ew_acceleration = 2100.;
constexpr double hwei_ew_max_speed = 2100.;

bool sphere_is(const WorldObject& object, SphereStage stage, double t) {
    return object.kind == ObjectKind::SyndraSphere && object.stage == stage && object.end > t;
}
WorldObject* sphere_slot(std::array<WorldObject,world_slots>& objects, double t) {
    int count = 0;
    WorldObject* vacant = nullptr;
    WorldObject* oldest = nullptr;
    for (auto& object : objects) {
        if (object.kind == ObjectKind::None || object.end <= t) {
            if (!vacant) vacant = &object;
        } else if (object.kind == ObjectKind::SyndraSphere) {
            ++count;
            if (object.stage != SphereHeld && (!oldest || object.end < oldest->end)) oldest = &object;
        }
    }
    return count < 7 && vacant ? vacant : oldest;
}
WorldObject persistent(ObjectKind kind, Vec pos, double at, double end, double radius) {
    WorldObject object;
    object.kind = kind;
    object.pos = object.to = pos;
    object.at = object.next = at;
    object.end = end;
    object.radius = radius;
    return object;
}
Projectile mage_shot(MissileKind kind, Vec from, Vec direction, double range, double speed, double radius, double damage) {
    return {kind,from,direction,from,from+direction*range,range,speed,radius,damage};
}
void mage_speed(Fighter& player, double t, double duration, double bonus) {
    if (player.speed_end > t && player.speed_bonus > bonus) return;
    player.speed_start = t;
    player.speed_end = t+duration;
    player.speed_bonus = bonus;
    player.speed_decay = false;
}
bool mage_travel(ChampionId id, int slot, int command) {
    if (id == ChampionId::Hwei) return slot == WQSlot || slot == WWSlot || slot == WESlot;
    return id == ChampionId::Syndra && command == Q;
}
}

bool Game::mage_legal(int i, int command, const Fighter& enemy, double t) const {
    const auto& p = current.p[i];
    const auto& kit = config(i);
    const std::array<double,4> cooldown{p.q_ready,p.w_ready,p.e_ready,p.r_ready};
    int slot = command-Q;
    if (kit.champion == ChampionId::Hwei && p.hwei_book) {
        if (command == R) return true;
        return p.resource+eps >= kit.abilities[QQSlot+(p.hwei_book-1)*3+slot].cost;
    }
    if (kit.champion == ChampionId::Syndra && command == W && p.w_charges > 0 && p.boost_end > t)
        return true;
    if (!ready(cooldown[slot],t) || p.resource+eps < kit.abilities[slot].cost) return false;
    if (kit.champion == ChampionId::Syndra) {
        if (command == W) {
            return std::any_of(current.objects[i].begin(),current.objects[i].end(),[&](const auto& sphere) {
                return sphere_is(sphere,SphereGround,t) && (sphere.pos-p.pos).norm2() <= 925.*925.;
            });
        }
        if (command == R) {
            double range = kit.abilities[RSlot].range;
            return (p.pos-enemy.pos).norm2() <= range*range && ready(enemy.untargetable,t) && visible(1-i,enemy,t);
        }
    }
    if (kit.champion == ChampionId::Ekko && (command == E || command == R))
        return !p.dash && p.root <= t;
    return true;
}

void Game::cast_mage(int i, const Action& action, double t) {
    auto& p = current.p[i];
    const auto& kit = config(i);
    ChampionId id = kit.champion;
    int command = action.cmd, slot = command-Q, cooldown_slot = slot;
    if (id == ChampionId::Hwei) {
        if (!p.hwei_book && command != R) {
            p.hwei_book = slot+1;
            return;
        }
        if (p.hwei_book) {
            int book = std::exchange(p.hwei_book,0);
            if (command == R) return;
            cooldown_slot = book-1;
            slot = QQSlot+cooldown_slot*3+slot;
        }
    }
    const auto& spell = kit.abilities[slot];
    const auto& viewed = delayed().p[1-i];
    double distance = action.distance;
    if (!action.point) {
        double fallback = spell.range*.6;
        distance = visible(1-i,viewed,history_now()) ? (viewed.pos-p.pos).dot(action.dir) : fallback;
    }
    Vec goal = clamp(i,p.pos+action.dir*std::clamp(distance,0.,spell.range));
    if (id == ChampionId::Syndra && command == W) {
        auto& objects = current.objects[i];
        auto held = std::find_if(objects.begin(),objects.end(),[&](const auto& object) {
            return sphere_is(object,SphereHeld,t);
        });
        if (held != objects.end()) {
            double at = t+.15+(goal-p.pos).norm()/std::max(1.,spell.speed);
            *held = persistent(ObjectKind::SyndraSphere,goal,at,at+kit.abilities[QSlot].duration,spell.radius);
            held->stage = SphereThrown;
            p.w_ready = t+spell.cooldown;
            p.w_charges = 0;
        } else {
            WorldObject* nearest = nullptr;
            double nearest2 = 925.*925.+eps;
            for (auto& object : objects) {
                double range2 = (object.pos-p.pos).norm2();
                if (!sphere_is(object,SphereGround,t) || range2 >= nearest2) continue;
                nearest = &object;
                nearest2 = range2;
            }
            if (!nearest) return;
            nearest->stage = SphereHeld;
            nearest->end = p.boost_end = t+5;
            nearest->pos = p.pos;
            p.w_charges = 1;
            p.resource = std::max(0.,p.resource-spell.cost);
            ++stats[W_CAST];
        }
        return;
    }

    const std::array<double*,4> cooldown{&p.q_ready,&p.w_ready,&p.e_ready,&p.r_ready};
    *cooldown[cooldown_slot] = t+kit.abilities[cooldown_slot].cooldown;
    p.resource = std::max(0.,p.resource-spell.cost);
    if (cooldown_slot == QSlot) ++stats[Q1_CAST];
    if (cooldown_slot == WSlot) ++stats[W_CAST];
    if (command == R) {
        ++stats[R_CAST];
        stats[R_TIME] += t;
        stats[R_HP] += p.hp/hp_max(i,p,t);
    }
    p.cast_dir = action.dir;
    p.cast_target = goal;
    p.cast_variant = slot;

    if (id == ChampionId::Ekko && command == E) {
        double dash_distance = action.point ? std::clamp(action.distance,0.,spell.range)
                                            : (action.dist_index ? spell.range : spell.range*.62);
        apply_dash(i,p.pos+action.dir*dash_distance,spell.speed,OrdinaryDash,t);
        p.e_window = p.aa_boost_end = t+spell.duration;
        p.aa_boost = 1;
        p.aa_ready = t;
        return;
    }
    if (id == ChampionId::Ekko && command == R) {
        auto rewind = four_seconds_ago(i);
        p.cast_target = rewind.pos;
        p.extra_damage = std::max(0.,p.damage_taken-rewind.damage);
        p.untargetable = t+spell.cast;
    }
    if (id == ChampionId::Syndra && command == Q) {
        if (auto* sphere = sphere_slot(current.objects[i],t)) {
            double at = t+.6;
            *sphere = persistent(ObjectKind::SyndraSphere,goal,at,at+spell.duration,spell.radius);
            sphere->stage = SphereForming;
        }
        return;
    }
    p.cast = command;
    p.cast_start = t;
    p.cast_end = t+spell.cast;
    if (spell.cast > 0 && !mage_travel(id,slot,command)) p.motion = NOOP;
    if (id != ChampionId::Ekko || command != R) p.face = action.dir;
}

void Game::mage_passive(int i, Combat& combat, double& magic, int source) {
    auto& p = current.p[i];
    const auto& b = current.p[1-i];
    const auto& kit = config(i);
    double t = combat.t;
    if (kit.champion == ChampionId::Hwei) {
        const auto& lights = kit.abilities[WESlot];
        if (p.w_charges && p.boost_end > t) {
            --p.w_charges;
            magic += lights.damage;
            p.resource = std::min(kit.resource_max,p.resource+lights.fraction);
        }
        if (source < 0) return;
        bool marked = p.mark_kind == MarkKind::HweiSignature && p.mark_end > t;
        if (marked) {
            if (p.extra_damage == source) return;
            place(i,persistent(ObjectKind::HweiSignature,b.pos,t+.85,t+1,225.));
            p.mark_end = 0;
            p.mark_kind = MarkKind::None;
        } else {
            p.mark_end = t+4;
            p.mark_kind = MarkKind::HweiSignature;
            p.extra_damage = source;
        }
    } else if (kit.champion == ChampionId::Syndra && source >= 0 && ready(p.p_ready,t)) {
        if (p.stacks_end <= t) {
            p.stacks_end = t+kit.p_duration;
            p.extra_damage = source;
        } else if (p.extra_damage != source) {
            p.stacks_end = 0;
            p.p_ready = t+kit.p_cd;
            p.resource = std::min(kit.resource_max,p.resource+kit.p_mana);
            ++stats[PASSIVE_HIT];
        }
    } else if (kit.champion == ChampionId::Ekko && ready(p.p_ready,t)) {
        if (p.stacks_end <= t) p.stacks = 0;
        p.stacks_end = t+4;
        if (++p.stacks == 3) {
            p.stacks = 0;
            p.p_ready = t+kit.p_cd;
            magic += kit.p_damage;
            mage_speed(p,t,kit.p_duration,kit.p_speed);
            ++stats[PASSIVE_HIT];
            emit({Effect::SkillImpact,i,b.pos,p.pos,0,0,0,3,true,false,kit.p_damage,"ekko_passive"});
        }
    }
}

void Game::mage_basic(int i, Combat& combat, double& magic) {
    auto& p = current.p[i];
    const auto& b = current.p[1-i];
    const auto& kit = config(i);
    double t = combat.t;
    if (kit.champion == ChampionId::Ekko) {
        double health = hp_max(1-i,b,t);
        if (b.hp <= .30*health) magic += kit.abilities[WSlot].fraction*(health-b.hp);
        if (p.e_window > t && p.root <= t && p.aa_boost) {
            Vec from = p.pos;
            Vec direction = (b.pos-from).unit();
            p.pos = clamp(i,b.pos-direction*(config(i).pathing+config(1-i).pathing));
            p.trail_from = from;
            p.trail_to = p.pos;
            p.trail_cmd = E;
            p.trail_end = t+.35;
            p.e_window = 0;
            magic += kit.abilities[ESlot].damage;
            emit({Effect::SkillImpact,i,p.pos,from,0,0,0,2,true,false,0,"ekko_e"});
        }
    }
    mage_passive(i,combat,magic,-1);
}

void Game::resolve_mage(int i, Combat& combat) {
    auto& p = current.p[i];
    auto& b = current.p[1-i];
    const auto& kit = config(i);
    double t = combat.t;
    double enemy_radius = body(1-i,b,t);
    auto can_hit = [&](Vec at,double radius) {
        return combat.targetable(1-i) && (b.pos-at).norm2() <= (radius+enemy_radius)*(radius+enemy_radius);
    };
    auto impact = [&](Vec at, const char* kind, bool hit, int stage=0) {
        emit({Effect::SkillImpact,i,at,p.pos,0,0,0,stage,hit,false,0,kind});
    };
    auto strike = [&](double magic, int source, bool triggered=true) {
        if (triggered) mage_passive(i,combat,magic,source);
        combat.hit(i,0,magic);
    };
    auto& objects = current.objects[i];
    if (kit.champion == ChampionId::Ekko) {
        if (auto* echo = find_object(i,ObjectKind::EkkoEcho,t)) {
            echo->pos = echo->to = four_seconds_ago(i).pos;
            echo->end = t+2*c.dt();
        } else {
            place(i,persistent(ObjectKind::EkkoEcho,four_seconds_ago(i).pos,t,t+2*c.dt(),kit.body));
        }
    }
    if (p.mark_end <= t) p.mark_kind = MarkKind::None;
    if (p.stacks_end <= t && kit.champion == ChampionId::Ekko) p.stacks = 0;
    if (p.w_charges && p.boost_end <= t) {
        p.w_charges = 0;
        if (kit.champion == ChampionId::Syndra) p.w_ready = t+kit.abilities[WSlot].cooldown;
    }
    for (auto& object : objects) {
        if (object.kind == ObjectKind::None || object.end <= t || !ready(object.at,t)) continue;
        switch (object.kind) {
            case ObjectKind::HweiSignature: {
                bool hit = can_hit(object.pos,object.radius);
                if (hit) {
                    strike(kit.p_damage,QQSlot,false);
                    ++stats[PASSIVE_HIT];
                }
                impact(object.pos,"hwei_signature",hit);
                object = {};
                break;
            }
            case ObjectKind::HweiQW: {
                bool hit = can_hit(object.pos,object.radius);
                if (hit) {
                    const auto& spell = kit.abilities[QWSlot];
                    double missing = std::clamp(1-b.hp/hp_max(1-i,b,t),0.,1.);
                    bool vulnerable = locked(b,t) || b.root > t || b.hp <= .40*hp_max(1-i,b,t);
                    strike(spell.damage*(1+(vulnerable ? (spell.fraction-1)*missing : 0.)),QWSlot);
                    ++stats[Q1_HIT];
                }
                impact(object.pos,"hwei_qw",hit);
                object = {};
                break;
            }
            case ObjectKind::HweiQE: {
                const auto& spell = kit.abilities[QESlot];
                double length = (object.to-object.pos).norm();
                double traveled = std::clamp((t-object.at)*spell.speed,0.,length);
                double former = std::clamp((t-object.at-c.dt())*spell.speed,0.,length);
                Vec front = object.pos+object.dir*traveled;
                double reach = object.radius+enemy_radius;
                auto damage = [&](double amount) {
                    bool first_hit = object.stage == 0;
                    strike(amount,QESlot,first_hit);
                    if (first_hit) ++stats[Q1_HIT];
                    object.stage = 1;
                };
                if (!object.used && former < length && combat.targetable(1-i) &&
                    segment_dist2({},object.pos+object.dir*former-combat.old[1-i],front-b.pos) <= reach*reach) {
                    damage(spell.initial_damage);
                    object.used = true;
                }
                if (ready(object.next,t)) {
                    object.next += .25;
                    if (combat.targetable(1-i) && segment_dist2(b.pos,object.pos,front) <= reach*reach) {
                        damage(spell.damage*.25);
                        combat.slow(1-i,spell.fraction,.35);
                    }
                }
                break;
            }
            case ObjectKind::HweiWQ:
                if (segment_dist2(p.pos,object.pos,object.to) <= object.radius*object.radius)
                    mage_speed(p,t,.15,kit.abilities[WQSlot].fraction);
                break;
            case ObjectKind::HweiWW: {
                const auto& spell = kit.abilities[WWSlot];
                if (!ready(object.next,t)) break;
                object.next += .25;
                if ((p.pos-object.pos).norm2() <= object.radius*object.radius) {
                    p.shield_end = std::max(p.shield_end,t+1.);
                    p.shield_all = std::min(spell.damage,p.shield_all+spell.damage*.25/spell.duration);
                }
                break;
            }
            case ObjectKind::HweiEW: {
                const auto& spell = kit.abilities[EWSlot];
                if (!can_hit(object.pos,object.radius) || !visible(1-i,b,t)) break;
                auto shot = mage_shot(MissileKind::HweiEW,object.pos,(b.pos-object.pos).unit(),c.radius*3,
                    spell.speed,spell.line_width,spell.damage);
                shot.activate = t+.3;
                shot.tracking = true;
                if (launch(i,shot)) object = {};
                break;
            }
            case ObjectKind::HweiEE: {
                const auto& spell = kit.abilities[EESlot];
                Vec local = b.pos-object.pos;
                double excess_depth = std::max(0.,std::abs(local.dot(object.dir))-object.inner);
                double excess_width = std::max(0.,std::abs(local.cross(object.dir))-object.radius);
                bool hit = combat.targetable(1-i) && excess_depth*excess_depth+excess_width*excess_width <=
                    enemy_radius*enemy_radius;
                if (hit) {
                    strike(spell.damage,EESlot);
                    combat.pulled[1-i] = true;
                    combat.anchors[1-i] = object.pos;
                    combat.pull_speed[1-i] = 1800;
                    combat.slow(1-i,spell.fraction,spell.duration);
                }
                VisualEvent event{Effect::SkillImpact,i,object.pos,object.to,0,0,0,1,hit,false,0,"hwei_ee"};
                event.cast_zone = {ZoneKind::HweiEE,object.pos,object.dir,object.to,object.pos,object.radius,0,object.inner};
                emit(event);
                object = {};
                break;
            }
            case ObjectKind::HweiR: {
                const auto& spell = kit.abilities[RSlot];
                object.pos = object.to = b.pos;
                double progress = std::clamp((t-object.at)/spell.duration,0.,1.);
                object.radius = spell.inner+(spell.radius-spell.inner)*progress;
                double detonate = object.at+spell.duration;
                if (ready(object.next,t) && !ready(detonate,t)) {
                    object.next += .25;
                    if (can_hit(object.pos,object.radius)) {
                        strike(10.*.25,RSlot,!object.used);
                        object.used = true;
                        combat.slow(1-i,std::min(.60,(1+std::floor((t-object.at)/.5))*spell.fraction),.35);
                    }
                }
                if (ready(detonate,t)) {
                    bool hit = can_hit(object.pos,object.radius);
                    if (hit) strike(spell.damage,RSlot,!object.used);
                    impact(object.pos,"hwei_r",hit,2);
                    object = {};
                }
                break;
            }
            case ObjectKind::SyndraSphere:
                if (object.stage == SphereHeld) object.pos = p.pos;
                if (object.stage == SphereForming || object.stage == SphereThrown) {
                    bool thrown = object.stage == SphereThrown;
                    const auto& spell = kit.abilities[thrown ? WSlot : QSlot];
                    bool hit = can_hit(object.pos,object.radius);
                    if (hit) {
                        strike(spell.damage,thrown ? WSlot : QSlot);
                        if (thrown) combat.slow(1-i,spell.fraction,spell.duration);
                        if (!thrown) ++stats[Q1_HIT];
                    }
                    impact(object.pos,thrown ? "syndra_w" : "syndra_q",hit);
                    object.stage = SphereGround;
                    object.radius = 42;
                }
                break;
            case ObjectKind::EkkoW: {
                const auto& spell = kit.abilities[WSlot];
                if (can_hit(object.pos,object.radius)) combat.slow(1-i,.40,.10);
                if ((p.pos-object.pos).norm2() <= object.radius*object.radius) {
                    p.shield_all = std::max(p.shield_all,spell.damage);
                    p.shield_end = std::max(p.shield_end,t+2.);
                    bool hit = can_hit(object.pos,object.radius);
                    if (hit) combat.control(i,Effect::Stun,spell.duration);
                    impact(object.pos,"ekko_w",hit);
                    object = {};
                }
                break;
            }
            case ObjectKind::EkkoQ:
                if (can_hit(object.pos,object.radius))
                    combat.slow(1-i,kit.abilities[QSlot].fraction,.10);
                break;
            default:
                break;
        }
    }

    if (p.cast == NOOP || !ready(p.cast_end,t)) return;
    int command = std::exchange(p.cast,NOOP), slot = p.cast_variant;
    const auto& spell = kit.abilities[slot];
    Vec at = p.cast_target;
    auto area = [&](ObjectKind kind,Vec pos,double start,double duration,double radius) -> WorldObject* {
        return place(i,persistent(kind,pos,start,start+duration,radius));
    };
    auto fire = [&](MissileKind kind,double radius) {
        launch(i,mage_shot(kind,p.pos,p.cast_dir,spell.range,spell.speed,radius,spell.damage));
    };
    if (kit.champion == ChampionId::Hwei) {
        switch (slot) {
            case QQSlot: fire(MissileKind::HweiQQ,spell.inner); break;
            case QWSlot: area(ObjectKind::HweiQW,at,t+spell.duration,.15,spell.radius); break;
            case QESlot:
            case WQSlot:
                if (auto* object = area(slot == QESlot ? ObjectKind::HweiQE : ObjectKind::HweiWQ,
                        p.pos,t,spell.duration,spell.radius)) {
                    object->to = p.pos+p.cast_dir*spell.range;
                    object->dir = p.cast_dir;
                }
                break;
            case WWSlot: area(ObjectKind::HweiWW,at,t,spell.duration,spell.radius); break;
            case WESlot: p.w_charges = 3; p.boost_end = t+spell.duration; break;
            case EQSlot: fire(MissileKind::HweiEQ,spell.radius); break;
            case EWSlot: area(ObjectKind::HweiEW,at,t+.65,3,spell.radius); break;
            case EESlot: {
                if (auto* jaws = area(ObjectKind::HweiEE,at,t+spell.delay,.15,spell.radius)) {
                    jaws->dir = p.cast_dir;
                    jaws->inner = spell.inner;
                    jaws->to = p.pos;
                }
                break;
            }
            case RSlot: fire(MissileKind::HweiR,spell.line_width); break;
            default: break;
        }
        return;
    }
    if (kit.champion == ChampionId::Syndra) {
        if (command == E) {
            bool hit = combat.targetable(1-i) && in_cone(b.pos-p.pos,p.cast_dir,spell,enemy_radius);
            if (hit) {
                strike(spell.damage,ESlot);
                combat.control(i,Effect::Knockback,.22);
                combat.pulled[1-i] = true;
                combat.anchors[1-i] = clamp(1-i,b.pos+(b.pos-p.pos).unit()*185.);
                combat.pull_speed[1-i] = 1100.;
            }
            for (auto& sphere : objects) {
                if (!sphere_is(sphere,SphereGround,t) || !in_cone(sphere.pos-p.pos,p.cast_dir,spell,sphere.radius)) continue;
                double range = std::max(0.,1200.-(sphere.pos-p.pos).norm());
                if (launch(i,mage_shot(MissileKind::SyndraE,sphere.pos,(sphere.pos-p.pos).unit(),
                    range,spell.speed,spell.radius,spell.damage))) sphere = {};
            }
            VisualEvent event{Effect::SkillImpact,i,p.pos,p.pos,0,0,0,0,hit,false,0,"syndra_e"};
            event.cast_zone = {ZoneKind::SyndraE,p.pos,p.cast_dir,p.pos,p.pos+p.cast_dir*spell.range,
                spell.range,0,0,spell.angle};
            emit(event);
        } else if (command == R && combat.targetable(1-i)) {
            int count = 0;
            auto fire_sphere = [&](Vec from) {
                auto shot = mage_shot(MissileKind::SyndraR,from,(b.pos-from).unit(),c.radius*4,
                    spell.speed,spell.radius,spell.damage);
                shot.activate = t+count*.10;
                shot.tracking = true;
                if (!launch(i,shot)) return false;
                ++count;
                return true;
            };
            for (int j=0;j<3;++j) fire_sphere(p.pos+bearing(j*tau/3)*45);
            for (auto& sphere : objects) {
                if (count == 7) break;
                if (sphere_is(sphere,SphereGround,t) && fire_sphere(sphere.pos)) sphere = {};
            }
            impact(b.pos,"syndra_r",count>0,count);
        }
        return;
    }
    if (command == Q) {
        launch(i,mage_shot(MissileKind::EkkoQ,p.pos,p.cast_dir,spell.missile_range,spell.speed,spell.radius,spell.damage));
    }
    if (command == W) area(ObjectKind::EkkoW,at,t+3.,1.5,spell.radius);
    if (command == R) {
        Vec from = p.pos;
        p.pos = clamp(i,at);
        p.dash = false;
        p.motion = NOOP;
        p.trail_from = from;
        p.trail_to = p.pos;
        p.trail_cmd = R;
        p.trail_end = t+.35;
        combat.heal[i] += kit.p_heal+spell.fraction*p.extra_damage;
        bool hit = can_hit(p.pos,spell.radius);
        if (hit) strike(spell.damage,RSlot);
        emit({Effect::SkillImpact,i,p.pos,from,0,0,0,1,hit,false,spell.radius,"ekko_r"});
    }
}

void Game::resolve_mage_projectiles(int i, Combat& combat) {
    auto& p = current.p[i];
    auto& b = current.p[1-i];
    const auto& kit = config(i);
    double t = combat.t, radius = body(1-i,b,t);
    const auto& q = kit.abilities[QSlot];
    for (auto& shot : current.projectiles[i]) {
        auto kind = shot.kind;
        if (kind < MissileKind::HweiQQ || kind > MissileKind::EkkoQ || !ready(shot.activate,t)) continue;
        bool gear = kind == MissileKind::EkkoQ;
        if (gear && !shot.returning && shot.left <= eps) {
            shot.returning = true;
            shot.hit = false;
            shot.left = c.radius*4;
            shot.speed = q.return_speed;
            shot.radius = 100.;
            shot.damage = q.return_damage;
            shot.from = shot.pos;
        }
        if (kind == MissileKind::HweiEW) {
            shot.speed = std::min(hwei_ew_max_speed,kit.abilities[EWSlot].speed+(t-shot.activate)*hwei_ew_acceleration);
        }
        double step = std::min(shot.left,shot.speed*c.dt());
        if (shot.tracking || shot.returning) {
            Vec delta = (shot.returning ? p.pos : b.pos)-shot.pos;
            shot.to = shot.returning ? p.pos : b.pos;
            if (delta.norm2() > eps) shot.dir = delta.unit();
            step = std::min(step,delta.norm());
        }
        Vec next = shot.pos+shot.dir*step;
        double width = shot.radius+radius;
        bool hit = combat.targetable(1-i) && segment_dist2({},shot.pos-combat.old[1-i],next-b.pos) <= width*width;
        shot.left -= step;
        shot.pos = next;
        bool expire = shot.left <= eps || (shot.tracking && (shot.to-next).norm2() <= eps);
        auto strike = [&](double magic,int source) {
            mage_passive(i,combat,magic,source);
            combat.hit(i,0,magic);
        };
        auto impact = [&](Vec pos,int stage,bool hit,double amount) {
            emit({Effect::ProjectileImpact,i,pos,shot.from,0,0,0,stage,hit,false,amount,
                missile_names[static_cast<int>(kind)]});
        };
        if (gear) {
            if (hit && !shot.hit) {
                strike(shot.damage,QSlot);
                impact(b.pos,shot.returning ? 2 : 1,true,shot.damage);
                ++stats[Q1_HIT];
                shot.hit = true;
            }
            if (shot.returning) {
                if ((p.pos-next).norm2() <= eps || expire) shot = {};
            } else if (hit || expire) {
                shot.left = 0;
                shot.activate = t+q.duration;
                place(i,persistent(ObjectKind::EkkoQ,next,t,shot.activate,q.inner));
            }
            continue;
        }
        if (!hit && !expire) continue;
        switch (kind) {
            case MissileKind::HweiQQ: {
                const auto& spell = kit.abilities[QQSlot];
                double blast = spell.radius+radius;
                hit = combat.targetable(1-i) && (hit || (next-b.pos).norm2() <= blast*blast);
                if (hit) {
                    strike(spell.damage+spell.fraction*hp_max(1-i,b,t),QQSlot);
                    ++stats[Q1_HIT];
                }
                impact(next,1,hit,spell.radius);
                break;
            }
            case MissileKind::HweiEQ:
                if (hit) {
                    strike(shot.damage,EQSlot);
                    combat.control(i,Effect::Fear,kit.abilities[EQSlot].duration);
                    impact(b.pos,1,true,shot.radius);
                }
                break;
            case MissileKind::HweiEW:
                if (hit) {
                    strike(shot.damage,EWSlot);
                    combat.control(i,Effect::Root,kit.abilities[EWSlot].duration);
                    impact(b.pos,1,true,shot.radius);
                }
                break;
            case MissileKind::HweiR:
                if (hit) {
                    const auto& spell = kit.abilities[RSlot];
                    place(i,persistent(ObjectKind::HweiR,b.pos,t,t+spell.duration+c.dt(),spell.inner));
                    impact(b.pos,1,true,spell.inner);
                }
                break;
            case MissileKind::SyndraE:
            case MissileKind::SyndraR: {
                bool pushed = kind == MissileKind::SyndraE;
                if (hit) {
                    strike(shot.damage,pushed ? ESlot : RSlot);
                    if (pushed) combat.control(i,Effect::Stun,kit.abilities[ESlot].duration);
                }
                impact(next,1,hit,shot.radius);
                if (auto* sphere = sphere_slot(current.objects[i],t))
                    *sphere = persistent(ObjectKind::SyndraSphere,clamp(i,next),t,t+q.duration,42.);
                break;
            }
            default:
                break;
        }
        shot = {};
    }
}
