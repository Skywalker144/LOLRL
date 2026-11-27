#include "arena.hpp"

namespace arena {
namespace {
double segment_dist2(Vec p, Vec a, Vec b) {
    Vec d = b-a;
    double f = d.norm2() > eps ? std::clamp((p-a).dot(d)/d.norm2(), 0., 1.) : 0.;
    return (p-(a+d*f)).norm2();
}
bool intersects(Vec p, const std::array<Vec,4>& poly, double radius) {
    bool inside = true;
    for (int i = 0; i < 4; ++i) {
        Vec a = poly[i], b = poly[(i+1)%4];
        inside &= (b-a).cross(p-a) >= -eps;
        if (radius > 0 && segment_dist2(p,a,b) <= radius*radius+eps) return true;
    }
    return inside;
}
std::array<Vec,4> trapezoid(double back, double front, double near_half, double far_half) {
    return {Vec{back,-near_half}, Vec{front,-far_half}, Vec{front,far_half}, Vec{back,near_half}};
}
double rem(double until, double now) { return std::max(0., until-now); }
bool ready(double until, double now) { return until <= now+eps; }
bool locked(const Fighter& p, double t) { return !ready(p.cc,t) || p.pull || !ready(p.pull_lock,t); }
}

Shape q_shape(const Config& c, int stage) {
    Shape s;
    if (stage == 0) {
        s.poly = trapezoid(0,c.q1_length,c.q1_width/2,c.q1_width/2);
        s.sweet_poly = trapezoid(c.q1_length-c.q1_sweet,c.q1_length,c.q1_width/2,c.q1_width/2);
    } else if (stage == 1) {
        double h0 = c.q2_back_width/2, h1 = c.q2_front_width/2;
        s.poly = trapezoid(-c.q2_back,c.q2_front,h0,h1);
        s.sweet_poly = trapezoid(c.q2_front-c.q2_sweet,c.q2_front,
                                 h1-(h1-h0)*c.q2_sweet/(c.q2_front+c.q2_back),h1);
    } else {
        s.circular = true;
        s.center = {c.q3_offset,0};
        s.radius = c.q3_radius;
        s.sweet_radius = c.q3_sweet;
    }
    return s;
}

int q_hit(const Config& c, int stage, Vec local, double radius) {
    Shape s = q_shape(c,stage);
    double sweet_extent = c.q_circle_all ? radius : 0;
    if (s.circular) {
        double distance = (local-s.center).norm();
        if (distance > s.radius+sweet_extent+eps) return 0;
        return distance <= s.sweet_radius+sweet_extent+eps ? 2 : 1;
    }
    if (!intersects(local,s.poly,radius)) return 0;
    return intersects(local,s.sweet_poly,sweet_extent) ? 2 : 1;
}

std::array<Vec,4> tether_shape(const Config& c) {
    return trapezoid(-c.w_back,c.w_front,c.w_near,c.w_far);
}

Game::Game(const Config& config, std::uint64_t seed, bool render)
    : c(config), history(c.delay_ticks+1), distances(c.tail_ticks()),
      visual(render ? std::make_unique<Visuals>() : nullptr) { reset(seed); }

double Game::random() {
    std::uint64_t z = (clock.rng += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return double((z ^ (z >> 31)) >> 11) * 0x1p-53;
}
Vec Game::clamp(Vec pos) const {
    double limit = c.radius-c.body;
    return pos.norm2() > limit*limit ? pos.unit()*limit : pos;
}
void Game::reset(std::uint64_t seed) {
    clock = {};
    clock.rng = seed;
    double angle = tau*random(), d = c.spawn_min + random()*(c.spawn_max-c.spawn_min);
    Vec p = bearing(angle)*(d/2);
    scenario({p*-1,p},{c.hp,c.hp});
}
void Game::scenario(std::array<Vec,2> positions, std::array<double,2> hp) {
    auto rng = clock.rng;
    clock = {};
    clock.rng = rng;
    current = {};
    stats = {};
    if (visual) {
        visual->events.clear();
        visual->swings = {};
    }
    for (int i = 0; i < 2; ++i) {
        auto& p = current.p[i];
        p.pos = clamp(positions[i]);
        p.face = (positions[1-i]-positions[i]).unit();
        p.hp = std::clamp(hp[i],0.,c.hp);
    }
    std::fill(history.begin(),history.end(),current);
    std::fill(distances.begin(),distances.end(),0.);
}
double Game::ms_bonus(const Fighter& p, double t) const {
    return p.r_end > t ? c.r_speed * std::pow(c.r_decay,std::floor((t-p.r_start+eps)/c.r_interval)) : 0.;
}
double Game::ms(const Fighter& p, double t) const {
    double v = c.speed*(1+ms_bonus(p,t))*(p.slow > t ? 1-c.w_slow : 1.);
    if (v > 490) return 230 + .5*v;
    if (v > 415) return 83 + .8*v;
    return v < 220 ? 110 + .5*v : v;
}
double Game::range(const Fighter& a, const Fighter& b, double t) const {
    return c.aa_range + (ready(a.p_ready,t) ? c.p_range : 0)
           + c.body*((a.r_end > t ? c.r_size : 1.) + (b.r_end > t ? c.r_size : 1.));
}
void Game::mask(int i, const Fighter& other, bool* out) const {
    std::fill(out,out+8,false);
    out[NOOP] = true;
    const auto& p = current.p[i];
    double t = now();
    if (clock.done || locked(p,t)) return;
    out[E] = ready(p.e_ready,t);
    out[FLASH] = !p.flash_used && ready(p.flash_ready,t);
    if (p.cast == Q || p.cast == W) return;
    out[MOVE] = true;
    if (p.cast != NOOP) return;
    double r = range(p,other,t);
    out[ATTACK] = !p.dash && p.aa_windup == 0 && ready(p.aa_ready,t) && (p.pos-other.pos).norm2() <= r*r;
    out[Q] = ready(p.q_ready,t) && (p.q_stage == 0 || ready(p.q_next,t));
    out[W] = ready(p.w_ready,t);
    out[R] = ready(p.r_ready,t);
}
Action Game::action(int i, int cmd, int direction, int distance, bool mirror) const {
    if (cmd < 0 || cmd > FLASH || direction < 0 || direction >= 16 || distance < 0 || distance >= 2)
        throw std::invalid_argument("action out of range");
    Vec x = delayed().p[1-i].pos-current.p[i].pos;
    x = x.norm2() > eps ? x.unit() : current.p[i].face;
    Vec rot = bearing(tau * direction / 16 * (mirror ? -1 : 1));
    double d = cmd == E ? (distance ? c.e_long : c.e_short)
                       : (distance ? c.f_long : c.f_short);
    return {cmd,x*rot.x+x.left()*rot.y,d,false,mirror ? (16-direction)%16 : direction,distance};
}
Action Game::point(int cmd, Vec target, int seat) const {
    if (cmd < 0 || cmd > ATTACK_MOVE || !std::isfinite(target.x) || !std::isfinite(target.y))
        throw std::invalid_argument("invalid point action");
    const auto& p = current.p[seat];
    Vec delta = target-p.pos;
    double d = delta.norm();
    return {cmd,d > eps ? delta*(1/d) : p.face,d,true,0,0};
}
bool Game::threatened(int i, double t) const {
    const auto& enemy = current.p[1-i];
    const auto& p = current.p[i];
    if (current.tether[1-i].end > t) return true;
    if (current.missile[1-i].left > 0 && (current.missile[1-i].pos-p.pos).norm() < 450) return true;
    Vec d = p.pos-enemy.pos;
    return enemy.cast == Q && q_hit(c,enemy.q_stage,{d.dot(enemy.cast_dir),enemy.cast_dir.cross(d)},c.body) != 0;
}
void Game::start_attack(int i, double t) {
    auto& p = current.p[i];
    p.aa_empowered = ready(p.p_ready,t);
    p.aa_windup = t+c.windup/c.as;
    p.aa_ready = t+1/c.as;
    p.face = (current.p[1-i].pos-p.pos).unit();
}
void Game::cast(int i, const Action& a, double t, const Mask& legal) {
    auto& p = current.p[i];
    p.last_cmd = a.cmd == CHASE || a.cmd == ATTACK_MOVE ? ATTACK : a.cmd == STOP ? NOOP : a.cmd;
    p.last_dir = a.dir_index;
    p.last_dist = a.dist_index;
    if (a.cmd == NOOP) return;
    if (a.cmd < STOP && !legal[a.cmd]) return;
    if (a.cmd >= STOP && !legal[MOVE]) return;
    if (a.cmd != ATTACK && a.cmd != CHASE && a.cmd != ATTACK_MOVE && p.aa_windup > 0) {
        p.aa_windup = 0;
        p.aa_ready = t;
    }
    if (a.cmd == MOVE || a.cmd == STOP || a.cmd == CHASE || a.cmd == ATTACK_MOVE) {
        p.motion = a.cmd == STOP ? NOOP : a.cmd == MOVE && a.point ? STOP : a.cmd;
        p.move = a.dir;
        bool has_goal = (a.cmd == MOVE && a.point) || a.cmd == ATTACK_MOVE;
        p.goal = has_goal ? clamp(p.pos+a.dir*a.distance) : p.pos;
        return;
    }
    if (a.cmd == ATTACK) {
        p.motion = NOOP;
        start_attack(i,t);
    } else if (a.cmd == E || a.cmd == FLASH) {
        double d = a.cmd == E ? std::clamp(a.distance,c.e_min,c.e_max) : std::clamp(a.distance,0.,c.f_max);
        Vec target = clamp(p.pos+a.dir*d);
        p.trail_from = p.pos;
        p.trail_to = target;
        p.trail_cmd = a.cmd;
        p.trail_end = t+.35;
        if (visual) visual->events.push_back({a.cmd == E ? Effect::Dash : Effect::Flash,i,p.pos,target});
        if (a.cmd == E) {
            p.e_ready = t+c.e_cd;
            p.aa_ready = t;
            p.dash_goal = target;
            p.dash = (target-p.pos).norm2() > eps;
            if (p.cast == Q) {
                ++stats[QE];
                ++stats[t-p.cast_start < c.q_cast/2 ? E_EARLY : E_LATE];
            } else ++stats[threatened(i,t) ? E_DEFENSE : E_OTHER];
        } else {
            ++stats[p.cast == Q || p.cast == W || !threatened(i,t) ? FLASH_OFFENSE : FLASH_DEFENSE];
            if (p.cast == Q) ++stats[QFLASH];
            p.flash_used = true;
            p.flash_ready = t+c.f_cd;
            if (p.dash) p.dash_goal = clamp(p.dash_goal+target-p.pos);
            p.pos = target;
        }
    } else {
        p.cast = a.cmd;
        p.cast_start = t;
        p.cast_dir = a.dir;
        if (a.cmd == Q) {
            p.motion = NOOP;
            p.face = a.dir;
            p.cast_end = t+c.q_cast;
            p.q_next = t+c.q_recast;
            p.q_window = t+c.q_window;
            ++stats[Q1_CAST+p.q_stage];
        } else if (a.cmd == W) {
            p.motion = NOOP;
            p.face = a.dir;
            p.cast_end = t+c.w_cast;
            p.w_ready = t+c.w_cd;
            ++stats[W_CAST];
        } else {
            p.cast_end = t+c.r_cast;
            p.r_ready = t+c.r_cd;
            ++stats[R_CAST];
            stats[R_TIME] += t;
            stats[R_HP] += p.hp/c.hp;
        }
    }
}
void Game::advance(const std::array<Action,2>& actions, int ticks, std::array<bool,2> apply) {
    if (clock.done) return;
    if (visual) visual->events.clear();
    double t = now();
    std::array<Mask,2> legal;
    for (int i = 0; i < 2; ++i) mask(i,current.p[1-i],legal[i].data());
    for (int i = 0; i < 2; ++i) if (apply[i]) cast(i,actions[i],t,legal[i]);
    tick();
    continue_ticks(ticks-1);
}
void Game::continue_ticks(int ticks) {
    for (int k = 0; k < ticks && !clock.done; ++k) {
        if (visual) visual->events.clear();
        tick();
    }
}

void Game::tick() {
    ++clock.tick;
    double t = now(), before = t-c.dt();
    std::array<Vec,2> old{};
    for (int i = 0; i < 2; ++i) old[i] = current.p[i].pos;
    for (int i = 0; i < 2; ++i) {
        auto& p = current.p[i];
        auto& b = current.p[1-i];
        if (p.pull) {
            Vec d = p.pull_goal-p.pos;
            double step = c.w_pull*c.dt();
            p.pull = d.norm2() > (step+eps)*(step+eps);
            p.pos = p.pull ? p.pos+d.unit()*step : p.pull_goal;
        } else if (locked(p,before)) {
            p.dash = false;
        } else if (p.dash) {
            Vec d = p.dash_goal-p.pos;
            double step = c.e_speed*c.dt();
            p.dash = d.norm2() > (step+eps)*(step+eps);
            p.pos = p.dash ? p.pos+d.unit()*step : p.dash_goal;
        } else if ((p.cast == NOOP || p.cast == R) && p.aa_windup == 0 && p.motion != NOOP) {
            Vec target = p.motion == CHASE ? old[1-i] : p.goal;
            Vec d = target-p.pos;
            double step = ms(p,before)*c.dt();
            bool seeks_attack = p.motion == CHASE || p.motion == ATTACK_MOVE;
            if (seeks_attack && (old[1-i]-p.pos).norm() <= range(p,b,before)) {
                if (p.cast == NOOP && ready(p.aa_ready,before)) start_attack(i,before);
            } else {
                if (p.motion == MOVE) d = p.move*step;
                if (d.norm2() > eps) p.face = d.unit();
                p.pos = clamp(p.pos+(d.norm2() > step*step ? p.face*step : d));
            }
        }
    }
    auto& a = current.p[0];
    auto& b = current.p[1];
    Vec separation = b.pos-a.pos;
    if (a.r_end <= t && b.r_end <= t && separation.norm2() < 4*c.pathing*c.pathing) {
        Vec diff = (separation.norm2() > eps ? separation.unit() : a.face)*(c.pathing-separation.norm()/2);
        a.pos = clamp(a.pos-diff);
        b.pos = clamp(b.pos+diff);
    }

    std::array<double,2> damage{}, heal{}, airborne{};
    std::array<bool,2> pulled{};
    std::array<Vec,2> anchors{};
    auto hit = [&](int i, double physical, double magic, double passive_heal, bool sweet) {
        auto& p = current.p[i];
        double total = physical*mit(c.armor)+magic*mit(c.mr);
        damage[1-i] += total;
        heal[i] += (c.e_heal*total+passive_heal)*(1+(p.r_end > t ? c.r_heal : 0));
        p.p_ready = std::max(t,p.p_ready-(sweet ? c.p_sweet : c.p_reduce));
    };
    for (int i = 0; i < 2; ++i) {
        auto& p = current.p[i];
        if (p.cast == R && ready(p.cast_end,t)) {
            p.r_start = t;
            p.r_end = t+c.r_duration;
            p.cast = NOOP;
            if (visual) visual->events.push_back({Effect::Ultimate,i,p.pos});
        }
    }
    for (int i = 0; i < 2; ++i) {
        auto& p = current.p[i];
        auto& other = current.p[1-i];
        auto& missile = current.missile[i];
        auto& tether = current.tether[i];
        p.velocity = (p.pos-old[i])*c.hz;
        if (p.cast == Q && ready(p.cast_end,t)) {
            Vec d = other.pos-p.pos;
            int stage = p.q_stage;
            int q_result = q_hit(c,stage,{d.dot(p.cast_dir),p.cast_dir.cross(d)},c.body*(other.r_end > t ? c.r_size : 1));
            bool sweet = q_result == 2;
            double raw = (c.q_damage+c.q_ad*ad(p,t))*(1+c.q_ramp*stage)*(1+(sweet ? c.q_sweet : 0));
            if (q_result) {
                hit(i,raw,0,0,sweet);
                ++stats[Q1_HIT+stage];
                if (sweet) {
                    ++stats[Q1_SWEET+stage];
                    airborne[1-i] = t+c.q_air;
                }
            }
            if (visual) {
                double center = stage == 0 ? c.q1_length/2 : stage == 1 ? (c.q2_front-c.q2_back)/2 : c.q3_offset;
                Vec impact = q_result ? other.pos : p.pos+p.cast_dir*center;
                visual->events.push_back({Effect::QImpact,i,impact,{},q_result ? raw*mit(c.armor) : 0,
                                          0,0,stage+1,q_result != 0,sweet});
            }
            p.impact_pos = p.pos;
            p.impact_dir = p.cast_dir;
            p.impact_stage = stage+1;
            p.impact_end = t+.15;
            p.cast = NOOP;
            if (++p.q_stage == 3) {
                p.q_stage = 0;
                p.q_window = 0;
                p.q_ready = t+c.q_cd;
            }
        }
        if (p.cast != Q && p.q_stage && ready(p.q_window,t)) {
            p.q_ready = p.q_window+c.q_cd;
            p.q_window = 0;
            p.q_stage = 0;
        }
        if (p.aa_windup > 0 && ready(p.aa_windup,t)) {
            p.aa_windup = 0;
            double r = c.aa_range + (p.aa_empowered ? c.p_range : 0) + c.aa_leash
                + c.body*((p.r_end > t ? c.r_size : 1.)+(other.r_end > t ? c.r_size : 1.));
            bool connected = (other.pos-p.pos).norm2() <= r*r;
            if (visual) visual->swings[i] = {p.face,other.pos,t,t+.32,p.aa_empowered,connected};
            if (connected) {
                double magic = p.aa_empowered ? c.p_damage*c.hp : 0.;
                if (p.aa_empowered) {
                    p.p_ready = t+c.p_cd;
                    ++stats[PASSIVE_HIT];
                }
                ++stats[AA_HIT];
                double physical = ad(p,t), passive_heal = magic*mit(c.mr)*c.p_heal;
                hit(i,physical,magic,passive_heal,false);
                if (visual) visual->events.push_back({p.aa_empowered ? Effect::Passive : Effect::Attack,i,other.pos,p.pos,
                    physical*mit(c.armor),magic*mit(c.mr),passive_heal*(1+(p.r_end > t ? c.r_heal : 0))});
            }
        }
        double w_damage = c.w_damage+c.w_ad*ad(p,t);
        if (tether.end > 0) {
            Vec d = other.pos-tether.anchor;
            double x = d.dot(tether.dir), y = tether.dir.cross(d);
            if (!intersects({x,y},tether_shape(c),0.)) {
                tether.end = 0;
                ++stats[W_ESCAPE];
                if (visual) visual->events.push_back({Effect::WEscape,i,other.pos,tether.anchor});
            } else if (ready(tether.end,t)) {
                tether.end = 0;
                pulled[1-i] = true;
                anchors[1-i] = tether.anchor;
                hit(i,w_damage,0,0,false);
                ++stats[W_PULL];
                if (visual) visual->events.push_back({Effect::WPull,i,other.pos,tether.anchor,w_damage*mit(c.armor)});
            }
        }
        if (missile.left > 0) {
            double step = std::min(missile.left,c.w_speed*c.dt());
            Vec next = missile.pos+missile.dir*step;
            // Relative sweep accounts for a moving target within the same tick.
            double radius = c.w_width+c.body*(other.r_end > t ? c.r_size : 1.);
            if (segment_dist2({},missile.pos-old[1-i],next-other.pos) <= radius*radius) {
                hit(i,w_damage,0,0,false);
                missile.left = 0;
                other.slow = t+c.w_tether;
                tether = {other.pos,missile.dir,t+c.w_tether};
                ++stats[W_HIT];
                if (visual) visual->events.push_back({Effect::WHit,i,other.pos,p.pos,w_damage*mit(c.armor)});
            } else {
                missile.pos = next;
                missile.left -= step;
            }
        }
        if (p.cast == W && ready(p.cast_end,t)) {
            missile = {p.pos,p.cast_dir,c.w_range};
            p.cast = NOOP;
        }
    }
    for (int i = 0; i < 2; ++i) {
        auto& p = current.p[i];
        if (pulled[i]) {
            p.pull_goal = anchors[i];
            p.pull = (anchors[i]-p.pos).norm2() > eps;
            p.pull_lock = t+c.w_lock;
            p.dash = false;
            if (p.aa_windup > 0) p.aa_ready = t;
            p.aa_windup = 0;
        }
        if (airborne[i] > 0) {
            p.cc = std::max(p.cc,airborne[i]);
            p.dash = false;
            if (p.aa_windup > 0) p.aa_ready = t;
            p.aa_windup = 0;
        }
        // Cross-seat damage is simultaneous. Healing cannot revive a lethal hit.
        p.hp -= damage[i];
        if (p.hp > 0) {
            double effective = std::min(c.hp-p.hp,heal[i]);
            if (visual && effective > eps) visual->events.push_back({Effect::Heal,i,p.pos,{},0,0,effective});
            p.hp = std::min(c.hp,p.hp+heal[i]+c.hp5*c.dt()/5);
        }
    }
    double distance = (b.pos-a.pos).norm();
    double& sample = distances[(clock.tick-1)%distances.size()];
    clock.tail_sum += distance-sample;
    sample = distance;
    clock.dist_sum += distance;
    clock.kill = a.hp <= 0 || b.hp <= 0;
    clock.done = clock.kill || ready(c.limit,t);
    if (clock.done) {
        double h0 = std::max(0.,a.hp), h1 = std::max(0.,b.hp);
        clock.score = h0 == h1 ? .5 : h0 > h1 ? 1. : 0.;
    }
    history[clock.tick%history.size()] = current;
}

void Game::observe(int i, bool mirror, float* out, bool* legal) const {
    const auto& past = delayed();
    const auto& p = current.p[i];
    const auto& b = past.p[1-i];
    double t = now(), old = history_now(), sign = mirror ? -1 : 1;
    Vec delta = b.pos-p.pos, x = delta.norm2() > eps ? delta.unit() : p.face;
    auto put = [&](double z) { *out++ = float(z == 0 ? 0 : z); };
    auto vec = [&](Vec v, double scale) { put(x.dot(v)/scale); put(x.cross(v)*sign/scale); };
    double r = c.aa_range + (ready(p.p_ready,t) ? c.p_range : 0)
               + c.body*((p.r_end > t ? c.r_size : 1.) + (b.r_end > old ? c.r_size : 1.));
    put(delta.norm()/c.radius);
    put(p.face.cross(x)*sign);
    put(p.face.dot(x));
    vec(p.pos*-1,c.radius);
    put((c.radius-c.body-p.pos.norm())/c.radius);
    put(rem(c.limit,t)/c.limit);
    put((t-old)/c.limit);
    put(r/c.radius);
    auto fighter = [&](const Fighter& f, double time, bool own) {
        put(f.hp/c.hp);
        vec(f.velocity,c.speed);
        vec(f.face,1.);
        put(f.cast/7.);
        double left = rem(f.cast_end,time);
        put(left);
        put(f.cast ? std::clamp(1-left/(f.cast_end-f.cast_start),0.,1.) : 0.);
        vec(f.cast ? f.cast_dir : Vec{},1.);
        put(rem(f.aa_ready,time));
        put(rem(f.aa_windup,time));
        put(rem(f.q_ready,time)/c.q_cd);
        put(f.q_stage/2.);
        put(rem(f.q_window,time)/c.q_window);
        put(rem(f.q_next,time));
        put(rem(f.w_ready,time)/c.w_cd);
        put(rem(f.e_ready,time)/c.e_cd);
        put(rem(f.r_ready,time)/c.r_cd);
        put(rem(f.flash_ready,time)/c.f_cd);
        put(rem(f.p_ready,time)/c.p_cd);
        put(rem(f.r_end,time)/c.r_duration);
        put(ms_bonus(f,time));
        put(rem(f.cc,time));
        put(rem(f.slow,time));
        put(f.pull || !ready(f.pull_lock,time));
        put(f.dash);
        put(f.flash_used);
        vec(own && f.dash ? f.dash_goal-f.pos : Vec{},c.radius);
        vec(f.pull ? f.pull_goal-f.pos : Vec{},c.radius);
        put(own ? f.motion/9. : 0.);
        put(ms(f,time)/c.speed);
    };
    fighter(p,t,true);
    fighter(b,old,false);
    auto objects = [&](const Frame& fr, int j, double time) {
        const auto& m = fr.missile[j];
        const auto& w = fr.tether[j];
        bool missile_active = m.left > 0;
        bool tether_active = w.end > time;
        put(missile_active);
        vec(missile_active ? m.pos-p.pos : Vec{},c.radius);
        vec(missile_active ? m.dir : Vec{},1.);
        put(m.left/c.w_range);
        put(tether_active);
        vec(tether_active ? w.anchor-p.pos : Vec{},c.radius);
        vec(tether_active ? w.dir : Vec{},1.);
        put(rem(w.end,time)/c.w_tether);
    };
    objects(current,i,t);
    objects(past,1-i,old);
    for (int cmd = 0; cmd < 8; ++cmd) put(p.last_cmd == cmd);
    bool directed = p.last_cmd == MOVE || p.last_cmd == Q || p.last_cmd == W || p.last_cmd == E || p.last_cmd == FLASH;
    put(directed ? std::cos(tau*p.last_dir/16) : 0.);
    put(directed ? std::sin(tau*p.last_dir/16)*sign : 0.);
    put((p.last_cmd == E || p.last_cmd == FLASH) ? p.last_dist : 0);
    vec(p.motion == MOVE ? p.move : Vec{},1.);
    vec(p.motion == STOP ? p.goal-p.pos : Vec{},c.radius);
    put(p.aa_empowered && p.aa_windup > 0);
    mask(i,b,legal);
    legal[ATTACK] = !clock.done && !locked(p,t) && p.cast == NOOP && !p.dash
                    && p.aa_windup == 0 && ready(p.aa_ready,t) && delta.norm2() <= r*r;
}
}
