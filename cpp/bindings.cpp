#include "arena.hpp"
#include <cstddef>
#include <cstring>
#include <omp.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>
#include <string_view>

namespace py = pybind11;
using namespace arena;
using namespace pybind11::literals;
using Double = py::array_t<double,py::array::c_style | py::array::forcecast>;
using Int = py::array_t<int,py::array::c_style | py::array::forcecast>;

namespace {
Config read_config(const py::dict& d) {
    auto section = [&](const char* k) { return py::cast<py::dict>(d[k]); };
    auto number = [](const py::dict& s, const char* k) {
        double x = py::cast<double>(s[k]);
        if (!std::isfinite(x)) throw std::invalid_argument(k);
        return x;
    };
    auto a = section("arena"), s = section("stats"), f = section("flash");
    auto ranks = d.contains("ranks") ? section("ranks") : py::dict{};
    int level = py::cast<int>(d["level"]);
    if (level < 1 || level > 18) throw std::invalid_argument("expected level 1–18");
    auto rank = [&](const py::dict& sec, const char* key, const char* spell) {
        int i = py::cast<int>(ranks[spell])-1;
        auto seq = py::cast<std::vector<double>>(sec[key]);
        if (i < 0 || i >= int(seq.size()) || !std::isfinite(seq[i])) throw std::invalid_argument(spell);
        return seq[i];
    };
    double growth = (level-1)*(.7025+.0175*(level-1)), linear = (level-1)/17.;
    auto stat = [&](const char* base, const char* per_level) {
        return number(s,base)+growth*number(s,per_level);
    };
    Config c{};
    std::string champion = d.contains("champion") ? py::cast<std::string>(d["champion"]) : "aatrox";
    auto id = std::find(champion_names.begin(),champion_names.end(),champion);
    if (id == champion_names.end()) throw std::invalid_argument("unknown champion: "+champion);
    c.champion = static_cast<ChampionId>(id-champion_names.begin());
#define N(member, section, key) c.member = number(section,key)
#define RANK(member, section, key) c.member = rank(section,key,#section)
    N(radius,a,"radius"); N(spawn_min,a,"spawn_min"); N(spawn_max,a,"spawn_max");
    N(hz,a,"hz"); N(limit,a,"limit"); N(tail_seconds,a,"tail_seconds");
    c.decision_ticks = py::cast<int>(a["decision_ticks"]);
    c.delay_ticks = py::cast<int>(a["delay_ticks"]);
    c.hp = stat("hp","hp_growth"); c.hp5 = stat("hp5","hp5_growth"); c.ad = stat("ad","ad_growth");
    c.armor = stat("armor","armor_growth"); c.mr = stat("mr","mr_growth");
    c.as = number(s,"attack_speed")+growth*number(s,"attack_speed_ratio")*number(s,"attack_speed_growth");
    c.as_ratio = s.contains("attack_speed_ratio") ? number(s,"attack_speed_ratio") : c.as;
    N(windup,s,"windup"); N(speed,s,"speed"); N(aa_range,s,"attack_range"); N(body,s,"radius");
    N(pathing,s,"pathing_radius"); N(aa_leash,s,"attack_leash");
    c.select = s.contains("select_radius") ? number(s,"select_radius") : c.body;
    N(f_cd,f,"cooldown"); N(f_short,f,"short"); N(f_long,f,"long"); N(f_max,f,"max");
    if (c.body <= 0 || c.select <= 0 || c.radius <= c.body || c.spawn_min < 0 || c.spawn_max < c.spawn_min
        || c.spawn_max > 2*(c.radius-c.body) || c.hz <= 0 || c.hz > 1000 || c.limit <= 0
        || c.limit*c.hz > 1e7 || c.tail_seconds <= 0 || c.decision_ticks < 1 || c.delay_ticks < 0
        || c.delay_ticks > 10000 || c.hp <= 0 || c.as <= 0 || c.as_ratio <= 0 || c.speed <= 0 || c.f_cd <= 0)
        throw std::invalid_argument("invalid arena parameter range");
    if (c.champion != ChampionId::Aatrox) {
        auto resources = section("resource");
        std::string type = py::cast<std::string>(resources["type"]);
        auto index = std::find(resource_names.begin(),resource_names.end(),type);
        if (index == resource_names.end()) throw std::invalid_argument("unknown resource type: "+type);
        c.resource_type = static_cast<Resource>(index-resource_names.begin());
        auto optional = [&](const py::dict& data,const char* key,double fallback=0.) {
            return data.contains(key) ? number(data,key) : fallback;
        };
        N(resource_max,resources,"max"); N(resource_regen,resources,"regen");
        c.aa_missile_speed = optional(s,"missile_speed");
        c.followup_range = optional(s,"followup_range");
        if (c.resource_max <= 0 || c.resource_regen < 0 || c.resource_type == Resource::None ||
            c.aa_missile_speed < 0 || c.followup_range < 0 || c.pathing < 0 || c.windup <= 0 ||
            c.aa_range <= 0 || c.f_max < 0)
            throw std::invalid_argument("invalid resource or attack parameters");
        constexpr std::array spell_names{"q","w","e","r","hammer_q","hammer_w","hammer_e",
            "qq","qw","qe","wq","ww","we","eq","ew","ee"};
        auto read_ability = [&](int k) {
            auto data = section(spell_names[k]);
            auto& spell = c.abilities[k];
            auto is = [&](ChampionId champion,int slot) { return c.champion == champion && k == slot; };
            spell = {optional(data,"cooldown",1),optional(data,"cast"),optional(data,"cost"),optional(data,"range"),
                optional(data,"radius"),optional(data,"speed"),optional(data,"damage"),optional(data,"ad"),
                optional(data,"duration"),optional(data,"inner_radius"),optional(data,"fraction"),optional(data,"angle")};
            spell.bonus_ad = optional(data,"bonus_ad");
            // Existing checkpoint specs can omit fields previously fixed in the simulator.
            double empowered = is(ChampionId::Renekton,0) ? 180 : is(ChampionId::Renekton,2) ? 70
                : is(ChampionId::Irelia,1) ? 30 : is(ChampionId::Akali,3) ? 70 : 0;
            spell.empowered_damage = optional(data,"empowered_damage",empowered);
            spell.empowered_ad = optional(data,"empowered_ad",is(ChampionId::Irelia,1) ? 1.2 : 0);
            spell.return_damage = optional(data,"return_damage",is(ChampionId::Talon,1) ? 60 : spell.damage);
            spell.return_speed = optional(data,"return_speed",is(ChampionId::Ekko,0) ? 2300 : is(ChampionId::Talon,1) ? 3000
                : is(ChampionId::Talon,3) ? 4000 : is(ChampionId::Akali,3) ? 3000 : 0);
            spell.return_bonus_ad = optional(data,"return_bonus_ad");
            spell.charge_time = optional(data,"charge_time",is(ChampionId::Irelia,1) ? .75 : 0);
            spell.initial_damage = optional(data,"initial_damage");
            double delay = is(ChampionId::Hwei,15) ? .25 : is(ChampionId::Hwei,8) ? .5
                : is(ChampionId::Irelia,2) ? .25 : is(ChampionId::Talon,1) ? .7
                : is(ChampionId::Zed,3) ? .5 : is(ChampionId::Akali,3) ? 2.5 : 0.;
            spell.delay = optional(data,"delay",delay);
            spell.missile_range = optional(data,"missile_range",is(ChampionId::Ekko,0) ? 700 : 0);
            double width = is(ChampionId::Jayce,0) ? 70 : is(ChampionId::Hwei,3) ? 90 : is(ChampionId::Hwei,14) ? 30
                : is(ChampionId::Talon,3) ? 140 : 0;
            spell.line_width = optional(data,"line_width",width);
            spell.bonus_range = optional(data,"bonus_range");
            spell.range_multiplier = optional(data,"range_multiplier",1.);
            spell.empowered_radius = optional(data,"empowered_radius",is(ChampionId::Jayce,0) ? 250 : 0);
            spell.empowered_speed = optional(data,"empowered_speed",is(ChampionId::Jayce,0) ? 2350 : 0);
            spell.knockback = optional(data,"knockback",is(ChampionId::Jayce,6) ? 600 : 0);
            spell.mana_on_hit = optional(data,"mana_on_hit",is(ChampionId::Jayce,5) ? 15 : 0);
            spell.move_speed = optional(data,"move_speed",is(ChampionId::Ahri,3) ? 1200 : is(ChampionId::Camille,0) ? .30
                : is(ChampionId::Akali,2) ? 1500 : 0);
            spell.resists = optional(data,"resists",is(ChampionId::Jayce,3) ? 12 : 0);
            spell.repeat_damage = optional(data,"repeat_damage",is(ChampionId::Ahri,1) ? .40 : 0);
            if (is(ChampionId::Akali,2) && !data.contains("fraction")) spell.fraction = .30;
            if (is(ChampionId::Akali,3) && !data.contains("fraction")) spell.fraction = .30;
            if (is(ChampionId::Zed,2) && !data.contains("inner_radius")) spell.inner = 290;
            if (spell.cooldown <= 0 || spell.cast < 0 || spell.cost < 0 || spell.range < 0 || spell.radius < 0
                || spell.speed < 0 || spell.damage < 0 || spell.ad < 0 || spell.duration < 0 || spell.inner < 0
                || spell.fraction < 0 || spell.angle < 0 || spell.angle > tau || spell.bonus_ad < 0 ||
                spell.empowered_damage < 0 || spell.empowered_ad < 0 || spell.return_damage < 0 ||
                spell.return_speed < 0 || spell.return_bonus_ad < 0 || spell.charge_time < 0 || spell.initial_damage < 0 || spell.delay < 0 ||
                spell.missile_range < 0 || spell.line_width < 0 || spell.bonus_range < 0 ||
                spell.range_multiplier < 1 || spell.empowered_radius < 0 || spell.empowered_speed < 0 ||
                spell.knockback < 0 || spell.mana_on_hit < 0 || spell.move_speed < 0 || spell.resists < 0 ||
                spell.repeat_damage < 0)
                throw std::invalid_argument(std::string("invalid spell parameters: ")+spell_names[k]);
        };
        for (int k = 0; k < (c.champion == ChampionId::Jayce ? 7 : 4); ++k) read_ability(k);
        if (c.champion == ChampionId::Hwei) for (int k = 7; k < int(spell_names.size()); ++k) read_ability(k);
        auto passive = section("passive");
        c.p_cd = optional(passive,"cooldown",1);
        bool darius = c.champion == ChampionId::Darius;
        bool ekko = c.champion == ChampionId::Ekko;
        bool syndra = c.champion == ChampionId::Syndra;
        bool akali = c.champion == ChampionId::Akali;
        c.p_damage = optional(passive,"damage");
        if (darius && c.p_damage < 0) c.p_damage = 18;
        c.p_ad = optional(passive,"bonus_ad",darius ? .30 : 0);
        c.p_fraction = optional(passive,"fraction",c.champion == ChampionId::Irelia ? .144 : 0);
        c.p_duration = optional(passive,"duration",ekko ? 2.5 : syndra ? 4 : 0);
        c.p_mana = optional(passive,"mana",syndra ? 20 : 0);
        c.p_speed = optional(passive,"speed",ekko ? .60 : akali ? .40 : 0);
        c.armor_penetration = optional(passive,"armor_penetration");
        c.p_heal = optional(passive,"heal");
        c.p_range = optional(passive,"range",akali ? 500 : 0);
        c.r_size = optional(section("r"),"size",1);
        c.q_cd = c.abilities[0].cooldown; c.w_cd = c.abilities[1].cooldown;
        c.e_cd = c.abilities[2].cooldown; c.r_cd = c.abilities[3].cooldown;
        c.q_window = 3.5; c.q_recast = 1.5;
        c.w_range = std::max(1.,c.abilities[1].range); c.w_tether = 1;
        c.r_duration = std::max(1.,c.abilities[3].duration);
        c.e_short = c.abilities[2].range/2; c.e_long = c.abilities[2].range;
        if (c.p_cd <= 0 || c.r_size < 1 || c.armor_penetration < 0 || c.armor_penetration > 1 || c.p_heal < 0 ||
            c.p_ad < 0 || c.p_fraction < 0 || c.p_duration < 0 || c.p_mana < 0 || c.p_speed < 0)
            throw std::invalid_argument("invalid passive or ultimate parameters");
        return c;
    }
    auto p = section("passive"), q = section("q"), w = section("w"), e = section("e"), r = section("r");
    N(p_range,p,"extra_range"); N(p_heal,p,"heal"); N(p_reduce,p,"reduce"); N(p_sweet,p,"sweet_reduce");
    c.p_cd = number(p,"cd_start")+linear*(number(p,"cd_end")-number(p,"cd_start"));
    c.p_damage = number(p,"damage_start")+linear*(number(p,"damage_end")-number(p,"damage_start"));
    N(q_cast,q,"cast"); N(q_window,q,"window"); N(q_recast,q,"recast"); N(q_ramp,q,"ramp");
    RANK(q_cd,q,"cooldowns"); RANK(q_damage,q,"damage"); RANK(q_ad,q,"ad");
    N(q_sweet,q,"sweet_bonus"); N(q_air,q,"airborne");
    N(q1_length,q,"q1_length"); N(q1_width,q,"q1_width"); N(q1_sweet,q,"q1_sweet_depth");
    N(q2_back,q,"q2_back"); N(q2_front,q,"q2_front"); N(q2_back_width,q,"q2_back_width");
    N(q2_front_width,q,"q2_front_width"); N(q2_sweet,q,"q2_sweet_depth");
    N(q3_offset,q,"q3_offset"); N(q3_radius,q,"q3_radius"); N(q3_sweet,q,"q3_sweet_radius");
    c.q_circle_all = py::cast<bool>(q["circle_all"]);
    N(w_cast,w,"cast"); RANK(w_cd,w,"cooldowns"); RANK(w_damage,w,"damage"); RANK(w_slow,w,"slow");
    N(w_ad,w,"ad"); N(w_range,w,"range"); N(w_width,w,"half_width"); N(w_speed,w,"speed");
    N(w_tether,w,"tether"); N(w_back,w,"tether_back"); N(w_front,w,"tether_front");
    N(w_near,w,w.contains("tether_near_half_width") ? "tether_near_half_width" : "tether_half_width");
    N(w_far,w,w.contains("tether_far_half_width") ? "tether_far_half_width" : "tether_half_width");
    N(w_pull,w,"pull_speed"); N(w_lock,w,"pull_lock_min");
    RANK(e_cd,e,"cooldowns"); N(e_heal,e,"heal"); N(e_min,e,"min"); N(e_max,e,"max");
    N(e_short,e,"short"); N(e_long,e,"long"); N(e_speed,e,"speed");
    N(r_cast,r,"cast"); N(r_duration,r,"duration"); RANK(r_cd,r,"cooldowns"); RANK(r_speed,r,"speed");
    RANK(r_ad,r,"ad"); RANK(r_heal,r,"heal"); N(r_decay,r,"speed_decay"); N(r_interval,r,"decay_interval");
    N(r_size,r,"size");
#undef N
#undef RANK
    if (c.q_cd <= 0 || c.q_window <= c.q_cast || c.q_cast <= 0 || c.q2_front+c.q2_back <= 0 || c.w_cd <= 0
        || c.w_range <= 0 || c.w_speed <= 0 || c.w_tether <= 0 || c.w_pull <= 0 || c.e_cd <= 0
        || c.w_back < 0 || c.w_front <= 0 || c.w_near <= 0 || c.w_far < c.w_near
        || c.e_min < 0 || c.e_max < c.e_min || c.e_speed <= 0 || c.r_cd <= 0 || c.r_duration <= 0
        || c.r_cast <= 0 || c.r_interval <= 0 || c.p_cd <= 0 || c.f_cd <= 0) {
        throw std::invalid_argument("invalid arena parameter range");
    }
    return c;
}

std::vector<Config> read_configs(const py::object& source) {
    if (py::isinstance<py::dict>(source)) return {read_config(source.cast<py::dict>())};
    if (!py::isinstance<py::list>(source) && !py::isinstance<py::tuple>(source))
        throw std::invalid_argument("expected one spec dict or a list of spec dicts");
    auto seq = source.cast<py::sequence>();
    if (seq.size() == 0 || seq.size() > 256) throw std::invalid_argument("expected 1 to 256 specs");
    std::vector<Config> configs;
    for (auto value : seq) configs.push_back(read_config(value.cast<py::dict>()));
    const auto& first = configs.front();
    for (const auto& c : configs) {
        if (c.radius != first.radius || c.spawn_min != first.spawn_min || c.spawn_max != first.spawn_max
            || c.hz != first.hz || c.limit != first.limit || c.tail_seconds != first.tail_seconds
            || c.decision_ticks != first.decision_ticks || c.delay_ticks != first.delay_ticks)
            throw std::invalid_argument("matchup specs must share arena settings");
    }
    return configs;
}

py::tuple xy(Vec v) { return py::make_tuple(v.x,v.y); }
py::dict shapes(const Config& c, int i, Vec pos, Vec dir) {
    auto s = q_shape(c,i);
    auto world = [&](Vec v) { return xy(pos+dir*v.x+dir.left()*v.y); };
    if (s.circular) return py::dict("center"_a=world(s.center),"radius"_a=s.radius,"sweet_radius"_a=s.sweet_radius);
    py::list poly,sweet;
    for (auto v : s.poly) poly.append(world(v));
    for (auto v : s.sweet_poly) sweet.append(world(v));
    return py::dict("poly"_a=poly,"sweet"_a=sweet);
}
void add_rectangle(py::dict& data, Vec center, Vec dir, double half_width, double half_depth) {
    data["shape"] = "rectangle";
    data["width"] = half_width;
    data["half_width"] = half_width;
    data["depth"] = half_depth;
    data["half_depth"] = half_depth;
    Vec along = dir*half_depth, side = dir.left()*half_width;
    data["poly"] = py::make_tuple(xy(center-along-side),xy(center+along-side),
        xy(center+along+side),xy(center-along+side));
}
py::dict zone_snapshot(const Zone& z, int seat) {
    py::dict data("seat"_a=seat,"kind"_a=zone_names[static_cast<int>(z.kind)],"pos"_a=xy(z.pos),
        "dir"_a=xy(z.dir),"from"_a=xy(z.from),"to"_a=xy(z.to),"radius"_a=z.radius,
        "inner_radius"_a=z.inner,"angle"_a=z.angle,"left"_a=z.left);
    if (z.angle > 0) {
        data["shape"] = "cone";
        data["range"] = z.radius;
    }
    if (z.kind == ZoneKind::IreliaW) {
        data["shape"] = "capsule";
        data["range"] = (z.to-z.from).norm();
        data["width"] = z.radius;
        data["half_width"] = z.radius;
    }
    if (z.kind == ZoneKind::HweiEE) add_rectangle(data,z.pos,z.dir,z.radius,z.inner);
    return data;
}
py::dict describe(const VisualEvent& e) {
    constexpr std::array names{"aa_hit","passive_hit","q_impact","w_hit","w_escape","w_pull",
                              "e_cast","flash_cast","r_cast","heal","shield_absorb","shield_break",
                              "charm","stun","knockback","form_change","bloodrage","true_dmg",
                              "skill_impact","projectile_impact","armor_shred","fear","root"};
    py::dict data("type"_a=names[static_cast<int>(e.effect)],"seat"_a=e.seat,"pos"_a=xy(e.pos));
    switch(e.effect) {
        case Effect::Attack:
        case Effect::Passive:
            data["from"] = xy(e.to);
            data["target"] = xy(e.pos);
            data["physical"] = e.physical;
            data["magic"] = e.magic;
            data["passive_heal"] = e.heal;
            break;
        case Effect::QImpact:
            data["stage"] = e.stage;
            data["hit"] = e.hit;
            data["sweet"] = e.sweet;
            data["damage"] = e.physical;
            break;
        case Effect::WHit:
        case Effect::WEscape:
        case Effect::WPull:
            data["damage"] = e.physical;
            data["to"] = xy(e.to);
            break;
        case Effect::Dash:
        case Effect::Flash:
            data["from"] = xy(e.pos);
            data["to"] = xy(e.to);
            break;
        case Effect::Heal:
            data["amount"] = e.heal;
            break;
        case Effect::Ultimate:
            break;
        default:
            data["kind"] = e.kind;
            data["amount"] = e.amount;
            data["damage"] = e.amount;
            data["physical"] = e.physical;
            data["magic"] = e.magic;
            data["from"] = xy(e.to);
            data["to"] = xy(e.pos);
            data["target"] = xy(e.pos);
            data["hit"] = e.hit;
            data["stage"] = e.stage;
            data["sweet"] = e.sweet;
            break;
    }
    if (e.cast_zone.kind != ZoneKind::None) data["castZone"] = zone_snapshot(e.cast_zone,e.seat);
    return data;
}
py::dict player_timings(const Config& c, int form = 0) {
    double q = form ? c.abilities[4].cooldown : c.q_cd;
    double w = form ? c.abilities[5].cooldown : c.w_cd;
    double e = form ? c.abilities[6].cooldown : c.e_cd;
    return py::dict("q"_a=q,"q_recast"_a=c.q_recast,"w"_a=w,"e"_a=e,"r"_a=c.r_cd,
        "f"_a=c.f_cd,"p"_a=c.p_cd,"cc"_a=c.q_air,"tether"_a=c.w_tether);
}
py::dict snapshot(const Game& g) {
    py::list players, missiles, tethers, delayed, events, zones, objects;
    double t = g.now();
    auto left = [=](double until) { return std::max(0.,until-t); };
    const auto& visual = g.visual_state();
    for (int i=0;i<2;++i) {
        const auto& c = g.config(i);
        const auto& p = g.current.p[i];
        const auto& m = g.current.missile[i];
        const auto& w = g.current.tether[i];
        const auto& prev = g.delayed().p[i];
        const auto& other = g.current.p[1-i];
        double center_range = g.range(i,p,other,t,t), other_body = g.body(1-i,other,t);
        double body = g.body(i,p,t);
        bool legacy = c.champion == ChampionId::Aatrox;
        delayed.append(xy(prev.pos));
        py::dict d("pos"_a=xy(p.pos),"face"_a=xy(p.face),"velocity"_a=xy(p.velocity),"hp"_a=std::max(0.,p.hp),
            "ad"_a=g.ad(i,p,t),"ms"_a=g.ms(i,p,t),"ms_bonus"_a=g.ms_bonus(i,p,t),"cast"_a=p.cast,
            "cast_left"_a=left(p.cast_end),"cast_time"_a=p.cast == NOOP ? 0 : p.cast_end-p.cast_start,
            "q_stage"_a=p.q_stage+1,"q_window"_a=left(p.q_window),"q_recast"_a=left(p.q_next),
            "q_cd"_a=left(p.q_ready),"w_cd"_a=left(p.w_ready),"e_cd"_a=left(p.e_ready),"r_cd"_a=left(p.r_ready),
            "flash_cd"_a=left(p.flash_ready),"flash_used"_a=p.flash_used,
            "passive_cd"_a=left(p.p_ready),"aa_cd"_a=left(p.aa_ready),"aa_windup"_a=left(p.aa_windup),
            "aa_windup_total"_a=c.champion == ChampionId::Renekton && p.cast == W
                ? p.cast_end-p.cast_start : c.windup/g.attack_speed(i,p,t),
            "aa_empowered"_a=(p.aa_windup > t ? p.aa_empowered : legacy ? p.p_ready <= t+eps : p.aa_boost || p.w_charges),
            "r_left"_a=left(p.r_end),"cc"_a=left(p.cc),"slow"_a=left(p.slow),
            "pull"_a=p.pull || left(p.pull_lock) > 0,"dash"_a=p.dash,
            "radius"_a=c.body,"select_radius"_a=c.select*(body/c.body),"body"_a=body,
            "champion"_a=champion_names[static_cast<int>(c.champion)],"aa_range"_a=center_range,
            "aa_edge_range"_a=center_range-other_body);
        double buff_left = std::max({left(p.buff_end),left(p.boost_end),c.champion == ChampionId::Camille && p.q_stage ? left(p.q_window) : 0.});
        d["timings"] = player_timings(c,p.form);
        d["hp_max"] = g.hp_max(i,p,t);
        d["attack_speed"] = g.attack_speed(i,p,t);
        d["resource"] = p.resource;
        d["resource_max"] = c.resource_max;
        d["resource_type"] = resource_names[static_cast<int>(c.resource_type)];
        bool seen = g.visible(i,p,t);
        d["visible"] = seen; d["stealth"] = seen ? 0. : left(p.stealth);
        d["fear"] = left(p.fear); d["root"] = left(p.root); d["channel"] = left(p.channel);
        d["hwei_book"] = p.hwei_book;
        d["mark_kind"] = p.mark_end > t ? mark_names[int(p.mark_kind)] : "";
        d["mark_left"] = left(p.mark_end); d["mark_damage"] = p.mark_end > t ? p.mark_damage : 0.;
        d["r_recast"] = left(p.recast_r);
        if (c.champion == ChampionId::Ekko) {
            d["ekko_echo"] = xy(p.echo_pos);
            d["ekko_4s_heal"] = p.echo_heal;
        }
        d["shield_phys"] = p.shield_phys; d["shield_magic"] = p.shield_magic; d["shield_all"] = p.shield_all;
        d["form"] = p.form;
        d["alt_cds"] = py::dict("q"_a=left(p.alt_ready[0]),"w"_a=left(p.alt_ready[1]),"e"_a=left(p.alt_ready[2]));
        d["stacks"] = p.stacks;
        d["buff_active"] = buff_left > 0;
        d["buff_left"] = buff_left;
        d["q2_ready"] = c.champion == ChampionId::Camille && p.q_stage && p.q_next <= t+eps && p.q_window > t;
        d["untargetable"] = left(p.untargetable);
        d["wall_hang"] = left(p.wall_hang);
        d["cage"] = left(std::max(p.cage_end,p.caged_end));
        d["charm"] = left(p.charm); d["stun"] = left(p.stun); d["knockback"] = left(p.knockback);
        d["r_charges"] = p.r_charges; d["w_charges"] = p.w_charges;
        d["e_recast"] = left(p.e_window);
        d["attack_range_base"] = c.champion == ChampionId::Jayce && p.form ? c.followup_range : c.aa_range;
        d["armor_shred"] = left(p.shred_end);
        const auto& swing = visual.swings[i];
        if (swing.end > t)
            d["aa_swing"] = py::dict("start"_a=swing.start,"end"_a=swing.end,"left"_a=left(swing.end),
                                     "dir"_a=xy(swing.direction),"target"_a=xy(swing.target),
                                     "empowered"_a=swing.empowered,"hit"_a=swing.hit);
        if (legacy && p.cast == Q) d["q_zone"] = shapes(c,p.q_stage,p.pos,p.cast_dir);
        if (p.cast == W) d["w_aim"] = xy(p.cast_dir);
        if (legacy && p.impact_end > t) d["impact"] = shapes(c,p.impact_stage-1,p.impact_pos,p.impact_dir);
        if (p.trail_end > t)
            d["trail"] = py::dict("from"_a=xy(p.trail_from),"to"_a=xy(p.trail_to),"cmd"_a=p.trail_cmd,"left"_a=left(p.trail_end));
        players.append(d);
        if (m.left > 0)
            missiles.append(py::dict("seat"_a=i,"slot"_a=0,"kind"_a="aatrox_w","pos"_a=xy(m.pos),
               "dir"_a=xy(m.dir),"width"_a=c.w_width,"radius"_a=c.w_width,"returning"_a=false,"accelerated"_a=false,
               "from"_a=xy(p.pos),"to"_a=xy(m.pos+m.dir*m.left),"left"_a=m.left));
        const auto& projectiles = g.current.projectiles[i];
        for (int k=0;k<projectile_slots;++k) {
            const auto& shot = projectiles[k];
            if (shot.kind == MissileKind::None) continue;
            double width = shot.kind == MissileKind::JayceQ ? c.abilities[0].line_width : shot.radius;
            missiles.append(py::dict("seat"_a=i,"slot"_a=k,"kind"_a=missile_names[static_cast<int>(shot.kind)],
                "pos"_a=xy(shot.pos),"dir"_a=xy(shot.dir),"radius"_a=shot.radius,"width"_a=width,
                "returning"_a=shot.returning,"accelerated"_a=shot.accelerated,"from"_a=xy(shot.from),"to"_a=xy(shot.to),
                "left"_a=shot.left));
        }
        for (const auto& z : g.zones(g.current,i,t)) {
            if (z.kind == ZoneKind::None) continue;
            auto entry = zone_snapshot(z,i);
            if (z.kind == ZoneKind::AatroxTether) {
                py::list poly;
                for (auto v:tether_shape(c)) poly.append(xy(w.anchor+w.dir*v.x+w.dir.left()*v.y));
                entry["poly"] = poly;
            }
            zones.append(entry);
        }
        for (int slot = 0; slot < world_slots; ++slot) {
            const auto& o = g.current.objects[i][slot];
            if (o.kind == ObjectKind::None || o.end <= t) continue;
            py::dict entry("seat"_a=i,"slot"_a=slot,"kind"_a=object_names13[int(o.kind)],
                "pos"_a=xy(o.pos),"dir"_a=xy(o.dir),"to"_a=xy(o.to),"radius"_a=o.radius,
                "inner_radius"_a=o.inner,"left"_a=left(o.end),"activate"_a=left(o.at),"stage"_a=o.stage);
            if (o.kind == ObjectKind::HweiEE) add_rectangle(entry,o.pos,o.dir,o.radius,o.inner);
            objects.append(entry);
        }
        if (w.end > t) {
            py::list poly;
            for (auto v:tether_shape(c)) poly.append(xy(w.anchor+w.dir*v.x+w.dir.left()*v.y));
            double remaining = left(w.end);
            tethers.append(py::dict("seat"_a=i,"anchor"_a=xy(w.anchor),"poly"_a=poly,"left"_a=remaining,
                                   "progress"_a=std::clamp(1-remaining/c.w_tether,0.,1.)));
        }
    }
    for (const auto& event : visual.events) events.append(describe(event));
    const auto& first = g.config(0);
    return py::dict("t"_a=t,"tick"_a=g.clock.tick,"limit"_a=g.c.limit,"radius"_a=g.c.radius,
                    "hp_max"_a=first.hp,"done"_a=g.clock.done,"kill"_a=g.clock.kill,"score"_a=g.clock.score,
                    "players"_a=players,"missiles"_a=missiles,"tethers"_a=tethers,"delayed"_a=delayed,
                    "events"_a=events,"zones"_a=zones,"objects"_a=objects,"timings"_a=player_timings(first,g.current.p[0].form),
                    "champion"_a=champion_names[static_cast<int>(first.champion)]);
}

constexpr std::array<const char*,METRICS> stats_names{
    "q1_cast","q2_cast","q3_cast","q1_hit","q2_hit","q3_hit","q1_sweet","q2_sweet","q3_sweet",
    "qe","qflash","e_early","e_late","e_defense","e_other","w_cast","w_hit","w_pull","w_escape",
    "r_cast","r_time","r_hp","flash_offense","flash_defense","aa_hit","passive_hit"
};
constexpr int summary_size = METRICS+5;
constexpr std::array<const char*,SEAT_METRICS> seat_metric_names{
    "aa_hit","passive_hit","q_cast","w_cast","r_cast","kill","complete"
};

// Version 3 predates the three Fighter timers and Projectile::origin_t.
// An intervening build stored those fields under the same tag.
constexpr auto fighter_prefix = offsetof(Fighter,aa_self_lock);
constexpr auto fighter_suffix = offsetof(Fighter,mark_kind);
constexpr auto old_fighter_size = sizeof(Fighter)-(fighter_suffix-fighter_prefix);
constexpr auto old_projectile_size = offsetof(Projectile,origin_t);
constexpr auto old_frame_size = 2*(old_fighter_size+sizeof(Missile)+sizeof(Tether)
    +projectile_slots*old_projectile_size+world_slots*sizeof(WorldObject));
static_assert(fighter_suffix-fighter_prefix == 3*sizeof(double));
static_assert(old_projectile_size+sizeof(double) == sizeof(Projectile));
static_assert(sizeof(Frame) == old_frame_size+6*sizeof(double)+2*projectile_slots*sizeof(double));

void read_v3_frame(const char*& data, Frame& frame, const Game& game) {
    auto read = [&](void* dest,std::size_t bytes) {
        std::memcpy(dest,data,bytes);
        data += bytes;
    };
    frame = {};
    for (auto& p : frame.p) {
        auto* bytes = reinterpret_cast<char*>(&p);
        read(bytes,fighter_prefix);
        read(bytes+fighter_suffix,sizeof(Fighter)-fighter_suffix);
    }
    read(&frame.missile,sizeof(frame.missile));
    read(&frame.tether,sizeof(frame.tether));
    for (int seat=0;seat<2;++seat) {
        for (auto& shot : frame.projectiles[seat]) {
            read(&shot,old_projectile_size);
            if (shot.kind == MissileKind::AhriW)
                shot.origin_t = shot.expires-game.config(seat).abilities[1].duration;
            if (shot.kind == MissileKind::EkkoQ && !shot.returning && shot.left == 0) {
                // A stationary Timewinder was already waiting for its return.
                shot.accelerated = true;
                shot.expires = shot.activate;
                shot.origin_t = shot.expires-game.config(seat).abilities[0].duration;
            }
        }
    }
    read(&frame.objects,sizeof(frame.objects));
}

void summary(const Game& g, double* out) {
    std::copy(g.stats.begin(),g.stats.end(),out);
    out[METRICS] = g.now();
    out[METRICS+1] = g.clock.dist_sum/std::max(1,g.clock.tick);
    out[METRICS+2] = g.clock.tail_sum/std::max(1,std::min(g.clock.tick,int(g.distances.size())));
    out[METRICS+3] = g.clock.kill;
    double max0 = g.hp_max(0,g.current.p[0],g.now()), max1 = g.hp_max(1,g.current.p[1],g.now());
    out[METRICS+4] = (std::max(0.,g.current.p[0].hp)-std::max(0.,g.current.p[1].hp)*max0/max1)/max0;
    if (max0 == max1) out[METRICS+4] = (std::max(0.,g.current.p[0].hp)-std::max(0.,g.current.p[1].hp))/max0;
}

struct Duel {
    std::vector<Config> configs;
    Game g;
    Duel(const py::object& d,std::uint64_t seed) : configs(read_configs(d)),g(configs.front(),configs.back(),seed,true) {
        if (configs.size() > 2) throw std::invalid_argument("Duel expects a spec or an ordered pair");
    }
    py::tuple observe(int i, bool mirror, bool privileged = false) const {
        if (i<0 || i>1) throw std::invalid_argument("seat must be 0 or 1");
        py::array_t<float> o(obs_size);
        py::array_t<bool> m(8);
        g.observe(i,mirror,o.mutable_data(),m.mutable_data(),privileged);
        return py::make_tuple(o,m);
    }
    void scenario(std::array<std::array<double,2>,2> pos,std::array<double,2> hp) {
        for (int i=0;i<2;++i) {
            if (!std::isfinite(pos[i][0]) || !std::isfinite(pos[i][1]) || !std::isfinite(hp[i]))
                throw std::invalid_argument("non-finite scenario");
        }
        g.scenario({Vec{pos[0][0],pos[0][1]},Vec{pos[1][0],pos[1][1]}},hp);
    }
    void advance(std::array<std::array<double,3>,2> actions, std::array<bool,2> point, int ticks, std::array<bool,2> apply) {
        if (ticks <= 0 || ticks > 10000) throw std::invalid_argument("invalid tick count");
        std::array<Action,2> a;
        for (int i=0;i<2;++i) {
            const auto& x = actions[i];
            auto integer = [](double v,int max) {
                if (!(v>=0 && v<=max) || std::floor(v)!=v) throw std::invalid_argument("invalid discrete action");
                return int(v);
            };
            a[i] = point[i] ? g.point(integer(x[0],ATTACK_MOVE),{x[1],x[2]},i)
                            : g.action(i,integer(x[0],FLASH),integer(x[1],15),integer(x[2],1),false);
        }
        g.advance(a,ticks,apply);
    }
};
struct Batch {
    using Matchup = std::array<std::uint16_t,2>;
    std::vector<Config> configs;
    const Config& c;
    int n, threads;
    bool swap;
    std::vector<Game> games;
    std::vector<unsigned char> mirror;
    std::vector<Matchup> matchups;
    Batch(const py::object& d,int count,std::uint64_t seed,int workers,bool augment,bool swap_pair)
        : configs(read_configs(d)),c(configs.front()),n(count),threads(workers),swap(swap_pair) {
        if (n<1 || n>65536 || threads<1 || threads>256) throw std::invalid_argument("invalid batch size or thread count");
        games.reserve(n);
        mirror.resize(n);
        matchups.resize(n);
        for (int k=0;k<n;++k) {
            std::uint64_t game_seed = seed+0x61c8864680b583ebULL*k;
            auto pair = matchups[k] = assign(game_seed);
            games.emplace_back(configs[pair[0]],configs[pair[1]],game_seed,false);
            mirror[k] = augment ? ((games[k].clock.rng >> 61)&1)+1 : 0;
        }
    }
    Matchup assign(std::uint64_t seed) const {
        if (configs.size() == 1) return {0,0};
        auto sample = [](std::uint64_t x) {
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            return x ^ (x >> 31);
        };
        if (configs.size() == 2) {
            bool reverse = swap && (sample(seed+0x8cb92baa3f3d8dd7ULL)&1);
            return reverse ? Matchup{1,0} : Matchup{0,1};
        }
        return {std::uint16_t(sample(seed+0x8cb92baa3f3d8dd7ULL)%configs.size()),
                std::uint16_t(sample(seed+0xbadc0ffeed8eaa21ULL)%configs.size())};
    }
    void reset(int k, std::uint64_t seed) {
        auto pair = matchups[k] = assign(seed);
        auto& g = games[k];
        g.set_matchup(configs[pair[0]],configs[pair[1]]);
        g.reset(seed);
    }
    void seeds(const std::vector<std::uint64_t>& seeds) {
        if (seeds.size()!=games.size()) throw std::invalid_argument("expected one seed per environment");
        for (int k=0;k<n;++k) reset(k,seeds[k]);
    }
    py::tuple observe(bool privileged = false) const {
        py::array_t<float> o({n,2,obs_size});
        py::array_t<bool> m({n,2,8});
        auto* obs=o.mutable_data();
        auto* mask=m.mutable_data();
        {
            py::gil_scoped_release unlock;
            #pragma omp parallel for num_threads(threads) if(n>=64)
            for (int k=0;k<n;++k) for (int i=0;i<2;++i)
                games[k].observe(i,mirror[k]==2,obs+(2*k+i)*obs_size,mask+(2*k+i)*8,privileged);
        }
        return py::make_tuple(o,m);
    }
    py::tuple advance(const Int& actions,bool include_seat_stats) {
        if(actions.ndim()!=3 || actions.shape(0)!=n || actions.shape(1)!=2 || actions.shape(2)!=3)
            throw std::invalid_argument("expected action shape [env, seat, 3]");
        auto* a = actions.data();
        for (int j=0;j<2*n;++j) {
            if (a[3*j]<0 || a[3*j]>FLASH || a[3*j+1]<0 || a[3*j+1]>=16 || a[3*j+2]<0 || a[3*j+2]>=2)
                throw std::invalid_argument("action out of range");
        }
        py::array_t<bool> term(n);
        py::array_t<float> scores(n);
        py::array_t<double> stats({n,summary_size});
        py::array_t<double> per_seat;
        if (include_seat_stats) per_seat = py::array_t<double>({n,2,int(SEAT_METRICS)});
        auto* done=term.mutable_data();
        auto* score=scores.mutable_data();
        auto* metrics=stats.mutable_data();
        auto* seat_metrics=include_seat_stats ? per_seat.mutable_data() : nullptr;
        {
            py::gil_scoped_release unlock;
            #pragma omp parallel for num_threads(threads) if(n>=64)
            for (int k=0;k<n;++k) {
                auto& g=games[k];
                std::array<Action,2> b;
                for (int i=0;i<2;++i) {
                    const int* x=a+3*(2*k+i);
                    b[i]=g.action(i,x[0],x[1],x[2],mirror[k]==2);
                }
                g.advance(b,c.decision_ticks);
                done[k]=g.clock.done;
                score[k]=g.clock.score;
                double* row=metrics+k*summary_size;
                double* seat_rows = seat_metrics ? seat_metrics+k*2*SEAT_METRICS : nullptr;
                if (seat_rows) {
                    for (int i=0;i<2;++i) {
                        auto* seat = seat_rows+i*SEAT_METRICS;
                        std::fill_n(seat,SEAT_METRICS,0.);
                        if (done[k]) {
                            std::copy(g.seat_stats[i].begin(),g.seat_stats[i].end(),seat);
                            seat[SEAT_KILL] = g.clock.kill && g.current.p[1-i].hp <= 0;
                            seat[SEAT_COMPLETE] = g.seat_stats_complete;
                        }
                    }
                }
                if (g.clock.done) {
                    summary(g,row);
                    reset(k,g.clock.rng);
                    if(mirror[k]) mirror[k]=((g.clock.rng >> 62)&1)+1;
                } else std::fill(row,row+summary_size,0.);
            }
        }
        if (include_seat_stats) return py::make_tuple(term,scores,stats,per_seat);
        return py::make_tuple(term,scores,stats);
    }
    std::size_t bytes_per_game(std::size_t frame_size,bool with_seat_stats) const {
        return (c.delay_ticks+2)*frame_size+sizeof(Clock)+sizeof(Stats)
            +(with_seat_stats ? sizeof(SeatStats)+1 : 0)
            +c.tail_ticks()*sizeof(double)+sizeof(Game::recent_trail)+1+sizeof(Matchup);
    }
    static constexpr std::string_view state_magic = "LOLRL-native-4";
    static constexpr std::string_view v3_magic = "LOLRL-native-3";
    py::bytes state() const {
        std::string buffer(state_magic);
        buffer.resize(state_magic.size()+n*bytes_per_game(sizeof(Frame),true));
        char* p=buffer.data()+state_magic.size();
        auto write=[&](const auto* data,std::size_t count) {
            std::size_t bytes=sizeof(*data)*count;
            std::memcpy(p,data,bytes);
            p+=bytes;
        };
        for(int k=0;k<n;++k) {
            const auto& g=games[k];
            write(&g.current,1); write(&g.clock,1); write(&g.stats,1);
            write(&g.seat_stats,1);
            unsigned char complete = g.seat_stats_complete;
            write(&complete,1);
            write(g.history.data(),g.history.size()); write(g.distances.data(),g.distances.size());
            write(&g.recent_trail,1);
            write(&mirror[k],1);
            write(&matchups[k],1);
        }
        return py::bytes(buffer);
    }
    void load(const std::string& buffer) {
        bool v4 = buffer.compare(0,state_magic.size(),state_magic) == 0;
        bool v3 = buffer.compare(0,v3_magic.size(),v3_magic) == 0;
        auto matches_size = [&](std::size_t bytes) { return buffer.size() == state_magic.size()+n*bytes; };
        bool old_frames = v3 && matches_size(bytes_per_game(old_frame_size,false));
        auto stride = bytes_per_game(old_frames ? old_frame_size : sizeof(Frame),v4);
        if ((!v4 && !v3) || !matches_size(stride))
            throw std::invalid_argument("native arena state version or size mismatch");
        const char* p=buffer.data()+state_magic.size();
        for (int k=0;k<n;++k) {
            Matchup pair;
            std::memcpy(&pair,p+(k+1)*stride-sizeof(pair),sizeof(pair));
            if (pair[0] >= configs.size() || pair[1] >= configs.size())
                throw std::invalid_argument("native arena state matchup mismatch");
        }
        auto read=[&](auto* data,std::size_t count) {
            std::size_t bytes=sizeof(*data)*count;
            std::memcpy(data,p,bytes);
            p+=bytes;
        };
        for(int k=0;k<n;++k) {
            auto& g=games[k];
            Matchup pair;
            std::memcpy(&pair,p+stride-sizeof(pair),sizeof(pair));
            g.set_matchup(configs[pair[0]],configs[pair[1]]);
            auto read_frames = [&](Frame* frames,std::size_t count) {
                if (old_frames) {
                    for (std::size_t j=0;j<count;++j) read_v3_frame(p,frames[j],g);
                } else read(frames,count);
            };
            read_frames(&g.current,1);
            read(&g.clock,1);
            read(&g.stats,1);
            if (v4) {
                unsigned char complete;
                read(&g.seat_stats,1);
                read(&complete,1);
                g.seat_stats_complete = complete != 0;
            } else {
                g.seat_stats = {};
                g.seat_stats_complete = g.clock.tick == 0;
            }
            read_frames(g.history.data(),g.history.size());
            read(g.distances.data(),g.distances.size());
            read(&g.recent_trail,1);
            read(&mirror[k],1);
            read(&matchups[k],1);
        }
    }
};
}

PYBIND11_MODULE(_arena,m) {
    m.attr("OBS_SIZE")=obs_size;
    std::vector<std::string> fields;
    for(auto name:globals) fields.emplace_back(name);
    for(auto prefix:{"own_","enemy_"}) for(auto name:player_names) fields.push_back(std::string(prefix)+name);
    for(auto prefix:{"own_","enemy_"}) {
        for(auto name:object_names) fields.push_back(std::string(prefix)+name);
        fields.push_back(std::string(prefix)+"tether_left");
    }
    for(int i=0;i<8;++i) fields.push_back("last_"+std::to_string(i));
    for(auto name:{"last_dx","last_dy","last_len","move_dx","move_dy","move_x","move_y","aa_locked_passive"})
        fields.emplace_back(name);
    for (auto prefix : {"own_","enemy_"}) {
        for (auto name : extra_player_names) fields.push_back(std::string(prefix)+name);
        for (int slot=0;slot<projectile_slots;++slot) for (auto name : projectile_fields)
            fields.push_back(std::string(prefix)+"projectile_"+std::to_string(slot)+"_"+name);
        for (int slot=0;slot<zone_slots;++slot) for (auto name : zone_fields)
            fields.push_back(std::string(prefix)+"zone_"+std::to_string(slot)+"_"+name);
    }
    for (auto prefix : {"own_","enemy_"}) {
        for (auto name : roster13_player_fields) fields.push_back(std::string(prefix)+name);
        for (int slot=0;slot<observed_objects;++slot) for (auto name : world_object_fields)
            fields.push_back(std::string(prefix)+"world_object_"+std::to_string(slot)+"_"+name);
    }
    m.attr("OBS_NAMES")=py::cast(fields);
    m.attr("LEGACY_OBS_SIZE")=legacy_obs_size;
    m.attr("ROSTER6_OBS_SIZE")=roster6_obs_size;
    std::vector<std::string> names(stats_names.begin(),stats_names.end());
    for(auto name:{"duration","distance","tail_distance","kill","hp_diff"}) names.emplace_back(name);
    m.attr("METRIC_NAMES")=py::cast(names);
    m.attr("SEAT_METRIC_NAMES")=py::cast(seat_metric_names);
    m.def("q_hit",[](const py::dict& d,int i,double x,double y) {
        auto c=read_config(d);
        if(i<1 || i>3) throw std::invalid_argument("Q stage must be 1 to 3");
        return q_hit(c,i-1,{x,y},c.body);
    });
    m.def("attributes",[](const py::dict& d) {
        auto c=read_config(d);
        return py::dict("hp"_a=c.hp,"hp5"_a=c.hp5,"ad"_a=c.ad,"armor"_a=c.armor,"mr"_a=c.mr,"as"_a=c.as,
                        "windup"_a=c.windup,"passive_cd"_a=c.p_cd,"passive_damage"_a=c.p_damage);
    });
    py::class_<Duel>(m,"Duel")
        .def(py::init<const py::object&,std::uint64_t>(),"spec"_a,"seed"_a=0)
        .def("reset",[](Duel& v,std::uint64_t seed) { v.g.reset(seed); })
        .def("scenario",&Duel::scenario)
        .def("observe",[](const Duel& v,int i,bool mirror) { return v.observe(i,mirror); },"seat"_a,"mirror"_a=false)
        .def("observe_privileged",[](const Duel& v,int i,bool mirror) { return v.observe(i,mirror,true); },"seat"_a,"mirror"_a=false)
        .def("advance",&Duel::advance,"actions"_a,"points"_a=std::array<bool,2>{false,false},"ticks"_a=2,"apply"_a=std::array<bool,2>{true,true})
        .def("continue_tick",[](Duel& v) { v.g.continue_ticks(1); })
        .def("snapshot",[](const Duel& v) { return snapshot(v.g); })
        .def("stats",[](const Duel& v) {
            std::array<double,summary_size> data;
            summary(v.g,data.data());
            return data;
        });
    py::class_<Batch>(m,"Batch")
        .def(py::init<const py::object&,int,std::uint64_t,int,bool,bool>(),"spec"_a,"count"_a,"seed"_a=0,"threads"_a=8,"mirror"_a=true,"swap"_a=true)
        .def("seeds",&Batch::seeds)
        .def("observe",[](const Batch& v) { return v.observe(); })
        .def("observe_privileged",[](const Batch& v) { return v.observe(true); })
        .def("advance",&Batch::advance,"actions"_a,"seat_stats"_a=false)
        .def("state",&Batch::state)
        .def("restore",&Batch::load);
}
