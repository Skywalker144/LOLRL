#include "arena.hpp"
#include <cstring>
#include <omp.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>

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
    auto a = section("arena"), s = section("stats"), p = section("passive"), q = section("q"),
        w = section("w"), e = section("e"), r = section("r"), f = section("flash"), ranks = section("ranks");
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
#define N(member, section, key) c.member = number(section,key)
#define RANK(member, section, key) c.member = rank(section,key,#section)
    N(radius,a,"radius"); N(spawn_min,a,"spawn_min"); N(spawn_max,a,"spawn_max");
    N(hz,a,"hz"); N(limit,a,"limit"); N(tail_seconds,a,"tail_seconds");
    c.decision_ticks = py::cast<int>(a["decision_ticks"]);
    c.delay_ticks = py::cast<int>(a["delay_ticks"]);
    c.hp = stat("hp","hp_growth"); c.hp5 = stat("hp5","hp5_growth"); c.ad = stat("ad","ad_growth");
    c.armor = stat("armor","armor_growth"); c.mr = stat("mr","mr_growth");
    c.as = number(s,"attack_speed")+growth*number(s,"attack_speed_ratio")*number(s,"attack_speed_growth");
    N(windup,s,"windup"); N(speed,s,"speed"); N(aa_range,s,"attack_range"); N(body,s,"radius");
    N(pathing,s,"pathing_radius"); N(aa_leash,s,"attack_leash");
    c.select = s.contains("select_radius") ? number(s,"select_radius") : c.body;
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
    N(r_size,r,"size"); N(f_cd,f,"cooldown"); N(f_short,f,"short"); N(f_long,f,"long"); N(f_max,f,"max");
#undef N
#undef RANK
    if (c.body <= 0 || c.select <= 0 || c.radius <= c.body || c.spawn_min < 0 || c.spawn_max < c.spawn_min
        || c.spawn_max > 2*(c.radius-c.body) || c.hz <= 0 || c.hz > 1000 || c.limit <= 0
        || c.limit*c.hz > 1e7 || c.tail_seconds <= 0 || c.decision_ticks < 1 || c.delay_ticks < 0
        || c.delay_ticks > 10000 || c.hp <= 0 || c.as <= 0 || c.speed <= 0 || c.q_cd <= 0
        || c.q_window <= c.q_cast || c.q_cast <= 0 || c.q2_front+c.q2_back <= 0 || c.w_cd <= 0
        || c.w_range <= 0 || c.w_speed <= 0 || c.w_tether <= 0 || c.w_pull <= 0 || c.e_cd <= 0
        || c.w_back < 0 || c.w_front <= 0 || c.w_near <= 0 || c.w_far < c.w_near
        || c.e_min < 0 || c.e_max < c.e_min || c.e_speed <= 0 || c.r_cd <= 0 || c.r_duration <= 0
        || c.r_cast <= 0 || c.r_interval <= 0 || c.p_cd <= 0 || c.f_cd <= 0) {
        throw std::invalid_argument("invalid arena parameter range");
    }
    return c;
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
py::dict describe(const VisualEvent& e) {
    constexpr std::array names{"aa_hit","passive_hit","q_impact","w_hit","w_escape","w_pull",
                              "e_cast","flash_cast","r_cast","heal"};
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
    }
    return data;
}
py::dict snapshot(const Game& g) {
    py::list players, missiles, tethers, delayed, events;
    double t = g.now();
    auto left = [=](double until) { return std::max(0.,until-t); };
    const auto& visual = g.visual_state();
    for (int i=0;i<2;++i) {
        const auto& p = g.current.p[i];
        const auto& m = g.current.missile[i];
        const auto& w = g.current.tether[i];
        const auto& prev = g.delayed().p[i];
        delayed.append(xy(prev.pos));
        py::dict d("pos"_a=xy(p.pos),"face"_a=xy(p.face),"velocity"_a=xy(p.velocity),"hp"_a=std::max(0.,p.hp),
            "ad"_a=g.ad(p,t),"ms"_a=g.ms(p,t),"ms_bonus"_a=g.ms_bonus(p,t),"cast"_a=p.cast,
            "cast_left"_a=left(p.cast_end),"cast_time"_a=p.cast == NOOP ? 0 : p.cast_end-p.cast_start,
            "q_stage"_a=p.q_stage+1,"q_window"_a=left(p.q_window),"q_recast"_a=left(p.q_next),
            "q_cd"_a=left(p.q_ready),"w_cd"_a=left(p.w_ready),"e_cd"_a=left(p.e_ready),"r_cd"_a=left(p.r_ready),
            "flash_cd"_a=left(p.flash_ready),"flash_used"_a=p.flash_used,
            "passive_cd"_a=left(p.p_ready),"aa_cd"_a=left(p.aa_ready),"aa_windup"_a=left(p.aa_windup),
            "aa_windup_total"_a=g.c.windup/g.c.as,
            "aa_empowered"_a=(p.aa_windup > t ? p.aa_empowered : p.p_ready <= t+eps),
            "r_left"_a=left(p.r_end),"cc"_a=left(p.cc),"slow"_a=left(p.slow),
            "pull"_a=p.pull || left(p.pull_lock) > 0,"dash"_a=p.dash,
            "radius"_a=g.c.body,
            "select_radius"_a=g.c.select*(p.r_end > t ? g.c.r_size : 1),
            "body"_a=g.c.body*(p.r_end > t ? g.c.r_size : 1),
            "aa_range"_a=g.range(p,g.current.p[1-i],t));
        const auto& swing = visual.swings[i];
        if (swing.end > t)
            d["aa_swing"] = py::dict("start"_a=swing.start,"end"_a=swing.end,"left"_a=left(swing.end),
                                     "dir"_a=xy(swing.direction),"target"_a=xy(swing.target),
                                     "empowered"_a=swing.empowered,"hit"_a=swing.hit);
        if (p.cast == Q) d["q_zone"] = shapes(g.c,p.q_stage,p.pos,p.cast_dir);
        if (p.cast == W) d["w_aim"] = xy(p.cast_dir);
        if (p.impact_end > t) d["impact"] = shapes(g.c,p.impact_stage-1,p.impact_pos,p.impact_dir);
        if (p.trail_end > t)
            d["trail"] = py::dict("from"_a=xy(p.trail_from),"to"_a=xy(p.trail_to),"cmd"_a=p.trail_cmd,"left"_a=left(p.trail_end));
        players.append(d);
        if (m.left > 0)
            missiles.append(py::dict("seat"_a=i,"pos"_a=xy(m.pos),"dir"_a=xy(m.dir),"width"_a=g.c.w_width));
        if (w.end > t) {
            py::list poly;
            for (auto v:tether_shape(g.c)) poly.append(xy(w.anchor+w.dir*v.x+w.dir.left()*v.y));
            double remaining = left(w.end);
            tethers.append(py::dict("seat"_a=i,"anchor"_a=xy(w.anchor),"poly"_a=poly,"left"_a=remaining,
                                   "progress"_a=std::clamp(1-remaining/g.c.w_tether,0.,1.)));
        }
    }
    for (const auto& event : visual.events) events.append(describe(event));
    py::dict timings("q"_a=g.c.q_cd,"q_recast"_a=g.c.q_recast,"w"_a=g.c.w_cd,"e"_a=g.c.e_cd,
                     "r"_a=g.c.r_cd,"f"_a=g.c.f_cd,"p"_a=g.c.p_cd,"cc"_a=g.c.q_air,
                     "tether"_a=g.c.w_tether);
    return py::dict("t"_a=t,"tick"_a=g.clock.tick,"limit"_a=g.c.limit,"radius"_a=g.c.radius,
                    "hp_max"_a=g.c.hp,"done"_a=g.clock.done,"kill"_a=g.clock.kill,"score"_a=g.clock.score,
                    "players"_a=players,"missiles"_a=missiles,"tethers"_a=tethers,"delayed"_a=delayed,
                    "events"_a=events,"timings"_a=timings);
}

constexpr std::array<const char*,METRICS> stats_names{
    "q1_cast","q2_cast","q3_cast","q1_hit","q2_hit","q3_hit","q1_sweet","q2_sweet","q3_sweet",
    "qe","qflash","e_early","e_late","e_defense","e_other","w_cast","w_hit","w_pull","w_escape",
    "r_cast","r_time","r_hp","flash_offense","flash_defense","aa_hit","passive_hit"
};
constexpr int summary_size = METRICS+5;

void summary(const Game& g, double* out) {
    std::copy(g.stats.begin(),g.stats.end(),out);
    out[METRICS] = g.now();
    out[METRICS+1] = g.clock.dist_sum/std::max(1,g.clock.tick);
    out[METRICS+2] = g.clock.tail_sum/std::max(1,std::min(g.clock.tick,int(g.distances.size())));
    out[METRICS+3] = g.clock.kill;
    out[METRICS+4] = (std::max(0.,g.current.p[0].hp)-std::max(0.,g.current.p[1].hp))/g.c.hp;
}

struct Duel {
    Config c;
    Game g;
    Duel(const py::dict& d,std::uint64_t seed) : c(read_config(d)),g(c,seed,true) {}
    py::tuple observe(int i, bool mirror) const {
        if (i<0 || i>1) throw std::invalid_argument("seat must be 0 or 1");
        py::array_t<float> o(obs_size);
        py::array_t<bool> m(8);
        g.observe(i,mirror,o.mutable_data(),m.mutable_data());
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
    Config c;
    int n, threads;
    std::vector<Game> games;
    std::vector<unsigned char> mirror;
    Batch(const py::dict& d,int count,std::uint64_t seed,int workers,bool augment)
        : c(read_config(d)),n(count),threads(workers) {
        if (n<1 || n>65536 || threads<1 || threads>256) throw std::invalid_argument("invalid batch size or thread count");
        games.reserve(n);
        mirror.resize(n);
        for (int k=0;k<n;++k) {
            games.emplace_back(c,seed+0x61c8864680b583ebULL*k);
            mirror[k] = augment ? ((games[k].clock.rng >> 61)&1)+1 : 0;
        }
    }
    void seeds(const std::vector<std::uint64_t>& seeds) {
        if (seeds.size()!=games.size()) throw std::invalid_argument("expected one seed per environment");
        for (int k=0;k<n;++k) games[k].reset(seeds[k]);
    }
    py::tuple observe() const {
        py::array_t<float> o({n,2,obs_size});
        py::array_t<bool> m({n,2,8});
        auto* obs=o.mutable_data();
        auto* mask=m.mutable_data();
        {
            py::gil_scoped_release unlock;
            #pragma omp parallel for num_threads(threads) if(n>=64)
            for (int k=0;k<n;++k) for (int i=0;i<2;++i)
                games[k].observe(i,mirror[k]==2,obs+(2*k+i)*obs_size,mask+(2*k+i)*8);
        }
        return py::make_tuple(o,m);
    }
    py::tuple advance(const Int& actions) {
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
        auto* done=term.mutable_data();
        auto* score=scores.mutable_data();
        auto* metrics=stats.mutable_data();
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
                if (g.clock.done) {
                    summary(g,row);
                    g.reset(g.clock.rng);
                    if(mirror[k]) mirror[k]=((g.clock.rng >> 62)&1)+1;
                } else std::fill(row,row+summary_size,0.);
            }
        }
        return py::make_tuple(term,scores,stats);
    }
    std::size_t bytes_per_game() const {
        return sizeof(Frame)+sizeof(Clock)+sizeof(Stats)+(c.delay_ticks+1)*sizeof(Frame)+c.tail_ticks()*sizeof(double)+1;
    }
    py::bytes state() const {
        std::string buffer(n*bytes_per_game(),'\0');
        char* p=buffer.data();
        auto write=[&](const auto* data,std::size_t count) {
            std::size_t bytes=sizeof(*data)*count;
            std::memcpy(p,data,bytes);
            p+=bytes;
        };
        for(int k=0;k<n;++k) {
            const auto& g=games[k];
            write(&g.current,1); write(&g.clock,1); write(&g.stats,1);
            write(g.history.data(),g.history.size()); write(g.distances.data(),g.distances.size());
            write(&mirror[k],1);
        }
        return py::bytes(buffer);
    }
    void load(const std::string& buffer) {
        if(buffer.size()!=n*bytes_per_game()) throw std::invalid_argument("native state size mismatch");
        const char* p=buffer.data();
        auto read=[&](auto* data,std::size_t count) {
            std::size_t bytes=sizeof(*data)*count;
            std::memcpy(data,p,bytes);
            p+=bytes;
        };
        for(int k=0;k<n;++k) {
            auto& g=games[k];
            read(&g.current,1); read(&g.clock,1); read(&g.stats,1);
            read(g.history.data(),g.history.size()); read(g.distances.data(),g.distances.size());
            read(&mirror[k],1);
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
    m.attr("OBS_NAMES")=py::cast(fields);
    std::vector<std::string> names(stats_names.begin(),stats_names.end());
    for(auto name:{"duration","distance","tail_distance","kill","hp_diff"}) names.emplace_back(name);
    m.attr("METRIC_NAMES")=py::cast(names);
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
        .def(py::init<const py::dict&,std::uint64_t>(),"spec"_a,"seed"_a=0)
        .def("reset",[](Duel& v,std::uint64_t seed) { v.g.reset(seed); })
        .def("scenario",&Duel::scenario)
        .def("observe",&Duel::observe,"seat"_a,"mirror"_a=false)
        .def("advance",&Duel::advance,"actions"_a,"points"_a=std::array<bool,2>{false,false},"ticks"_a=2,"apply"_a=std::array<bool,2>{true,true})
        .def("continue_tick",[](Duel& v) { v.g.continue_ticks(1); })
        .def("snapshot",[](const Duel& v) { return snapshot(v.g); })
        .def("stats",[](const Duel& v) {
            std::array<double,summary_size> data;
            summary(v.g,data.data());
            return data;
        });
    py::class_<Batch>(m,"Batch")
        .def(py::init<const py::dict&,int,std::uint64_t,int,bool>(),"spec"_a,"count"_a,"seed"_a=0,"threads"_a=8,"mirror"_a=true)
        .def("seeds",&Batch::seeds)
        .def("observe",&Batch::observe)
        .def("advance",&Batch::advance)
        .def("state",&Batch::state)
        .def("restore",&Batch::load);
}
