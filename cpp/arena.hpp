#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace arena {
constexpr double tau = 6.283185307179586;
constexpr double eps = 1e-8;
enum Cmd { NOOP, MOVE, ATTACK, Q, W, E, R, FLASH, STOP, CHASE, ATTACK_MOVE };
enum Metric {
    Q1_CAST, Q2_CAST, Q3_CAST, Q1_HIT, Q2_HIT, Q3_HIT, Q1_SWEET, Q2_SWEET, Q3_SWEET,
    QE, QFLASH, E_EARLY, E_LATE, E_DEFENSE, E_OTHER, W_CAST, W_HIT, W_PULL, W_ESCAPE,
    R_CAST, R_TIME, R_HP, FLASH_OFFENSE, FLASH_DEFENSE, AA_HIT, PASSIVE_HIT, METRICS
};
struct Vec {
    double x = 0, y = 0;
    Vec operator+(Vec b) const { return {x + b.x, y + b.y}; }
    Vec operator-(Vec b) const { return {x - b.x, y - b.y}; }
    Vec operator*(double q) const { return {x * q, y * q}; }
    double dot(Vec b) const { return x*b.x + y*b.y; }
    double cross(Vec b) const { return x*b.y - y*b.x; }
    double norm2() const { return dot(*this); }
    double norm() const { return std::hypot(x, y); }
    Vec unit() const { double n = norm(); return n > eps ? *this * (1/n) : Vec{1, 0}; }
    Vec left() const { return {-y, x}; }
};
inline Vec bearing(double radians) { return {std::cos(radians), std::sin(radians)}; }
inline double mit(double resist) { return resist >= 0 ? 100/(100+resist) : 2 - 100/(100-resist); }
struct Config {
    double radius, spawn_min, spawn_max, hz, limit, tail_seconds;
    int decision_ticks, delay_ticks;
    double hp, hp5, ad, armor, mr, as, windup, speed, aa_range, body, pathing, select, aa_leash;
    double p_range, p_cd, p_damage, p_heal, p_reduce, p_sweet;
    double q_cast, q_window, q_recast, q_cd, q_damage, q_ad, q_ramp, q_sweet, q_air;
    double q1_length, q1_width, q1_sweet, q2_back, q2_front, q2_back_width, q2_front_width, q2_sweet;
    double q3_offset, q3_radius, q3_sweet;
    bool q_circle_all;
    double w_cast, w_cd, w_damage, w_ad, w_slow, w_range, w_width, w_speed, w_tether;
    double w_back, w_front, w_near, w_far, w_pull, w_lock;
    double e_cd, e_heal, e_min, e_max, e_short, e_long, e_speed;
    double r_cast, r_duration, r_cd, r_speed, r_decay, r_interval, r_ad, r_heal, r_size;
    double f_cd, f_short, f_long, f_max;
    double dt() const { return 1/hz; }
    int tail_ticks() const { return std::max(1, int(std::ceil(std::min(tail_seconds, limit)*hz))); }
};
struct Shape {
    std::array<Vec,4> poly{}, sweet_poly{};
    Vec center{};
    double radius = 0, sweet_radius = 0;
    bool circular = false;
};
Shape q_shape(const Config& c, int stage);
int q_hit(const Config& c, int stage, Vec local, double radius);
std::array<Vec,4> tether_shape(const Config& c);

struct Action {
    int cmd = NOOP;
    Vec dir{1, 0};
    double distance = 0;
    bool point = false;
    int dir_index = 0, dist_index = 0;
};
struct Missile {
    Vec pos{}, dir{};
    double left = 0;
};
struct Tether {
    Vec anchor{}, dir{};
    double end = 0;
};
enum class Effect { Attack, Passive, QImpact, WHit, WEscape, WPull, Dash, Flash, Ultimate, Heal };
struct VisualEvent {
    Effect effect;
    int seat;
    Vec pos{}, to{};
    double physical = 0, magic = 0, heal = 0;
    int stage = 0;
    bool hit = false, sweet = false;
};
struct Swing {
    Vec direction{}, target{};
    double start = 0, end = 0;
    bool empowered = false, hit = false;
};
struct Visuals {
    std::array<Swing,2> swings{};
    std::vector<VisualEvent> events;
};
struct Fighter {
    Vec pos{}, face{1,0}, velocity{}, move{}, goal{}, cast_dir{1,0}, dash_goal{}, pull_goal{};
    Vec trail_from{}, trail_to{};
    double hp = 0, cast_end = 0, cast_start = 0, aa_ready = 0, aa_windup = 0;
    double q_ready = 0, q_window = 0, q_next = 0, w_ready = 0, e_ready = 0, r_ready = 0;
    double flash_ready = 0, p_ready = 0, r_start = 0, r_end = 0, cc = 0, slow = 0, pull_lock = 0;
    double trail_end = 0, impact_end = 0;
    Vec impact_pos{}, impact_dir{};
    int cast = NOOP, q_stage = 0, impact_stage = 0, trail_cmd = NOOP;
    int motion = NOOP, last_cmd = NOOP, last_dir = 0, last_dist = 0;
    bool aa_empowered = false, flash_used = false, dash = false, pull = false;
};
struct Frame {
    std::array<Fighter,2> p{};
    std::array<Missile,2> missile{};
    std::array<Tether,2> tether{};
};
struct Clock {
    std::uint64_t rng = 0;
    int tick = 0;
    bool done = false, kill = false;
    double score = .5, dist_sum = 0, tail_sum = 0;
};
using Stats = std::array<double,METRICS>;

constexpr std::array<const char*,9> globals = {
    "distance", "bearing_sin", "bearing_cos", "center_x", "center_y", "boundary", "time_left",
    "enemy_age", "seat_own_attack_range"
};
constexpr std::array<const char*,34> player_names = {
    "hp", "vx", "vy", "face_x", "face_y", "cast", "cast_left", "cast_progress", "aim_x", "aim_y",
    "aa_cd", "aa_windup", "q_cd", "q_stage", "q_window", "q_recast", "w_cd", "e_cd", "r_cd",
    "flash_cd", "passive_cd", "r_left", "r_ms", "cc", "slow", "pull", "dash", "flash_used",
    "dash_x", "dash_y", "pull_x", "pull_y", "attack_intent", "speed"
};
constexpr std::array<const char*,11> object_names = {
    "missile", "missile_x", "missile_y", "missile_dx", "missile_dy", "missile_left",
    "tether", "tether_x", "tether_y", "tether_dx", "tether_dy"
};
constexpr int obs_size = globals.size() + 2*player_names.size() + 2*(object_names.size()+1) + 16;
using Obs = std::array<float,obs_size>;
using Mask = std::array<bool,8>;

class Game {
public:
    explicit Game(const Config& config, std::uint64_t seed = 0, bool render = false);
    void reset(std::uint64_t seed);
    void scenario(std::array<Vec,2> positions, std::array<double,2> hp);
    void advance(const std::array<Action,2>& actions, int ticks, std::array<bool,2> apply = {true,true});
    void continue_ticks(int ticks);
    Action action(int seat, int cmd, int direction, int distance, bool mirror) const;
    Action point(int cmd, Vec target, int seat) const;
    void observe(int seat, bool mirror, float* out, bool* mask) const;
    double now() const { return clock.tick / c.hz; }
    double history_now() const { return std::max(0, clock.tick-c.delay_ticks)/c.hz; }
    double ad(const Fighter& p, double t) const { return c.ad * (1 + (p.r_end > t ? c.r_ad : 0)); }
    double ms_bonus(const Fighter& p, double t) const;
    double ms(const Fighter& p, double t) const;
    double range(const Fighter& a, const Fighter& b, double t) const;
    const Frame& delayed() const { return history[(std::max(0, clock.tick-c.delay_ticks))%history.size()]; }
    const Visuals& visual_state() const { return *visual; }
    const Config& c;
    Frame current{};
    Clock clock{};
    Stats stats{};
    std::vector<Frame> history;
    std::vector<double> distances;
private:
    std::unique_ptr<Visuals> visual;
    double random();
    Vec clamp(Vec pos) const;
    void mask(int seat, const Fighter& other, bool* out) const;
    void cast(int i, const Action& a, double t, const Mask& legal);
    void tick();
    void start_attack(int i, double t);
    bool threatened(int i, double t) const;
};
}
