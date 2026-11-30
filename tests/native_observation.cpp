#include "arena.hpp"
#include <cassert>

using namespace arena;

int main() {
    Config config{};
    config.champion = ChampionId::Jayce;
    config.radius = 1000;
    config.spawn_min = config.spawn_max = 600;
    config.hz = 30;
    config.limit = 60;
    config.tail_seconds = 15;
    config.hp = 1000;
    config.body = 65;
    config.speed = 340;
    config.q_window = config.q_cd = config.r_cd = config.f_cd = config.p_cd = config.r_duration = 1;
    Game game(config);
    game.scenario({Vec{0,0},Vec{600,0}},{1000,1000});

    std::array<float,global_fields.size()> global{};
    std::array<float,2*fighter_fields.size()> fighter{};
    std::array<float,max_entities*entity_fields.size()> entities{};
    std::array<float,privileged_fields.size()> privileged{};
    std::array<float,belief_fields.size()> belief{};
    std::array<std::uint8_t,global_categories.size()> global_ids{};
    std::array<std::uint8_t,2*fighter_categories.size()> fighter_ids{};
    std::array<std::uint8_t,max_entities*entity_categories.size()> entity_ids{};
    std::uint8_t cast_id{};
    std::array<bool,max_entities> valid{};
    Mask legal{}, direction{}, distance{};
    Observation obs{global.data(),global_ids.data(),fighter.data(),fighter_ids.data(),entities.data(),
        entity_ids.data(),valid.data(),legal.data(),direction.data(),distance.data(),privileged.data(),belief.data(),&cast_id};

    game.observe(0,false,obs);
    assert(std::none_of(valid.begin(),valid.end(),[](bool x) { return x; }));
    for (int seat = 0; seat < 2; ++seat) {
        for (int i = 0; i < projectile_slots; ++i) {
            auto& shot = game.current.projectiles[seat][i];
            shot.kind = MissileKind::JayceQ;
            shot.pos = {double(2*i+seat+1),0};
            shot.dir = {1,0};
            shot.left = 100;
            shot.speed = 100;
        }
        for (int i = 0; i < world_slots; ++i) {
            auto& object = game.current.objects[seat][i];
            object.kind = ObjectKind::SyndraSphere;
            object.pos = {double(2*i+seat+17),0};
            object.dir = {1,0};
            object.end = 1;
        }
        auto& p = game.current.p[seat];
        p.gate_pos = {double(33+seat),0};
        p.gate_dir = {1,0};
        p.gate_end = 1;
    }

    game.observe(0,false,obs);
    for (int i = 0; i < max_entities; ++i) {
        assert(valid[i]);
        assert(std::abs(entities[i*entity_fields.size()]-(i+1)/1000.) < 1e-8);
        assert(entity_ids[i*entity_categories.size()+2] == i%2);
        assert(entity_ids[i*entity_categories.size()+1] ==
            (i < 2*projectile_slots ? int(MissileKind::JayceQ) : world_offset+int(ObjectKind::SyndraSphere)));
    }
}
