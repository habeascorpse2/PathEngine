//! Super Mario 3D World gameplay mechanics: power-ups, `?`/brick blocks, moving platforms,
//! spring pads, coins, 3 Green Stars, Goombo/Koopino/Piranha AI, fireballs, cat dash, and Goal Flagpole.

use std::f32::consts::PI;

use audio::AudioEngine;
use characters::{apply_marco_powerup_visual, PowerUpVisualForm};
use engine_core::{DisneyMaterial, EntityId, InputState, KeyCode, MouseButton, Transform};
use glam::{Quat, Vec3};
use physics::PhysicsWorld;
use scene::{create_cylinder, create_uv_sphere, MeshRendererComp, SceneGraph};
use scripting::ConsoleLog;

use crate::world1_1::{
    BlockKind, CoinMeta, EnemyKind, EnemySpawnMeta, GreenStarMeta, MovingPlatformMeta,
    QuestionReward, SpringPadMeta, World1_1Info, WorldBlockMeta,
};

/// Active Mario 3D World power-up state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PowerUpState {
    #[default]
    Normal,
    Super,
    Fire,
    BellCat,
}

impl PowerUpState {
    pub fn display_name(&self) -> &'static str {
        match self {
            Self::Normal => "Padrão",
            Self::Super => "Super Marco",
            Self::Fire => "Flor de Fogo",
            Self::BellCat => "Gato (Super Sino)",
        }
    }

    pub fn to_visual_form(self) -> PowerUpVisualForm {
        match self {
            Self::Normal => PowerUpVisualForm::Normal,
            Self::Super => PowerUpVisualForm::Super,
            Self::Fire => PowerUpVisualForm::Fire,
            Self::BellCat => PowerUpVisualForm::BellCat,
        }
    }
}

/// Enemy AI state machine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EnemyBehaviorState {
    Patrol,
    AlertHop { timer: f32 },
    Charge,
    ShellIdle,
    ShellSliding { dir: Vec3 },
    Squashed { timer: f32 },
    Defeated,
}

/// Live enemy instance tracked during Play Mode.
#[derive(Debug, Clone)]
pub struct ActiveEnemy {
    pub meta: EnemySpawnMeta,
    pub pos: Vec3,
    pub dir: Vec3,
    pub anim_phase: f32,
    pub state: EnemyBehaviorState,
}

/// Spawned collectible power-up emerging from a `?` Block.
#[derive(Debug, Clone)]
pub struct ActivePowerUpPickup {
    pub entity_id: EntityId,
    pub kind: QuestionReward,
    pub pos: Vec3,
    pub vel: Vec3,
    pub sprout_timer: f32,
    pub collected: bool,
}

/// Active bouncing fireball projectile.
#[derive(Debug, Clone)]
pub struct ActiveFireball {
    pub entity_id: EntityId,
    pub pos: Vec3,
    pub vel: Vec3,
    pub ttl: f32,
}

/// Ground pound airborne state machine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GroundPoundPhase {
    None,
    Stall(f32),
    Slamming,
    Recovery(f32),
}

/// Pre-physics motion overrides computed by [`PlatformerState::prepare_player_motion`].
#[derive(Debug, Clone, Default)]
pub struct PlayerMotionOverride {
    pub override_horizontal_vel: Option<Vec3>,
    pub force_vertical_vel: Option<f32>,
    pub jump_requested_override: Option<bool>,
    pub platform_carry_delta: Vec3,
    pub cat_sprint_multiplier: f32,
}

/// Complete gameplay state for **"Colina do Sino — Fase 1-1"**.
#[derive(Debug, Clone)]
pub struct PlatformerState {
    pub marco_id: EntityId,
    pub start_pos: Vec3,
    pub used_block_mat_id: engine_core::MaterialId,
    pub coin_mesh_id: engine_core::MeshId,
    pub coin_mat_id: engine_core::MaterialId,

    pub blocks: Vec<WorldBlockMeta>,
    pub moving_platforms: Vec<MovingPlatformMeta>,
    pub springs: Vec<SpringPadMeta>,
    pub coins: Vec<CoinMeta>,
    pub green_stars: Vec<GreenStarMeta>,
    pub enemies: Vec<ActiveEnemy>,
    pub pickups: Vec<ActivePowerUpPickup>,
    pub fireballs: Vec<ActiveFireball>,

    pub flagpole_base: Vec3,
    pub flagpole_height: f32,
    pub flag_entity_id: EntityId,
    pub flag_drop_progress: f32,

    pub powerup: PowerUpState,
    pub coins_collected: u32,
    pub green_stars_collected: [bool; 3],
    pub score: u32,
    pub lives: u32,
    pub timer_sec: f32,
    pub invuln_timer: f32,
    pub cat_dash_timer: f32,
    pub cat_dash_dir: Vec3,
    pub fireball_cooldown: f32,
    pub ground_pound: GroundPoundPhase,
    pub stage_cleared: bool,
    pub victory_bonus: u32,

    pub elapsed: f32,
    pub scene_topology_changed: bool,
}

impl PlatformerState {
    /// Constructs gameplay state from a freshly built [`World1_1Info`].
    pub fn from_world_info(info: &World1_1Info) -> Self {
        let enemies = info
            .enemies
            .iter()
            .cloned()
            .map(|meta| {
                let dir = meta.patrol_axis.normalize_or(Vec3::X);
                ActiveEnemy {
                    pos: meta.spawn_pos,
                    dir,
                    anim_phase: 0.0,
                    state: EnemyBehaviorState::Patrol,
                    meta,
                }
            })
            .collect();

        Self {
            marco_id: info.marco_id,
            start_pos: info.start_pos,
            used_block_mat_id: info.used_block_mat_id,
            coin_mesh_id: info.coin_mesh_id,
            coin_mat_id: info.coin_mat_id,
            blocks: info.blocks.clone(),
            moving_platforms: info.moving_platforms.clone(),
            springs: info.springs.clone(),
            coins: info.coins.clone(),
            green_stars: info.green_stars.clone(),
            enemies,
            pickups: Vec::new(),
            fireballs: Vec::new(),
            flagpole_base: info.flagpole_base,
            flagpole_height: info.flagpole_height,
            flag_entity_id: info.flag_entity_id,
            flag_drop_progress: 0.0,
            powerup: PowerUpState::Normal,
            coins_collected: 0,
            green_stars_collected: [false; 3],
            score: 0,
            lives: 3,
            timer_sec: 300.0,
            invuln_timer: 0.0,
            cat_dash_timer: 0.0,
            cat_dash_dir: Vec3::NEG_Z,
            fireball_cooldown: 0.0,
            ground_pound: GroundPoundPhase::None,
            stage_cleared: false,
            victory_bonus: 0,
            elapsed: 0.0,
            scene_topology_changed: false,
        }
    }

    /// Computes special Mario 3D World moveset overrides (Long Jump, Ground Pound, Cat Dash,
    /// Fireball throw, and moving-platform carry) before `PhysicsWorld::move_character`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_player_motion(
        &mut self,
        scene: &mut SceneGraph,
        physics: &PhysicsWorld,
        audio: &AudioEngine,
        console: &mut ConsoleLog,
        input: &InputState,
        active_char: EntityId,
        char_foot_pos: Vec3,
        desired_horizontal_vel: Vec3,
        dt: f32,
    ) -> PlayerMotionOverride {
        let mut out = PlayerMotionOverride {
            cat_sprint_multiplier: if self.powerup == PowerUpState::BellCat {
                1.18
            } else {
                1.0
            },
            ..Default::default()
        };

        if self.stage_cleared {
            out.override_horizontal_vel = Some(Vec3::ZERO);
            out.jump_requested_override = Some(false);
            return out;
        }

        // Carry player horizontally along oscillating moving platforms when standing atop one.
        for plat in &self.moving_platforms {
            let delta = scene
                .get(plat.entity_id)
                .map(|n| n.local_transform.position - plat.prev_pos)
                .unwrap_or(Vec3::ZERO);
            let top_y = plat.base_pos.y + plat.half_extents.y;
            let dx = (char_foot_pos.x - plat.prev_pos.x).abs();
            let dz = (char_foot_pos.z - plat.prev_pos.z).abs();
            if dx <= plat.half_extents.x + 0.35
                && dz <= plat.half_extents.z + 0.35
                && (char_foot_pos.y - top_y).abs() <= 0.35
            {
                out.platform_carry_delta = delta;
                break;
            }
        }

        let char_state = physics.character_states.get(&active_char);
        let grounded = char_state.map(|s| s.grounded).unwrap_or(true);
        let char_rot = scene
            .get(active_char)
            .map(|n| n.local_transform.rotation)
            .unwrap_or(Quat::IDENTITY);
        let facing_xz = (char_rot * Vec3::NEG_Z)
            .with_y(0.0)
            .normalize_or(Vec3::NEG_Z);

        // Ground Pound state machine (Ctrl or C while airborne)
        let crouch_held = input.is_key_down(KeyCode::LCtrl)
            || input.is_key_down(KeyCode::RCtrl)
            || input.is_key_down(KeyCode::C);
        let crouch_just = input.is_key_just_pressed(KeyCode::LCtrl)
            || input.is_key_just_pressed(KeyCode::RCtrl)
            || input.is_key_just_pressed(KeyCode::C);

        match self.ground_pound {
            GroundPoundPhase::Stall(t) => {
                let next_t = t - dt;
                out.override_horizontal_vel = Some(Vec3::ZERO);
                out.force_vertical_vel = Some(0.0);
                out.jump_requested_override = Some(false);
                if next_t <= 0.0 {
                    self.ground_pound = GroundPoundPhase::Slamming;
                } else {
                    self.ground_pound = GroundPoundPhase::Stall(next_t);
                }
                return out;
            }
            GroundPoundPhase::Slamming => {
                out.override_horizontal_vel = Some(Vec3::ZERO);
                out.force_vertical_vel = Some(-26.0);
                out.jump_requested_override = Some(false);
                return out;
            }
            GroundPoundPhase::Recovery(t) => {
                let next_t = t - dt;
                out.override_horizontal_vel = Some(desired_horizontal_vel * 0.25);
                if next_t <= 0.0 {
                    self.ground_pound = GroundPoundPhase::None;
                } else {
                    self.ground_pound = GroundPoundPhase::Recovery(next_t);
                }
            }
            GroundPoundPhase::None => {
                if !grounded && crouch_just {
                    self.ground_pound = GroundPoundPhase::Stall(0.14);
                    audio.play_3d("jump", char_foot_pos, 0.55, 1.35, false, 1.5, 22.0);
                    out.override_horizontal_vel = Some(Vec3::ZERO);
                    out.force_vertical_vel = Some(0.0);
                    return out;
                }
                // Long Jump: crouch + jump while moving briskly on ground
                if grounded
                    && crouch_held
                    && input.is_key_just_pressed(KeyCode::Space)
                    && desired_horizontal_vel.length() > 3.2
                {
                    let dir = desired_horizontal_vel.normalize_or(facing_xz);
                    out.override_horizontal_vel = Some(dir * 12.2);
                    out.force_vertical_vel = Some(8.2);
                    out.jump_requested_override = Some(false);
                    audio.play_3d("jump", char_foot_pos, 0.75, 1.15, false, 1.5, 25.0);
                    return out;
                }
            }
        }

        // Power-Up action: F or Left Mouse Button
        self.fireball_cooldown = (self.fireball_cooldown - dt).max(0.0);
        let action_pressed = input.is_key_just_pressed(KeyCode::F)
            || input.is_mouse_just_pressed(MouseButton::Left);

        if action_pressed {
            match self.powerup {
                PowerUpState::Fire if self.fireball_cooldown <= 0.0 && self.fireballs.len() < 4 => {
                    self.spawn_fireball(scene, char_foot_pos + Vec3::Y * 0.75 + facing_xz * 0.55, facing_xz);
                    self.fireball_cooldown = 0.28;
                    audio.play_3d("fireball", char_foot_pos, 0.85, 1.0, false, 1.5, 25.0);
                }
                PowerUpState::BellCat if self.cat_dash_timer <= 0.0 => {
                    self.cat_dash_timer = 0.24;
                    self.cat_dash_dir = if desired_horizontal_vel.length_squared() > 0.25 {
                        desired_horizontal_vel.normalize()
                    } else {
                        facing_xz
                    };
                    audio.play_3d("jump", char_foot_pos, 0.7, 1.5, false, 1.5, 22.0);
                    console.info("Marco Gato", "Arranhão Dash executado!");
                }
                _ => {}
            }
        }

        if self.cat_dash_timer > 0.0 {
            self.cat_dash_timer = (self.cat_dash_timer - dt).max(0.0);
            out.override_horizontal_vel = Some(self.cat_dash_dir * 12.8);
            if !grounded {
                out.force_vertical_vel = Some(1.6);
            }
        }

        out
    }

    /// Spawns a bouncing glowing fireball projectile.
    pub fn spawn_fireball(&mut self, scene: &mut SceneGraph, pos: Vec3, dir: Vec3) -> EntityId {
        let mesh_id = scene.add_mesh(create_uv_sphere(0.18, 12, 8));
        let mat_id = scene.add_material(DisneyMaterial::emissive_lantern([1.0, 0.42, 0.05], 12.0));
        let fid = scene.create_node("Bola_de_Fogo", None);
        if let Some(n) = scene.get_mut(fid) {
            n.local_transform = Transform::from_position(pos);
            n.mesh_renderer = Some(MeshRendererComp {
                mesh_id,
                material_id: mat_id,
                cast_shadows: false,
                dynamic_mesh: None,
            });
        }
        scene.propagate_transforms();
        let d = dir.with_y(0.0).normalize_or(Vec3::NEG_Z);
        self.fireballs.push(ActiveFireball {
            entity_id: fid,
            pos,
            vel: d * 14.0 + Vec3::Y * 2.5,
            ttl: 2.6,
        });
        self.scene_topology_changed = true;
        fid
    }

    /// Steps all World 1-1 blocks, moving platforms, springs, collectibles, power-ups,
    /// enemies, fireballs, and Goal Flagpole interactions after character movement.
    #[allow(clippy::too_many_arguments)]
    pub fn post_move_step(
        &mut self,
        scene: &mut SceneGraph,
        physics: &mut PhysicsWorld,
        audio: &AudioEngine,
        console: &mut ConsoleLog,
        active_char: EntityId,
        char_foot_pos: Vec3,
        char_vertical_vel: f32,
        char_grounded: bool,
        dt: f32,
    ) -> (Option<f32>, Option<Vec3>) {
        self.elapsed += dt;
        self.invuln_timer = (self.invuln_timer - dt).max(0.0);
        if !self.stage_cleared {
            self.timer_sec = (self.timer_sec - dt).max(0.0);
        }

        let mut new_vertical_vel: Option<f32> = None;
        let mut respawn_pos: Option<Vec3> = None;

        // 1. Update oscillating Moving Platforms
        for plat in &mut self.moving_platforms {
            let cur = scene
                .get(plat.entity_id)
                .map(|n| n.local_transform.position)
                .unwrap_or(plat.base_pos);
            plat.prev_pos = cur;
            let offset = plat.axis * ((self.elapsed * plat.speed + plat.phase).sin() * plat.amplitude);
            let next_pos = plat.base_pos + offset;
            if let Some(n) = scene.get_mut(plat.entity_id) {
                n.local_transform.position = next_pos;
            }
        }

        // 2. Check Ground Pound landing shockwave & block smash
        if self.ground_pound == GroundPoundPhase::Slamming && char_grounded {
            self.ground_pound = GroundPoundPhase::Recovery(0.16);
            audio.play_3d("land", char_foot_pos, 0.95, 0.85, false, 2.0, 30.0);
            self.trigger_ground_pound_impact(scene, audio, console, char_foot_pos);
        }

        // 3. Head-bump check against `?` & Brick blocks + Cat Claw swipe hit
        let head_pos = char_foot_pos + Vec3::Y * if self.powerup == PowerUpState::Normal { 1.48 } else { 1.72 };
        let mut hit_indices = Vec::new();
        for (bi, blk) in self.blocks.iter().enumerate() {
            if blk.broken || blk.bump_timer > 0.0 {
                continue;
            }
            let dx = (char_foot_pos.x - blk.base_pos.x).abs();
            let dz = (char_foot_pos.z - blk.base_pos.z).abs();
            let bottom_y = blk.base_pos.y - blk.half_extents.y;

            let head_bump = char_vertical_vel > 0.2
                && dx <= blk.half_extents.x + 0.35
                && dz <= blk.half_extents.z + 0.35
                && head_pos.y >= bottom_y - 0.32
                && head_pos.y <= bottom_y + 0.45;

            let cat_hit = self.cat_dash_timer > 0.0
                && (char_foot_pos + Vec3::Y * 0.8).distance(blk.base_pos) <= 1.45;

            if head_bump || cat_hit {
                hit_indices.push((bi, head_bump));
            }
        }
        for (bi, is_head_bump) in hit_indices {
            self.activate_block(scene, audio, console, bi, false);
            if is_head_bump {
                new_vertical_vel = Some(-2.5);
            }
        }

        // Animate bumping blocks
        for blk in &mut self.blocks {
            if blk.broken {
                continue;
            }
            if blk.bump_timer > 0.0 {
                blk.bump_timer = (blk.bump_timer - dt).max(0.0);
                let u = 1.0 - (blk.bump_timer / 0.22).clamp(0.0, 1.0);
                let lift = (u * PI).sin() * 0.28;
                if let Some(n) = scene.get_mut(blk.entity_id) {
                    n.local_transform.position = blk.base_pos + Vec3::Y * lift;
                }
            }
        }

        // 4. Spring Pads
        for sp in &mut self.springs {
            if sp.bounce_timer > 0.0 {
                sp.bounce_timer = (sp.bounce_timer - dt).max(0.0);
                let s = 1.0 + (sp.bounce_timer / 0.25 * PI).sin() * 0.65;
                if let Some(n) = scene.get_mut(sp.entity_id) {
                    n.local_transform.scale = Vec3::new(1.0, s, 1.0);
                }
            }
            let horiz = Vec2Dist(char_foot_pos, sp.pos);
            if horiz <= 0.85 && (char_foot_pos.y - sp.pos.y).abs() <= 0.45 && char_vertical_vel <= 2.5 {
                new_vertical_vel = Some(15.2);
                sp.bounce_timer = 0.25;
                audio.play_3d("spring", sp.pos, 0.9, 1.0, false, 2.0, 30.0);
            }
        }

        // 5. Coins (Spin + Collect)
        let mut coin_awards = 0u32;
        for coin in &mut self.coins {
            if coin.collected {
                continue;
            }
            if let Some(n) = scene.get_mut(coin.entity_id) {
                n.local_transform.position =
                    coin.base_pos + Vec3::Y * ((self.elapsed * 3.5 + coin.base_pos.z).sin() * 0.08);
                n.local_transform.rotation =
                    Quat::from_rotation_y(self.elapsed * 3.2) * Quat::from_rotation_x(PI * 0.5);
            }
            if (char_foot_pos + Vec3::Y * 0.75).distance(coin.base_pos) <= 1.05 {
                coin.collected = true;
                if let Some(n) = scene.get_mut(coin.entity_id) {
                    n.enabled = false;
                }
                coin_awards += 1;
                self.scene_topology_changed = true;
            }
        }
        for _ in 0..coin_awards {
            self.award_coin(audio);
        }

        // 6. 3 Green Stars (`EstrelaVerde`)
        for star in &mut self.green_stars {
            if star.collected {
                continue;
            }
            if let Some(n) = scene.get_mut(star.entity_id) {
                n.local_transform.position =
                    star.base_pos + Vec3::Y * ((self.elapsed * 2.6 + star.index as f32).sin() * 0.14);
                n.local_transform.rotation = Quat::from_rotation_y(self.elapsed * 2.2);
            }
            if (char_foot_pos + Vec3::Y * 0.8).distance(star.base_pos) <= 1.25 {
                star.collected = true;
                if star.index < 3 {
                    self.green_stars_collected[star.index] = true;
                }
                if let Some(n) = scene.get_mut(star.entity_id) {
                    n.enabled = false;
                }
                self.score += 1000;
                audio.play_2d("star_get", 0.95, 1.0, false);
                console.info(
                    "Estrela Verde",
                    format!("Estrela Verde #{}/3 coletada!", star.index + 1),
                );
                self.scene_topology_changed = true;
            }
        }

        // 7. Spawned Power-Up Pickups (Mushroom slides, Flower/Bell bob)
        let mut collected_powerups = Vec::new();
        for (pi, p) in self.pickups.iter_mut().enumerate() {
            if p.collected {
                continue;
            }
            if p.sprout_timer > 0.0 {
                p.sprout_timer = (p.sprout_timer - dt).max(0.0);
                p.pos.y += 1.65 * dt;
            } else if p.kind == QuestionReward::SuperMushroom {
                p.vel.y -= 20.0 * dt;
                p.pos += p.vel * dt;
                let floor_y = approximate_course_floor_y(p.pos) + 0.36;
                if p.pos.y <= floor_y {
                    p.pos.y = floor_y;
                    p.vel.y = 0.0;
                }
                if p.pos.x.abs() > 8.6 {
                    p.vel.x = -p.vel.x;
                }
            }

            if let Some(n) = scene.get_mut(p.entity_id) {
                let bob = if p.kind != QuestionReward::SuperMushroom {
                    (self.elapsed * 3.0).sin() * 0.08
                } else {
                    0.0
                };
                n.local_transform.position = p.pos + Vec3::Y * bob;
                if p.kind == QuestionReward::SuperBell {
                    n.local_transform.rotation = Quat::from_rotation_y(self.elapsed * 2.5);
                }
            }

            if (char_foot_pos + Vec3::Y * 0.75).distance(p.pos) <= 1.15 {
                p.collected = true;
                if let Some(n) = scene.get_mut(p.entity_id) {
                    n.enabled = false;
                }
                collected_powerups.push(p.kind);
                self.scene_topology_changed = true;
            }
            let _ = pi;
        }
        for reward in collected_powerups {
            self.apply_powerup_reward(scene, audio, console, reward);
        }

        // 8. Fireballs update & enemy hit check
        for fb in &mut self.fireballs {
            if fb.ttl <= 0.0 {
                continue;
            }
            fb.ttl -= dt;
            fb.vel.y -= 24.0 * dt;
            fb.pos += fb.vel * dt;
            let floor_y = approximate_course_floor_y(fb.pos) + 0.18;
            if fb.pos.y <= floor_y {
                fb.pos.y = floor_y;
                fb.vel.y = 6.2;
            }
            if let Some(n) = scene.get_mut(fb.entity_id) {
                n.local_transform.position = fb.pos;
            }
            if fb.ttl <= 0.0 {
                if let Some(n) = scene.get_mut(fb.entity_id) {
                    n.enabled = false;
                }
                self.scene_topology_changed = true;
            }
        }

        // 9. Enemies update & player/fireball/shell combat
        let mut player_hurt = false;
        let mut stomp_bounce = false;
        let enemy_count = self.enemies.len();
        let mut shell_hits: Vec<usize> = Vec::new();

        for i in 0..enemy_count {
            let kind = self.enemies[i].meta.kind;
            let st = self.enemies[i].state;
            if matches!(st, EnemyBehaviorState::Defeated) {
                continue;
            }
            if let EnemyBehaviorState::Squashed { timer } = st {
                let nt = timer - dt;
                if nt <= 0.0 {
                    self.enemies[i].state = EnemyBehaviorState::Defeated;
                    if let Some(n) = scene.get_mut(self.enemies[i].meta.entity_id) {
                        n.enabled = false;
                    }
                    self.scene_topology_changed = true;
                } else {
                    self.enemies[i].state = EnemyBehaviorState::Squashed { timer: nt };
                }
                continue;
            }

            // Fireball hit check
            let e_pos = self.enemies[i].pos + Vec3::Y * 0.45;
            let mut hit_by_fireball = false;
            for fb in &mut self.fireballs {
                if fb.ttl > 0.0 && fb.pos.distance(e_pos) <= 0.85 {
                    fb.ttl = 0.0;
                    if let Some(n) = scene.get_mut(fb.entity_id) {
                        n.enabled = false;
                    }
                    hit_by_fireball = true;
                    break;
                }
            }
            if hit_by_fireball
                || (self.cat_dash_timer > 0.0
                    && (char_foot_pos + Vec3::Y * 0.65).distance(e_pos) <= 1.55)
            {
                self.defeat_enemy(scene, audio, i, 200);
                continue;
            }

            // Movement / AI
            match kind {
                EnemyKind::PiranhaPipe => {
                    let dist_xz = Vec2Dist(char_foot_pos, self.enemies[i].meta.spawn_pos);
                    let osc = if dist_xz < 1.35 {
                        -0.65
                    } else {
                        ((self.elapsed * 2.1 + i as f32).sin() * 0.5 + 0.5) * 0.85 - 0.55
                    };
                    self.enemies[i].pos =
                        self.enemies[i].meta.spawn_pos + Vec3::Y * osc;
                    if let Some(n) = scene.get_mut(self.enemies[i].meta.entity_id) {
                        n.local_transform.position = self.enemies[i].pos;
                    }
                }
                EnemyKind::Goombo | EnemyKind::Koopino => {
                    let axis = self.enemies[i].meta.patrol_axis.normalize_or(Vec3::X);
                    let range = self.enemies[i].meta.patrol_range;
                    let spawn = self.enemies[i].meta.spawn_pos;
                    let dist_to_player = char_foot_pos.distance(self.enemies[i].pos);

                    match self.enemies[i].state {
                        EnemyBehaviorState::Patrol => {
                            let speed = if kind == EnemyKind::Goombo { 1.7 } else { 1.9 };
                            let dir_cur = self.enemies[i].dir;
                            self.enemies[i].pos += dir_cur * speed * dt;
                            let offset = (self.enemies[i].pos - spawn).dot(axis);
                            if offset.abs() > range {
                                self.enemies[i].pos = spawn + axis * offset.clamp(-range, range);
                                self.enemies[i].dir = -self.enemies[i].dir;
                            }
                            if kind == EnemyKind::Goombo
                                && dist_to_player < 5.5
                                && (char_foot_pos.y - self.enemies[i].pos.y).abs() < 1.2
                            {
                                self.enemies[i].state = EnemyBehaviorState::AlertHop { timer: 0.22 };
                            }
                        }
                        EnemyBehaviorState::AlertHop { timer } => {
                            let nt = timer - dt;
                            let hop_y = ((1.0 - (nt / 0.22).clamp(0.0, 1.0)) * PI).sin() * 0.45;
                            self.enemies[i].pos.y = spawn.y + hop_y;
                            if nt <= 0.0 {
                                self.enemies[i].pos.y = spawn.y;
                                self.enemies[i].state = EnemyBehaviorState::Charge;
                            } else {
                                self.enemies[i].state = EnemyBehaviorState::AlertHop { timer: nt };
                            }
                        }
                        EnemyBehaviorState::Charge => {
                            let to_p = (char_foot_pos - self.enemies[i].pos)
                                .with_y(0.0)
                                .normalize_or(self.enemies[i].dir);
                            self.enemies[i].dir = to_p;
                            self.enemies[i].pos += to_p * 3.1 * dt;
                            if (self.enemies[i].pos - spawn).length() > range + 2.5
                                || dist_to_player > 8.0
                            {
                                self.enemies[i].state = EnemyBehaviorState::Patrol;
                            }
                        }
                        EnemyBehaviorState::ShellIdle => {}
                        EnemyBehaviorState::ShellSliding { dir } => {
                            self.enemies[i].pos += dir * 11.5 * dt;
                            if self.enemies[i].pos.x.abs() > 8.6 {
                                self.enemies[i].state = EnemyBehaviorState::ShellSliding {
                                    dir: Vec3::new(-dir.x, 0.0, dir.z),
                                };
                            }
                            for j in 0..enemy_count {
                                if j != i
                                    && !matches!(
                                        self.enemies[j].state,
                                        EnemyBehaviorState::Defeated | EnemyBehaviorState::Squashed { .. }
                                    )
                                    && self.enemies[i].pos.distance(self.enemies[j].pos) < 0.95
                                {
                                    shell_hits.push(j);
                                }
                            }
                        }
                        EnemyBehaviorState::Squashed { .. } | EnemyBehaviorState::Defeated => {}
                    }

                    // Waddle animation on feet & body
                    self.enemies[i].anim_phase += dt * 9.0;
                    let waddle = self.enemies[i].anim_phase.sin();
                    let yaw = self.enemies[i].dir.x.atan2(self.enemies[i].dir.z);
                    if let Some(n) = scene.get_mut(self.enemies[i].meta.entity_id) {
                        n.local_transform.position = self.enemies[i].pos;
                        n.local_transform.rotation = Quat::from_rotation_y(yaw);
                    }
                    if let Some(lf) = self.enemies[i].meta.left_foot {
                        if let Some(n) = scene.get_mut(lf) {
                            n.local_transform.position.z = waddle * 0.14;
                            n.local_transform.position.y = 0.09 + waddle.max(0.0) * 0.06;
                        }
                    }
                    if let Some(rf) = self.enemies[i].meta.right_foot {
                        if let Some(n) = scene.get_mut(rf) {
                            n.local_transform.position.z = -waddle * 0.14;
                            n.local_transform.position.y = 0.09 + (-waddle).max(0.0) * 0.06;
                        }
                    }
                    if let Some(bp) = self.enemies[i].meta.body_part {
                        if let Some(n) = scene.get_mut(bp) {
                            n.local_transform.rotation = Quat::from_rotation_z(waddle * 0.10);
                        }
                    }
                }
            }

            // Player vs Enemy collision
            let player_center = char_foot_pos + Vec3::Y * 0.55;
            let enemy_hit_center = self.enemies[i].pos + Vec3::Y * 0.42;
            let horiz_dist = Vec2Dist(char_foot_pos, self.enemies[i].pos);
            let vert_diff = char_foot_pos.y - self.enemies[i].pos.y;

            if horiz_dist < 0.86 && player_center.distance(enemy_hit_center) < 1.08 {
                let is_stomp = kind != EnemyKind::PiranhaPipe
                    && char_vertical_vel <= 1.2
                    && vert_diff >= 0.28;

                if is_stomp {
                    stomp_bounce = true;
                    match kind {
                        EnemyKind::Goombo => {
                            self.enemies[i].state = EnemyBehaviorState::Squashed { timer: 0.42 };
                            if let Some(n) = scene.get_mut(self.enemies[i].meta.entity_id) {
                                n.local_transform.scale = Vec3::new(1.35, 0.25, 1.35);
                            }
                            self.score += 100;
                            audio.play_3d("stomp", self.enemies[i].pos, 0.9, 1.0, false, 1.5, 25.0);
                        }
                        EnemyKind::Koopino => match self.enemies[i].state {
                            EnemyBehaviorState::ShellIdle => {
                                let kick_dir = (self.enemies[i].pos - char_foot_pos)
                                    .with_y(0.0)
                                    .normalize_or(Vec3::NEG_Z);
                                self.enemies[i].state =
                                    EnemyBehaviorState::ShellSliding { dir: kick_dir };
                                audio.play_3d("stomp", self.enemies[i].pos, 0.9, 1.25, false, 1.5, 25.0);
                            }
                            _ => {
                                self.enemies[i].state = EnemyBehaviorState::ShellIdle;
                                if let Some(n) = scene.get_mut(self.enemies[i].meta.entity_id) {
                                    n.local_transform.scale = Vec3::new(1.0, 0.65, 1.0);
                                }
                                self.score += 100;
                                audio.play_3d("stomp", self.enemies[i].pos, 0.9, 1.0, false, 1.5, 25.0);
                            }
                        },
                        EnemyKind::PiranhaPipe => {}
                    }
                } else if matches!(self.enemies[i].state, EnemyBehaviorState::ShellIdle) {
                    let kick_dir = (self.enemies[i].pos - char_foot_pos)
                        .with_y(0.0)
                        .normalize_or(Vec3::NEG_Z);
                    self.enemies[i].state = EnemyBehaviorState::ShellSliding { dir: kick_dir };
                    audio.play_3d("stomp", self.enemies[i].pos, 0.85, 1.25, false, 1.5, 25.0);
                } else if self.invuln_timer <= 0.0 {
                    player_hurt = true;
                }
            }
        }

        for j in shell_hits {
            self.defeat_enemy(scene, audio, j, 200);
        }

        if stomp_bounce {
            new_vertical_vel = Some(9.2);
        }
        if player_hurt {
            respawn_pos = self.handle_player_hurt(scene, audio, console);
        }

        // Fall out-of-bounds safety respawn
        if char_foot_pos.y < -7.0 {
            respawn_pos = self.handle_player_hurt(scene, audio, console);
        }

        // 10. Goal Flagpole (`MastroFinal`)
        if !self.stage_cleared {
            let d_pole = Vec2Dist(char_foot_pos, self.flagpole_base);
            if d_pole <= 1.35 && char_foot_pos.y >= self.flagpole_base.y - 0.5 {
                let height_frac = ((char_foot_pos.y - self.flagpole_base.y)
                    / self.flagpole_height.max(1.0))
                .clamp(0.0, 1.0);
                self.victory_bonus = 500 + ((height_frac * 4500.0).round() as u32);
                self.score += self.victory_bonus;
                self.stage_cleared = true;
                audio.play_2d("victory", 0.95, 1.0, false);
                console.info(
                    "Fase 1-1",
                    format!(
                        "FASE 1-1 CONCLUÍDA! Bônus do Mastro: +{} pts (Total: {})",
                        self.victory_bonus, self.score
                    ),
                );
            }
        } else if self.flag_drop_progress < 1.0 {
            self.flag_drop_progress = (self.flag_drop_progress + dt * 1.4).min(1.0);
            let y_top = self.flagpole_base.y + self.flagpole_height - 0.75;
            let y_bot = self.flagpole_base.y + 0.85;
            let y = y_top + (y_bot - y_top) * self.flag_drop_progress;
            if let Some(n) = scene.get_mut(self.flag_entity_id) {
                n.local_transform.position.y = y;
            }
        }

        let _ = (physics, active_char);
        (new_vertical_vel, respawn_pos)
    }

    /// Triggers `?` or Brick block action directly (used by head-bump, Ground Pound, and tests).
    pub fn activate_block(
        &mut self,
        scene: &mut SceneGraph,
        audio: &AudioEngine,
        console: &mut ConsoleLog,
        block_index: usize,
        force_break_brick: bool,
    ) {
        let Some(blk) = self.blocks.get_mut(block_index) else {
            return;
        };
        if blk.broken {
            return;
        }
        let eid = blk.entity_id;
        let base_pos = blk.base_pos;
        match blk.kind {
            BlockKind::Question(reward) => {
                blk.kind = BlockKind::Used;
                blk.bump_timer = 0.22;
                if let Some(mr) = scene.get_mut(eid).and_then(|n| n.mesh_renderer.as_mut()) {
                    mr.material_id = self.used_block_mat_id;
                }
                if reward == QuestionReward::Coin {
                    audio.play_3d("block_bump", base_pos, 0.7, 1.0, false, 1.5, 25.0);
                    self.award_coin(audio);
                } else {
                    audio.play_3d("powerup_spawn", base_pos, 0.9, 1.0, false, 1.5, 28.0);
                    self.spawn_powerup_pickup(scene, base_pos + Vec3::Y * 0.35, reward);
                    console.info("Bloco ?", "Power-Up surgiu do bloco!");
                }
                self.scene_topology_changed = true;
            }
            BlockKind::Brick => {
                if force_break_brick || self.powerup != PowerUpState::Normal {
                    blk.broken = true;
                    if let Some(n) = scene.get_mut(eid) {
                        n.enabled = false;
                    }
                    self.score += 50;
                    audio.play_3d("brick_break", base_pos, 0.85, 1.0, false, 1.5, 25.0);
                    self.scene_topology_changed = true;
                } else {
                    blk.bump_timer = 0.20;
                    audio.play_3d("block_bump", base_pos, 0.7, 1.0, false, 1.5, 25.0);
                }
            }
            BlockKind::Used => {
                blk.bump_timer = 0.12;
                audio.play_3d("block_bump", base_pos, 0.45, 0.85, false, 1.5, 20.0);
            }
        }
    }

    fn trigger_ground_pound_impact(
        &mut self,
        scene: &mut SceneGraph,
        audio: &AudioEngine,
        console: &mut ConsoleLog,
        foot_pos: Vec3,
    ) {
        let mut to_hit = Vec::new();
        for (bi, blk) in self.blocks.iter().enumerate() {
            if blk.broken {
                continue;
            }
            let top_y = blk.base_pos.y + blk.half_extents.y;
            if Vec2Dist(foot_pos, blk.base_pos) <= 0.95 && (foot_pos.y - top_y).abs() <= 0.55 {
                to_hit.push(bi);
            }
        }
        for bi in to_hit {
            self.activate_block(scene, audio, console, bi, true);
        }
        for i in 0..self.enemies.len() {
            if !matches!(
                self.enemies[i].state,
                EnemyBehaviorState::Defeated | EnemyBehaviorState::Squashed { .. }
            ) && self.enemies[i].pos.distance(foot_pos) <= 2.1
            {
                self.defeat_enemy(scene, audio, i, 200);
            }
        }
    }

    fn spawn_powerup_pickup(
        &mut self,
        scene: &mut SceneGraph,
        pos: Vec3,
        kind: QuestionReward,
    ) -> EntityId {
        let pid = match kind {
            QuestionReward::SuperMushroom => {
                let cap_mesh = scene.add_mesh(create_uv_sphere(0.36, 16, 10));
                let cap_mat = scene.add_material(DisneyMaterial::clearcoat_paint([0.92, 0.12, 0.14]));
                let id = scene.create_node("Super_Cogumelo", None);
                if let Some(n) = scene.get_mut(id) {
                    n.local_transform = Transform::from_position(pos);
                    n.mesh_renderer = Some(MeshRendererComp {
                        mesh_id: cap_mesh,
                        material_id: cap_mat,
                        cast_shadows: true,
                        dynamic_mesh: None,
                    });
                }
                id
            }
            QuestionReward::FireFlower => {
                let fl_mesh = scene.add_mesh(create_uv_sphere(0.34, 16, 10));
                let fl_mat =
                    scene.add_material(DisneyMaterial::emissive_lantern([1.0, 0.45, 0.08], 3.5));
                let id = scene.create_node("Flor_de_Fogo", None);
                if let Some(n) = scene.get_mut(id) {
                    n.local_transform = Transform::from_position(pos);
                    n.mesh_renderer = Some(MeshRendererComp {
                        mesh_id: fl_mesh,
                        material_id: fl_mat,
                        cast_shadows: true,
                        dynamic_mesh: None,
                    });
                }
                id
            }
            QuestionReward::SuperBell | QuestionReward::Coin => {
                let bell_mesh = scene.add_mesh(create_cylinder(0.28, 0.48, 16));
                let mut bell_mat = DisneyMaterial::gold();
                bell_mat.emission = [1.0, 0.82, 0.2];
                bell_mat.emission_strength = 1.6;
                let bell_mat_id = scene.add_material(bell_mat);
                let id = scene.create_node("Super_Sino", None);
                if let Some(n) = scene.get_mut(id) {
                    n.local_transform = Transform::from_position(pos);
                    n.mesh_renderer = Some(MeshRendererComp {
                        mesh_id: bell_mesh,
                        material_id: bell_mat_id,
                        cast_shadows: true,
                        dynamic_mesh: None,
                    });
                }
                id
            }
        };

        self.pickups.push(ActivePowerUpPickup {
            entity_id: pid,
            kind,
            pos,
            vel: Vec3::new(2.2, 0.0, 0.0),
            sprout_timer: 0.35,
            collected: false,
        });
        pid
    }

    /// Applies a collected power-up reward to Marco (updates `powerup`, score, SFX, and outfit).
    pub fn apply_powerup_reward(
        &mut self,
        scene: &mut SceneGraph,
        audio: &AudioEngine,
        console: &mut ConsoleLog,
        reward: QuestionReward,
    ) {
        self.powerup = match reward {
            QuestionReward::Coin => self.powerup,
            QuestionReward::SuperMushroom => {
                if self.powerup == PowerUpState::Normal {
                    PowerUpState::Super
                } else {
                    self.powerup
                }
            }
            QuestionReward::FireFlower => PowerUpState::Fire,
            QuestionReward::SuperBell => PowerUpState::BellCat,
        };
        self.score += 1000;
        apply_marco_powerup_visual(scene, self.marco_id, self.powerup.to_visual_form());
        audio.play_2d("powerup_get", 0.9, 1.0, false);
        console.info(
            "Power-Up",
            format!("Marco obteve: {}!", self.powerup.display_name()),
        );
    }

    fn defeat_enemy(
        &mut self,
        scene: &mut SceneGraph,
        audio: &AudioEngine,
        index: usize,
        points: u32,
    ) {
        self.enemies[index].state = EnemyBehaviorState::Defeated;
        if let Some(n) = scene.get_mut(self.enemies[index].meta.entity_id) {
            n.enabled = false;
        }
        self.score += points;
        audio.play_3d(
            "stomp",
            self.enemies[index].pos,
            0.85,
            1.2,
            false,
            1.5,
            25.0,
        );
        self.scene_topology_changed = true;
    }

    fn award_coin(&mut self, audio: &AudioEngine) {
        self.coins_collected += 1;
        self.score += 100;
        if self.coins_collected.is_multiple_of(100) {
            self.lives += 1;
        }
        audio.play_2d("coin", 0.85, 1.0, false);
    }

    fn handle_player_hurt(
        &mut self,
        scene: &mut SceneGraph,
        audio: &AudioEngine,
        console: &mut ConsoleLog,
    ) -> Option<Vec3> {
        self.invuln_timer = 1.8;
        audio.play_2d("hurt", 0.9, 1.0, false);
        match self.powerup {
            PowerUpState::Fire | PowerUpState::BellCat => {
                self.powerup = PowerUpState::Super;
                apply_marco_powerup_visual(scene, self.marco_id, PowerUpVisualForm::Super);
                console.warn("Marco", "Dano sofrido! Voltou para Super Marco.");
                None
            }
            PowerUpState::Super => {
                self.powerup = PowerUpState::Normal;
                apply_marco_powerup_visual(scene, self.marco_id, PowerUpVisualForm::Normal);
                console.warn("Marco", "Dano sofrido! Voltou para Marco Padrão.");
                None
            }
            PowerUpState::Normal => {
                if self.lives > 1 {
                    self.lives -= 1;
                } else {
                    self.lives = 3;
                    self.score = 0;
                    self.coins_collected = 0;
                }
                console.warn("Marco", "Vida perdida! Retornando ao início da Fase 1-1.");
                Some(self.start_pos + Vec3::Y * 0.79)
            }
        }
    }
}

#[allow(non_snake_case)]
#[inline]
fn Vec2Dist(a: Vec3, b: Vec3) -> f32 {
    let dx = a.x - b.x;
    let dz = a.z - b.z;
    (dx * dx + dz * dz).sqrt()
}

/// Fast height estimate for sliding mushrooms & bouncing fireballs across World 1-1 zones.
fn approximate_course_floor_y(pos: Vec3) -> f32 {
    if pos.z <= -23.5 {
        1.6
    } else if pos.x > 3.0 && pos.z < -9.8 && pos.z > -14.8 {
        2.6
    } else {
        0.0
    }
}
