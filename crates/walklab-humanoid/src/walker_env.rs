use walklab_autodiff::Rng;
use walklab_core::Vec2;
use walklab_physics::{Body, Shape, World};
use walklab_ppo::{StepResult, VecEnv};

use crate::walker2d::{build_walker2d, Walker2dHandles, Walker2dSpec};

const G: f32 = 9.81;
const PHYSICS_DT: f32 = 1.0 / 200.0;
const SUBSTEPS: usize = 6;
const NUM_JOINTS: usize = 6;
const OBS_DIM: usize = 17;
const STANDING_TORSO_Y: f32 = 1.31;
const FALL_TORSO_Y: f32 = 0.7;
const MAX_PITCH: f32 = 1.0;
const EPISODE_LEN: usize = 1000;

const KP: f32 = 40.0;
const KD: f32 = 4.0;
const MAX_TORQUE: f32 = 30.0;
const ACTION_SCALE: f32 = 1.0;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum WalkerTask {
    /// Stay upright. Reward = alive − pitch² − small control cost.
    StandUp,
    /// Move forward. Reward = alive + capped forward velocity − control cost.
    Walk,
}

/// Walker2D RL environment over `num_envs` independent physics worlds.
/// Action is `[NUM_JOINTS]` per env in `[-1, 1]`, interpreted as a target
/// joint angle (× ACTION_SCALE, clamped to the joint limit) tracked by a PD
/// controller. Control runs at 1/33 s (SUBSTEPS × PHYSICS_DT).
pub struct WalkerEnv {
    worlds: Vec<World>,
    handles: Walker2dHandles,
    joint_ids: [usize; NUM_JOINTS],
    steps: Vec<usize>,
    task: WalkerTask,
    num_envs: usize,
    rng: Rng,
}

impl WalkerEnv {
    pub fn new(num_envs: usize, task: WalkerTask, seed: u64) -> Self {
        let rng = Rng::new(seed);
        let mut worlds = Vec::with_capacity(num_envs);
        let mut handles = None;
        for _ in 0..num_envs {
            let (w, h) = build_world();
            handles = Some(h);
            worlds.push(w);
        }
        let handles = handles.expect("at least one env");
        let joint_ids = [
            handles.left_hip as usize,
            handles.right_hip as usize,
            handles.left_knee as usize,
            handles.right_knee as usize,
            handles.left_ankle as usize,
            handles.right_ankle as usize,
        ];
        let mut env = Self {
            worlds,
            handles,
            joint_ids,
            steps: vec![0; num_envs],
            task,
            num_envs,
            rng,
        };
        for i in 0..num_envs {
            env.reset_one(i);
        }
        env
    }

    fn reset_one(&mut self, i: usize) {
        let (w, _) = build_world();
        self.worlds[i] = w;
        self.steps[i] = 0;
        // Small initial perturbation so episodes differ.
        let torso = self.handles.torso as usize;
        self.worlds[i].bodies[torso].ang_vel = (self.rng.uniform() - 0.5) * 0.2;
        self.worlds[i].bodies[torso].vel.x = (self.rng.uniform() - 0.5) * 0.1;
    }

    fn pitch(&self, env: usize) -> f32 {
        self.worlds[env].bodies[self.handles.torso as usize]
            .rot
            .angle()
    }

    fn torso_y(&self, env: usize) -> f32 {
        self.worlds[env].bodies[self.handles.torso as usize].pos.y
    }

    fn apply_pd(&mut self, env: usize, targets: &[f32]) {
        for (k, &jid) in self.joint_ids.iter().enumerate() {
            let joint = &self.worlds[env].joints[jid];
            let (a, b) = (joint.body_a as usize, joint.body_b as usize);
            let angle = joint.current_angle(&self.worlds[env].bodies);
            let rel_omega = self.worlds[env].bodies[b].ang_vel - self.worlds[env].bodies[a].ang_vel;
            let torque =
                (KP * (targets[k] - angle) - KD * rel_omega).clamp(-MAX_TORQUE, MAX_TORQUE);
            let ai = torque * PHYSICS_DT;
            self.worlds[env].bodies[a].apply_angular_impulse(-ai);
            self.worlds[env].bodies[b].apply_angular_impulse(ai);
        }
    }

    fn observe(&self, env: usize, out: &mut [f32]) {
        let w = &self.worlds[env];
        let torso = &w.bodies[self.handles.torso as usize];
        out[0] = torso.pos.y - STANDING_TORSO_Y;
        out[1] = torso.rot.angle();
        for (k, &jid) in self.joint_ids.iter().enumerate() {
            out[2 + k] = w.joints[jid].current_angle(&w.bodies) * 0.5;
        }
        out[8] = torso.vel.x * 0.3;
        out[9] = torso.vel.y * 0.3;
        out[10] = torso.ang_vel * 0.3;
        for (k, &jid) in self.joint_ids.iter().enumerate() {
            let j = &w.joints[jid];
            let rel = w.bodies[j.body_b as usize].ang_vel - w.bodies[j.body_a as usize].ang_vel;
            out[11 + k] = rel * 0.1;
        }
    }

    fn target_angles(&self, action: &[f32]) -> [f32; NUM_JOINTS] {
        let mut t = [0.0f32; NUM_JOINTS];
        for (k, slot) in t.iter_mut().enumerate() {
            let joint = &self.worlds[0].joints[self.joint_ids[k]];
            let raw = action[k].clamp(-1.0, 1.0) * ACTION_SCALE;
            *slot = if let Some(lim) = joint.limit {
                raw.clamp(lim.lower, lim.upper)
            } else {
                raw
            };
        }
        t
    }
}

impl VecEnv for WalkerEnv {
    fn obs_dim(&self) -> usize {
        OBS_DIM
    }
    fn act_dim(&self) -> usize {
        NUM_JOINTS
    }
    fn num_envs(&self) -> usize {
        self.num_envs
    }

    fn reset(&mut self) -> Vec<f32> {
        for i in 0..self.num_envs {
            self.reset_one(i);
        }
        let mut obs = vec![0.0; self.num_envs * OBS_DIM];
        for i in 0..self.num_envs {
            let (lo, hi) = (i * OBS_DIM, (i + 1) * OBS_DIM);
            self.observe(i, &mut obs[lo..hi]);
        }
        obs
    }

    fn step(&mut self, actions: &[f32]) -> StepResult {
        let act_dim = NUM_JOINTS;
        let mut obs = vec![0.0f32; self.num_envs * OBS_DIM];
        let mut rewards = vec![0.0f32; self.num_envs];
        let mut dones = vec![false; self.num_envs];
        let mut truncated = vec![false; self.num_envs];

        for i in 0..self.num_envs {
            let action = &actions[i * act_dim..(i + 1) * act_dim];
            let targets = self.target_angles(action);
            let x_before = self.worlds[i].bodies[self.handles.torso as usize].pos.x;
            for _ in 0..SUBSTEPS {
                self.apply_pd(i, &targets);
                self.worlds[i].step(PHYSICS_DT);
            }
            let x_after = self.worlds[i].bodies[self.handles.torso as usize].pos.x;
            let forward_vel = (x_after - x_before) / (SUBSTEPS as f32 * PHYSICS_DT);

            let pitch = self.pitch(i);
            let torso_y = self.torso_y(i);
            let control_cost: f32 = action.iter().map(|a| a * a).sum::<f32>() * 0.001;
            let fell = torso_y < FALL_TORSO_Y || pitch.abs() > MAX_PITCH;

            rewards[i] = match self.task {
                WalkerTask::StandUp => 1.0 - 2.0 * pitch * pitch - control_cost,
                WalkerTask::Walk => {
                    let fwd = forward_vel.min(2.0);
                    1.0 + fwd - control_cost
                }
            };

            self.steps[i] += 1;
            if fell {
                dones[i] = true;
                self.reset_one(i);
            } else if self.steps[i] >= EPISODE_LEN {
                truncated[i] = true;
                self.reset_one(i);
            }
            let (lo, hi) = (i * OBS_DIM, (i + 1) * OBS_DIM);
            self.observe(i, &mut obs[lo..hi]);
        }

        StepResult {
            obs,
            rewards,
            dones,
            truncated,
        }
    }
}

fn build_world() -> (World, Walker2dHandles) {
    let mut w = World::new(Vec2::new(0.0, -G));
    w.velocity_iterations = 10;
    w.position_iterations = 4;
    w.disable_dynamic_collisions = true;
    w.add_body(
        Body::new_static(
            Vec2::new(0.0, -0.5),
            Shape::Box {
                half_extents: Vec2::new(50.0, 0.5),
            },
        )
        .with_friction(1.0),
    );
    let handles = build_walker2d(
        &mut w,
        &Walker2dSpec {
            base_y: 0.0,
            friction: 1.0,
            apply_joint_limits: true,
            linear_damping: 0.0,
            angular_damping: 0.1,
        },
    );
    (w, handles)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn obs_and_action_dims() {
        let env = WalkerEnv::new(2, WalkerTask::StandUp, 1);
        assert_eq!(env.obs_dim(), 17);
        assert_eq!(env.act_dim(), 6);
        assert_eq!(env.num_envs(), 2);
    }

    #[test]
    fn reset_then_step_no_nan() {
        let mut env = WalkerEnv::new(3, WalkerTask::StandUp, 7);
        let obs = env.reset();
        assert_eq!(obs.len(), 3 * 17);
        assert!(obs.iter().all(|x| x.is_finite()));
        let actions = vec![0.0f32; 3 * 6];
        for _ in 0..50 {
            let res = env.step(&actions);
            assert!(res.obs.iter().all(|x| x.is_finite()), "NaN in obs");
            assert!(res.rewards.iter().all(|r| r.is_finite()), "NaN in reward");
        }
    }

    #[test]
    fn standing_still_gives_positive_reward_early() {
        // With zero action and PD holding the rest pose, the first step should
        // produce a positive (alive-dominated) reward before the walker tips.
        let mut env = WalkerEnv::new(1, WalkerTask::StandUp, 3);
        env.reset();
        let res = env.step(&[0.0; 6]);
        assert!(res.rewards[0] > 0.0, "reward = {}", res.rewards[0]);
    }
}
