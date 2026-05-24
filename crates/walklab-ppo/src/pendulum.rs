use walklab_autodiff::Rng;

use crate::env::{StepResult, VecEnv};

const G: f32 = 10.0;
const M: f32 = 1.0;
const L: f32 = 1.0;
const DT: f32 = 0.05;
const MAX_TORQUE: f32 = 2.0;
const MAX_SPEED: f32 = 8.0;
const EPISODE_LEN: usize = 200;

/// OpenAI Gym Pendulum-v1, vectorised. Observation is `[cos θ, sin θ, ω]`;
/// action is 1-D in `[-1, 1]` and scaled to `[-MAX_TORQUE, MAX_TORQUE]` before
/// applying. No terminal state — episodes truncate at 200 steps.
pub struct PendulumEnv {
    num_envs: usize,
    theta: Vec<f32>,
    omega: Vec<f32>,
    steps: Vec<usize>,
    rng: Rng,
}

impl PendulumEnv {
    pub fn new(num_envs: usize, seed: u64) -> Self {
        let mut env = Self {
            num_envs,
            theta: vec![0.0; num_envs],
            omega: vec![0.0; num_envs],
            steps: vec![0; num_envs],
            rng: Rng::new(seed),
        };
        env.reset_all();
        env
    }

    fn reset_one(&mut self, i: usize) {
        self.theta[i] = (self.rng.uniform() * 2.0 - 1.0) * std::f32::consts::PI;
        self.omega[i] = self.rng.uniform() * 2.0 - 1.0;
        self.steps[i] = 0;
    }

    fn reset_all(&mut self) {
        for i in 0..self.num_envs {
            self.reset_one(i);
        }
    }

    fn obs_into(&self, out: &mut [f32]) {
        for i in 0..self.num_envs {
            out[i * 3] = self.theta[i].cos();
            out[i * 3 + 1] = self.theta[i].sin();
            out[i * 3 + 2] = self.omega[i];
        }
    }
}

impl VecEnv for PendulumEnv {
    fn obs_dim(&self) -> usize {
        3
    }
    fn act_dim(&self) -> usize {
        1
    }
    fn num_envs(&self) -> usize {
        self.num_envs
    }

    fn reset(&mut self) -> Vec<f32> {
        self.reset_all();
        let mut obs = vec![0.0; self.num_envs * 3];
        self.obs_into(&mut obs);
        obs
    }

    fn step(&mut self, actions: &[f32]) -> StepResult {
        assert_eq!(actions.len(), self.num_envs);
        let mut obs = vec![0.0f32; self.num_envs * 3];
        let mut rewards = vec![0.0f32; self.num_envs];
        let dones = vec![false; self.num_envs];
        let mut truncated = vec![false; self.num_envs];
        for i in 0..self.num_envs {
            let u = (actions[i].clamp(-1.0, 1.0)) * MAX_TORQUE;
            let theta_norm = wrap_to_pi(self.theta[i]);
            let cost =
                theta_norm * theta_norm + 0.1 * self.omega[i] * self.omega[i] + 0.001 * u * u;
            rewards[i] = -cost;
            let new_omega = self.omega[i]
                + (3.0 * G / (2.0 * L) * self.theta[i].sin() + 3.0 / (M * L * L) * u) * DT;
            self.omega[i] = new_omega.clamp(-MAX_SPEED, MAX_SPEED);
            self.theta[i] += self.omega[i] * DT;
            self.steps[i] += 1;
            if self.steps[i] >= EPISODE_LEN {
                truncated[i] = true;
                self.reset_one(i);
            }
        }
        self.obs_into(&mut obs);
        StepResult {
            obs,
            rewards,
            dones,
            truncated,
        }
    }
}

fn wrap_to_pi(angle: f32) -> f32 {
    let two_pi = 2.0 * std::f32::consts::PI;
    let mut a = (angle + std::f32::consts::PI) % two_pi;
    if a < 0.0 {
        a += two_pi;
    }
    a - std::f32::consts::PI
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrap_canonical() {
        let pi = std::f32::consts::PI;
        for &(input, expected) in &[
            (0.0, 0.0),
            (pi, -pi),
            (pi + 0.1, -pi + 0.1),
            (-pi - 0.1, pi - 0.1),
            (3.0 * pi, -pi),
        ] {
            let w = wrap_to_pi(input);
            assert!(
                (w - expected).abs() < 1e-4,
                "{input} → {w}, expected {expected}"
            );
        }
    }

    #[test]
    fn step_returns_correct_buffer_sizes() {
        let mut env = PendulumEnv::new(4, 0xABCDEF);
        let obs = env.reset();
        assert_eq!(obs.len(), 12);
        let res = env.step(&[0.0, 0.5, -0.5, 1.0]);
        assert_eq!(res.obs.len(), 12);
        assert_eq!(res.rewards.len(), 4);
        assert_eq!(res.dones.len(), 4);
        assert_eq!(res.truncated.len(), 4);
    }

    #[test]
    fn truncates_after_episode_len() {
        let mut env = PendulumEnv::new(1, 42);
        env.reset();
        let mut hit = false;
        for _ in 0..EPISODE_LEN {
            let res = env.step(&[0.0]);
            if res.truncated[0] {
                hit = true;
                break;
            }
        }
        assert!(hit);
    }

    #[test]
    fn reward_is_zero_at_upright_with_no_motion() {
        let mut env = PendulumEnv::new(1, 7);
        env.reset();
        env.theta[0] = 0.0;
        env.omega[0] = 0.0;
        let res = env.step(&[0.0]);
        // Initial cost: theta² + 0.1·omega² + 0.001·u² all zero ⇒ reward = 0.
        assert!(res.rewards[0].abs() < 1e-6, "reward = {}", res.rewards[0]);
    }
}
