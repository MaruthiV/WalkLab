use crate::rollout::Rollout;

pub struct GaeOutput {
    pub advantages: Vec<f32>,
    pub returns: Vec<f32>,
}

/// Generalised Advantage Estimation (Schulman 2015). Bootstraps from
/// `last_values` at step `T` and mask via `terminals` (real terminations only,
/// not truncations — truncated trajectories should still bootstrap from the
/// learned value). Both outputs are time-major `[T * num_envs]`.
pub fn compute_gae(rollout: &Rollout, last_values: &[f32], gamma: f32, lambda: f32) -> GaeOutput {
    let t_steps = rollout.num_steps;
    let n_env = rollout.num_envs;
    assert_eq!(last_values.len(), n_env);
    let mut advantages = vec![0.0f32; t_steps * n_env];
    let mut last_adv = vec![0.0f32; n_env];
    for t in (0..t_steps).rev() {
        for e in 0..n_env {
            let next_value = if t == t_steps - 1 {
                last_values[e]
            } else {
                rollout.values[(t + 1) * n_env + e]
            };
            let next_nonterminal = if rollout.terminals[t * n_env + e] {
                0.0
            } else {
                1.0
            };
            let delta = rollout.rewards[t * n_env + e] + gamma * next_value * next_nonterminal
                - rollout.values[t * n_env + e];
            let adv = delta + gamma * lambda * next_nonterminal * last_adv[e];
            advantages[t * n_env + e] = adv;
            last_adv[e] = adv;
        }
    }
    let returns: Vec<f32> = advantages
        .iter()
        .zip(&rollout.values)
        .map(|(a, v)| a + v)
        .collect();
    GaeOutput {
        advantages,
        returns,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_rollout(rewards: Vec<f32>, values: Vec<f32>, terminals: Vec<bool>) -> Rollout {
        let n = rewards.len();
        Rollout {
            obs: vec![],
            actions: vec![],
            log_probs: vec![0.0; n],
            values,
            rewards,
            dones: terminals.clone(),
            terminals,
            num_steps: n,
            num_envs: 1,
            obs_dim: 0,
            act_dim: 0,
        }
    }

    #[test]
    fn lambda_zero_recovers_td_one_step() {
        // λ=0 ⇒ advantages = td-error: r_t + γ·V_{t+1} − V_t.
        let rollout = make_rollout(
            vec![1.0, 1.0, 1.0],
            vec![0.5, 0.5, 0.5],
            vec![false, false, false],
        );
        let out = compute_gae(&rollout, &[0.5], 1.0, 0.0);
        for adv in out.advantages.iter() {
            assert!((adv - 1.0).abs() < 1e-6, "adv = {adv}");
        }
    }

    #[test]
    fn terminal_zeros_bootstrap() {
        // 2-step trajectory ending in a true terminal. Expect:
        // adv_1 = r_1 - V_1 = 1.0 - 0.5 = 0.5 (no bootstrap since terminal)
        // adv_0 = (r_0 + γ·V_1 - V_0) + γλ · adv_1
        //       = (1.0 + 0.99·0.5 - 0.5) + 0.99·0.95·0.5 = 0.995 + 0.470 = 1.465
        let rollout = make_rollout(vec![1.0, 1.0], vec![0.5, 0.5], vec![false, true]);
        let out = compute_gae(&rollout, &[0.0], 0.99, 0.95);
        assert!((out.advantages[1] - 0.5).abs() < 1e-5);
        let expected_0 = 0.995 + 0.99 * 0.95 * 0.5;
        assert!(
            (out.advantages[0] - expected_0).abs() < 1e-4,
            "adv[0] = {} (expected {})",
            out.advantages[0],
            expected_0
        );
    }

    #[test]
    fn returns_equal_advantages_plus_values() {
        let rollout = make_rollout(
            vec![0.3, -0.1, 0.5, 0.2],
            vec![1.0, 0.8, 0.9, 1.1],
            vec![false; 4],
        );
        let out = compute_gae(&rollout, &[1.0], 0.99, 0.95);
        for i in 0..4 {
            assert!((out.returns[i] - (out.advantages[i] + rollout.values[i])).abs() < 1e-6);
        }
    }
}
