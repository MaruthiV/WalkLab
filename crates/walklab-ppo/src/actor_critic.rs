use walklab_autodiff::{Rng, Tensor};
use walklab_nn::{Activation, Mlp};

const HALF_LOG_2PI: f32 = 0.918_938_5;

/// Shared-trunkless actor + critic. Two separate MLPs (small enough that
/// sharing trunks would save < 1ms) plus a state-independent `log_std`
/// parameter (Schulman 2017 ablations show this is enough for Pendulum-class
/// problems). Actions sampled from `N(mean, exp(log_std))`.
pub struct ActorCritic {
    pub policy: Mlp,
    pub value: Mlp,
    pub log_std: Tensor,
    pub obs_dim: usize,
    pub act_dim: usize,
}

impl ActorCritic {
    pub fn new(
        obs_dim: usize,
        act_dim: usize,
        hidden: usize,
        initial_log_std: f32,
        rng: &mut Rng,
    ) -> Self {
        let policy = Mlp::new(&[obs_dim, hidden, hidden, act_dim], Activation::Tanh, rng);
        let value = Mlp::new(&[obs_dim, hidden, hidden, 1], Activation::Tanh, rng);
        let log_std = Tensor::from_data(vec![initial_log_std; act_dim], &[act_dim]);
        Self {
            policy,
            value,
            log_std,
            obs_dim,
            act_dim,
        }
    }

    /// Builds the autodiff graph: `obs: [batch, obs_dim] → (mean[batch, act_dim], value[batch, 1])`.
    pub fn forward(&self, obs: &Tensor) -> (Tensor, Tensor) {
        (self.policy.forward(obs), self.value.forward(obs))
    }

    /// Sample one action per row from `N(mean, exp(log_std))` and compute the
    /// joint log-prob numerically (no graph). Returns row-major
    /// `[batch * act_dim]` actions and `[batch]` log-probs.
    pub fn sample_and_log_prob(&self, mean: &Tensor, rng: &mut Rng) -> (Vec<f32>, Vec<f32>) {
        let batch = mean.shape()[0];
        let act_dim = self.act_dim;
        let mean_d = mean.data();
        let log_std_d = self.log_std.data();
        let std_d: Vec<f32> = log_std_d.iter().map(|x| x.exp()).collect();
        let mut actions = vec![0.0f32; batch * act_dim];
        let mut log_probs = vec![0.0f32; batch];
        for b in 0..batch {
            let mut lp = 0.0f32;
            for d in 0..act_dim {
                let eps = rng.randn();
                let a = mean_d[b * act_dim + d] + std_d[d] * eps;
                actions[b * act_dim + d] = a;
                let z = eps; // (a - mean)/std == eps by construction
                lp += -HALF_LOG_2PI - log_std_d[d] - 0.5 * z * z;
            }
            log_probs[b] = lp;
        }
        (actions, log_probs)
    }

    /// Owning params list in the order Adam will see them. The order is
    /// stable across calls so the optimizer's moment slots line up.
    pub fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut p = self.policy.parameters_mut();
        p.extend(self.value.parameters_mut());
        p.push(&mut self.log_std);
        p
    }
}
