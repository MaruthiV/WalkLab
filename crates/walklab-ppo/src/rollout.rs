use walklab_autodiff::{Rng, Tensor};

use crate::actor_critic::ActorCritic;
use crate::env::VecEnv;
use crate::running_mean_std::RunningMeanStd;

/// Time-major rollout: index `[t * num_envs + e]` for scalars, with `* dim`
/// for obs/actions. `dones` = terminations ∨ truncations (boundary for stats),
/// `terminals` = real terminations only (boundary for GAE bootstrap mask).
pub struct Rollout {
    pub obs: Vec<f32>,
    pub actions: Vec<f32>,
    pub log_probs: Vec<f32>,
    pub values: Vec<f32>,
    pub rewards: Vec<f32>,
    pub dones: Vec<bool>,
    pub terminals: Vec<bool>,
    pub num_steps: usize,
    pub num_envs: usize,
    pub obs_dim: usize,
    pub act_dim: usize,
}

impl Rollout {
    pub fn new(num_steps: usize, num_envs: usize, obs_dim: usize, act_dim: usize) -> Self {
        let n = num_steps * num_envs;
        Self {
            obs: vec![0.0; n * obs_dim],
            actions: vec![0.0; n * act_dim],
            log_probs: vec![0.0; n],
            values: vec![0.0; n],
            rewards: vec![0.0; n],
            dones: vec![false; n],
            terminals: vec![false; n],
            num_steps,
            num_envs,
            obs_dim,
            act_dim,
        }
    }
}

/// Run the policy for `num_steps` and fill a fresh `Rollout`. `last_obs` holds
/// the env's *raw* observations and is updated in place. When `obs_rms` is
/// `Some`, raw obs feed the running stats and the policy sees normalised obs;
/// the rollout stores the NORMALISED obs so the update phase is consistent.
/// Policy/value evaluations here are detached — gradients only flow in the
/// update phase against the stored observations.
pub fn collect_rollout(
    env: &mut dyn VecEnv,
    ac: &ActorCritic,
    num_steps: usize,
    last_obs: &mut Vec<f32>,
    rng: &mut Rng,
    mut obs_rms: Option<&mut RunningMeanStd>,
) -> Rollout {
    let num_envs = env.num_envs();
    let obs_dim = env.obs_dim();
    let act_dim = env.act_dim();
    let mut r = Rollout::new(num_steps, num_envs, obs_dim, act_dim);
    for t in 0..num_steps {
        let mut obs_for_policy = last_obs.clone();
        if let Some(rms) = obs_rms.as_deref_mut() {
            rms.update(last_obs, num_envs);
            rms.normalise(&mut obs_for_policy);
        }
        let obs_tensor = Tensor::from_data(obs_for_policy.clone(), &[num_envs, obs_dim]);
        let (mean, value) = ac.forward(&obs_tensor);
        let (actions, log_probs) = ac.sample_and_log_prob(&mean, rng);
        let v = value.data();
        let obs_slot = t * num_envs * obs_dim;
        let act_slot = t * num_envs * act_dim;
        let scalar_slot = t * num_envs;
        r.obs[obs_slot..obs_slot + num_envs * obs_dim].copy_from_slice(&obs_for_policy);
        r.actions[act_slot..act_slot + num_envs * act_dim].copy_from_slice(&actions);
        r.log_probs[scalar_slot..scalar_slot + num_envs].copy_from_slice(&log_probs);
        r.values[scalar_slot..scalar_slot + num_envs].copy_from_slice(&v[..num_envs]);
        let step_res = env.step(&actions);
        for e in 0..num_envs {
            r.rewards[scalar_slot + e] = step_res.rewards[e];
            r.terminals[scalar_slot + e] = step_res.dones[e];
            r.dones[scalar_slot + e] = step_res.dones[e] || step_res.truncated[e];
        }
        last_obs.clone_from(&step_res.obs);
    }
    r
}
