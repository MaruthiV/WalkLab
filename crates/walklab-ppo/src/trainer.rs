use walklab_autodiff::{backward, GradStore, Rng, Tensor};
use walklab_nn::Adam;

use crate::actor_critic::ActorCritic;
use crate::env::VecEnv;
use crate::gae::compute_gae;
use crate::rollout::{collect_rollout, Rollout};
use crate::running_mean_std::RunningMeanStd;

#[derive(Clone, Debug)]
pub struct PpoConfig {
    pub num_steps: usize,
    pub update_epochs: usize,
    pub minibatch_size: usize,
    pub gamma: f32,
    pub gae_lambda: f32,
    pub clip_coef: f32,
    pub vf_coef: f32,
    pub ent_coef: f32,
    pub max_grad_norm: f32,
    pub lr: f32,
    pub target_kl: Option<f32>,
    pub normalise_obs: bool,
    pub normalise_adv: bool,
}

impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            num_steps: 200,
            update_epochs: 10,
            minibatch_size: 64,
            gamma: 0.99,
            gae_lambda: 0.95,
            clip_coef: 0.2,
            vf_coef: 0.5,
            ent_coef: 0.0,
            max_grad_norm: 0.5,
            lr: 3e-4,
            target_kl: None,
            // M7 humanoid will turn this on; Pendulum-v1 converges without.
            normalise_obs: false,
            normalise_adv: true,
        }
    }
}

pub struct UpdateStats {
    pub policy_loss: f32,
    pub value_loss: f32,
    pub approx_kl: f32,
    pub clip_fraction: f32,
    pub explained_variance: f32,
    pub epochs_run: usize,
}

pub struct Trainer {
    pub config: PpoConfig,
    pub ac: ActorCritic,
    pub adam: Adam,
    pub obs_rms: RunningMeanStd,
    pub rng: Rng,
    last_obs: Vec<f32>,
}

impl Trainer {
    pub fn new(ac: ActorCritic, config: PpoConfig, seed: u64) -> Self {
        let obs_dim = ac.obs_dim;
        let num_params = {
            let mut tmp = ActorCritic {
                policy: ac.policy.clone(),
                value: ac.value.clone(),
                log_std: ac.log_std.clone(),
                obs_dim: ac.obs_dim,
                act_dim: ac.act_dim,
            };
            tmp.parameters_mut().len()
        };
        let adam = Adam::new(num_params, config.lr);
        Self {
            config,
            ac,
            adam,
            obs_rms: RunningMeanStd::new(obs_dim),
            rng: Rng::new(seed),
            last_obs: Vec::new(),
        }
    }

    /// Run one rollout-then-update cycle. Returns the rollout (for stats) and
    /// the per-update telemetry.
    pub fn rollout_and_update(&mut self, env: &mut dyn VecEnv) -> (Rollout, UpdateStats) {
        if self.last_obs.is_empty() {
            self.last_obs = env.reset();
        }
        let obs_rms = if self.config.normalise_obs {
            Some(&mut self.obs_rms)
        } else {
            None
        };
        let rollout = collect_rollout(
            env,
            &self.ac,
            self.config.num_steps,
            &mut self.last_obs,
            &mut self.rng,
            obs_rms,
        );
        let mut boot_obs = self.last_obs.clone();
        if self.config.normalise_obs {
            self.obs_rms.normalise(&mut boot_obs);
        }
        let last_obs_tensor = Tensor::from_data(boot_obs, &[env.num_envs(), env.obs_dim()]);
        let (_, last_value_tensor) = self.ac.forward(&last_obs_tensor);
        let last_values: Vec<f32> = last_value_tensor.data().to_vec();
        let gae = compute_gae(
            &rollout,
            &last_values,
            self.config.gamma,
            self.config.gae_lambda,
        );

        let stats = self.update(&rollout, &gae.advantages, &gae.returns);
        (rollout, stats)
    }

    fn update(&mut self, rollout: &Rollout, advantages: &[f32], returns: &[f32]) -> UpdateStats {
        let n = rollout.num_steps * rollout.num_envs;
        let obs_dim = rollout.obs_dim;
        let act_dim = rollout.act_dim;

        let mut indices: Vec<usize> = (0..n).collect();
        let mut mb_x = vec![0.0f32; self.config.minibatch_size * obs_dim];
        let mut mb_a = vec![0.0f32; self.config.minibatch_size * act_dim];
        let mut mb_old_lp = vec![0.0f32; self.config.minibatch_size];
        let mut mb_adv = vec![0.0f32; self.config.minibatch_size];
        let mut mb_ret = vec![0.0f32; self.config.minibatch_size];

        let mut sum_policy_loss = 0.0f32;
        let mut sum_value_loss = 0.0f32;
        let mut sum_approx_kl = 0.0f32;
        let mut sum_clip_frac = 0.0f32;
        let mut num_minibatches = 0usize;
        let mut epochs_run = 0usize;

        'outer: for _ in 0..self.config.update_epochs {
            epochs_run += 1;
            shuffle(&mut indices, &mut self.rng);
            let mut start = 0;
            while start + self.config.minibatch_size <= n {
                let end = start + self.config.minibatch_size;
                let mb = &indices[start..end];
                for (k, &idx) in mb.iter().enumerate() {
                    mb_x[k * obs_dim..(k + 1) * obs_dim]
                        .copy_from_slice(&rollout.obs[idx * obs_dim..(idx + 1) * obs_dim]);
                    mb_a[k * act_dim..(k + 1) * act_dim]
                        .copy_from_slice(&rollout.actions[idx * act_dim..(idx + 1) * act_dim]);
                    mb_old_lp[k] = rollout.log_probs[idx];
                    mb_adv[k] = advantages[idx];
                    mb_ret[k] = returns[idx];
                }
                // Per-minibatch advantage normalisation.
                if self.config.normalise_adv {
                    let mean: f32 = mb_adv.iter().sum::<f32>() / self.config.minibatch_size as f32;
                    let var: f32 = mb_adv.iter().map(|a| (a - mean).powi(2)).sum::<f32>()
                        / self.config.minibatch_size as f32;
                    let std = (var + 1e-8).sqrt();
                    for a in mb_adv.iter_mut() {
                        *a = (*a - mean) / std;
                    }
                }

                let x = Tensor::from_data(mb_x.clone(), &[self.config.minibatch_size, obs_dim]);
                let a = Tensor::from_data(mb_a.clone(), &[self.config.minibatch_size, act_dim]);
                let old_lp = Tensor::from_data(mb_old_lp.clone(), &[self.config.minibatch_size]);
                let adv = Tensor::from_data(mb_adv.clone(), &[self.config.minibatch_size]);
                let ret = Tensor::from_data(mb_ret.clone(), &[self.config.minibatch_size, 1]);

                let (mean, value) = self.ac.forward(&x);
                let new_lp = a.gaussian_log_prob_diag(&mean, &self.ac.log_std);

                let log_ratio = new_lp.sub(&old_lp);
                let ratio = log_ratio.exp();
                let surr1 = ratio.mul(&adv);
                let clipped_ratio =
                    ratio.clamp_scalar(1.0 - self.config.clip_coef, 1.0 + self.config.clip_coef);
                let surr2 = clipped_ratio.mul(&adv);
                let policy_loss = surr1.minimum(&surr2).mean().neg();

                let v_diff = value.sub(&ret);
                let value_loss = v_diff.mul(&v_diff).mean();

                let scaled_v = scalar_mul(&value_loss, self.config.vf_coef);
                let total_loss = policy_loss.add(&scaled_v);

                let mut grads = backward(&total_loss);
                {
                    let params = self.ac.parameters_mut();
                    clip_grad_norm(&mut grads, &params, self.config.max_grad_norm);
                }
                let mut params = self.ac.parameters_mut();
                self.adam.step(&mut params, &grads);

                // Stats — Schulman k3 approximation of KL.
                let approx_kl = {
                    let r_data = ratio.data();
                    let mut sum = 0.0f32;
                    for &r in r_data {
                        sum += (r - 1.0) - (r.max(1e-8)).ln();
                    }
                    sum / self.config.minibatch_size as f32
                };
                let clip_frac = {
                    let r_data = ratio.data();
                    let mut c = 0;
                    for &r in r_data {
                        if (r - 1.0).abs() > self.config.clip_coef {
                            c += 1;
                        }
                    }
                    c as f32 / self.config.minibatch_size as f32
                };

                sum_policy_loss += policy_loss.data()[0];
                sum_value_loss += value_loss.data()[0];
                sum_approx_kl += approx_kl;
                sum_clip_frac += clip_frac;
                num_minibatches += 1;

                if let Some(target) = self.config.target_kl {
                    if approx_kl > target {
                        break 'outer;
                    }
                }
                start = end;
            }
        }
        let denom = num_minibatches.max(1) as f32;
        let explained_variance = explained_var(&rollout.values, returns);
        UpdateStats {
            policy_loss: sum_policy_loss / denom,
            value_loss: sum_value_loss / denom,
            approx_kl: sum_approx_kl / denom,
            clip_fraction: sum_clip_frac / denom,
            explained_variance,
            epochs_run,
        }
    }
}

/// Multiply a tensor by a scalar via element-wise mul with a constant tensor.
/// Builds a fresh graph node so the gradient still flows.
fn scalar_mul(t: &Tensor, c: f32) -> Tensor {
    let n = t.numel();
    let const_t = Tensor::from_data(vec![c; n], t.shape());
    t.mul(&const_t)
}

/// Global-L2 grad-norm clipping, rescaling each parameter's gradient in place
/// via `GradStore::insert`.
fn clip_grad_norm(grads: &mut GradStore, params: &[&mut Tensor], max_norm: f32) {
    let mut sq = 0.0f32;
    for p in params.iter() {
        if let Some(g) = grads.get(p.id()) {
            for &x in g.data() {
                sq += x * x;
            }
        }
    }
    let norm = sq.sqrt();
    if norm <= max_norm || norm == 0.0 {
        return;
    }
    let scale = max_norm / norm;
    let rescaled: Vec<(walklab_autodiff::TensorId, Tensor)> = params
        .iter()
        .filter_map(|p| {
            grads.get(p.id()).map(|g| {
                let scaled: Vec<f32> = g.data().iter().map(|x| x * scale).collect();
                (p.id(), Tensor::from_data(scaled, g.shape()))
            })
        })
        .collect();
    for (id, t) in rescaled {
        grads.insert(id, t);
    }
}

fn explained_var(values: &[f32], returns: &[f32]) -> f32 {
    let n = values.len() as f32;
    let mean_ret: f32 = returns.iter().sum::<f32>() / n;
    let mut var_ret = 0.0f32;
    let mut var_diff = 0.0f32;
    for (v, r) in values.iter().zip(returns) {
        var_ret += (r - mean_ret).powi(2);
        var_diff += (r - v).powi(2);
    }
    if var_ret < 1e-8 {
        return 0.0;
    }
    1.0 - var_diff / var_ret
}

fn shuffle(indices: &mut [usize], rng: &mut Rng) {
    for i in (1..indices.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        indices.swap(i, j);
    }
}
