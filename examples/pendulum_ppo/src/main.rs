use std::time::Instant;

use walklab_autodiff::Rng;
use walklab_ppo::{ActorCritic, PendulumEnv, PpoConfig, Trainer};

const NUM_ENVS: usize = 4;
const NUM_STEPS: usize = 1024;
const TOTAL_TIMESTEPS: usize = 1_000_000;
const HIDDEN: usize = 64;
const INITIAL_LOG_STD: f32 = -0.5;
const GATE_RETURN: f32 = -200.0;
const TIME_BUDGET_SECS: f32 = 120.0;
const INITIAL_LR: f32 = 3e-4;

fn main() {
    let mut rng = Rng::new(0xA5A5_A5A5);
    let mut env = PendulumEnv::new(NUM_ENVS, 0xC0FFEE);
    let ac = ActorCritic::new(env.obs_dim_static(), 1, HIDDEN, INITIAL_LOG_STD, &mut rng);
    let cfg = PpoConfig {
        num_steps: NUM_STEPS,
        update_epochs: 10,
        minibatch_size: 64,
        gamma: 0.9,
        gae_lambda: 0.95,
        clip_coef: 0.2,
        vf_coef: 0.5,
        ent_coef: 0.0,
        max_grad_norm: 0.5,
        lr: INITIAL_LR,
        target_kl: None,
        normalise_obs: false,
        normalise_adv: true,
    };
    let mut trainer = Trainer::new(ac, cfg, 0xDEAD_BEEF);

    let updates = TOTAL_TIMESTEPS / (NUM_ENVS * NUM_STEPS);
    println!(
        "# PPO Pendulum-v1: {} envs × {} steps × {} updates ({} timesteps)",
        NUM_ENVS,
        NUM_STEPS,
        updates,
        NUM_ENVS * NUM_STEPS * updates
    );
    println!("update,steps,ep_return,policy_loss,value_loss,approx_kl,clip_frac,ev,secs");

    let started = Instant::now();
    let mut ep_return_acc: Vec<f32> = vec![0.0; NUM_ENVS];
    let mut completed_returns: Vec<f32> = Vec::new();
    let mut last_mean_return = f32::NEG_INFINITY;

    for u in 0..updates {
        // Linear LR anneal — CleanRL default for Pendulum-v1.
        let frac = 1.0 - (u as f32) / (updates as f32);
        trainer.adam.lr = INITIAL_LR * frac.max(0.0);
        let (rollout, stats) = trainer.rollout_and_update(&mut env);
        // Aggregate episodic returns from the rollout (use truncations + terminals).
        for t in 0..rollout.num_steps {
            for (e, acc) in ep_return_acc.iter_mut().enumerate() {
                *acc += rollout.rewards[t * NUM_ENVS + e];
                if rollout.dones[t * NUM_ENVS + e] {
                    completed_returns.push(*acc);
                    *acc = 0.0;
                }
            }
        }
        // Keep the last 32 completed episodes for the moving average.
        if completed_returns.len() > 32 {
            let drop = completed_returns.len() - 32;
            completed_returns.drain(..drop);
        }
        let mean_return = if completed_returns.is_empty() {
            f32::NEG_INFINITY
        } else {
            completed_returns.iter().sum::<f32>() / completed_returns.len() as f32
        };
        last_mean_return = mean_return;
        let secs = started.elapsed().as_secs_f32();
        if (u + 1) % 5 == 0 || u == 0 || u == updates - 1 {
            println!(
                "{},{},{:.2},{:.4},{:.4},{:.4},{:.3},{:.3},{:.1}",
                u + 1,
                (u + 1) * NUM_ENVS * NUM_STEPS,
                mean_return,
                stats.policy_loss,
                stats.value_loss,
                stats.approx_kl,
                stats.clip_fraction,
                stats.explained_variance,
                secs,
            );
        }
        if secs > TIME_BUDGET_SECS {
            println!("# time budget reached at update {} ({:.1}s)", u + 1, secs);
            break;
        }
    }

    let secs = started.elapsed().as_secs_f32();
    let pass = last_mean_return > GATE_RETURN && secs < TIME_BUDGET_SECS;
    println!();
    println!("final mean return (last 32 eps): {:.2}", last_mean_return);
    println!("wall-clock: {:.1} s (budget {} s)", secs, TIME_BUDGET_SECS);
    println!(
        "M6 gate (mean return > -200 in < {:.0}s): {}",
        TIME_BUDGET_SECS,
        if pass { "PASS" } else { "FAIL" }
    );
    if !pass {
        std::process::exit(1);
    }
}

trait PendulumExt {
    fn obs_dim_static(&self) -> usize;
}

impl PendulumExt for PendulumEnv {
    fn obs_dim_static(&self) -> usize {
        use walklab_ppo::VecEnv;
        self.obs_dim()
    }
}
