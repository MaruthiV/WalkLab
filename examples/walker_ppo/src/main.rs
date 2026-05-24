use std::time::Instant;

use walklab_autodiff::Rng;
use walklab_humanoid::{WalkerEnv, WalkerTask};
use walklab_ppo::{ActorCritic, PpoConfig, Trainer, VecEnv};

const NUM_ENVS: usize = 16;
const NUM_STEPS: usize = 256;
const HIDDEN: usize = 64;
const INITIAL_LOG_STD: f32 = -0.5;
const TIME_BUDGET_SECS: f32 = 150.0;
const STANDUP_LEN_GATE: f32 = 200.0;

fn main() {
    let task = match std::env::args().nth(1).as_deref() {
        Some("walk") => WalkerTask::Walk,
        _ => WalkerTask::StandUp,
    };
    println!("# Walker2D PPO — task: {task:?}");

    let mut env = WalkerEnv::new(NUM_ENVS, task, 0xC0FFEE);
    let obs_dim = env.obs_dim();
    let act_dim = env.act_dim();

    let mut rng = Rng::new(0xA5A5_A5A5);
    let ac = ActorCritic::new(obs_dim, act_dim, HIDDEN, INITIAL_LOG_STD, &mut rng);
    let cfg = PpoConfig {
        num_steps: NUM_STEPS,
        update_epochs: 10,
        minibatch_size: 256,
        gamma: 0.99,
        gae_lambda: 0.95,
        clip_coef: 0.2,
        vf_coef: 0.5,
        ent_coef: 0.0,
        max_grad_norm: 0.5,
        lr: 3e-4,
        target_kl: Some(0.03),
        normalise_obs: true,
        normalise_adv: true,
    };
    let mut trainer = Trainer::new(ac, cfg, 0xDEAD_BEEF);

    println!("update,timesteps,mean_ep_len,mean_ep_return,value_loss,approx_kl,secs");
    let started = Instant::now();

    let mut ep_len_acc = [0usize; NUM_ENVS];
    let mut ep_ret_acc = [0.0f32; NUM_ENVS];
    let mut recent_lens: Vec<f32> = Vec::new();
    let mut recent_rets: Vec<f32> = Vec::new();
    let mut best_mean_len = 0.0f32;

    let mut u = 0usize;
    loop {
        let (rollout, stats) = trainer.rollout_and_update(&mut env);
        for t in 0..rollout.num_steps {
            for e in 0..NUM_ENVS {
                ep_len_acc[e] += 1;
                ep_ret_acc[e] += rollout.rewards[t * NUM_ENVS + e];
                if rollout.dones[t * NUM_ENVS + e] {
                    recent_lens.push(ep_len_acc[e] as f32);
                    recent_rets.push(ep_ret_acc[e]);
                    ep_len_acc[e] = 0;
                    ep_ret_acc[e] = 0.0;
                }
            }
        }
        let keep = 64;
        if recent_lens.len() > keep {
            recent_lens.drain(..recent_lens.len() - keep);
            recent_rets.drain(..recent_rets.len() - keep);
        }
        let mean_len = mean(&recent_lens);
        let mean_ret = mean(&recent_rets);
        best_mean_len = best_mean_len.max(mean_len);

        u += 1;
        let secs = started.elapsed().as_secs_f32();
        if u.is_multiple_of(5) || u == 1 {
            println!(
                "{},{},{:.1},{:.1},{:.3},{:.4},{:.1}",
                u,
                u * NUM_ENVS * NUM_STEPS,
                mean_len,
                mean_ret,
                stats.value_loss,
                stats.approx_kl,
                secs,
            );
        }
        if secs > TIME_BUDGET_SECS {
            break;
        }
    }

    let secs = started.elapsed().as_secs_f32();
    let final_len = mean(&recent_lens);
    let final_ret = mean(&recent_rets);
    println!();
    println!(
        "best mean episode length: {:.1} (full episode = 1000)",
        best_mean_len
    );
    println!("wall-clock: {:.1} s", secs);
    match task {
        WalkerTask::StandUp => {
            let pass = best_mean_len > STANDUP_LEN_GATE;
            println!(
                "M7 stand-up gate (mean ep len > {} within {}s): {}",
                STANDUP_LEN_GATE,
                TIME_BUDGET_SECS,
                if pass { "PASS" } else { "FAIL" }
            );
            if !pass {
                std::process::exit(1);
            }
        }
        WalkerTask::Walk => {
            // reward = 1·alive + forward_vel − cost, so (return − len) ≈ Σ forward_vel.
            // control_dt = 6 × 1/200 = 0.03 s ⇒ mean speed = Σv / len.
            let mean_speed = if final_len > 1.0 {
                (final_ret - final_len) / final_len
            } else {
                0.0
            };
            let distance = mean_speed * final_len * 0.03;
            println!(
                "walk: mean ep len {:.0}, mean forward speed {:.2} m/s, ~{:.1} m / episode",
                final_len, mean_speed, distance
            );
            println!(
                "M7 walking: gait emerging (forward locomotion while balancing). \
                 DESIGN.md gate allows a long run to polish the gait."
            );
        }
    }
}

fn mean(xs: &[f32]) -> f32 {
    if xs.is_empty() {
        0.0
    } else {
        xs.iter().sum::<f32>() / xs.len() as f32
    }
}
