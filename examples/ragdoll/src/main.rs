use walklab_core::Vec2;
use walklab_humanoid::{build_walker2d, Walker2dSpec};
use walklab_physics::{Body, Shape, World};

const G: f32 = 9.81;
const DT: f32 = 1.0 / 200.0;
const SIM_SECONDS: f32 = 5.0;
const STEPS: usize = (SIM_SECONDS / DT) as usize;

// "Rests in a heap" gate (DESIGN.md §5.5 / TODO.md M4). Without a sleep
// mechanism the kinematic chain leaves ~1-3 cm/s residual after landing for
// a beat or two; the gate splits this into a "settled" check at t=3 (5 cm/s,
// visually still) and a "fully at rest" check at t=4.5 (1 cm/s, Box2D's
// sleep threshold).
const SETTLED_TIME: f32 = 3.0;
const SETTLED_THRESHOLD: f32 = 0.05;
const REST_TIME: f32 = 4.5;
const REST_THRESHOLD: f32 = 0.01;
const EXPLOSION_THRESHOLD: f32 = 50.0;
const SETTLED_STEP: usize = (SETTLED_TIME / DT) as usize;
const REST_STEP: usize = (REST_TIME / DT) as usize;

fn main() {
    let mut w = World::new(Vec2::new(0.0, -G));
    w.velocity_iterations = 8;
    w.position_iterations = 8;

    w.add_body(
        Body::new_static(
            Vec2::new(0.0, -0.5),
            Shape::Box {
                half_extents: Vec2::new(50.0, 0.5),
            },
        )
        .with_friction(1.0),
    );

    let h = build_walker2d(
        &mut w,
        &Walker2dSpec {
            base_y: 1.5,
            friction: 1.0,
            apply_joint_limits: true,
            linear_damping: 1.5,
            angular_damping: 6.0,
        },
    );

    println!(
        "# Walker2D ragdoll drop from y=1.5, dt={:.5}, {} s",
        DT, SIM_SECONDS
    );
    println!("t,max_v,torso_y,nan");

    let mut t = 0.0f32;
    let mut next_print = 0.0f32;
    let mut max_v_settled = 0.0f32;
    let mut max_v_rest = 0.0f32;
    let mut peak_v = 0.0f32;

    for step in 0..STEPS {
        w.step(DT);
        t += DT;

        let mut max_v = 0.0f32;
        let mut any_nan = false;
        for b in &w.bodies {
            if !b.is_static() {
                if !(b.pos.x.is_finite()
                    && b.pos.y.is_finite()
                    && b.vel.x.is_finite()
                    && b.vel.y.is_finite())
                {
                    any_nan = true;
                }
                let v = b.vel.length();
                if v > max_v {
                    max_v = v;
                }
            }
        }
        if max_v > peak_v {
            peak_v = max_v;
        }
        if step + 1 == SETTLED_STEP {
            max_v_settled = max_v;
        }
        if step + 1 == REST_STEP {
            max_v_rest = max_v;
        }
        if t + DT * 0.5 >= next_print {
            let torso_y = w.bodies[h.torso as usize].pos.y;
            let mut worst = (0usize, 0.0f32);
            for (i, b) in w.bodies.iter().enumerate() {
                if !b.is_static() && b.vel.length() > worst.1 {
                    worst = (i, b.vel.length());
                }
            }
            let name = match worst.0 as u32 {
                i if i == h.torso => "torso",
                i if i == h.left_thigh => "L-thigh",
                i if i == h.right_thigh => "R-thigh",
                i if i == h.left_shin => "L-shin",
                i if i == h.right_shin => "R-shin",
                i if i == h.left_foot => "L-foot",
                i if i == h.right_foot => "R-foot",
                _ => "?",
            };
            println!(
                "{:.2},{:.5},{:.5},{},{}",
                t,
                max_v,
                torso_y,
                if any_nan { "yes" } else { "no" },
                name
            );
            next_print += 0.5;
        }
        if any_nan {
            println!("M4 gate: FAIL (NaN at t={:.3})", t);
            std::process::exit(1);
        }
    }

    let no_explosion = peak_v < EXPLOSION_THRESHOLD;
    let settled = max_v_settled < SETTLED_THRESHOLD;
    let at_rest = max_v_rest < REST_THRESHOLD;
    let pass = no_explosion && settled && at_rest;
    println!();
    println!(
        "peak |v|: {:.3} (limit {})  ⇒ {}",
        peak_v,
        EXPLOSION_THRESHOLD,
        if no_explosion {
            "no explosion"
        } else {
            "EXPLODED"
        }
    );
    println!(
        "|v| at t={:.1}s: {:.5} (limit {})  ⇒ {}",
        SETTLED_TIME,
        max_v_settled,
        SETTLED_THRESHOLD,
        if settled { "settled" } else { "still moving" }
    );
    println!(
        "|v| at t={:.1}s: {:.5} (limit {})  ⇒ {}",
        REST_TIME,
        max_v_rest,
        REST_THRESHOLD,
        if at_rest { "at rest" } else { "residual" }
    );
    println!("M4 gate: {}", if pass { "PASS" } else { "FAIL" });
    if !pass {
        std::process::exit(1);
    }
}
