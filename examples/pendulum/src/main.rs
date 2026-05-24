use walklab_core::Vec2;
use walklab_physics::{Body, RevoluteJoint, Shape, World};

const G: f32 = 9.81;
const DT: f32 = 1.0 / 200.0;
const SIM_SECONDS: f32 = 60.0;
const STEPS: usize = (SIM_SECONDS / DT) as usize;

const LINK_HALF_X: f32 = 0.05;
const LINK_HALF_Y: f32 = 0.25;
const LINK_MASS: f32 = 1.0;
// I = m·(w² + h²) / 12 for a uniform rectangle.
const LINK_INERTIA: f32 =
    LINK_MASS * (4.0 * LINK_HALF_X * LINK_HALF_X + 4.0 * LINK_HALF_Y * LINK_HALF_Y) / 12.0;

fn main() {
    let mut w = World::new(Vec2::new(0.0, -G));
    w.velocity_iterations = 8;
    w.position_iterations = 3;

    let pivot = Vec2::new(0.0, 1.5);
    let link_shape = Shape::Box {
        half_extents: Vec2::new(LINK_HALF_X, LINK_HALF_Y),
    };
    // Anchor body: dummy static box, filtered from contacts by the joint.
    let anchor_shape = Shape::Box {
        half_extents: Vec2::splat(0.01),
    };
    let anchor_id = w.add_body(Body::new_static(pivot, anchor_shape));

    // Top link: COM 0.25 m below the pivot. Anchor at its top edge.
    let top_id = w.add_body(Body::new_dynamic(
        LINK_MASS,
        LINK_INERTIA,
        Vec2::new(0.0, pivot.y - LINK_HALF_Y),
        link_shape,
    ));
    // Bottom link: COM 0.75 m below the pivot. Anchor at its top edge.
    let bot_id = w.add_body(Body::new_dynamic(
        LINK_MASS,
        LINK_INERTIA,
        Vec2::new(0.0, pivot.y - 3.0 * LINK_HALF_Y),
        link_shape,
    ));

    w.add_joint(RevoluteJoint::new(
        anchor_id,
        top_id,
        Vec2::zero(),
        Vec2::new(0.0, LINK_HALF_Y),
    ));
    w.add_joint(RevoluteJoint::new(
        top_id,
        bot_id,
        Vec2::new(0.0, -LINK_HALF_Y),
        Vec2::new(0.0, LINK_HALF_Y),
    ));

    // Kick the bottom link sideways. Without a perturbation the pendulum
    // is in (unstable) equilibrium and you can't tell if the constraint is
    // actually doing work.
    w.bodies[bot_id as usize].vel = Vec2::new(0.5, 0.0);

    println!(
        "# 2-link pendulum, dt={:.5}, {} s ({} steps)",
        DT, SIM_SECONDS, STEPS
    );
    println!("t,j1_drift,j2_drift,max_drift_so_far");

    let mut max_drift = 0.0f32;
    let mut next_print = 0.0f32;
    let print_every = 5.0f32;

    for step in 0..STEPS {
        w.step(DT);
        let t = (step + 1) as f32 * DT;
        let j1_drift = (w.joints[0].anchor_b_world(&w.bodies)
            - w.joints[0].anchor_a_world(&w.bodies))
        .length();
        let j2_drift = (w.joints[1].anchor_b_world(&w.bodies)
            - w.joints[1].anchor_a_world(&w.bodies))
        .length();
        max_drift = max_drift.max(j1_drift).max(j2_drift);
        if t + DT * 0.5 >= next_print {
            println!("{:.1},{:.7},{:.7},{:.7}", t, j1_drift, j2_drift, max_drift);
            next_print += print_every;
        }
    }

    let pass = max_drift < 1e-3;
    println!(
        "M3 gate (max anchor drift < 1e-3 over 60 s): {} (max_drift = {:.7})",
        if pass { "PASS" } else { "FAIL" },
        max_drift
    );
    if !pass {
        std::process::exit(1);
    }
}
