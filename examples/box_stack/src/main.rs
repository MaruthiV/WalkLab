use std::collections::VecDeque;

use walklab_core::Vec2;
use walklab_physics::{Body, Shape, World};

const G: f32 = 9.81;
const DT: f32 = 1.0 / 200.0; // 200 Hz physics (DESIGN.md §5.1)
const SIM_SECONDS: f32 = 60.0;
const STEPS: usize = (SIM_SECONDS / DT) as usize;
const SAMPLE_EVERY_STEPS: usize = (5.0 / DT) as usize; // every 5 sim-seconds
const WINDOW_STEPS: usize = (1.0 / DT) as usize; // max |v| over trailing 1 s

const NUM_BOXES: usize = 10;
const BOX_HALF: f32 = 0.5; // 1 m × 1 m
const BOX_MASS: f32 = 1.0;
// I = m(w² + h²)/12 for a uniform rectangle. Unit square + unit mass → 1/6.
const BOX_INERTIA: f32 =
    BOX_MASS * (2.0 * BOX_HALF * 2.0 * BOX_HALF + 2.0 * BOX_HALF * 2.0 * BOX_HALF) / 12.0;

fn main() {
    let mut world = World::new(Vec2::new(0.0, -G));
    // M2 default solver budget. This is enough for stacks up to ~5 high with
    // the current sequential PGS; taller stacks need the 2-point block solver
    // (TODO before M3) to hit the |v| < 0.01 hard gate.
    world.velocity_iterations = 8;
    world.position_iterations = 3;

    // Ground: 100 m wide, 1 m tall, top surface at y=0.
    world.add_body(Body::new_static(
        Vec2::new(0.0, -0.5),
        Shape::Box {
            half_extents: Vec2::new(50.0, 0.5),
        },
    ));

    // 10 boxes centered on x=0, stacked with their centers at y = 0.5, 1.5, ...
    // Stack starts just touching so they settle from rest under gravity rather
    // than dropping in from height — the hard gate is settled |v|, not transient.
    for i in 0..NUM_BOXES {
        let y = BOX_HALF + (i as f32) * (2.0 * BOX_HALF);
        world.add_body(Body::new_dynamic(
            BOX_MASS,
            BOX_INERTIA,
            Vec2::new(0.0, y),
            Shape::Box {
                half_extents: Vec2::splat(BOX_HALF),
            },
        ));
    }

    let mut window: VecDeque<f32> = VecDeque::with_capacity(WINDOW_STEPS);

    println!("# box_stack: {NUM_BOXES} boxes on static ground, dt={DT}, {SIM_SECONDS} s");
    println!("t,max_v_over_last_1s");
    for step in 0..=STEPS {
        let step_max_v = world
            .bodies
            .iter()
            .filter(|b| !b.is_static())
            .map(|b| b.vel.length())
            .fold(0.0f32, f32::max);
        if window.len() == WINDOW_STEPS {
            window.pop_front();
        }
        window.push_back(step_max_v);

        if step % SAMPLE_EVERY_STEPS == 0 {
            let max_v = window.iter().copied().fold(0.0f32, f32::max);
            let t = step as f32 * DT;
            println!("{t:.1},{max_v:.6}");
        }

        if step < STEPS {
            world.step(DT);
        }
    }

    // M2 hard gate: max body |v| < 0.01 m/s in the final 1 s window.
    let final_max_v = window.iter().copied().fold(0.0f32, f32::max);
    let status = if final_max_v < 0.01 { "PASS" } else { "FAIL" };
    eprintln!("M2 gate (max |v| < 0.01 over last 1 s): {status} (max_v = {final_max_v:.6})");
}
