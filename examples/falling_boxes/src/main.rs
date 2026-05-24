use walklab_core::Vec2;
use walklab_physics::{Body, Shape, World};

// Tiny LCG so the example stays dependency-free. The constants come from
// Numerical Recipes; we only need varied initial conditions, not statistical
// quality.
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next_unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        // Upper bits have a longer period than the low bits of an LCG.
        ((self.0 >> 33) as f32) / ((1u64 << 31) as f32)
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_unit()
    }
}

const G: f32 = 9.81;
const DT: f32 = 1.0 / 120.0;
const STEPS: usize = 600;
const N_BODIES: usize = 100;

fn main() {
    let mut world = World::new(Vec2::new(0.0, -G));
    let mut rng = Lcg::new(0xDEAD_BEEF);

    let shape = Shape::Box {
        half_extents: Vec2::splat(0.5),
    };
    for _ in 0..N_BODIES {
        let pos = Vec2::new(rng.range(-10.0, 10.0), rng.range(5.0, 15.0));
        let mut body = Body::new_dynamic(1.0, 1.0, pos, shape);
        body.vel = Vec2::new(rng.range(-1.0, 1.0), rng.range(-1.0, 1.0));
        world.add_body(body);
    }

    println!("# falling_boxes: {N_BODIES} bodies, dt={DT}, steps={STEPS}");
    println!("step,mean_y,mean_speed");
    for step in 0..=STEPS {
        if step % 60 == 0 {
            let n = world.bodies.len() as f32;
            let mean_y = world.bodies.iter().map(|b| b.pos.y).sum::<f32>() / n;
            let mean_speed = world.bodies.iter().map(|b| b.vel.length()).sum::<f32>() / n;
            println!("{step},{mean_y:.3},{mean_speed:.3}");
        }
        if step < STEPS {
            world.step(DT);
        }
    }
}
