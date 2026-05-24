use walklab_core::Vec2;

use crate::body::Body;
use crate::integrator::integrate;

pub type BodyId = u32;

pub struct World {
    pub bodies: Vec<Body>,
    pub gravity: Vec2,
}

impl World {
    pub fn new(gravity: Vec2) -> Self {
        Self {
            bodies: Vec::new(),
            gravity,
        }
    }

    pub fn add_body(&mut self, body: Body) -> BodyId {
        let id = self.bodies.len() as BodyId;
        self.bodies.push(body);
        id
    }

    pub fn step(&mut self, dt: f32) {
        for body in &mut self.bodies {
            integrate(body, dt, self.gravity);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_body_returns_sequential_ids() {
        let mut w = World::new(Vec2::zero());
        let a = w.add_body(Body::new_dynamic(1.0, 1.0, Vec2::zero()));
        let b = w.add_body(Body::new_dynamic(1.0, 1.0, Vec2::zero()));
        assert_eq!(a, 0);
        assert_eq!(b, 1);
        assert_eq!(w.bodies.len(), 2);
    }

    #[test]
    fn world_steps_one_hundred_bodies() {
        let mut w = World::new(Vec2::new(0.0, -9.81));
        for i in 0..100 {
            w.add_body(Body::new_dynamic(1.0, 1.0, Vec2::new(i as f32, 10.0)));
        }
        for _ in 0..600 {
            w.step(1.0 / 120.0);
        }
        assert_eq!(w.bodies.len(), 100);
        // All non-static bodies have fallen; mean y should be solidly negative.
        let mean_y: f32 = w.bodies.iter().map(|b| b.pos.y).sum::<f32>() / w.bodies.len() as f32;
        assert!(mean_y < -50.0, "mean y after 5 s of free fall: {mean_y}");
    }

    #[test]
    fn world_with_no_bodies_steps_cleanly() {
        let mut w = World::new(Vec2::new(0.0, -9.81));
        for _ in 0..10 {
            w.step(1.0 / 60.0);
        }
    }
}
