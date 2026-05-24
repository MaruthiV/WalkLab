use std::collections::HashMap;

use walklab_core::Vec2;

use crate::body::Body;
use crate::broad_phase;
use crate::contact_box_box;
use crate::contact_cache::{ContactCache, ContactKey};
use crate::integrator::{integrate_position, integrate_velocity};
use crate::solver::{build_solver_manifold, solve_positions, solve_velocities};

pub type BodyId = u32;

pub struct World {
    pub bodies: Vec<Body>,
    pub gravity: Vec2,
    pub restitution: f32,
    pub velocity_iterations: usize,
    pub position_iterations: usize,
    pub contact_cache: ContactCache,
}

impl World {
    pub fn new(gravity: Vec2) -> Self {
        Self {
            bodies: Vec::new(),
            gravity,
            restitution: 0.0,
            velocity_iterations: 8,
            position_iterations: 3,
            contact_cache: ContactCache::new(),
        }
    }

    pub fn add_body(&mut self, body: Body) -> BodyId {
        let id = self.bodies.len() as BodyId;
        self.bodies.push(body);
        id
    }

    /// Full physics tick:
    /// 1. apply gravity to velocity
    /// 2. broad + narrow phase ⇒ manifolds
    /// 3. build solver manifolds (warm-start from cache, 2-point block solve ready)
    /// 4. PGS velocity solve (block solve for 2-point manifolds)
    /// 5. integrate position with the corrected velocity
    /// 6. NGS position solve
    /// 7. write back accumulated impulses to the cache
    pub fn step(&mut self, dt: f32) {
        for body in &mut self.bodies {
            integrate_velocity(body, dt, self.gravity);
        }

        let pairs = broad_phase::brute_force(&self.bodies);

        let mut manifolds = Vec::with_capacity(pairs.len());
        // Parallel arrays to manifolds: keys[m][i] is the cache key for
        // manifolds[m].points[i]. Sentinel `FeaturePair(0)` is replaced.
        let mut keys: Vec<[Option<ContactKey>; 2]> = Vec::with_capacity(pairs.len());

        for (i, j) in pairs {
            let Some(raw) =
                contact_box_box::box_box(&self.bodies[i as usize], &self.bodies[j as usize])
            else {
                continue;
            };
            let mut warm = [0.0f32; 2];
            let mut row_keys: [Option<ContactKey>; 2] = [None, None];
            for (k, point) in raw.points().iter().enumerate() {
                let key = ContactKey::new(i, j, point.feature_pair);
                warm[k] = self.contact_cache.lookup(&key);
                row_keys[k] = Some(key);
            }
            manifolds.push(build_solver_manifold(
                &self.bodies,
                i,
                j,
                &raw,
                self.restitution,
                warm,
            ));
            keys.push(row_keys);
        }

        solve_velocities(&mut manifolds, &mut self.bodies, self.velocity_iterations);

        for body in &mut self.bodies {
            integrate_position(body, dt);
        }

        solve_positions(&manifolds, &mut self.bodies, self.position_iterations);

        let mut next_cache = HashMap::with_capacity(manifolds.len() * 2);
        for (m, row_keys) in manifolds.iter().zip(keys.iter()) {
            for (i, key_slot) in row_keys.iter().enumerate().take(m.count as usize) {
                if let Some(k) = key_slot {
                    next_cache.insert(*k, m.points[i].lambda);
                }
            }
        }
        self.contact_cache.replace(next_cache);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Shape;

    fn unit_box() -> Shape {
        Shape::Box {
            half_extents: Vec2::splat(0.5),
        }
    }

    #[test]
    fn add_body_returns_sequential_ids() {
        let mut w = World::new(Vec2::zero());
        let a = w.add_body(Body::new_dynamic(1.0, 1.0, Vec2::zero(), unit_box()));
        let b = w.add_body(Body::new_dynamic(1.0, 1.0, Vec2::zero(), unit_box()));
        assert_eq!(a, 0);
        assert_eq!(b, 1);
        assert_eq!(w.bodies.len(), 2);
    }

    #[test]
    fn free_fall_of_widely_spaced_bodies() {
        let mut w = World::new(Vec2::new(0.0, -9.81));
        for i in 0..20 {
            w.add_body(Body::new_dynamic(
                1.0,
                1.0,
                Vec2::new(i as f32 * 5.0, 10.0),
                unit_box(),
            ));
        }
        for _ in 0..600 {
            w.step(1.0 / 120.0);
        }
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

    #[test]
    fn box_resting_on_ground_does_not_sink() {
        let mut w = World::new(Vec2::new(0.0, -9.81));
        w.add_body(Body::new_static(
            Vec2::new(0.0, -0.5),
            Shape::Box {
                half_extents: Vec2::new(10.0, 0.5),
            },
        ));
        w.add_body(Body::new_dynamic(
            1.0,
            1.0 / 6.0,
            Vec2::new(0.0, 0.5),
            unit_box(),
        ));
        for _ in 0..600 {
            w.step(1.0 / 200.0);
        }
        let box_body = &w.bodies[1];
        assert!(box_body.vel.length() < 0.05, "vel = {:?}", box_body.vel);
        let bottom_y = box_body.pos.y - 0.5;
        assert!(bottom_y.abs() < 0.05, "bottom_y = {}", bottom_y);
    }

    #[test]
    fn ten_box_stack_settles_below_hard_gate() {
        // M2 hard gate: 10-box stack stable for 60 s with max |v| < 0.01.
        // Default 8 vel + 3 pos iters; the block solver is what makes this
        // achievable. See solver::solve_velocity_block_2pt.
        let mut w = World::new(Vec2::new(0.0, -9.81));
        w.add_body(Body::new_static(
            Vec2::new(0.0, -0.5),
            Shape::Box {
                half_extents: Vec2::new(50.0, 0.5),
            },
        ));
        let half = 0.5;
        let inertia = 1.0 * (4.0 * half * half + 4.0 * half * half) / 12.0; // m·(w²+h²)/12
        for i in 0..10 {
            w.add_body(Body::new_dynamic(
                1.0,
                inertia,
                Vec2::new(0.0, half + (i as f32) * (2.0 * half)),
                Shape::Box {
                    half_extents: Vec2::splat(half),
                },
            ));
        }
        let dt = 1.0 / 200.0;
        let steps = (60.0 / dt) as usize;
        let window_steps = (1.0 / dt) as usize;
        let mut last_window_max = 0.0f32;
        for step in 0..steps {
            w.step(dt);
            if step + window_steps >= steps {
                let max_v = w
                    .bodies
                    .iter()
                    .filter(|b| !b.is_static())
                    .map(|b| b.vel.length())
                    .fold(0.0f32, f32::max);
                if max_v > last_window_max {
                    last_window_max = max_v;
                }
            }
        }
        assert!(
            last_window_max < 0.01,
            "10-box stack max |v| over last 1 s = {last_window_max} (gate is 0.01)"
        );
    }
}
