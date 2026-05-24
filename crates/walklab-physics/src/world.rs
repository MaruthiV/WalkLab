use std::collections::HashMap;

use walklab_core::Vec2;

use crate::body::Body;
use crate::broad_phase;
use crate::contact_box_box;
use crate::contact_cache::{ContactCache, ContactKey};
use crate::integrator::{integrate_position, integrate_velocity};
use crate::solver::{build_normal_contact, solve_positions, solve_velocities, Contact};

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
    /// 3. build contact rows (warm-start from cache)
    /// 4. PGS velocity solve
    /// 5. integrate position with the corrected velocity
    /// 6. NGS position solve
    /// 7. write back accumulated impulses to the cache
    pub fn step(&mut self, dt: f32) {
        for body in &mut self.bodies {
            integrate_velocity(body, dt, self.gravity);
        }

        let pairs = broad_phase::brute_force(&self.bodies);

        let mut contacts: Vec<Contact> = Vec::new();
        let mut keys: Vec<ContactKey> = Vec::new();
        for (i, j) in pairs {
            let Some(manifold) =
                contact_box_box::box_box(&self.bodies[i as usize], &self.bodies[j as usize])
            else {
                continue;
            };
            for point in manifold.points() {
                let key = ContactKey::new(i, j, point.feature_pair);
                let warm_lambda = self.contact_cache.lookup(&key);
                let mut warm_point = *point;
                warm_point.lambda_n = warm_lambda;
                let contact = build_normal_contact(
                    &self.bodies,
                    i,
                    j,
                    manifold.normal,
                    &warm_point,
                    self.restitution,
                );
                contacts.push(contact);
                keys.push(key);
            }
        }

        solve_velocities(&mut contacts, &mut self.bodies, self.velocity_iterations);

        for body in &mut self.bodies {
            integrate_position(body, dt);
        }

        solve_positions(&contacts, &mut self.bodies, self.position_iterations);

        let mut next_cache = HashMap::with_capacity(contacts.len());
        for (c, key) in contacts.into_iter().zip(keys) {
            next_cache.insert(key, c.lambda);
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
        // Bodies 5m apart horizontally so the broad phase never pairs them —
        // pure gravity test in the new pipeline. mean_y must still drop below
        // -50 after 5 s like in the old single-body integrator path.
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
        // Single box dropped half a meter onto a static ground; after a few
        // hundred steps it should be settled near rest with depth ≤ slop and
        // |vel| close to zero.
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
        // Bottom of box should rest near top of ground (y=0).
        let bottom_y = box_body.pos.y - 0.5;
        assert!(bottom_y.abs() < 0.05, "bottom_y = {}", bottom_y);
    }
}
