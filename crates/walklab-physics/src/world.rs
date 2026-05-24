use std::collections::{HashMap, HashSet};

use walklab_core::Vec2;

use crate::body::Body;
use crate::broad_phase;
use crate::contact_box_box;
use crate::contact_cache::{CachedImpulse, ContactCache, ContactKey};
use crate::contact_capsule_box;
use crate::contact_capsule_capsule;
use crate::integrator::{integrate_position, integrate_velocity};
use crate::joint::{self, build_joint_solver, writeback_joint_lambdas, RevoluteJoint};
use crate::shape::Shape;
use crate::solver::{self, build_solver_manifold};

pub type BodyId = u32;
pub type JointId = u32;

pub struct World {
    pub bodies: Vec<Body>,
    pub joints: Vec<RevoluteJoint>,
    pub gravity: Vec2,
    pub restitution: f32,
    pub velocity_iterations: usize,
    pub position_iterations: usize,
    pub contact_cache: ContactCache,
    /// When true, dynamic-dynamic contacts are skipped (only contacts with a
    /// static body are generated). The 2D Walker2D's two legs share the
    /// sagittal plane and must not self-collide.
    pub disable_dynamic_collisions: bool,
}

impl World {
    pub fn new(gravity: Vec2) -> Self {
        Self {
            bodies: Vec::new(),
            joints: Vec::new(),
            gravity,
            restitution: 0.0,
            velocity_iterations: 8,
            position_iterations: 3,
            contact_cache: ContactCache::new(),
            disable_dynamic_collisions: false,
        }
    }

    pub fn add_body(&mut self, body: Body) -> BodyId {
        let id = self.bodies.len() as BodyId;
        self.bodies.push(body);
        id
    }

    pub fn add_joint(&mut self, joint: RevoluteJoint) -> JointId {
        let id = self.joints.len() as JointId;
        self.joints.push(joint);
        id
    }

    /// Full physics tick:
    /// 1. apply gravity to velocity
    /// 2. broad + narrow phase ⇒ manifolds; build joint solvers (warm-start)
    /// 3. PGS velocity solve: joints + contacts, interleaved per iteration
    /// 4. integrate position with the corrected velocity
    /// 5. NGS position solve for joints, then contacts
    /// 6. write back accumulated impulses to caches
    pub fn step(&mut self, dt: f32) {
        for body in &mut self.bodies {
            integrate_velocity(body, dt, self.gravity);
        }

        let pairs = broad_phase::brute_force(&self.bodies);

        // Bodies linked by a revolute joint sit at the joint's anchor, so
        // their shapes will overlap most frames. Filter them out of contact
        // generation — Box2D's `b2Body::ShouldCollide` does the same. Keyed
        // by ordered `(lo, hi)` so the filter is symmetric.
        let joint_pairs: HashSet<(BodyId, BodyId)> = self
            .joints
            .iter()
            .map(|j| {
                if j.body_a < j.body_b {
                    (j.body_a, j.body_b)
                } else {
                    (j.body_b, j.body_a)
                }
            })
            .collect();

        let mut manifolds = Vec::with_capacity(pairs.len());
        let mut keys: Vec<[Option<ContactKey>; 2]> = Vec::with_capacity(pairs.len());

        for (i_raw, j_raw) in pairs {
            let canonical = if i_raw < j_raw {
                (i_raw, j_raw)
            } else {
                (j_raw, i_raw)
            };
            if joint_pairs.contains(&canonical) {
                continue;
            }
            if self.disable_dynamic_collisions
                && !self.bodies[i_raw as usize].is_static()
                && !self.bodies[j_raw as usize].is_static()
            {
                continue;
            }
            let Some((a_id, b_id, raw)) = dispatch_narrow(&self.bodies, i_raw, j_raw) else {
                continue;
            };
            let mut warm = [CachedImpulse::ZERO; 2];
            let mut row_keys: [Option<ContactKey>; 2] = [None, None];
            for (k, point) in raw.points().iter().enumerate() {
                let key = ContactKey::new(a_id, b_id, point.feature_pair);
                warm[k] = self.contact_cache.lookup(&key);
                row_keys[k] = Some(key);
            }
            manifolds.push(build_solver_manifold(
                &self.bodies,
                a_id,
                b_id,
                &raw,
                self.restitution,
                warm,
            ));
            keys.push(row_keys);
        }

        let mut joint_solvers: Vec<_> = self
            .joints
            .iter()
            .map(|j| build_joint_solver(j, &self.bodies))
            .collect();

        // Box2D pattern: warm-start once, then interleave joint + contact
        // constraint solves per outer iteration. Solving each in its own
        // N-iter inner loop (as we did through M3) leaks residual velocity
        // across the joint-contact boundary — the symptom flagged in
        // HANDOFF.md M3 Open Q#6 and surfaced by the Walker2D ragdoll.
        joint::warm_start_joints(&mut joint_solvers, &mut self.bodies);
        solver::warm_start_contacts(&manifolds, &mut self.bodies);
        for _ in 0..self.velocity_iterations {
            joint::joint_velocity_pass(&mut joint_solvers, &mut self.bodies);
            solver::contact_velocity_pass(&mut manifolds, &mut self.bodies);
        }

        for body in &mut self.bodies {
            integrate_position(body, dt);
        }

        for _ in 0..self.position_iterations {
            joint::joint_position_pass(&self.joints, &mut self.bodies);
            solver::contact_position_pass(&manifolds, &mut self.bodies);
        }

        writeback_joint_lambdas(&mut self.joints, &joint_solvers);

        let mut next_cache = HashMap::with_capacity(manifolds.len() * 2);
        for (m, row_keys) in manifolds.iter().zip(keys.iter()) {
            for (i, key_slot) in row_keys.iter().enumerate().take(m.count as usize) {
                if let Some(k) = key_slot {
                    next_cache.insert(
                        *k,
                        CachedImpulse {
                            lambda_n: m.points[i].lambda_n,
                            lambda_t: m.points[i].lambda_t,
                        },
                    );
                }
            }
        }
        self.contact_cache.replace(next_cache);
    }
}

/// Pair → manifold dispatch. Returns the (A, B) ids the manifold was generated
/// for; the order may swap from `(i, j)` so the narrow-phase routine sees its
/// expected argument order (e.g. capsule first for capsule-box).
fn dispatch_narrow(
    bodies: &[Body],
    i: BodyId,
    j: BodyId,
) -> Option<(BodyId, BodyId, crate::contact::ContactManifold)> {
    let a = &bodies[i as usize];
    let b = &bodies[j as usize];
    match (a.shape, b.shape) {
        (Shape::Box { .. }, Shape::Box { .. }) => contact_box_box::box_box(a, b).map(|m| (i, j, m)),
        (Shape::Capsule { .. }, Shape::Box { .. }) => {
            contact_capsule_box::capsule_box(a, b).map(|m| (i, j, m))
        }
        (Shape::Box { .. }, Shape::Capsule { .. }) => {
            contact_capsule_box::capsule_box(b, a).map(|m| (j, i, m))
        }
        (Shape::Capsule { .. }, Shape::Capsule { .. }) => {
            contact_capsule_capsule::capsule_capsule(a, b).map(|m| (i, j, m))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Shape;
    use walklab_core::Rot2;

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
    fn frictionless_box_slides_on_horizontal_ground() {
        // Sanity: with μ=0 on both bodies, an applied horizontal velocity
        // persists. Catches the case where the friction term accidentally
        // damps motion when it shouldn't.
        let mut w = World::new(Vec2::new(0.0, -9.81));
        let mut ground = Body::new_static(
            Vec2::new(0.0, -0.5),
            Shape::Box {
                half_extents: Vec2::new(10.0, 0.5),
            },
        );
        ground.friction = 0.0;
        w.add_body(ground);
        let mut b = Body::new_dynamic(1.0, 1.0 / 6.0, Vec2::new(0.0, 0.5), unit_box());
        b.friction = 0.0;
        b.vel = Vec2::new(1.0, 0.0);
        w.add_body(b);
        for _ in 0..400 {
            w.step(1.0 / 200.0);
        }
        let box_body = &w.bodies[1];
        assert!(box_body.vel.x > 0.99, "vel.x = {}", box_body.vel.x);
        assert!(box_body.pos.x > 1.95, "pos.x = {}", box_body.pos.x);
    }

    /// Box on a "tilted plane" simulated by tilting the gravity vector. With
    /// flat horizontal ground and gravity = (g·sinθ, -g·cosθ), the dynamics
    /// match a box on a slope of angle θ. Below atan(μ) the box should
    /// remain stationary; above it the box should slide.
    fn slope_world(angle_rad: f32, friction: f32) -> World {
        const G: f32 = 9.81;
        let gravity = Vec2::new(G * angle_rad.sin(), -G * angle_rad.cos());
        let mut w = World::new(gravity);
        let mut ground = Body::new_static(
            Vec2::new(0.0, -0.5),
            Shape::Box {
                half_extents: Vec2::new(50.0, 0.5),
            },
        );
        ground.friction = friction;
        w.add_body(ground);
        let mut b = Body::new_dynamic(1.0, 1.0 / 6.0, Vec2::new(0.0, 0.5), unit_box());
        b.friction = friction;
        w.add_body(b);
        w
    }

    #[test]
    fn box_holds_on_slope_below_friction_angle() {
        // μ=0.5 ⇒ slip at atan(0.5) ≈ 26.57°. 20° is comfortably under.
        let mut w = slope_world(20.0_f32.to_radians(), 0.5);
        let dt = 1.0 / 200.0;
        for _ in 0..(2.0 / dt) as usize {
            w.step(dt);
        }
        let b = &w.bodies[1];
        assert!(
            b.pos.x.abs() < 0.01,
            "x drift = {} after 2 s on 20° slope",
            b.pos.x
        );
        assert!(b.vel.length() < 0.01, "|v| = {}", b.vel.length());
    }

    #[test]
    fn box_slides_on_slope_above_friction_angle() {
        // 35° is well above the 26.57° friction angle. Expected analytical
        // acceleration: g·(sin θ − μ·cos θ) = 1.62 m/s² ⇒ ~3.2 m after 2 s.
        let mut w = slope_world(35.0_f32.to_radians(), 0.5);
        let dt = 1.0 / 200.0;
        for _ in 0..(2.0 / dt) as usize {
            w.step(dt);
        }
        let b = &w.bodies[1];
        assert!(b.pos.x > 2.5, "x = {} after 2 s on 35° slope", b.pos.x);
        assert!(b.vel.x > 2.5, "vel.x = {}", b.vel.x);
    }

    #[test]
    fn horizontal_capsule_settles_on_ground() {
        // Capsule axis horizontal, dropped from above a wide ground box.
        // Should rest within 1 s, no NaN, and final |v| < 0.05.
        let mut w = World::new(Vec2::new(0.0, -9.81));
        w.add_body(Body::new_static(
            Vec2::new(0.0, -0.5),
            Shape::Box {
                half_extents: Vec2::new(10.0, 0.5),
            },
        ));
        let r = 0.05;
        let hl = 0.2;
        let i_com = crate::capsule_inertia(1.0, hl, r);
        let mut c = Body::new_dynamic(
            1.0,
            i_com,
            Vec2::new(0.0, 0.5),
            Shape::Capsule {
                half_length: hl,
                radius: r,
            },
        );
        c.rot = Rot2::from_angle(std::f32::consts::FRAC_PI_2);
        w.add_body(c);
        for _ in 0..400 {
            w.step(1.0 / 200.0);
        }
        let b = &w.bodies[1];
        assert!(b.pos.x.is_finite() && b.pos.y.is_finite());
        assert!(b.vel.length() < 0.05, "|v| = {}", b.vel.length());
        assert!(b.pos.y > -0.5 && b.pos.y < 0.5, "y = {}", b.pos.y);
    }

    #[test]
    fn pendulum_period_within_5pct_of_analytical() {
        // Physical pendulum: 0.2×0.2 box (m=1, I_com=2/300), pinned at its
        // top edge to a static anchor. Pivot–COM distance d=0.1.
        //
        //   T = 2π√(I_pivot / (m·g·d)),   I_pivot = I_com + m·d²
        //     = 2π√(0.01667 / (1·9.81·0.1)) ≈ 0.819 s
        //
        // Small initial angle keeps us in the linear regime where the
        // amplitude-dependent T correction is O(θ²/16) — at θ=0.05 rad that
        // is ~0.016%, comfortably under the 5% gate.
        const G: f32 = 9.81;
        let mut w = World::new(Vec2::new(0.0, -G));
        let half = 0.1;
        let mass = 1.0;
        let i_com = mass * (4.0 * half * half + 4.0 * half * half) / 12.0;
        let shape = Shape::Box {
            half_extents: Vec2::splat(half),
        };
        let pivot = Vec2::new(0.0, 0.5);
        let theta_0 = 0.05f32;

        let a_id = w.add_body(Body::new_static(pivot, shape));

        let r = Rot2::from_angle(theta_0);
        let mut box_body = Body::new_dynamic(mass, i_com, Vec2::zero(), shape);
        // Place the box so that its top-edge anchor (local (0, half)) coincides
        // with the pivot after rotation.
        let local_anchor_b = Vec2::new(0.0, half);
        box_body.pos = pivot - r.rotate(local_anchor_b);
        box_body.rot = r;
        let b_id = w.add_body(box_body);

        w.add_joint(RevoluteJoint::new(a_id, b_id, Vec2::zero(), local_anchor_b));

        let d = half;
        let i_pivot = i_com + mass * d * d;
        let t_expected = 2.0 * std::f32::consts::PI * (i_pivot / (mass * G * d)).sqrt();

        let dt = 1.0 / 400.0;
        let total_steps = (3.5 * t_expected / dt) as usize;
        let mut prev_x = w.bodies[b_id as usize].pos.x;
        let mut prev_t = 0.0f32;
        let mut t = 0.0f32;
        let mut crossings: Vec<f32> = Vec::new();
        for _ in 0..total_steps {
            w.step(dt);
            t += dt;
            let x = w.bodies[b_id as usize].pos.x;
            // Down-going zero crossing of COM x: pendulum sweeps left through
            // the bottom. Consecutive crossings are exactly one period apart.
            if prev_x > 0.0 && x <= 0.0 {
                let alpha = prev_x / (prev_x - x);
                crossings.push(prev_t + alpha * dt);
            }
            prev_x = x;
            prev_t = t;
        }
        assert!(
            crossings.len() >= 3,
            "expected ≥3 crossings, got {}",
            crossings.len()
        );
        let t_measured = crossings[1] - crossings[0];
        let rel_err = (t_measured - t_expected).abs() / t_expected;
        assert!(
            rel_err < 0.05,
            "T_meas {:.5} vs T_exp {:.5} (rel err {:.3}%)",
            t_measured,
            t_expected,
            rel_err * 100.0
        );
    }

    #[test]
    fn two_link_pendulum_drift_stays_below_hard_gate() {
        // M3 hard gate: 2-link pendulum stable for 60 s with max anchor drift
        // < 1e-3 m. Same setup as `examples/pendulum`.
        const G: f32 = 9.81;
        let mut w = World::new(Vec2::new(0.0, -G));
        let half_x = 0.05;
        let half_y = 0.25;
        let mass = 1.0;
        let i_com = mass * (4.0 * half_x * half_x + 4.0 * half_y * half_y) / 12.0;
        let link_shape = Shape::Box {
            half_extents: Vec2::new(half_x, half_y),
        };
        let anchor_shape = Shape::Box {
            half_extents: Vec2::splat(0.01),
        };
        let pivot = Vec2::new(0.0, 1.5);

        let anchor = w.add_body(Body::new_static(pivot, anchor_shape));
        let top = w.add_body(Body::new_dynamic(
            mass,
            i_com,
            Vec2::new(0.0, pivot.y - half_y),
            link_shape,
        ));
        let bot = w.add_body(Body::new_dynamic(
            mass,
            i_com,
            Vec2::new(0.0, pivot.y - 3.0 * half_y),
            link_shape,
        ));

        w.add_joint(RevoluteJoint::new(
            anchor,
            top,
            Vec2::zero(),
            Vec2::new(0.0, half_y),
        ));
        w.add_joint(RevoluteJoint::new(
            top,
            bot,
            Vec2::new(0.0, -half_y),
            Vec2::new(0.0, half_y),
        ));
        w.bodies[bot as usize].vel = Vec2::new(0.5, 0.0);

        let dt = 1.0 / 200.0;
        let steps = (60.0 / dt) as usize;
        let mut max_drift = 0.0f32;
        for _ in 0..steps {
            w.step(dt);
            for j in &w.joints {
                let d = (j.anchor_b_world(&w.bodies) - j.anchor_a_world(&w.bodies)).length();
                if d > max_drift {
                    max_drift = d;
                }
            }
        }
        assert!(
            max_drift < 1e-3,
            "2-link pendulum max anchor drift = {} (gate is 1e-3)",
            max_drift
        );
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
