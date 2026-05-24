use walklab_core::{Rot2, Vec2};

use crate::body::Body;

/// Velocity half of semi-implicit Euler. Apply forces (gravity etc) before
/// the contact solver runs so the solver sees the post-gravity velocity and
/// can cancel the downward component on stacked bodies.
#[inline]
pub fn integrate_velocity(body: &mut Body, dt: f32, gravity: Vec2) {
    if body.is_static() {
        return;
    }
    body.vel += gravity * dt;
    if body.linear_damping > 0.0 {
        body.vel /= 1.0 + body.linear_damping * dt;
    }
    if body.angular_damping > 0.0 {
        body.ang_vel /= 1.0 + body.angular_damping * dt;
    }
}

/// Position half. Run AFTER the velocity contact solver so positions advance
/// using the impulse-corrected velocity. Composing rotations avoids the
/// atan2→sin/cos round-trip that would happen if we read back the angle.
#[inline]
pub fn integrate_position(body: &mut Body, dt: f32) {
    if body.is_static() {
        return;
    }
    body.pos += body.vel * dt;
    body.rot = body.rot.compose(Rot2::from_angle(body.ang_vel * dt));
}

/// Symplectic Euler in one shot. Equivalent to
/// [`integrate_velocity`] followed by [`integrate_position`].
pub fn integrate(body: &mut Body, dt: f32, gravity: Vec2) {
    integrate_velocity(body, dt, gravity);
    integrate_position(body, dt);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Shape;

    const G: f32 = 9.81;

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() < eps
    }

    fn unit_box() -> Shape {
        Shape::Box {
            half_extents: Vec2::splat(0.5),
        }
    }

    #[test]
    fn free_fall_matches_analytical() {
        let mut b = Body::new_dynamic(1.0, 1.0, Vec2::zero(), unit_box());
        // Symplectic Euler on free fall has bias dt·g·t/2 (because position
        // uses the post-impulse velocity). With dt=1e-3 the bias would be
        // ~0.005 m at t=1, just outside the 1e-3 tolerance. dt=1e-4 brings
        // it under 5e-4 while still exercising 10k integration steps.
        let dt = 1.0e-4;
        for _ in 0..10_000 {
            integrate(&mut b, dt, Vec2::new(0.0, -G));
        }
        assert!(approx(b.pos.y, -4.905, 1e-3), "got y = {}", b.pos.y);
    }

    #[test]
    fn static_body_does_not_move_under_gravity() {
        let mut b = Body::new_static(Vec2::new(1.0, 2.0), unit_box());
        for _ in 0..100 {
            integrate(&mut b, 1.0 / 60.0, Vec2::new(0.0, -G));
        }
        assert_eq!(b.pos, Vec2::new(1.0, 2.0));
        assert_eq!(b.vel, Vec2::zero());
    }

    #[test]
    fn mass_independent_fall_rate() {
        let mut light = Body::new_dynamic(1.0, 1.0, Vec2::zero(), unit_box());
        let mut heavy = Body::new_dynamic(100.0, 1.0, Vec2::zero(), unit_box());
        let dt = 1.0 / 60.0;
        for _ in 0..60 {
            integrate(&mut light, dt, Vec2::new(0.0, -G));
            integrate(&mut heavy, dt, Vec2::new(0.0, -G));
        }
        assert_eq!(light.pos.y, heavy.pos.y);
    }

    #[test]
    fn symplectic_oscillator_bounds_energy() {
        // Harmonic oscillator x'' = -(k/m) x. Symplectic Euler bounds the
        // measured energy to small oscillation around its initial value as
        // long as ω·dt is well below 2.
        let k: f32 = 10.0;
        let mass: f32 = 1.0;
        let mut b = Body::new_dynamic(mass, 1.0, Vec2::new(1.0, 0.0), unit_box());

        let initial_e = 0.5 * k * b.pos.x * b.pos.x + 0.5 * mass * b.vel.length_sq();
        let dt = 1e-3;

        for _ in 0..10_000 {
            // The integrator accepts a gravity vector — feed it the spring
            // acceleration of this step. This is what the per-body solver
            // will do in later milestones (gravity is just an external accel).
            let accel = Vec2::new(-k * b.pos.x / mass, 0.0);
            integrate(&mut b, dt, accel);
        }

        let e = 0.5 * k * b.pos.x * b.pos.x + 0.5 * mass * b.vel.length_sq();
        let rel_drift = ((e - initial_e) / initial_e).abs();
        assert!(rel_drift < 0.01, "energy drift {:.4}", rel_drift);
    }

    #[test]
    fn angular_velocity_advances_rotation() {
        let mut b = Body::new_dynamic(1.0, 1.0, Vec2::zero(), unit_box());
        b.ang_vel = 1.0;
        integrate(&mut b, 0.5, Vec2::zero());
        assert!(approx(b.rot.angle(), 0.5, 1e-5));
    }
}
