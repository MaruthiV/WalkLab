use walklab_core::{Rot2, Vec2};

use crate::body::Body;
use crate::contact::ContactPoint;
use crate::world::BodyId;

/// One row of the PGS solver. For a normal contact, `normal` is the contact
/// normal (A → B) and `lambda_min/max = (0, +∞)`. For friction (later) the
/// same row shape carries the tangent direction with `lambda_min/max =
/// (-µ·λn, +µ·λn)`.
///
/// `local_a` / `local_b` are the contact point in each body's local frame —
/// the NGS position pass uses them to recompute fresh world offsets after the
/// velocity solver and position integration have moved the bodies.
#[derive(Clone, Debug)]
pub struct Contact {
    pub body_a: BodyId,
    pub body_b: BodyId,
    pub normal: Vec2,
    pub local_a: Vec2,
    pub local_b: Vec2,
    pub r_a: Vec2,
    pub r_b: Vec2,
    pub eff_mass: f32,
    pub bias: f32,
    pub lambda: f32,
    pub lambda_min: f32,
    pub lambda_max: f32,
}

/// Velocity of `body` at world offset `r` from its center of mass.
/// 2D: ω × r = (-ω·r.y, ω·r.x).
#[inline]
pub fn velocity_at(body: &Body, r: Vec2) -> Vec2 {
    body.vel + Vec2::new(-body.ang_vel * r.y, body.ang_vel * r.x)
}

/// Apply impulse `j` at world offset `r` from the body's center. Linear and
/// angular components are scaled by the inverse mass / inertia, so static
/// bodies are silently no-op.
#[inline]
pub fn apply_impulse_at(body: &mut Body, j: Vec2, r: Vec2) {
    body.vel += j * body.inv_mass;
    body.ang_vel += r.cross(j) * body.inv_inertia;
}

/// Approach speeds below this threshold get zero restitution bias. Without
/// the gate, a settled stack with tiny residual velocities would keep bouncing
/// itself awake. Box2D ships with 1 m/s; we inherit the value.
pub const RESTITUTION_VELOCITY_THRESHOLD: f32 = 1.0;

/// Build a normal-only contact row from a manifold point.
///
/// `local_a` is the contact in body A's local frame (as stored in the
/// manifold). `lambda_warm_start` is the impulse accumulated for this contact
/// in the previous frame (zero on first contact). `restitution = 0.0` gives a
/// perfectly inelastic contact (the M2 default); higher values bounce, but
/// only when approach speed exceeds `RESTITUTION_VELOCITY_THRESHOLD`.
pub fn build_normal_contact(
    bodies: &[Body],
    body_a: BodyId,
    body_b: BodyId,
    normal: Vec2,
    point: &ContactPoint,
    restitution: f32,
) -> Contact {
    let a = &bodies[body_a as usize];
    let b = &bodies[body_b as usize];
    let local_a = point.local_a;
    let local_b = point.local_b;
    let r_a = a.rot.rotate(local_a);
    let r_b = b.rot.rotate(local_b);
    let k_n = a.inv_mass
        + b.inv_mass
        + a.inv_inertia * sqr(r_a.cross(normal))
        + b.inv_inertia * sqr(r_b.cross(normal));
    let eff_mass = if k_n > 0.0 { 1.0 / k_n } else { 0.0 };

    // PGS drives `v_n + bias → 0`, so to produce a post-solve normal
    // velocity of `-e · v_n_pre` we set bias = e · v_n_pre. Both are
    // negative for an approaching pair, which pushes v_n past zero
    // (bouncing apart).
    let v_n_pre = (velocity_at(b, r_b) - velocity_at(a, r_a)).dot(normal);
    let bias = if v_n_pre < -RESTITUTION_VELOCITY_THRESHOLD {
        restitution * v_n_pre
    } else {
        0.0
    };

    Contact {
        body_a,
        body_b,
        normal,
        local_a,
        local_b,
        r_a,
        r_b,
        eff_mass,
        bias,
        lambda: point.lambda_n,
        lambda_min: 0.0,
        lambda_max: f32::INFINITY,
    }
}

/// Projected Gauss-Seidel: warm-start with each constraint's accumulated
/// `lambda`, then sweep `iterations` times. 8 iterations is the Box2D default;
/// we can pull it down to 4 once we measure SPS, but correctness first.
pub fn solve_velocities(constraints: &mut [Contact], bodies: &mut [Body], iterations: usize) {
    for c in constraints.iter_mut() {
        let impulse = c.normal * c.lambda;
        let (a, b) = get_two_mut(bodies, c.body_a, c.body_b);
        apply_impulse_at(a, -impulse, c.r_a);
        apply_impulse_at(b, impulse, c.r_b);
    }
    for _ in 0..iterations {
        for c in constraints.iter_mut() {
            let (a, b) = get_two_mut(bodies, c.body_a, c.body_b);
            let v_a = velocity_at(a, c.r_a);
            let v_b = velocity_at(b, c.r_b);
            let v_n = (v_b - v_a).dot(c.normal);
            let delta = -(v_n + c.bias) * c.eff_mass;
            let new_lambda = (c.lambda + delta).clamp(c.lambda_min, c.lambda_max);
            let applied = new_lambda - c.lambda;
            c.lambda = new_lambda;
            let impulse = c.normal * applied;
            apply_impulse_at(a, -impulse, c.r_a);
            apply_impulse_at(b, impulse, c.r_b);
        }
    }
}

/// Allowed residual penetration. Inside the slop, NGS skips correction. The
/// slop absorbs the float noise that would otherwise jitter resting stacks.
pub const PENETRATION_SLOP: f32 = 0.005;

/// Per-iteration position correction fraction. Box2D's default. Less than 1
/// is critical: aggressive correction over-shoots and triggers oscillation
/// (especially on tall stacks). Not the velocity-Baumgarte technique.
pub const POSITION_CORRECTION: f32 = 0.2;

/// Cap on the corrective shift any single contact may apply in one iteration.
/// Matches Box2D — prevents a deeply-interpenetrated bug-frame from launching
/// bodies across the world.
pub const MAX_LINEAR_CORRECTION: f32 = 0.2;

/// Nonlinear Gauss-Seidel position correction. Recomputes the world contact
/// points and effective mass each iteration from each body's current pose, so
/// rotations and translations from earlier corrections feed back into later
/// ones. Returns the maximum remaining penetration across all contacts.
pub fn solve_positions(contacts: &[Contact], bodies: &mut [Body], iterations: usize) -> f32 {
    let mut max_pen = 0.0f32;
    for _ in 0..iterations {
        max_pen = 0.0;
        for c in contacts {
            let (a, b) = get_two_mut(bodies, c.body_a, c.body_b);
            let p_a = a.pos + a.rot.rotate(c.local_a);
            let p_b = b.pos + b.rot.rotate(c.local_b);
            let r_a = p_a - a.pos;
            let r_b = p_b - b.pos;
            // Signed separation along the contact normal. Negative ⇒ penetration.
            let separation = (p_b - p_a).dot(c.normal);
            let penetration = -separation;
            if penetration > max_pen {
                max_pen = penetration;
            }
            if penetration <= PENETRATION_SLOP {
                continue;
            }
            let correction =
                (POSITION_CORRECTION * (penetration - PENETRATION_SLOP)).min(MAX_LINEAR_CORRECTION);
            let k_n = a.inv_mass
                + b.inv_mass
                + a.inv_inertia * sqr(r_a.cross(c.normal))
                + b.inv_inertia * sqr(r_b.cross(c.normal));
            if k_n <= 0.0 {
                continue;
            }
            let lambda = correction / k_n;
            let impulse = c.normal * lambda;
            a.pos -= impulse * a.inv_mass;
            a.rot = a
                .rot
                .compose(Rot2::from_angle(-r_a.cross(impulse) * a.inv_inertia));
            b.pos += impulse * b.inv_mass;
            b.rot = b
                .rot
                .compose(Rot2::from_angle(r_b.cross(impulse) * b.inv_inertia));
        }
    }
    max_pen
}

#[inline]
fn sqr(x: f32) -> f32 {
    x * x
}

fn get_two_mut(bodies: &mut [Body], i: BodyId, j: BodyId) -> (&mut Body, &mut Body) {
    let (i, j) = (i as usize, j as usize);
    assert!(i != j, "constraint must reference distinct bodies");
    if i < j {
        let (lo, hi) = bodies.split_at_mut(j);
        (&mut lo[i], &mut hi[0])
    } else {
        let (lo, hi) = bodies.split_at_mut(i);
        (&mut hi[0], &mut lo[j])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contact::FeaturePair;
    use crate::Shape;

    fn unit_box_body(x: f32, y: f32) -> Body {
        Body::new_dynamic(
            1.0,
            1.0,
            Vec2::new(x, y),
            Shape::Box {
                half_extents: Vec2::splat(0.5),
            },
        )
    }

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() < eps
    }

    fn cp(local_a: Vec2, local_b: Vec2) -> ContactPoint {
        ContactPoint {
            local_a,
            local_b,
            depth: 0.0,
            lambda_n: 0.0,
            lambda_t: 0.0,
            feature_pair: FeaturePair::default(),
        }
    }

    fn cp_warm(local_a: Vec2, local_b: Vec2, lambda_n: f32) -> ContactPoint {
        let mut p = cp(local_a, local_b);
        p.lambda_n = lambda_n;
        p
    }

    #[test]
    fn impulse_at_center_only_changes_linear_velocity() {
        let mut b = unit_box_body(0.0, 0.0);
        apply_impulse_at(&mut b, Vec2::new(2.0, 0.0), Vec2::zero());
        assert_eq!(b.vel, Vec2::new(2.0, 0.0));
        assert_eq!(b.ang_vel, 0.0);
    }

    #[test]
    fn off_center_impulse_spins_body() {
        let mut b = unit_box_body(0.0, 0.0);
        // r=(0, 1), j=(1, 0) → torque = r×j = 0·0 - 1·1 = -1; spin = -1·inv_I = -1.
        apply_impulse_at(&mut b, Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0));
        assert_eq!(b.vel, Vec2::new(1.0, 0.0));
        assert!(approx(b.ang_vel, -1.0, 1e-6));
    }

    #[test]
    fn impulse_on_static_body_is_noop() {
        let mut b = Body::new_static(
            Vec2::zero(),
            Shape::Box {
                half_extents: Vec2::splat(0.5),
            },
        );
        apply_impulse_at(&mut b, Vec2::new(100.0, 0.0), Vec2::new(0.0, 1.0));
        assert_eq!(b.vel, Vec2::zero());
        assert_eq!(b.ang_vel, 0.0);
    }

    #[test]
    fn velocity_at_picks_up_rotational_contribution() {
        let mut b = unit_box_body(0.0, 0.0);
        b.vel = Vec2::new(1.0, 0.0);
        b.ang_vel = 2.0;
        // ω × r where r=(0,1): (-2·1, 2·0) = (-2, 0).
        let v = velocity_at(&b, Vec2::new(0.0, 1.0));
        assert!(approx(v.x, -1.0, 1e-6));
        assert!(approx(v.y, 0.0, 1e-6));
    }

    #[test]
    fn head_on_inelastic_collision_zeroes_relative_normal_velocity() {
        // Two equal-mass bodies meeting along x; PGS without restitution
        // should bring relative normal velocity to zero (perfectly inelastic).
        let mut bodies = vec![unit_box_body(-0.4, 0.0), unit_box_body(0.4, 0.0)];
        bodies[0].vel = Vec2::new(1.0, 0.0);
        bodies[1].vel = Vec2::new(-1.0, 0.0);
        let normal = Vec2::new(1.0, 0.0); // A → B
                                          // Contact point assumed at world (0,0); local_a = (0.4, 0) in A's frame.
        let point = cp(Vec2::new(0.4, 0.0), Vec2::new(-0.4, 0.0));
        let mut c = build_normal_contact(&bodies, 0, 1, normal, &point, 0.0);
        solve_velocities(std::slice::from_mut(&mut c), &mut bodies, 8);
        let v_rel_n = (bodies[1].vel - bodies[0].vel).dot(normal);
        assert!(approx(v_rel_n, 0.0, 1e-5), "v_rel_n = {}", v_rel_n);
        // Momentum conservation: total p stays at 0.
        let p_total = bodies[0].vel.x + bodies[1].vel.x;
        assert!(approx(p_total, 0.0, 1e-5));
    }

    #[test]
    fn separating_bodies_get_no_normal_impulse() {
        // Two bodies already moving apart; lambda must stay clamped at 0.
        let mut bodies = vec![unit_box_body(-0.4, 0.0), unit_box_body(0.4, 0.0)];
        bodies[0].vel = Vec2::new(-1.0, 0.0);
        bodies[1].vel = Vec2::new(1.0, 0.0);
        let normal = Vec2::new(1.0, 0.0);
        let point = cp(Vec2::new(0.4, 0.0), Vec2::new(-0.4, 0.0));
        let mut c = build_normal_contact(&bodies, 0, 1, normal, &point, 0.0);
        solve_velocities(std::slice::from_mut(&mut c), &mut bodies, 8);
        assert_eq!(c.lambda, 0.0);
        // Velocities unchanged.
        assert!(approx(bodies[0].vel.x, -1.0, 1e-6));
        assert!(approx(bodies[1].vel.x, 1.0, 1e-6));
    }

    #[test]
    fn ground_contact_only_moves_dynamic_body() {
        // Dynamic body falling, hits static ground. After solve, downward
        // velocity is removed and the ground stays put.
        let ground = Body::new_static(
            Vec2::new(0.0, -1.0),
            Shape::Box {
                half_extents: Vec2::new(10.0, 0.5),
            },
        );
        let mut faller = unit_box_body(0.0, 0.0);
        faller.vel = Vec2::new(0.0, -5.0);
        let mut bodies = vec![ground, faller];
        let normal = Vec2::new(0.0, 1.0); // ground (A) → faller (B)
                                          // Contact point at world (0, -0.5); in ground's local frame: (0, 0.5).
        let point = cp(Vec2::new(0.0, 0.5), Vec2::new(0.0, -0.5));
        let mut c = build_normal_contact(&bodies, 0, 1, normal, &point, 0.0);
        solve_velocities(std::slice::from_mut(&mut c), &mut bodies, 8);
        assert_eq!(bodies[0].vel, Vec2::zero()); // ground unmoved
        assert!(approx(bodies[1].vel.y, 0.0, 1e-5));
        assert!(c.lambda > 0.0); // we pushed the faller up
    }

    #[test]
    fn fast_approach_with_full_restitution_bounces() {
        // Fast head-on collision (5 m/s each side, > threshold) with e=1.0:
        // the post-solve relative normal velocity should flip sign.
        let mut bodies = vec![unit_box_body(-0.4, 0.0), unit_box_body(0.4, 0.0)];
        bodies[0].vel = Vec2::new(5.0, 0.0);
        bodies[1].vel = Vec2::new(-5.0, 0.0);
        let normal = Vec2::new(1.0, 0.0);
        let v_n_pre = (bodies[1].vel - bodies[0].vel).dot(normal);
        let point = cp(Vec2::new(0.4, 0.0), Vec2::new(-0.4, 0.0));
        let mut c = build_normal_contact(&bodies, 0, 1, normal, &point, 1.0);
        solve_velocities(std::slice::from_mut(&mut c), &mut bodies, 8);
        let v_n_post = (bodies[1].vel - bodies[0].vel).dot(normal);
        assert!(
            approx(v_n_post, -v_n_pre, 1e-4),
            "v_n {} → {}",
            v_n_pre,
            v_n_post
        );
    }

    #[test]
    fn slow_approach_below_threshold_does_not_bounce() {
        // Approach speed 0.4 m/s (below 1.0 threshold). Even with e=1.0,
        // restitution is suppressed and the contact is perfectly inelastic.
        let mut bodies = vec![unit_box_body(-0.4, 0.0), unit_box_body(0.4, 0.0)];
        bodies[0].vel = Vec2::new(0.2, 0.0);
        bodies[1].vel = Vec2::new(-0.2, 0.0);
        let normal = Vec2::new(1.0, 0.0);
        let point = cp(Vec2::new(0.4, 0.0), Vec2::new(-0.4, 0.0));
        let mut c = build_normal_contact(&bodies, 0, 1, normal, &point, 1.0);
        solve_velocities(std::slice::from_mut(&mut c), &mut bodies, 8);
        let v_n_post = (bodies[1].vel - bodies[0].vel).dot(normal);
        assert!(approx(v_n_post, 0.0, 1e-5));
    }

    #[test]
    fn fast_approach_with_half_restitution_halves_bounce() {
        let mut bodies = vec![unit_box_body(-0.4, 0.0), unit_box_body(0.4, 0.0)];
        bodies[0].vel = Vec2::new(5.0, 0.0);
        bodies[1].vel = Vec2::new(-5.0, 0.0);
        let normal = Vec2::new(1.0, 0.0);
        let v_n_pre = (bodies[1].vel - bodies[0].vel).dot(normal);
        let point = cp(Vec2::new(0.4, 0.0), Vec2::new(-0.4, 0.0));
        let mut c = build_normal_contact(&bodies, 0, 1, normal, &point, 0.5);
        solve_velocities(std::slice::from_mut(&mut c), &mut bodies, 8);
        let v_n_post = (bodies[1].vel - bodies[0].vel).dot(normal);
        assert!(approx(v_n_post, -0.5 * v_n_pre, 1e-4));
    }

    #[test]
    fn warm_start_lambda_is_applied_before_iteration() {
        // If we pre-load lambda, the warm-start impulse should appear in the
        // body state even before any iterations run their delta-impulses.
        let mut bodies = vec![unit_box_body(-0.4, 0.0), unit_box_body(0.4, 0.0)];
        let normal = Vec2::new(1.0, 0.0);
        // Bodies at rest, but supply lambda = 2.0 (a "remembered" push from
        // last frame). With zero iterations, the warm-start alone should
        // produce equal-and-opposite linear velocities.
        let point = cp_warm(Vec2::new(0.4, 0.0), Vec2::new(-0.4, 0.0), 2.0);
        let mut c = build_normal_contact(&bodies, 0, 1, normal, &point, 0.0);
        solve_velocities(std::slice::from_mut(&mut c), &mut bodies, 0);
        assert!(approx(bodies[0].vel.x, -2.0, 1e-6));
        assert!(approx(bodies[1].vel.x, 2.0, 1e-6));
    }

    fn overlap_contact_xaxis(bodies: &[Body]) -> Contact {
        // Two unit boxes; contact at the midpoint between their centers.
        let mid = (bodies[0].pos + bodies[1].pos) * 0.5;
        let normal = Vec2::new(1.0, 0.0);
        let point = cp(mid - bodies[0].pos, mid - bodies[1].pos);
        build_normal_contact(bodies, 0, 1, normal, &point, 0.0)
    }

    #[test]
    fn ngs_reduces_penetration_over_iterations() {
        // 0.3m overlap (well above slop). 3 iters should pull penetration
        // down by roughly (1 - 0.2)^3 ≈ 0.51 → ~0.15m residual.
        let mut bodies = vec![unit_box_body(0.0, 0.0), unit_box_body(0.7, 0.0)];
        let c = overlap_contact_xaxis(&bodies);
        let initial = ((bodies[1].pos - bodies[0].pos).x - 1.0).abs();
        let residual = solve_positions(&[c], &mut bodies, 3);
        assert!(
            residual < initial,
            "residual {} ≥ initial {}",
            residual,
            initial
        );
        assert!(residual < initial * 0.6);
    }

    #[test]
    fn ngs_within_slop_is_a_no_op() {
        // Penetration 0.003m, smaller than slop=0.005. NGS should not move
        // anything.
        let mut bodies = vec![unit_box_body(0.0, 0.0), unit_box_body(0.997, 0.0)];
        let c = overlap_contact_xaxis(&bodies);
        let before_a = bodies[0].pos;
        let before_b = bodies[1].pos;
        let residual = solve_positions(&[c], &mut bodies, 3);
        assert_eq!(bodies[0].pos, before_a);
        assert_eq!(bodies[1].pos, before_b);
        assert!(residual <= PENETRATION_SLOP + 1e-6);
    }

    #[test]
    fn ngs_against_static_only_moves_dynamic() {
        // Static ground at y=-1 (1m thick), dynamic box centered at y=0
        // (radius 0.5). Penetration = 0.5 + 0.5 - 1.0 = 0.0. Push it down
        // 0.1m to create a real overlap.
        let ground = Body::new_static(
            Vec2::new(0.0, -1.0),
            Shape::Box {
                half_extents: Vec2::new(10.0, 0.5),
            },
        );
        let mut box_body = unit_box_body(0.0, -0.1);
        box_body.pos.y = -0.1;
        let mut bodies = vec![ground, box_body];
        let normal = Vec2::new(0.0, 1.0); // ground → box
                                          // Contact at world y=-0.5 (top of ground / bottom of box).
        let point = cp(Vec2::new(0.0, 0.5), Vec2::new(0.0, -0.5));
        let c = build_normal_contact(&bodies, 0, 1, normal, &point, 0.0);
        let ground_before = bodies[0].pos;
        let _ = solve_positions(&[c], &mut bodies, 3);
        assert_eq!(bodies[0].pos, ground_before);
        assert!(
            bodies[1].pos.y > -0.1,
            "box should move up; got {}",
            bodies[1].pos.y
        );
    }

    #[test]
    fn ngs_converges_for_stack_of_three_boxes() {
        // Three bodies in a vertical chain → two coupled contacts. NGS sweeps
        // are Gauss-Seidel so corrections at one contact disturb the other;
        // 3 iters (the per-step budget) isn't enough to converge on its own
        // — but running enough iters in one call should pull both into slop.
        let mut bodies = vec![
            unit_box_body(0.0, 0.0),
            unit_box_body(0.0, 0.7), // overlaps 0 by 0.3
            unit_box_body(0.0, 1.4), // overlaps 1 by 0.3
        ];
        let normal = Vec2::new(0.0, 1.0);
        let p_lo = cp(Vec2::new(0.0, 0.5), Vec2::new(0.0, -0.5));
        let c01 = build_normal_contact(&bodies, 0, 1, normal, &p_lo, 0.0);
        let c12 = build_normal_contact(&bodies, 1, 2, normal, &p_lo, 0.0);
        let residual = solve_positions(&[c01, c12], &mut bodies, 60);
        assert!(residual <= 2.0 * PENETRATION_SLOP, "residual {}", residual);
    }
}
