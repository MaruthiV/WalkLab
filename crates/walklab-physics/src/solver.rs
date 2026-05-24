use walklab_core::{Rot2, Vec2};

use crate::body::Body;
use crate::contact::{ContactManifold, FeaturePair};
use crate::contact_cache::CachedImpulse;
use crate::world::BodyId;

/// Approach speeds below this get zero restitution bias. Without the gate, a
/// settled stack with tiny residual velocities would keep bouncing itself
/// awake. Box2D ships with 1 m/s; we inherit the value.
pub const RESTITUTION_VELOCITY_THRESHOLD: f32 = 1.0;

/// Allowed residual penetration. Inside the slop, NGS skips correction.
pub const PENETRATION_SLOP: f32 = 0.005;

/// Per-iteration position correction fraction. Box2D's default. Less than 1
/// is critical: aggressive correction over-shoots and oscillates.
pub const POSITION_CORRECTION: f32 = 0.2;

/// Cap on the corrective shift any single contact may apply in one iteration.
pub const MAX_LINEAR_CORRECTION: f32 = 0.2;

/// Box2D's condition-number gate. When `k_11² ≥ k_ratio · det(K)`, the 2×2
/// effective-mass matrix is too ill-conditioned to invert reliably and we
/// fall back to sequential per-point PGS for that manifold this iteration.
const BLOCK_SOLVER_MAX_CONDITION: f32 = 1000.0;

#[derive(Clone, Debug)]
pub struct ContactSolvePoint {
    pub local_a: Vec2,
    pub local_b: Vec2,
    pub r_a: Vec2,
    pub r_b: Vec2,
    pub bias: f32,
    /// Accumulated normal impulse for this point.
    pub lambda_n: f32,
    /// Accumulated tangent (friction) impulse for this point.
    pub lambda_t: f32,
    pub feature_pair: FeaturePair,
    /// `1 / k_n` for this row (the diagonal of the 2×2 effective-mass matrix
    /// in the 2-point case). Used directly for the 1-point PGS step.
    pub eff_mass_n: f32,
    /// `1 / k_t` for the tangent row. Friction is solved per point (not as a
    /// block), so the off-diagonal between the two tangent rows is ignored.
    pub eff_mass_t: f32,
}

/// One manifold's worth of contact rows for the solver. Stays grouped so the
/// 2-point block solver can treat both points as a coupled system instead of
/// the sequential per-point PGS that was destabilizing tall stacks.
#[derive(Clone, Debug)]
pub struct ContactSolverManifold {
    pub body_a: BodyId,
    pub body_b: BodyId,
    pub normal: Vec2,
    pub count: u8,
    pub points: [ContactSolvePoint; 2],
    /// Off-diagonal of the 2×2 effective-mass matrix. Only meaningful when
    /// `count == 2`.
    pub k_12: f32,
    /// Combined friction `sqrt(μ_a · μ_b)`. Box2D's geometric mean — preserves
    /// the friction-pair symmetry (μ ↔ μ swaps the two bodies trivially).
    pub friction: f32,
}

/// Velocity of `body` at world offset `r` from its center of mass.
/// 2D: ω × r = (−ω·r.y, ω·r.x).
#[inline]
pub fn velocity_at(body: &Body, r: Vec2) -> Vec2 {
    body.vel + Vec2::new(-body.ang_vel * r.y, body.ang_vel * r.x)
}

/// Apply impulse `j` at world offset `r` from the body's center. Static
/// bodies are silently no-op via the zero inverse mass/inertia.
#[inline]
pub fn apply_impulse_at(body: &mut Body, j: Vec2, r: Vec2) {
    body.vel += j * body.inv_mass;
    body.ang_vel += r.cross(j) * body.inv_inertia;
}

/// 2D right-perpendicular: `t = (−n.y, n.x)`. With `n` pointing A→B, `t`
/// orients counterclockwise of the normal — the friction sign convention
/// matches Box2D.
#[inline]
fn tangent_of(normal: Vec2) -> Vec2 {
    Vec2::new(-normal.y, normal.x)
}

/// Build a solver manifold from a SAT manifold + body pair. `warm[i]` supplies
/// the previous-frame accumulated normal and tangent impulses for point `i`
/// (zero if this contact is new). For a 1-point manifold, only index 0 is
/// consulted.
pub fn build_solver_manifold(
    bodies: &[Body],
    body_a: BodyId,
    body_b: BodyId,
    manifold: &ContactManifold,
    restitution: f32,
    warm: [CachedImpulse; 2],
) -> ContactSolverManifold {
    let a = &bodies[body_a as usize];
    let b = &bodies[body_b as usize];
    let normal = manifold.normal;
    let tangent = tangent_of(normal);
    let friction = (a.friction * b.friction).max(0.0).sqrt();

    let mut points = [empty_point(), empty_point()];
    for (i, p) in manifold.points().iter().enumerate() {
        let r_a = a.rot.rotate(p.local_a);
        let r_b = b.rot.rotate(p.local_b);
        let k_n = a.inv_mass
            + b.inv_mass
            + a.inv_inertia * sqr(r_a.cross(normal))
            + b.inv_inertia * sqr(r_b.cross(normal));
        let k_t = a.inv_mass
            + b.inv_mass
            + a.inv_inertia * sqr(r_a.cross(tangent))
            + b.inv_inertia * sqr(r_b.cross(tangent));
        let eff_mass_n = if k_n > 0.0 { 1.0 / k_n } else { 0.0 };
        let eff_mass_t = if k_t > 0.0 { 1.0 / k_t } else { 0.0 };

        let v_a = velocity_at(a, r_a);
        let v_b = velocity_at(b, r_b);
        let v_n_pre = (v_b - v_a).dot(normal);
        // PGS drives `v_n + bias → 0`; bias = e · v_n_pre when approach speed
        // exceeds the threshold so the post-solve velocity is −e · v_n_pre.
        let bias = if v_n_pre < -RESTITUTION_VELOCITY_THRESHOLD {
            restitution * v_n_pre
        } else {
            0.0
        };

        points[i] = ContactSolvePoint {
            local_a: p.local_a,
            local_b: p.local_b,
            r_a,
            r_b,
            bias,
            lambda_n: warm[i].lambda_n,
            lambda_t: warm[i].lambda_t,
            feature_pair: p.feature_pair,
            eff_mass_n,
            eff_mass_t,
        };
    }

    let k_12 = if manifold.count == 2 {
        a.inv_mass
            + b.inv_mass
            + a.inv_inertia * points[0].r_a.cross(normal) * points[1].r_a.cross(normal)
            + b.inv_inertia * points[0].r_b.cross(normal) * points[1].r_b.cross(normal)
    } else {
        0.0
    };

    ContactSolverManifold {
        body_a,
        body_b,
        normal,
        count: manifold.count,
        points,
        k_12,
        friction,
    }
}

/// PGS with block solve for 2-point manifolds and per-point tangent friction.
/// Warm-starts using each point's accumulated normal + tangent λ (carried
/// from the previous frame), then sweeps `iterations` times. Each iteration
/// solves friction first (clamped to ±μ·λ_n using the *current* λ_n) and then
/// the normal constraints — Box2D's `b2ContactSolver` order.
/// Apply warm-start impulses for every contact point once at the start of
/// the step. Pair with `contact_velocity_pass` per outer iteration.
pub fn warm_start_contacts(manifolds: &[ContactSolverManifold], bodies: &mut [Body]) {
    for m in manifolds.iter() {
        let tangent = tangent_of(m.normal);
        let (a, b) = get_two_mut(bodies, m.body_a, m.body_b);
        for i in 0..m.count as usize {
            let p = &m.points[i];
            let impulse = m.normal * p.lambda_n + tangent * p.lambda_t;
            apply_impulse_at(a, -impulse, p.r_a);
            apply_impulse_at(b, impulse, p.r_b);
        }
    }
}

/// One PGS sweep over all manifolds. Tangent friction before normal block
/// (Box2D ordering).
pub fn contact_velocity_pass(manifolds: &mut [ContactSolverManifold], bodies: &mut [Body]) {
    for m in manifolds.iter_mut() {
        let (a, b) = get_two_mut(bodies, m.body_a, m.body_b);
        for i in 0..m.count as usize {
            solve_friction(m, i, a, b);
        }
        match m.count {
            1 => solve_velocity_solo(m, 0, a, b),
            2 => solve_velocity_block_2pt(m, a, b),
            _ => {}
        }
    }
}

/// Convenience wrapper for tests and callers that want the all-in-one interface.
pub fn solve_velocities(
    manifolds: &mut [ContactSolverManifold],
    bodies: &mut [Body],
    iterations: usize,
) {
    warm_start_contacts(manifolds, bodies);
    for _ in 0..iterations {
        contact_velocity_pass(manifolds, bodies);
    }
}

/// Tangent (friction) PGS step for one point. Coulomb cone clamp uses the
/// *current* `lambda_n`, which is why friction is solved separately from the
/// normal block in 2D — keeps the clamp local and lets the normal solver
/// continue to operate as a pure 2×2 LCP. Box2D `b2ContactSolver`, friction
/// section.
fn solve_friction(m: &mut ContactSolverManifold, idx: usize, a: &mut Body, b: &mut Body) {
    let tangent = tangent_of(m.normal);
    let p = &mut m.points[idx];
    let v_a = velocity_at(a, p.r_a);
    let v_b = velocity_at(b, p.r_b);
    let v_t = (v_b - v_a).dot(tangent);
    let delta = -v_t * p.eff_mass_t;
    let max = m.friction * p.lambda_n;
    let new_lambda_t = (p.lambda_t + delta).clamp(-max, max);
    let applied = new_lambda_t - p.lambda_t;
    p.lambda_t = new_lambda_t;
    let impulse = tangent * applied;
    apply_impulse_at(a, -impulse, p.r_a);
    apply_impulse_at(b, impulse, p.r_b);
}

/// Sequential PGS step on a single point of a manifold.
fn solve_velocity_solo(m: &mut ContactSolverManifold, idx: usize, a: &mut Body, b: &mut Body) {
    let p = &mut m.points[idx];
    let v_a = velocity_at(a, p.r_a);
    let v_b = velocity_at(b, p.r_b);
    let v_n = (v_b - v_a).dot(m.normal);
    let delta = -(v_n + p.bias) * p.eff_mass_n;
    let new_lambda = (p.lambda_n + delta).max(0.0);
    let applied = new_lambda - p.lambda_n;
    p.lambda_n = new_lambda;
    let impulse = m.normal * applied;
    apply_impulse_at(a, -impulse, p.r_a);
    apply_impulse_at(b, impulse, p.r_b);
}

/// Box2D's b2ContactSolver::SolveVelocityConstraints, 2-point case. Tries each
/// of the 4 (λ₀, λ₁)-active-set cases until one satisfies both `λ ≥ 0` and
/// post-solve normal velocity `v_n + bias ≥ 0`. The block solve removes the
/// per-corner asymmetry that sequential PGS leaves behind, which is what
/// fixes the tall-stack instability we hit in M2.
fn solve_velocity_block_2pt(m: &mut ContactSolverManifold, a: &mut Body, b: &mut Body) {
    let normal = m.normal;
    let k_11 = if m.points[0].eff_mass_n > 0.0 {
        1.0 / m.points[0].eff_mass_n
    } else {
        return;
    };
    let k_22 = if m.points[1].eff_mass_n > 0.0 {
        1.0 / m.points[1].eff_mass_n
    } else {
        return;
    };
    let k_12 = m.k_12;
    let det = k_11 * k_22 - k_12 * k_12;
    if k_11 * k_11 >= BLOCK_SOLVER_MAX_CONDITION * det {
        // Ill-conditioned matrix — fall back to sequential PGS.
        solve_velocity_solo(m, 0, a, b);
        solve_velocity_solo(m, 1, a, b);
        return;
    }
    let inv_det = 1.0 / det;

    let lambda_curr = (m.points[0].lambda_n, m.points[1].lambda_n);

    let v_a0 = velocity_at(a, m.points[0].r_a);
    let v_b0 = velocity_at(b, m.points[0].r_b);
    let v_n_0 = (v_b0 - v_a0).dot(normal);
    let v_a1 = velocity_at(a, m.points[1].r_a);
    let v_b1 = velocity_at(b, m.points[1].r_b);
    let v_n_1 = (v_b1 - v_a1).dot(normal);

    let b_0 = v_n_0 + m.points[0].bias;
    let b_1 = v_n_1 + m.points[1].bias;

    // Case 1: both rows active (λ_new[0] > 0 and λ_new[1] > 0).
    // Solve K · Δλ = −b directly. inv(K) = (1/det) · [[k_22, −k_12], [−k_12, k_11]].
    let d_0 = -(k_22 * b_0 - k_12 * b_1) * inv_det;
    let d_1 = -(-k_12 * b_0 + k_11 * b_1) * inv_det;
    let lambda_new = (lambda_curr.0 + d_0, lambda_curr.1 + d_1);
    if lambda_new.0 >= 0.0 && lambda_new.1 >= 0.0 {
        apply_block_delta(m, a, b, lambda_new, (d_0, d_1));
        return;
    }

    // Case 2: row 1 inactive (λ_new[1] = 0). Solve the 1×1 for row 0 with
    // the row-1 column of K folded into the right-hand side.
    let d_0 = -(b_0 - k_12 * lambda_curr.1) / k_11;
    let d_1 = -lambda_curr.1;
    let lambda_new_0 = lambda_curr.0 + d_0;
    // Resultant v_n at point 1 if we apply this. Must be ≥ 0 (separating).
    let v_n_new_1 = b_1 + k_12 * d_0 - k_22 * lambda_curr.1;
    if lambda_new_0 >= 0.0 && v_n_new_1 >= 0.0 {
        apply_block_delta(m, a, b, (lambda_new_0, 0.0), (d_0, d_1));
        return;
    }

    // Case 3: row 0 inactive (symmetric to case 2).
    let d_1 = -(b_1 - k_12 * lambda_curr.0) / k_22;
    let d_0 = -lambda_curr.0;
    let lambda_new_1 = lambda_curr.1 + d_1;
    let v_n_new_0 = b_0 + k_12 * d_1 - k_11 * lambda_curr.0;
    if lambda_new_1 >= 0.0 && v_n_new_0 >= 0.0 {
        apply_block_delta(m, a, b, (0.0, lambda_new_1), (d_0, d_1));
        return;
    }

    // Case 4: both rows inactive. Only valid if removing all impulse leaves
    // both points separating.
    let v_n_new_0 = b_0 - k_11 * lambda_curr.0 - k_12 * lambda_curr.1;
    let v_n_new_1 = b_1 - k_12 * lambda_curr.0 - k_22 * lambda_curr.1;
    if v_n_new_0 >= 0.0 && v_n_new_1 >= 0.0 {
        let d_0 = -lambda_curr.0;
        let d_1 = -lambda_curr.1;
        apply_block_delta(m, a, b, (0.0, 0.0), (d_0, d_1));
    }
    // If no case is feasible, leave the state alone. This is exceedingly rare
    // (would require an inconsistent LCP) and Box2D also no-ops here.
}

fn apply_block_delta(
    m: &mut ContactSolverManifold,
    a: &mut Body,
    b: &mut Body,
    lambda_new: (f32, f32),
    delta: (f32, f32),
) {
    m.points[0].lambda_n = lambda_new.0;
    m.points[1].lambda_n = lambda_new.1;
    let impulse_0 = m.normal * delta.0;
    let impulse_1 = m.normal * delta.1;
    apply_impulse_at(a, -impulse_0, m.points[0].r_a);
    apply_impulse_at(b, impulse_0, m.points[0].r_b);
    apply_impulse_at(a, -impulse_1, m.points[1].r_a);
    apply_impulse_at(b, impulse_1, m.points[1].r_b);
}

/// Nonlinear Gauss-Seidel position correction. Recomputes world contact points
/// from each body's current pose every iteration, so rotations and translations
/// from earlier corrections feed back into later ones. Returns the maximum
/// remaining penetration across all contact points.
/// One NGS sweep over all contacts. Recomputes contact world positions each
/// call so corrections from prior bodies/joints feed back.
pub fn contact_position_pass(manifolds: &[ContactSolverManifold], bodies: &mut [Body]) -> f32 {
    let mut max_pen = 0.0f32;
    for m in manifolds {
        let (a, b) = get_two_mut(bodies, m.body_a, m.body_b);
        for i in 0..m.count as usize {
            let p = &m.points[i];
            let p_a = a.pos + a.rot.rotate(p.local_a);
            let p_b = b.pos + b.rot.rotate(p.local_b);
            let r_a = p_a - a.pos;
            let r_b = p_b - b.pos;
            let separation = (p_b - p_a).dot(m.normal);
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
                + a.inv_inertia * sqr(r_a.cross(m.normal))
                + b.inv_inertia * sqr(r_b.cross(m.normal));
            if k_n <= 0.0 {
                continue;
            }
            let lambda = correction / k_n;
            let impulse = m.normal * lambda;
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

/// Convenience wrapper. Returns the max penetration seen in the last pass.
pub fn solve_positions(
    manifolds: &[ContactSolverManifold],
    bodies: &mut [Body],
    iterations: usize,
) -> f32 {
    let mut last = 0.0;
    for _ in 0..iterations {
        last = contact_position_pass(manifolds, bodies);
    }
    last
}

#[inline]
fn sqr(x: f32) -> f32 {
    x * x
}

fn empty_point() -> ContactSolvePoint {
    ContactSolvePoint {
        local_a: Vec2::zero(),
        local_b: Vec2::zero(),
        r_a: Vec2::zero(),
        r_b: Vec2::zero(),
        bias: 0.0,
        lambda_n: 0.0,
        lambda_t: 0.0,
        feature_pair: FeaturePair(0),
        eff_mass_n: 0.0,
        eff_mass_t: 0.0,
    }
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
    use crate::contact::ContactPoint;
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

    /// One-point manifold builder for tests.
    fn one_point(normal: Vec2, local_a: Vec2, local_b: Vec2, feature: u32) -> ContactManifold {
        ContactManifold {
            normal,
            count: 1,
            points: [
                ContactPoint {
                    local_a,
                    local_b,
                    depth: 0.0,
                    lambda_n: 0.0,
                    lambda_t: 0.0,
                    feature_pair: FeaturePair(feature),
                },
                ContactPoint::EMPTY,
            ],
        }
    }

    fn two_points(normal: Vec2, la0: Vec2, lb0: Vec2, la1: Vec2, lb1: Vec2) -> ContactManifold {
        ContactManifold {
            normal,
            count: 2,
            points: [
                ContactPoint {
                    local_a: la0,
                    local_b: lb0,
                    depth: 0.0,
                    lambda_n: 0.0,
                    lambda_t: 0.0,
                    feature_pair: FeaturePair(1),
                },
                ContactPoint {
                    local_a: la1,
                    local_b: lb1,
                    depth: 0.0,
                    lambda_n: 0.0,
                    lambda_t: 0.0,
                    feature_pair: FeaturePair(2),
                },
            ],
        }
    }

    const COLD: [CachedImpulse; 2] = [CachedImpulse::ZERO; 2];

    fn warm_n(n0: f32, n1: f32) -> [CachedImpulse; 2] {
        [
            CachedImpulse {
                lambda_n: n0,
                lambda_t: 0.0,
            },
            CachedImpulse {
                lambda_n: n1,
                lambda_t: 0.0,
            },
        ]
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
        let v = velocity_at(&b, Vec2::new(0.0, 1.0));
        assert!(approx(v.x, -1.0, 1e-6));
        assert!(approx(v.y, 0.0, 1e-6));
    }

    #[test]
    fn head_on_inelastic_one_point_zeros_relative_velocity() {
        let mut bodies = vec![unit_box_body(-0.4, 0.0), unit_box_body(0.4, 0.0)];
        bodies[0].vel = Vec2::new(1.0, 0.0);
        bodies[1].vel = Vec2::new(-1.0, 0.0);
        let normal = Vec2::new(1.0, 0.0);
        let raw = one_point(normal, Vec2::new(0.4, 0.0), Vec2::new(-0.4, 0.0), 0);
        let mut m = build_solver_manifold(&bodies, 0, 1, &raw, 0.0, COLD);
        solve_velocities(std::slice::from_mut(&mut m), &mut bodies, 8);
        let v_rel_n = (bodies[1].vel - bodies[0].vel).dot(normal);
        assert!(approx(v_rel_n, 0.0, 1e-5), "v_rel_n = {}", v_rel_n);
        let p_total = bodies[0].vel.x + bodies[1].vel.x;
        assert!(approx(p_total, 0.0, 1e-5));
    }

    #[test]
    fn separating_bodies_get_no_normal_impulse() {
        let mut bodies = vec![unit_box_body(-0.4, 0.0), unit_box_body(0.4, 0.0)];
        bodies[0].vel = Vec2::new(-1.0, 0.0);
        bodies[1].vel = Vec2::new(1.0, 0.0);
        let normal = Vec2::new(1.0, 0.0);
        let raw = one_point(normal, Vec2::new(0.4, 0.0), Vec2::new(-0.4, 0.0), 0);
        let mut m = build_solver_manifold(&bodies, 0, 1, &raw, 0.0, COLD);
        solve_velocities(std::slice::from_mut(&mut m), &mut bodies, 8);
        assert_eq!(m.points[0].lambda_n, 0.0);
        assert!(approx(bodies[0].vel.x, -1.0, 1e-6));
        assert!(approx(bodies[1].vel.x, 1.0, 1e-6));
    }

    #[test]
    fn ground_contact_only_moves_dynamic_body() {
        let ground = Body::new_static(
            Vec2::new(0.0, -1.0),
            Shape::Box {
                half_extents: Vec2::new(10.0, 0.5),
            },
        );
        let mut faller = unit_box_body(0.0, 0.0);
        faller.vel = Vec2::new(0.0, -5.0);
        let mut bodies = vec![ground, faller];
        let normal = Vec2::new(0.0, 1.0);
        let raw = one_point(normal, Vec2::new(0.0, 0.5), Vec2::new(0.0, -0.5), 0);
        let mut m = build_solver_manifold(&bodies, 0, 1, &raw, 0.0, COLD);
        solve_velocities(std::slice::from_mut(&mut m), &mut bodies, 8);
        assert_eq!(bodies[0].vel, Vec2::zero());
        assert!(approx(bodies[1].vel.y, 0.0, 1e-5));
        assert!(m.points[0].lambda_n > 0.0);
    }

    #[test]
    fn fast_approach_with_full_restitution_bounces() {
        let mut bodies = vec![unit_box_body(-0.4, 0.0), unit_box_body(0.4, 0.0)];
        bodies[0].vel = Vec2::new(5.0, 0.0);
        bodies[1].vel = Vec2::new(-5.0, 0.0);
        let normal = Vec2::new(1.0, 0.0);
        let v_n_pre = (bodies[1].vel - bodies[0].vel).dot(normal);
        let raw = one_point(normal, Vec2::new(0.4, 0.0), Vec2::new(-0.4, 0.0), 0);
        let mut m = build_solver_manifold(&bodies, 0, 1, &raw, 1.0, COLD);
        solve_velocities(std::slice::from_mut(&mut m), &mut bodies, 8);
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
        let mut bodies = vec![unit_box_body(-0.4, 0.0), unit_box_body(0.4, 0.0)];
        bodies[0].vel = Vec2::new(0.2, 0.0);
        bodies[1].vel = Vec2::new(-0.2, 0.0);
        let normal = Vec2::new(1.0, 0.0);
        let raw = one_point(normal, Vec2::new(0.4, 0.0), Vec2::new(-0.4, 0.0), 0);
        let mut m = build_solver_manifold(&bodies, 0, 1, &raw, 1.0, COLD);
        solve_velocities(std::slice::from_mut(&mut m), &mut bodies, 8);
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
        let raw = one_point(normal, Vec2::new(0.4, 0.0), Vec2::new(-0.4, 0.0), 0);
        let mut m = build_solver_manifold(&bodies, 0, 1, &raw, 0.5, COLD);
        solve_velocities(std::slice::from_mut(&mut m), &mut bodies, 8);
        let v_n_post = (bodies[1].vel - bodies[0].vel).dot(normal);
        assert!(approx(v_n_post, -0.5 * v_n_pre, 1e-4));
    }

    #[test]
    fn warm_start_lambda_is_applied_before_iteration() {
        let mut bodies = vec![unit_box_body(-0.4, 0.0), unit_box_body(0.4, 0.0)];
        let normal = Vec2::new(1.0, 0.0);
        let raw = one_point(normal, Vec2::new(0.4, 0.0), Vec2::new(-0.4, 0.0), 0);
        let mut m = build_solver_manifold(&bodies, 0, 1, &raw, 0.0, warm_n(2.0, 0.0));
        solve_velocities(std::slice::from_mut(&mut m), &mut bodies, 0);
        assert!(approx(bodies[0].vel.x, -2.0, 1e-6));
        assert!(approx(bodies[1].vel.x, 2.0, 1e-6));
    }

    #[test]
    fn block_solve_face_face_balances_both_corners_in_one_iter() {
        // Two stacked boxes, each falling at the same speed. The 2-point
        // face contact's block solve should bring v_n to zero at BOTH
        // corners simultaneously, with no spurious angular velocity.
        let mut bodies = vec![unit_box_body(0.0, 0.0), unit_box_body(0.0, 1.0)];
        bodies[0].vel = Vec2::new(0.0, -0.5);
        bodies[1].vel = Vec2::new(0.0, -0.5);
        let normal = Vec2::new(0.0, 1.0);
        let raw = two_points(
            normal,
            Vec2::new(-0.5, 0.5),
            Vec2::new(-0.5, -0.5),
            Vec2::new(0.5, 0.5),
            Vec2::new(0.5, -0.5),
        );
        let mut m = build_solver_manifold(&bodies, 0, 1, &raw, 0.0, COLD);
        solve_velocities(std::slice::from_mut(&mut m), &mut bodies, 1);
        // No relative motion at either corner.
        let v_rel = bodies[1].vel - bodies[0].vel;
        assert!(approx(v_rel.y, 0.0, 1e-5), "v_rel.y = {}", v_rel.y);
        // No spurious spin (the asymmetry that destabilizes tall stacks).
        assert!(
            approx(bodies[0].ang_vel, 0.0, 1e-5),
            "a.ω = {}",
            bodies[0].ang_vel
        );
        assert!(
            approx(bodies[1].ang_vel, 0.0, 1e-5),
            "b.ω = {}",
            bodies[1].ang_vel
        );
    }

    #[test]
    fn block_solve_distributes_impulse_symmetrically() {
        // Same setup. Both corners should receive the same lambda since the
        // configuration is perfectly symmetric.
        let mut bodies = vec![unit_box_body(0.0, 0.0), unit_box_body(0.0, 1.0)];
        bodies[0].vel = Vec2::new(0.0, -0.5);
        bodies[1].vel = Vec2::new(0.0, -0.5);
        let normal = Vec2::new(0.0, 1.0);
        let raw = two_points(
            normal,
            Vec2::new(-0.5, 0.5),
            Vec2::new(-0.5, -0.5),
            Vec2::new(0.5, 0.5),
            Vec2::new(0.5, -0.5),
        );
        let mut m = build_solver_manifold(&bodies, 0, 1, &raw, 0.0, COLD);
        solve_velocities(std::slice::from_mut(&mut m), &mut bodies, 1);
        assert!(approx(m.points[0].lambda_n, m.points[1].lambda_n, 1e-5));
    }

    fn overlap_solver_manifold_xaxis(bodies: &[Body]) -> ContactSolverManifold {
        let mid = (bodies[0].pos + bodies[1].pos) * 0.5;
        let normal = Vec2::new(1.0, 0.0);
        let raw = one_point(normal, mid - bodies[0].pos, mid - bodies[1].pos, 0);
        build_solver_manifold(bodies, 0, 1, &raw, 0.0, COLD)
    }

    #[test]
    fn ngs_reduces_penetration_over_iterations() {
        let mut bodies = vec![unit_box_body(0.0, 0.0), unit_box_body(0.7, 0.0)];
        let m = overlap_solver_manifold_xaxis(&bodies);
        let initial = ((bodies[1].pos - bodies[0].pos).x - 1.0).abs();
        let residual = solve_positions(&[m], &mut bodies, 3);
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
        let mut bodies = vec![unit_box_body(0.0, 0.0), unit_box_body(0.997, 0.0)];
        let m = overlap_solver_manifold_xaxis(&bodies);
        let before_a = bodies[0].pos;
        let before_b = bodies[1].pos;
        let residual = solve_positions(&[m], &mut bodies, 3);
        assert_eq!(bodies[0].pos, before_a);
        assert_eq!(bodies[1].pos, before_b);
        assert!(residual <= PENETRATION_SLOP + 1e-6);
    }

    #[test]
    fn ngs_against_static_only_moves_dynamic() {
        let ground = Body::new_static(
            Vec2::new(0.0, -1.0),
            Shape::Box {
                half_extents: Vec2::new(10.0, 0.5),
            },
        );
        let box_body = unit_box_body(0.0, -0.1);
        let mut bodies = vec![ground, box_body];
        let normal = Vec2::new(0.0, 1.0);
        let raw = one_point(normal, Vec2::new(0.0, 0.5), Vec2::new(0.0, -0.5), 0);
        let m = build_solver_manifold(&bodies, 0, 1, &raw, 0.0, COLD);
        let ground_before = bodies[0].pos;
        let _ = solve_positions(&[m], &mut bodies, 3);
        assert_eq!(bodies[0].pos, ground_before);
        assert!(
            bodies[1].pos.y > -0.1,
            "box should move up; got {}",
            bodies[1].pos.y
        );
    }

    #[test]
    fn ngs_converges_for_stack_of_three_boxes() {
        let mut bodies = vec![
            unit_box_body(0.0, 0.0),
            unit_box_body(0.0, 0.7),
            unit_box_body(0.0, 1.4),
        ];
        let normal = Vec2::new(0.0, 1.0);
        let raw_lo = one_point(normal, Vec2::new(0.0, 0.5), Vec2::new(0.0, -0.5), 0);
        let m01 = build_solver_manifold(&bodies, 0, 1, &raw_lo, 0.0, COLD);
        let m12 = build_solver_manifold(&bodies, 1, 2, &raw_lo, 0.0, COLD);
        let residual = solve_positions(&[m01, m12], &mut bodies, 60);
        assert!(residual <= 2.0 * PENETRATION_SLOP, "residual {}", residual);
    }

    #[test]
    fn friction_zero_does_not_resist_sliding() {
        // Two stacked boxes: top has horizontal velocity, both have μ=0.
        let mut bodies = vec![unit_box_body(0.0, 0.0), unit_box_body(0.0, 1.0)];
        bodies[0].friction = 0.0;
        bodies[1].friction = 0.0;
        bodies[1].vel = Vec2::new(1.0, 0.0);
        let normal = Vec2::new(0.0, 1.0);
        let raw = two_points(
            normal,
            Vec2::new(-0.5, 0.5),
            Vec2::new(-0.5, -0.5),
            Vec2::new(0.5, 0.5),
            Vec2::new(0.5, -0.5),
        );
        let mut m = build_solver_manifold(&bodies, 0, 1, &raw, 0.0, COLD);
        solve_velocities(std::slice::from_mut(&mut m), &mut bodies, 8);
        // Tangential velocity preserved since μ=0.
        assert!(
            approx(bodies[1].vel.x, 1.0, 1e-5),
            "vel.x = {}",
            bodies[1].vel.x
        );
    }

    #[test]
    fn friction_high_zeros_tangent_velocity_at_contact() {
        // Friction kills tangential velocity *at the contact point*, not the
        // body COM. The impulse applied at r_b generates a balancing angular
        // velocity; the body keeps translating + rotating, but the contact-
        // point velocity is zero in the tangent direction.
        let ground = Body::new_static(
            Vec2::new(0.0, -1.0),
            Shape::Box {
                half_extents: Vec2::new(10.0, 0.5),
            },
        )
        .with_friction(1.0);
        let mut box_a = unit_box_body(0.0, 0.0);
        box_a.friction = 1.0;
        box_a.vel = Vec2::new(1.0, -1.0);
        let mut bodies = vec![ground, box_a];
        let normal = Vec2::new(0.0, 1.0);
        let raw = one_point(normal, Vec2::new(0.0, 0.5), Vec2::new(0.0, -0.5), 0);
        let mut m = build_solver_manifold(&bodies, 0, 1, &raw, 0.0, COLD);
        solve_velocities(std::slice::from_mut(&mut m), &mut bodies, 8);
        let tangent = tangent_of(normal);
        let v_contact = velocity_at(&bodies[1], m.points[0].r_b);
        let v_t = v_contact.dot(tangent);
        assert!(v_t.abs() < 1e-5, "v_t at contact = {} (should be ≈0)", v_t);
    }

    #[test]
    fn friction_clamp_caps_tangent_impulse() {
        // Strong horizontal velocity, modest friction → tangent impulse is
        // clamped to μ·λ_n. Direction: tangent = perp(normal) = (-1, 0); the
        // box moving in +x has v_t = -10, so λ_t resolves positive (impulse
        // applied to B as tangent · λ_t = (-1,0) · 0.25 = (-0.25, 0)).
        let ground = Body::new_static(
            Vec2::new(0.0, -1.0),
            Shape::Box {
                half_extents: Vec2::new(10.0, 0.5),
            },
        )
        .with_friction(0.25);
        let mut box_a = unit_box_body(0.0, 0.0);
        box_a.friction = 0.25;
        box_a.vel = Vec2::new(10.0, -1.0);
        let mut bodies = vec![ground, box_a];
        let normal = Vec2::new(0.0, 1.0);
        let raw = one_point(normal, Vec2::new(0.0, 0.5), Vec2::new(0.0, -0.5), 0);
        let mut m = build_solver_manifold(&bodies, 0, 1, &raw, 0.0, COLD);
        solve_velocities(std::slice::from_mut(&mut m), &mut bodies, 8);
        // λ_n ≈ 1, μ = 0.25 ⇒ |λ_t| capped at 0.25; vx reduced by 0.25.
        assert!(
            approx(bodies[1].vel.x, 9.75, 1e-4),
            "vel.x = {} (expected 9.75)",
            bodies[1].vel.x
        );
        assert!(
            approx(m.points[0].lambda_t, 0.25, 1e-4),
            "λ_t = {} (expected 0.25)",
            m.points[0].lambda_t
        );
    }

    #[test]
    fn friction_warm_start_applies_tangent_impulse() {
        let mut bodies = vec![unit_box_body(0.0, 0.0), unit_box_body(0.0, 1.0)];
        let normal = Vec2::new(0.0, 1.0);
        let raw = one_point(normal, Vec2::new(0.0, 0.5), Vec2::new(0.0, -0.5), 0);
        let warm = [
            CachedImpulse {
                lambda_n: 0.0,
                lambda_t: 0.5,
            },
            CachedImpulse::ZERO,
        ];
        let mut m = build_solver_manifold(&bodies, 0, 1, &raw, 0.0, warm);
        solve_velocities(std::slice::from_mut(&mut m), &mut bodies, 0);
        // tangent = perp(normal) = (-1, 0). Impulse +tangent·0.5 onto B,
        // -tangent·0.5 onto A. So bodies[0].vel.x = +0.5, bodies[1].vel.x = -0.5.
        assert!(approx(bodies[0].vel.x, 0.5, 1e-5));
        assert!(approx(bodies[1].vel.x, -0.5, 1e-5));
    }
}
