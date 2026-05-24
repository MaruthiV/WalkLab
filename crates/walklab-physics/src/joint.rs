use walklab_core::{Rot2, Vec2};

use crate::body::Body;
use crate::solver::{apply_impulse_at, velocity_at};
use crate::world::BodyId;

/// Box2D's `b2_maxAngularCorrection` — 8°. Caps a single iteration's NGS
/// angular shift so a deeply-violated limit doesn't snap into place.
const MAX_ANGULAR_CORRECTION: f32 = 8.0 / 180.0 * std::f32::consts::PI;

/// Per-iteration position correction fraction for joints. Match the contact
/// solver — too aggressive overshoots, too soft leaves drift.
const POSITION_CORRECTION: f32 = 0.2;

#[derive(Copy, Clone, Debug)]
pub struct AngleLimit {
    pub lower: f32,
    pub upper: f32,
}

/// Pin constraint between two bodies — the world-space anchor on body A
/// coincides with the world-space anchor on body B. Two equality rows
/// (`C = (pos_b + R_b·local_b) − (pos_a + R_a·local_a) = 0`), solved with a
/// 2×2 effective-mass block as a single coupled system. `lambda` accumulates
/// the linear-anchor impulse for warm-starting the next frame.
///
/// Optional angular limit clamps `(rot_b.angle() − rot_a.angle()) − reference_angle`
/// into `[lower, upper]`. `lambda_limit` is the warm-start scalar for that
/// inequality row.
#[derive(Clone, Debug)]
pub struct RevoluteJoint {
    pub body_a: BodyId,
    pub body_b: BodyId,
    pub local_anchor_a: Vec2,
    pub local_anchor_b: Vec2,
    pub reference_angle: f32,
    pub limit: Option<AngleLimit>,
    pub lambda: Vec2,
    pub lambda_limit: f32,
}

impl RevoluteJoint {
    pub fn new(body_a: BodyId, body_b: BodyId, local_anchor_a: Vec2, local_anchor_b: Vec2) -> Self {
        Self {
            body_a,
            body_b,
            local_anchor_a,
            local_anchor_b,
            reference_angle: 0.0,
            limit: None,
            lambda: Vec2::zero(),
            lambda_limit: 0.0,
        }
    }

    pub fn with_limit(mut self, lower: f32, upper: f32) -> Self {
        assert!(lower <= upper, "lower limit must be ≤ upper");
        self.limit = Some(AngleLimit { lower, upper });
        self
    }

    pub fn with_reference_angle(mut self, reference_angle: f32) -> Self {
        self.reference_angle = reference_angle;
        self
    }

    /// World-space anchor on body A. Match against `anchor_b_world` to measure
    /// drift, which is the M3 hard-gate metric.
    pub fn anchor_a_world(&self, bodies: &[Body]) -> Vec2 {
        let a = &bodies[self.body_a as usize];
        a.pos + a.rot.rotate(self.local_anchor_a)
    }

    pub fn anchor_b_world(&self, bodies: &[Body]) -> Vec2 {
        let b = &bodies[self.body_b as usize];
        b.pos + b.rot.rotate(self.local_anchor_b)
    }

    /// Signed angle of body B relative to body A in joint frame (relative to
    /// `reference_angle`). Wrapped to (−π, π] by atan2 — the angles used here
    /// are always small for a well-conditioned joint.
    pub fn current_angle(&self, bodies: &[Body]) -> f32 {
        let a = &bodies[self.body_a as usize];
        let b = &bodies[self.body_b as usize];
        b.rot.angle() - a.rot.angle() - self.reference_angle
    }
}

/// Which side (if any) of the angular limit is currently active. Recomputed
/// once per step inside `build_joint_solver`; staying in one state across the
/// PGS iterations is the standard Box2D simplification (`b2RevoluteJoint::
/// InitVelocityConstraints` does the same).
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum LimitState {
    Inactive,
    AtLower,
    AtUpper,
}

/// Per-step solver image of a `RevoluteJoint`. Caches the world-space anchor
/// offsets and the 2×2 effective-mass inverse so each PGS iteration is just
/// a matrix-vector multiply against the current relative velocity.
#[derive(Clone, Debug)]
pub struct RevoluteJointSolver {
    pub body_a: BodyId,
    pub body_b: BodyId,
    pub r_a: Vec2,
    pub r_b: Vec2,
    /// `K_inv[0]` = top row, `K_inv[1]` = bottom row of the 2×2 inverse.
    pub k_inv: [Vec2; 2],
    pub lambda: Vec2,
    pub eff_mass_angular: f32,
    pub limit_state: LimitState,
    pub lambda_limit: f32,
}

/// 2×2 effective mass for the anchor-coincidence constraint.
/// K = (m_a⁻¹ + m_b⁻¹)·I + I_a⁻¹·perp(r_a)·perp(r_a)ᵀ + I_b⁻¹·perp(r_b)·perp(r_b)ᵀ.
/// Erin Catto, Box2D `b2RevoluteJoint::InitVelocityConstraints` is the same
/// computation with a +y/+x convention swap.
pub fn build_joint_solver(joint: &RevoluteJoint, bodies: &[Body]) -> RevoluteJointSolver {
    let a = &bodies[joint.body_a as usize];
    let b = &bodies[joint.body_b as usize];
    let r_a = a.rot.rotate(joint.local_anchor_a);
    let r_b = b.rot.rotate(joint.local_anchor_b);

    let inv_m_sum = a.inv_mass + b.inv_mass;
    let k_xx = inv_m_sum + a.inv_inertia * r_a.y * r_a.y + b.inv_inertia * r_b.y * r_b.y;
    let k_yy = inv_m_sum + a.inv_inertia * r_a.x * r_a.x + b.inv_inertia * r_b.x * r_b.x;
    let k_xy = -a.inv_inertia * r_a.x * r_a.y - b.inv_inertia * r_b.x * r_b.y;
    let det = k_xx * k_yy - k_xy * k_xy;
    // Two static bodies (or numerically degenerate) → no constraint to solve.
    // Caller should avoid this; we fall through with a zero matrix so the
    // velocity / position passes are no-ops.
    let inv_det = if det > 0.0 { 1.0 / det } else { 0.0 };
    let k_inv = [
        Vec2::new(k_yy * inv_det, -k_xy * inv_det),
        Vec2::new(-k_xy * inv_det, k_xx * inv_det),
    ];

    let inv_i_sum = a.inv_inertia + b.inv_inertia;
    let eff_mass_angular = if inv_i_sum > 0.0 {
        1.0 / inv_i_sum
    } else {
        0.0
    };

    let limit_state = if let Some(lim) = joint.limit {
        let angle = b.rot.angle() - a.rot.angle() - joint.reference_angle;
        if angle <= lim.lower {
            LimitState::AtLower
        } else if angle >= lim.upper {
            LimitState::AtUpper
        } else {
            LimitState::Inactive
        }
    } else {
        LimitState::Inactive
    };
    // Warm-start lambda_limit only carries over while the same side is active.
    // Box2D `b2RevoluteJoint::InitVelocityConstraints` zeroes the limit impulse
    // on state change for exactly this reason — a stale lambda for the
    // opposite side would kick the joint the wrong way.
    let lambda_limit = if limit_state == LimitState::Inactive {
        0.0
    } else {
        joint.lambda_limit
    };

    RevoluteJointSolver {
        body_a: joint.body_a,
        body_b: joint.body_b,
        r_a,
        r_b,
        k_inv,
        lambda: joint.lambda,
        eff_mass_angular,
        limit_state,
        lambda_limit,
    }
}

/// Velocity-level joint solver pass. Warm-starts each joint with its
/// accumulated `lambda` (and `lambda_limit` when the limit is active), then
/// runs PGS for `iterations` sweeps. The anchor block is equality so it
/// converges in a handful of iterations; the limit row is a 1D inequality
/// with the standard clamp.
pub fn solve_joint_velocities(
    joints: &mut [RevoluteJointSolver],
    bodies: &mut [Body],
    iterations: usize,
) {
    for j in joints.iter() {
        let (a, b) = get_two_mut(bodies, j.body_a, j.body_b);
        apply_impulse_at(a, -j.lambda, j.r_a);
        apply_impulse_at(b, j.lambda, j.r_b);
        if j.limit_state != LimitState::Inactive {
            a.ang_vel -= j.lambda_limit * a.inv_inertia;
            b.ang_vel += j.lambda_limit * b.inv_inertia;
        }
    }
    for _ in 0..iterations {
        for j in joints.iter_mut() {
            let (a, b) = get_two_mut(bodies, j.body_a, j.body_b);
            // Limit row first, then the linear anchor block. Box2D does the
            // same ordering — limits operate purely on ω so the anchor block
            // sees the post-limit angular velocity.
            if j.limit_state != LimitState::Inactive {
                let omega_rel = b.ang_vel - a.ang_vel;
                let delta = -omega_rel * j.eff_mass_angular;
                let new_lambda = match j.limit_state {
                    LimitState::AtLower => (j.lambda_limit + delta).max(0.0),
                    LimitState::AtUpper => (j.lambda_limit + delta).min(0.0),
                    LimitState::Inactive => unreachable!(),
                };
                let applied = new_lambda - j.lambda_limit;
                j.lambda_limit = new_lambda;
                a.ang_vel -= applied * a.inv_inertia;
                b.ang_vel += applied * b.inv_inertia;
            }

            let v_a = velocity_at(a, j.r_a);
            let v_b = velocity_at(b, j.r_b);
            let c_dot = v_b - v_a;
            let delta = mul_mat2(&j.k_inv, -c_dot);
            j.lambda += delta;
            apply_impulse_at(a, -delta, j.r_a);
            apply_impulse_at(b, delta, j.r_b);
        }
    }
}

/// NGS position correction for joints. Recomputes world anchors and the K
/// matrix each iteration so rotations and translations from earlier corrections
/// feed back. Returns the maximum anchor drift across all joints — the gate
/// metric for M3. Limit violations are corrected as a separate angular row.
pub fn solve_joint_positions(
    joints: &[RevoluteJoint],
    bodies: &mut [Body],
    iterations: usize,
) -> f32 {
    let mut max_drift = 0.0f32;
    for _ in 0..iterations {
        max_drift = 0.0;
        for j in joints {
            let (a, b) = get_two_mut(bodies, j.body_a, j.body_b);

            // Angular limit correction (one-shot per iteration, clamped to
            // MAX_ANGULAR_CORRECTION). Same formula on both sides — sign of
            // `correction` carries the direction.
            if let Some(lim) = j.limit {
                let angle = b.rot.angle() - a.rot.angle() - j.reference_angle;
                let raw_correction = if angle < lim.lower {
                    lim.lower - angle
                } else if angle > lim.upper {
                    lim.upper - angle
                } else {
                    0.0
                };
                if raw_correction != 0.0 {
                    let inv_i_sum = a.inv_inertia + b.inv_inertia;
                    if inv_i_sum > 0.0 {
                        let correction = (POSITION_CORRECTION * raw_correction)
                            .clamp(-MAX_ANGULAR_CORRECTION, MAX_ANGULAR_CORRECTION);
                        let p_ang = correction / inv_i_sum;
                        a.rot = a.rot.compose(Rot2::from_angle(-p_ang * a.inv_inertia));
                        b.rot = b.rot.compose(Rot2::from_angle(p_ang * b.inv_inertia));
                    }
                }
            }

            // Linear anchor coincidence — recompute r_* after the angular
            // correction so the linear pass sees the post-rotation anchors.
            let r_a = a.rot.rotate(j.local_anchor_a);
            let r_b = b.rot.rotate(j.local_anchor_b);
            let anchor_a = a.pos + r_a;
            let anchor_b = b.pos + r_b;
            let c = anchor_b - anchor_a;
            let drift = c.length();
            if drift > max_drift {
                max_drift = drift;
            }
            let inv_m_sum = a.inv_mass + b.inv_mass;
            let k_xx = inv_m_sum + a.inv_inertia * r_a.y * r_a.y + b.inv_inertia * r_b.y * r_b.y;
            let k_yy = inv_m_sum + a.inv_inertia * r_a.x * r_a.x + b.inv_inertia * r_b.x * r_b.x;
            let k_xy = -a.inv_inertia * r_a.x * r_a.y - b.inv_inertia * r_b.x * r_b.y;
            let det = k_xx * k_yy - k_xy * k_xy;
            if det <= 0.0 {
                continue;
            }
            let inv_det = 1.0 / det;
            let p = Vec2::new(
                -(k_yy * c.x - k_xy * c.y) * inv_det,
                -(-k_xy * c.x + k_xx * c.y) * inv_det,
            );
            // Direct positional correction for the linear constraint (no
            // MAX_LINEAR_CORRECTION cap — equality, capping leaves drift).
            a.pos -= p * a.inv_mass;
            a.rot = a
                .rot
                .compose(Rot2::from_angle(-r_a.cross(p) * a.inv_inertia));
            b.pos += p * b.inv_mass;
            b.rot = b
                .rot
                .compose(Rot2::from_angle(r_b.cross(p) * b.inv_inertia));
        }
    }
    max_drift
}

/// Write the per-step accumulated lambdas back to the joint so the next
/// frame's `build_joint_solver` warm-starts from them.
pub fn writeback_joint_lambdas(joints: &mut [RevoluteJoint], solvers: &[RevoluteJointSolver]) {
    for (j, s) in joints.iter_mut().zip(solvers.iter()) {
        j.lambda = s.lambda;
        j.lambda_limit = s.lambda_limit;
    }
}

#[inline]
fn mul_mat2(m: &[Vec2; 2], v: Vec2) -> Vec2 {
    Vec2::new(m[0].dot(v), m[1].dot(v))
}

fn get_two_mut(bodies: &mut [Body], i: BodyId, j: BodyId) -> (&mut Body, &mut Body) {
    let (i, j) = (i as usize, j as usize);
    assert!(i != j, "joint must reference distinct bodies");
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
    use crate::Shape;

    fn unit_box() -> Shape {
        Shape::Box {
            half_extents: Vec2::splat(0.5),
        }
    }

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() < eps
    }

    #[test]
    fn warm_start_applies_lambda_at_anchors() {
        let mut bodies = vec![
            Body::new_static(Vec2::zero(), unit_box()),
            Body::new_dynamic(1.0, 1.0, Vec2::new(1.0, 0.0), unit_box()),
        ];
        let mut j = RevoluteJoint::new(0, 1, Vec2::new(0.5, 0.0), Vec2::new(-0.5, 0.0));
        j.lambda = Vec2::new(1.0, 0.0);
        let mut s = vec![build_joint_solver(&j, &bodies)];
        solve_joint_velocities(&mut s, &mut bodies, 0);
        // body B receives +lambda at r_b = (-0.5, 0): linear vel = (1, 0),
        // angular impulse = r_b × lambda = -0.5·0 - 0·1 = 0.
        assert!(approx(bodies[1].vel.x, 1.0, 1e-6));
        assert!(approx(bodies[1].ang_vel, 0.0, 1e-6));
    }

    #[test]
    fn velocity_solve_kills_anchor_relative_velocity() {
        // Two free-floating bodies pinned by a joint at their shared edge,
        // moving apart linearly. Velocity solve should cancel the relative
        // anchor velocity in one iteration (well-conditioned 2×2).
        let mut bodies = vec![
            Body::new_dynamic(1.0, 1.0, Vec2::new(-0.5, 0.0), unit_box()),
            Body::new_dynamic(1.0, 1.0, Vec2::new(0.5, 0.0), unit_box()),
        ];
        bodies[0].vel = Vec2::new(-1.0, 0.0);
        bodies[1].vel = Vec2::new(1.0, 0.0);
        let j = RevoluteJoint::new(0, 1, Vec2::new(0.5, 0.0), Vec2::new(-0.5, 0.0));
        let mut s = vec![build_joint_solver(&j, &bodies)];
        solve_joint_velocities(&mut s, &mut bodies, 1);
        let r_a = bodies[0].rot.rotate(j.local_anchor_a);
        let r_b = bodies[1].rot.rotate(j.local_anchor_b);
        let v_a = velocity_at(&bodies[0], r_a);
        let v_b = velocity_at(&bodies[1], r_b);
        let c_dot = v_b - v_a;
        assert!(c_dot.length() < 1e-5, "c_dot = {:?}", c_dot);
    }

    #[test]
    fn position_solve_pulls_drifted_anchors_together() {
        // Anchor B drifts off to the right; NGS should pull it back to
        // anchor A.
        let mut bodies = vec![
            Body::new_static(Vec2::zero(), unit_box()),
            Body::new_dynamic(1.0, 1.0, Vec2::new(1.2, 0.0), unit_box()),
        ];
        let j = RevoluteJoint::new(0, 1, Vec2::new(0.5, 0.0), Vec2::new(-0.5, 0.0));
        let initial_drift = (j.anchor_b_world(&bodies) - j.anchor_a_world(&bodies)).length();
        assert!(initial_drift > 0.1, "initial drift = {initial_drift}");
        let residual = solve_joint_positions(std::slice::from_ref(&j), &mut bodies, 10);
        let final_drift = (j.anchor_b_world(&bodies) - j.anchor_a_world(&bodies)).length();
        assert!(
            final_drift < 1e-4,
            "final drift = {final_drift} (initial {initial_drift})"
        );
        assert!(residual < 1e-4, "residual = {residual}");
    }

    #[test]
    fn position_solve_against_static_only_moves_dynamic() {
        let mut bodies = vec![
            Body::new_static(Vec2::zero(), unit_box()),
            Body::new_dynamic(1.0, 1.0, Vec2::new(1.5, 0.0), unit_box()),
        ];
        let before_static = bodies[0].pos;
        let j = RevoluteJoint::new(0, 1, Vec2::new(0.5, 0.0), Vec2::new(-0.5, 0.0));
        let _ = solve_joint_positions(std::slice::from_ref(&j), &mut bodies, 10);
        assert_eq!(bodies[0].pos, before_static);
    }

    #[test]
    fn writeback_persists_lambda_for_next_frame() {
        let mut bodies = vec![
            Body::new_static(Vec2::zero(), unit_box()),
            Body::new_dynamic(1.0, 1.0, Vec2::new(1.0, 0.0), unit_box()),
        ];
        bodies[1].vel = Vec2::new(1.0, 0.0);
        let mut joints = vec![RevoluteJoint::new(
            0,
            1,
            Vec2::new(0.5, 0.0),
            Vec2::new(-0.5, 0.0),
        )];
        let mut s: Vec<RevoluteJointSolver> = joints
            .iter()
            .map(|j| build_joint_solver(j, &bodies))
            .collect();
        solve_joint_velocities(&mut s, &mut bodies, 4);
        writeback_joint_lambdas(&mut joints, &s);
        assert!(joints[0].lambda.length() > 0.0);
        assert_eq!(joints[0].lambda, s[0].lambda);
    }

    #[test]
    fn limit_classification_picks_correct_side() {
        let mut bodies = vec![
            Body::new_static(Vec2::zero(), unit_box()),
            Body::new_dynamic(1.0, 1.0, Vec2::new(1.0, 0.0), unit_box()),
        ];
        let mut j = RevoluteJoint::new(0, 1, Vec2::new(0.5, 0.0), Vec2::new(-0.5, 0.0))
            .with_limit(-0.2, 0.2);

        // At rest (angle = 0): inactive.
        let s = build_joint_solver(&j, &bodies);
        assert_eq!(s.limit_state, LimitState::Inactive);

        // Rotate B by +0.3 ⇒ above upper limit.
        bodies[1].rot = Rot2::from_angle(0.3);
        let s = build_joint_solver(&j, &bodies);
        assert_eq!(s.limit_state, LimitState::AtUpper);

        // Rotate B by -0.3 ⇒ below lower limit.
        bodies[1].rot = Rot2::from_angle(-0.3);
        let s = build_joint_solver(&j, &bodies);
        assert_eq!(s.limit_state, LimitState::AtLower);

        // Reference angle shifts the band.
        bodies[1].rot = Rot2::from_angle(0.0);
        j = j.with_reference_angle(0.3);
        let s = build_joint_solver(&j, &bodies);
        assert_eq!(s.limit_state, LimitState::AtLower);
    }

    #[test]
    fn limit_position_correction_clamps_within_band() {
        // Set B's rotation past the upper limit, run NGS, expect correction
        // back into the band (or close to it within iteration budget).
        let mut bodies = vec![
            Body::new_static(Vec2::zero(), unit_box()),
            Body::new_dynamic(1.0, 1.0, Vec2::new(1.0, 0.0), unit_box()),
        ];
        bodies[1].rot = Rot2::from_angle(0.5);
        let j = RevoluteJoint::new(0, 1, Vec2::new(0.5, 0.0), Vec2::new(-0.5, 0.0))
            .with_limit(-0.1, 0.1);
        let initial_violation = j.current_angle(&bodies) - 0.1;
        let _ = solve_joint_positions(std::slice::from_ref(&j), &mut bodies, 30);
        let final_angle = j.current_angle(&bodies);
        let final_violation = (final_angle - 0.1).max(0.0) + (-0.1 - final_angle).max(0.0);
        // POSITION_CORRECTION = 0.2 ⇒ ~0.8 per iter on the limit row; the
        // linear anchor solve nudges the angle a bit too, so we check that
        // the violation shrunk by at least 50× rather than asserting a hard
        // band — 1.5e-3 residual on a 0.4 rad initial violation is fine.
        assert!(
            final_violation < initial_violation / 50.0,
            "violation {} → {} (initial × 1/50 = {})",
            initial_violation,
            final_violation,
            initial_violation / 50.0
        );
    }

    #[test]
    fn limit_velocity_solve_blocks_motion_past_limit() {
        // At the upper limit, spinning B further upward should be cancelled.
        let mut bodies = vec![
            Body::new_static(Vec2::zero(), unit_box()),
            Body::new_dynamic(1.0, 1.0, Vec2::new(1.0, 0.0), unit_box()),
        ];
        bodies[1].rot = Rot2::from_angle(0.1); // at upper
        bodies[1].ang_vel = 2.0; // pushing further into the limit
        let j = RevoluteJoint::new(0, 1, Vec2::new(0.5, 0.0), Vec2::new(-0.5, 0.0))
            .with_limit(-0.1, 0.1);
        let mut s = vec![build_joint_solver(&j, &bodies)];
        assert_eq!(s[0].limit_state, LimitState::AtUpper);
        solve_joint_velocities(&mut s, &mut bodies, 4);
        // Upper limit clamps λ ≤ 0 ⇒ the limit row removes the +ang_vel of B.
        assert!(
            bodies[1].ang_vel.abs() < 1e-4,
            "ω_b = {} (should be ≈0 at limit)",
            bodies[1].ang_vel
        );
        // λ_limit is the (signed) angular impulse; at the upper limit it
        // should be negative (pulling B back toward the band).
        assert!(s[0].lambda_limit < 0.0, "λ_limit = {}", s[0].lambda_limit);
    }

    #[test]
    fn limit_lets_motion_away_from_limit_pass() {
        // Past the upper limit but moving back into the band — the constraint
        // should not fight motion that's reducing the violation.
        let mut bodies = vec![
            Body::new_static(Vec2::zero(), unit_box()),
            Body::new_dynamic(1.0, 1.0, Vec2::new(1.0, 0.0), unit_box()),
        ];
        bodies[1].rot = Rot2::from_angle(0.15);
        bodies[1].ang_vel = -1.0;
        let j = RevoluteJoint::new(0, 1, Vec2::new(0.5, 0.0), Vec2::new(-0.5, 0.0))
            .with_limit(-0.1, 0.1);
        let mut s = vec![build_joint_solver(&j, &bodies)];
        let omega_before = bodies[1].ang_vel;
        solve_joint_velocities(&mut s, &mut bodies, 4);
        // Negative ω at upper limit is fine; constraint should leave it alone
        // (the linear anchor solve may shift it slightly).
        assert!(
            (bodies[1].ang_vel - omega_before).abs() < 0.5,
            "ω changed unexpectedly: {} → {}",
            omega_before,
            bodies[1].ang_vel
        );
        assert!(bodies[1].ang_vel < 0.0);
    }
}
