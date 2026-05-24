use walklab_core::Vec2;
use walklab_physics::{capsule_inertia, Body, BodyId, JointId, RevoluteJoint, Shape, World};

const TORSO_HL: f32 = 0.20;
const TORSO_R: f32 = 0.07;
const TORSO_M: f32 = 3.5;
const THIGH_HL: f32 = 0.225;
const THIGH_R: f32 = 0.05;
const THIGH_M: f32 = 1.0;
const SHIN_HL: f32 = 0.25;
const SHIN_R: f32 = 0.04;
const SHIN_M: f32 = 0.8;
const FOOT_HL: f32 = 0.05;
const FOOT_R: f32 = 0.06;
const FOOT_M: f32 = 0.4;
const LEG_X_OFFSET: f32 = 0.05;

/// Builder config for `build_walker2d`. `base_y` is the world Y of the lowest
/// point on the feet at rest pose; default 0 puts the soles on a ground at y=0.
#[derive(Clone, Copy, Debug)]
pub struct Walker2dSpec {
    pub base_y: f32,
    pub friction: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub apply_joint_limits: bool,
}

impl Default for Walker2dSpec {
    fn default() -> Self {
        Self {
            base_y: 0.0,
            friction: 0.5,
            linear_damping: 0.0,
            angular_damping: 0.0,
            apply_joint_limits: true,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Walker2dHandles {
    pub torso: BodyId,
    pub left_thigh: BodyId,
    pub right_thigh: BodyId,
    pub left_shin: BodyId,
    pub right_shin: BodyId,
    pub left_foot: BodyId,
    pub right_foot: BodyId,
    pub left_hip: JointId,
    pub right_hip: JointId,
    pub left_knee: JointId,
    pub right_knee: JointId,
    pub left_ankle: JointId,
    pub right_ankle: JointId,
}

/// 7-body Walker2D skeleton at rest pose (all axes vertical). Dimensions follow
/// the MuJoCo Walker2D XML (DESIGN.md §5.1). Joint limits per DESIGN.md §5.5:
/// hip [-150°, 0°], knee [-150°, 0°], ankle [-45°, 45°].
pub fn build_walker2d(world: &mut World, spec: &Walker2dSpec) -> Walker2dHandles {
    let base = spec.base_y;
    let foot_y = base + FOOT_HL + FOOT_R;
    let shin_y = foot_y + FOOT_HL + SHIN_HL;
    let thigh_y = shin_y + SHIN_HL + THIGH_HL;
    let torso_y = thigh_y + THIGH_HL + TORSO_HL;

    let add = |w: &mut World, pos: Vec2, m: f32, hl: f32, r: f32| {
        add_capsule(
            w,
            pos,
            m,
            hl,
            r,
            spec.friction,
            spec.linear_damping,
            spec.angular_damping,
        )
    };
    let torso = add(world, Vec2::new(0.0, torso_y), TORSO_M, TORSO_HL, TORSO_R);
    let left_thigh = add(
        world,
        Vec2::new(LEG_X_OFFSET, thigh_y),
        THIGH_M,
        THIGH_HL,
        THIGH_R,
    );
    let right_thigh = add(
        world,
        Vec2::new(-LEG_X_OFFSET, thigh_y),
        THIGH_M,
        THIGH_HL,
        THIGH_R,
    );
    let left_shin = add(
        world,
        Vec2::new(LEG_X_OFFSET, shin_y),
        SHIN_M,
        SHIN_HL,
        SHIN_R,
    );
    let right_shin = add(
        world,
        Vec2::new(-LEG_X_OFFSET, shin_y),
        SHIN_M,
        SHIN_HL,
        SHIN_R,
    );
    let left_foot = add(
        world,
        Vec2::new(LEG_X_OFFSET, foot_y),
        FOOT_M,
        FOOT_HL,
        FOOT_R,
    );
    let right_foot = add(
        world,
        Vec2::new(-LEG_X_OFFSET, foot_y),
        FOOT_M,
        FOOT_HL,
        FOOT_R,
    );

    let hip_limit = (-150.0_f32.to_radians(), 0.0);
    let knee_limit = (-150.0_f32.to_radians(), 0.0);
    let ankle_limit = (-45.0_f32.to_radians(), 45.0_f32.to_radians());

    let left_hip = add_joint(
        world,
        torso,
        left_thigh,
        Vec2::new(LEG_X_OFFSET, -TORSO_HL),
        Vec2::new(0.0, THIGH_HL),
        spec.apply_joint_limits.then_some(hip_limit),
    );
    let right_hip = add_joint(
        world,
        torso,
        right_thigh,
        Vec2::new(-LEG_X_OFFSET, -TORSO_HL),
        Vec2::new(0.0, THIGH_HL),
        spec.apply_joint_limits.then_some(hip_limit),
    );
    let left_knee = add_joint(
        world,
        left_thigh,
        left_shin,
        Vec2::new(0.0, -THIGH_HL),
        Vec2::new(0.0, SHIN_HL),
        spec.apply_joint_limits.then_some(knee_limit),
    );
    let right_knee = add_joint(
        world,
        right_thigh,
        right_shin,
        Vec2::new(0.0, -THIGH_HL),
        Vec2::new(0.0, SHIN_HL),
        spec.apply_joint_limits.then_some(knee_limit),
    );
    let left_ankle = add_joint(
        world,
        left_shin,
        left_foot,
        Vec2::new(0.0, -SHIN_HL),
        Vec2::new(0.0, FOOT_HL),
        spec.apply_joint_limits.then_some(ankle_limit),
    );
    let right_ankle = add_joint(
        world,
        right_shin,
        right_foot,
        Vec2::new(0.0, -SHIN_HL),
        Vec2::new(0.0, FOOT_HL),
        spec.apply_joint_limits.then_some(ankle_limit),
    );

    Walker2dHandles {
        torso,
        left_thigh,
        right_thigh,
        left_shin,
        right_shin,
        left_foot,
        right_foot,
        left_hip,
        right_hip,
        left_knee,
        right_knee,
        left_ankle,
        right_ankle,
    }
}

#[allow(clippy::too_many_arguments)]
fn add_capsule(
    world: &mut World,
    pos: Vec2,
    mass: f32,
    half_length: f32,
    radius: f32,
    friction: f32,
    linear_damping: f32,
    angular_damping: f32,
) -> BodyId {
    let inertia = capsule_inertia(mass, half_length, radius);
    let shape = Shape::Capsule {
        half_length,
        radius,
    };
    let body = Body::new_dynamic(mass, inertia, pos, shape)
        .with_friction(friction)
        .with_damping(linear_damping, angular_damping);
    world.add_body(body)
}

fn add_joint(
    world: &mut World,
    body_a: BodyId,
    body_b: BodyId,
    local_a: Vec2,
    local_b: Vec2,
    limit: Option<(f32, f32)>,
) -> JointId {
    let mut j = RevoluteJoint::new(body_a, body_b, local_a, local_b);
    if let Some((lo, hi)) = limit {
        j = j.with_limit(lo, hi);
    }
    world.add_joint(j)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_returns_seven_bodies_and_six_joints() {
        let mut w = World::new(Vec2::new(0.0, -9.81));
        let h = build_walker2d(&mut w, &Walker2dSpec::default());
        assert_eq!(w.bodies.len(), 7);
        assert_eq!(w.joints.len(), 6);
        let _ = (h.torso, h.left_hip);
    }

    #[test]
    fn joint_anchors_coincide_at_rest_pose() {
        let mut w = World::new(Vec2::new(0.0, -9.81));
        let _ = build_walker2d(&mut w, &Walker2dSpec::default());
        for j in &w.joints {
            let drift = (j.anchor_b_world(&w.bodies) - j.anchor_a_world(&w.bodies)).length();
            assert!(drift < 1e-5, "joint drift = {drift}");
        }
    }

    #[test]
    fn ragdoll_drop_lands_no_nan_no_explosion() {
        let mut w = World::new(Vec2::new(0.0, -9.81));
        w.velocity_iterations = 8;
        w.position_iterations = 8;
        w.add_body(
            walklab_physics::Body::new_static(
                Vec2::new(0.0, -0.5),
                walklab_physics::Shape::Box {
                    half_extents: Vec2::new(50.0, 0.5),
                },
            )
            .with_friction(1.0),
        );
        let _ = build_walker2d(
            &mut w,
            &Walker2dSpec {
                base_y: 1.5,
                friction: 1.0,
                apply_joint_limits: true,
                linear_damping: 1.5,
                angular_damping: 6.0,
            },
        );
        let dt = 1.0 / 200.0;
        let mut max_v_at_3s = 0.0f32;
        let mut max_v_at_45s = 0.0f32;
        let mut peak = 0.0f32;
        for step in 0..((5.0 / dt) as usize) {
            w.step(dt);
            let mut v = 0.0f32;
            for b in &w.bodies {
                if !b.is_static() {
                    assert!(b.pos.x.is_finite() && b.pos.y.is_finite(), "NaN pos");
                    let vl = b.vel.length();
                    if vl > v {
                        v = vl;
                    }
                }
            }
            if v > peak {
                peak = v;
            }
            if step + 1 == (3.0 / dt) as usize {
                max_v_at_3s = v;
            }
            if step + 1 == (4.5 / dt) as usize {
                max_v_at_45s = v;
            }
        }
        assert!(peak < 50.0, "peak |v| = {peak} (explosion)");
        assert!(
            max_v_at_3s < 0.05,
            "|v| at 3s = {max_v_at_3s} (not settled)"
        );
        assert!(
            max_v_at_45s < 0.01,
            "|v| at 4.5s = {max_v_at_45s} (not at rest)"
        );
    }

    #[test]
    fn feet_rest_just_above_base_y() {
        let mut w = World::new(Vec2::new(0.0, -9.81));
        let h = build_walker2d(
            &mut w,
            &Walker2dSpec {
                base_y: 0.0,
                ..Walker2dSpec::default()
            },
        );
        let foot = &w.bodies[h.left_foot as usize];
        let lowest = foot.pos.y - FOOT_HL - FOOT_R;
        assert!(lowest.abs() < 1e-5, "lowest = {lowest}");
    }
}
