use walklab_core::{Rot2, Vec2};

use crate::aabb::Aabb;
use crate::shape::Shape;

/// Box2D's default static-friction coefficient. Used when a body is created
/// without an explicit friction; combined per-contact via `sqrt(μ_a · μ_b)`.
pub const DEFAULT_FRICTION: f32 = 0.5;

#[derive(Clone, Debug)]
pub struct Body {
    pub pos: Vec2,
    pub rot: Rot2,
    pub vel: Vec2,
    pub ang_vel: f32,
    /// `0.0` marks a static body. Box2D convention — keeps the per-step loop
    /// branch-free on the common dynamic path.
    pub inv_mass: f32,
    pub inv_inertia: f32,
    pub friction: f32,
    /// Per-step velocity decay: `v ← v / (1 + linear_damping · dt)`.
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub shape: Shape,
}

impl Body {
    pub fn new_dynamic(mass: f32, inertia: f32, pos: Vec2, shape: Shape) -> Self {
        assert!(mass > 0.0, "dynamic body needs positive mass");
        assert!(inertia > 0.0, "dynamic body needs positive inertia");
        Self {
            pos,
            rot: Rot2::identity(),
            vel: Vec2::zero(),
            ang_vel: 0.0,
            inv_mass: 1.0 / mass,
            inv_inertia: 1.0 / inertia,
            friction: DEFAULT_FRICTION,
            linear_damping: 0.0,
            angular_damping: 0.0,
            shape,
        }
    }

    pub fn new_static(pos: Vec2, shape: Shape) -> Self {
        Self {
            pos,
            rot: Rot2::identity(),
            vel: Vec2::zero(),
            ang_vel: 0.0,
            inv_mass: 0.0,
            inv_inertia: 0.0,
            friction: DEFAULT_FRICTION,
            linear_damping: 0.0,
            angular_damping: 0.0,
            shape,
        }
    }

    pub fn with_friction(mut self, friction: f32) -> Self {
        assert!(friction >= 0.0, "friction must be ≥ 0");
        self.friction = friction;
        self
    }

    pub fn with_damping(mut self, linear: f32, angular: f32) -> Self {
        assert!(linear >= 0.0 && angular >= 0.0, "damping must be ≥ 0");
        self.linear_damping = linear;
        self.angular_damping = angular;
        self
    }

    #[inline]
    pub fn is_static(&self) -> bool {
        self.inv_mass == 0.0
    }

    #[inline]
    pub fn apply_impulse(&mut self, impulse: Vec2) {
        self.vel += impulse * self.inv_mass;
    }

    #[inline]
    pub fn apply_angular_impulse(&mut self, ai: f32) {
        self.ang_vel += ai * self.inv_inertia;
    }

    pub fn aabb(&self) -> Aabb {
        match self.shape {
            Shape::Box { half_extents } => Aabb::from_body(self, half_extents),
            Shape::Capsule {
                half_length,
                radius,
            } => Aabb::from_capsule(self, half_length, radius),
        }
    }

    /// Four world-space corners in CCW order from local `(-hx,-hy)`. SAT
    /// clipping consumes them in this order. Capsules return `None`.
    pub fn vertices_world(&self) -> Option<[Vec2; 4]> {
        match self.shape {
            Shape::Box { half_extents } => {
                let hx = half_extents.x;
                let hy = half_extents.y;
                let local = [
                    Vec2::new(-hx, -hy),
                    Vec2::new(hx, -hy),
                    Vec2::new(hx, hy),
                    Vec2::new(-hx, hy),
                ];
                Some([
                    self.pos + self.rot.rotate(local[0]),
                    self.pos + self.rot.rotate(local[1]),
                    self.pos + self.rot.rotate(local[2]),
                    self.pos + self.rot.rotate(local[3]),
                ])
            }
            Shape::Capsule { .. } => None,
        }
    }

    /// World-space endpoints of a capsule's axis (the two segment ends, not
    /// the rounded extremes). Returns `None` for non-capsule shapes.
    pub fn capsule_endpoints(&self) -> Option<(Vec2, Vec2)> {
        match self.shape {
            Shape::Capsule { half_length, .. } => {
                let axis = self.rot.rotate(Vec2::new(0.0, half_length));
                Some((self.pos - axis, self.pos + axis))
            }
            Shape::Box { .. } => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_box() -> Shape {
        Shape::Box {
            half_extents: Vec2::splat(0.5),
        }
    }

    #[test]
    fn dynamic_inverts_mass_and_inertia() {
        let b = Body::new_dynamic(2.0, 4.0, Vec2::zero(), unit_box());
        assert_eq!(b.inv_mass, 0.5);
        assert_eq!(b.inv_inertia, 0.25);
        assert!(!b.is_static());
    }

    #[test]
    fn static_has_zero_inverses() {
        let b = Body::new_static(Vec2::new(1.0, 2.0), unit_box());
        assert_eq!(b.inv_mass, 0.0);
        assert_eq!(b.inv_inertia, 0.0);
        assert!(b.is_static());
        assert_eq!(b.pos, Vec2::new(1.0, 2.0));
    }

    #[test]
    fn impulse_scales_by_inv_mass() {
        let mut b = Body::new_dynamic(2.0, 1.0, Vec2::zero(), unit_box());
        b.apply_impulse(Vec2::new(4.0, 0.0));
        assert_eq!(b.vel, Vec2::new(2.0, 0.0));
        b.apply_angular_impulse(3.0);
        assert_eq!(b.ang_vel, 3.0);
    }

    #[test]
    fn impulse_on_static_is_noop() {
        let mut b = Body::new_static(Vec2::zero(), unit_box());
        b.apply_impulse(Vec2::new(100.0, 200.0));
        b.apply_angular_impulse(50.0);
        assert_eq!(b.vel, Vec2::zero());
        assert_eq!(b.ang_vel, 0.0);
    }

    #[test]
    #[should_panic(expected = "positive mass")]
    fn zero_mass_is_disallowed_for_dynamic() {
        let _ = Body::new_dynamic(0.0, 1.0, Vec2::zero(), unit_box());
    }

    #[test]
    fn shape_round_trips() {
        let shape = Shape::Box {
            half_extents: Vec2::new(1.5, 0.25),
        };
        let b = Body::new_dynamic(1.0, 1.0, Vec2::zero(), shape);
        assert_eq!(b.shape, shape);
    }

    #[test]
    fn aabb_dispatches_to_box_shape() {
        let shape = Shape::Box {
            half_extents: Vec2::new(1.0, 0.5),
        };
        let b = Body::new_dynamic(1.0, 1.0, Vec2::new(3.0, -2.0), shape);
        let a = b.aabb();
        assert_eq!(a.min, Vec2::new(2.0, -2.5));
        assert_eq!(a.max, Vec2::new(4.0, -1.5));
    }

    #[test]
    fn vertices_world_axis_aligned() {
        let shape = Shape::Box {
            half_extents: Vec2::new(1.0, 0.5),
        };
        let b = Body::new_dynamic(1.0, 1.0, Vec2::new(10.0, 20.0), shape);
        let v = b.vertices_world().unwrap();
        assert_eq!(v[0], Vec2::new(9.0, 19.5));
        assert_eq!(v[1], Vec2::new(11.0, 19.5));
        assert_eq!(v[2], Vec2::new(11.0, 20.5));
        assert_eq!(v[3], Vec2::new(9.0, 20.5));
    }

    #[test]
    fn vertices_world_quarter_turn() {
        let shape = Shape::Box {
            half_extents: Vec2::new(1.0, 0.5),
        };
        let mut b = Body::new_dynamic(1.0, 1.0, Vec2::zero(), shape);
        b.rot = walklab_core::Rot2::from_angle(std::f32::consts::FRAC_PI_2);
        let v = b.vertices_world().unwrap();
        let approx = |a: Vec2, b: Vec2| (a.x - b.x).abs() < 1e-6 && (a.y - b.y).abs() < 1e-6;
        assert!(approx(v[0], Vec2::new(0.5, -1.0)));
        assert!(approx(v[1], Vec2::new(0.5, 1.0)));
        assert!(approx(v[2], Vec2::new(-0.5, 1.0)));
        assert!(approx(v[3], Vec2::new(-0.5, -1.0)));
    }

    #[test]
    fn vertices_world_none_for_capsule() {
        let b = Body::new_dynamic(
            1.0,
            1.0,
            Vec2::zero(),
            Shape::Capsule {
                half_length: 0.5,
                radius: 0.1,
            },
        );
        assert!(b.vertices_world().is_none());
    }

    #[test]
    fn capsule_endpoints_world_align_with_axis() {
        let mut b = Body::new_dynamic(
            1.0,
            1.0,
            Vec2::new(1.0, 2.0),
            Shape::Capsule {
                half_length: 0.5,
                radius: 0.1,
            },
        );
        let (p1, p2) = b.capsule_endpoints().unwrap();
        assert_eq!(p1, Vec2::new(1.0, 1.5));
        assert_eq!(p2, Vec2::new(1.0, 2.5));
        b.rot = walklab_core::Rot2::from_angle(std::f32::consts::FRAC_PI_2);
        let (p1, p2) = b.capsule_endpoints().unwrap();
        let approx = |a: Vec2, b: Vec2| (a.x - b.x).abs() < 1e-6 && (a.y - b.y).abs() < 1e-6;
        assert!(approx(p1, Vec2::new(1.5, 2.0)));
        assert!(approx(p2, Vec2::new(0.5, 2.0)));
    }

    #[test]
    fn aabb_dispatches_to_capsule_shape() {
        let b = Body::new_dynamic(
            1.0,
            1.0,
            Vec2::zero(),
            Shape::Capsule {
                half_length: 1.0,
                radius: 0.25,
            },
        );
        let a = b.aabb();
        assert_eq!(a.min, Vec2::new(-0.25, -1.25));
        assert_eq!(a.max, Vec2::new(0.25, 1.25));
    }
}
