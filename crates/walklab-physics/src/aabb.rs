use crate::Body;
use walklab_core::Vec2;

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Aabb {
    pub min: Vec2,
    pub max: Vec2,
}

impl Aabb {
    #[inline]
    pub const fn new(min: Vec2, max: Vec2) -> Self {
        Self { min, max }
    }

    /// AABB of an oriented box centered on `body.pos` with `half_extents` in the
    /// body's local frame. Uses `|cos|·hx + |sin|·hy` instead of min/max over
    /// the four rotated corners — same result, half the work.
    pub fn from_body(body: &Body, half_extents: Vec2) -> Self {
        let c = body.rot.cos.abs();
        let s = body.rot.sin.abs();
        let hx = c * half_extents.x + s * half_extents.y;
        let hy = s * half_extents.x + c * half_extents.y;
        Self {
            min: Vec2::new(body.pos.x - hx, body.pos.y - hy),
            max: Vec2::new(body.pos.x + hx, body.pos.y + hy),
        }
    }

    #[inline]
    pub fn overlap(&self, other: &Self) -> bool {
        self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Shape;
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};
    use walklab_core::Rot2;

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() < eps
    }

    fn unit_box() -> Shape {
        Shape::Box {
            half_extents: Vec2::splat(0.5),
        }
    }

    #[test]
    fn axis_aligned_body_aabb_matches_half_extents() {
        let b = Body::new_dynamic(1.0, 1.0, Vec2::new(3.0, -2.0), unit_box());
        let aabb = Aabb::from_body(&b, Vec2::new(1.0, 0.5));
        assert_eq!(aabb.min, Vec2::new(2.0, -2.5));
        assert_eq!(aabb.max, Vec2::new(4.0, -1.5));
    }

    #[test]
    fn quarter_turn_swaps_extents() {
        let mut b = Body::new_dynamic(1.0, 1.0, Vec2::zero(), unit_box());
        b.rot = Rot2::from_angle(FRAC_PI_2);
        let aabb = Aabb::from_body(&b, Vec2::new(2.0, 0.5));
        assert!(approx(aabb.min.x, -0.5, 1e-6));
        assert!(approx(aabb.max.x, 0.5, 1e-6));
        assert!(approx(aabb.min.y, -2.0, 1e-6));
        assert!(approx(aabb.max.y, 2.0, 1e-6));
    }

    #[test]
    fn forty_five_degree_square_grows_by_sqrt_two() {
        let mut b = Body::new_dynamic(1.0, 1.0, Vec2::zero(), unit_box());
        b.rot = Rot2::from_angle(FRAC_PI_4);
        let aabb = Aabb::from_body(&b, Vec2::splat(1.0));
        let expected = std::f32::consts::SQRT_2;
        assert!(approx(aabb.max.x, expected, 1e-6));
        assert!(approx(aabb.max.y, expected, 1e-6));
        assert!(approx(aabb.min.x, -expected, 1e-6));
        assert!(approx(aabb.min.y, -expected, 1e-6));
    }

    #[test]
    fn overlap_separated_in_x() {
        let a = Aabb::new(Vec2::new(0.0, 0.0), Vec2::new(1.0, 1.0));
        let b = Aabb::new(Vec2::new(2.0, 0.0), Vec2::new(3.0, 1.0));
        assert!(!a.overlap(&b));
        assert!(!b.overlap(&a));
    }

    #[test]
    fn overlap_separated_in_y() {
        let a = Aabb::new(Vec2::new(0.0, 0.0), Vec2::new(1.0, 1.0));
        let b = Aabb::new(Vec2::new(0.0, 2.0), Vec2::new(1.0, 3.0));
        assert!(!a.overlap(&b));
    }

    #[test]
    fn overlap_touching_counts() {
        let a = Aabb::new(Vec2::new(0.0, 0.0), Vec2::new(1.0, 1.0));
        let b = Aabb::new(Vec2::new(1.0, 0.0), Vec2::new(2.0, 1.0));
        assert!(a.overlap(&b));
    }

    #[test]
    fn overlap_contained() {
        let outer = Aabb::new(Vec2::new(-1.0, -1.0), Vec2::new(1.0, 1.0));
        let inner = Aabb::new(Vec2::new(-0.5, -0.5), Vec2::new(0.5, 0.5));
        assert!(outer.overlap(&inner));
        assert!(inner.overlap(&outer));
    }

    #[test]
    fn overlap_partial() {
        let a = Aabb::new(Vec2::new(0.0, 0.0), Vec2::new(2.0, 2.0));
        let b = Aabb::new(Vec2::new(1.0, 1.0), Vec2::new(3.0, 3.0));
        assert!(a.overlap(&b));
    }
}
