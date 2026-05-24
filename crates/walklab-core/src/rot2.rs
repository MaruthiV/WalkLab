use crate::vec2::Vec2;

/// 2D rotation stored as the cos/sin pair of its angle. Storing the trig
/// values directly keeps `rotate` and `compose` branch-free and out of the
/// hot path of trig calls during a physics step.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Rot2 {
    pub cos: f32,
    pub sin: f32,
}

impl Rot2 {
    #[inline]
    pub const fn identity() -> Self {
        Self { cos: 1.0, sin: 0.0 }
    }

    #[inline]
    pub fn from_angle(radians: f32) -> Self {
        let (sin, cos) = radians.sin_cos();
        Self { cos, sin }
    }

    #[inline]
    pub fn angle(&self) -> f32 {
        self.sin.atan2(self.cos)
    }

    #[inline]
    pub fn rotate(&self, v: Vec2) -> Vec2 {
        Vec2::new(
            self.cos * v.x - self.sin * v.y,
            self.sin * v.x + self.cos * v.y,
        )
    }

    #[inline]
    pub fn inverse(&self) -> Self {
        Self {
            cos: self.cos,
            sin: -self.sin,
        }
    }

    /// Composition: `self.compose(other).rotate(v) == self.rotate(other.rotate(v))`.
    /// Equivalent to adding the underlying angles.
    #[inline]
    pub fn compose(&self, other: Rot2) -> Self {
        Self {
            cos: self.cos * other.cos - self.sin * other.sin,
            sin: self.sin * other.cos + self.cos * other.sin,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::{FRAC_PI_2, PI, TAU};

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() < eps
    }

    fn vec_approx(a: Vec2, b: Vec2, eps: f32) -> bool {
        approx(a.x, b.x, eps) && approx(a.y, b.y, eps)
    }

    #[test]
    fn from_angle_zero_equals_identity() {
        let id = Rot2::identity();
        let z = Rot2::from_angle(0.0);
        assert!(approx(id.cos, z.cos, 1e-6));
        assert!(approx(id.sin, z.sin, 1e-6));
    }

    #[test]
    fn rotate_x_by_quarter_turn() {
        let r = Rot2::from_angle(FRAC_PI_2);
        assert!(vec_approx(
            r.rotate(Vec2::new(1.0, 0.0)),
            Vec2::new(0.0, 1.0),
            1e-6
        ));
    }

    #[test]
    fn rotate_then_inverse_round_trips() {
        let r = Rot2::from_angle(0.7);
        let v = Vec2::new(2.0, -3.0);
        assert!(vec_approx(r.inverse().rotate(r.rotate(v)), v, 1e-5));
    }

    #[test]
    fn compose_with_inverse_is_identity() {
        let r = Rot2::from_angle(1.234);
        let id = r.compose(r.inverse());
        assert!(approx(id.cos, 1.0, 1e-6));
        assert!(approx(id.sin, 0.0, 1e-6));
    }

    #[test]
    fn compose_adds_angles() {
        let a = Rot2::from_angle(0.3);
        let b = Rot2::from_angle(0.4);
        let composed = a.compose(b);
        let expected = Rot2::from_angle(0.7);
        assert!(approx(composed.cos, expected.cos, 1e-6));
        assert!(approx(composed.sin, expected.sin, 1e-6));
    }

    #[test]
    fn angle_recovers_input() {
        for &a in &[-PI + 0.1, -1.0, 0.0, 0.5, FRAC_PI_2, 2.0, PI - 0.1] {
            assert!(approx(Rot2::from_angle(a).angle(), a, 1e-5));
        }
        // Full turn wraps to 0 via atan2 — expected and load-bearing for the
        // integrator, where ang_vel * dt is always small.
        assert!(approx(Rot2::from_angle(TAU).angle(), 0.0, 1e-5));
    }
}
