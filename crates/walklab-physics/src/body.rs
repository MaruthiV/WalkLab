use walklab_core::{Rot2, Vec2};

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
}

impl Body {
    pub fn new_dynamic(mass: f32, inertia: f32, pos: Vec2) -> Self {
        assert!(mass > 0.0, "dynamic body needs positive mass");
        assert!(inertia > 0.0, "dynamic body needs positive inertia");
        Self {
            pos,
            rot: Rot2::identity(),
            vel: Vec2::zero(),
            ang_vel: 0.0,
            inv_mass: 1.0 / mass,
            inv_inertia: 1.0 / inertia,
        }
    }

    pub fn new_static(pos: Vec2) -> Self {
        Self {
            pos,
            rot: Rot2::identity(),
            vel: Vec2::zero(),
            ang_vel: 0.0,
            inv_mass: 0.0,
            inv_inertia: 0.0,
        }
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_inverts_mass_and_inertia() {
        let b = Body::new_dynamic(2.0, 4.0, Vec2::zero());
        assert_eq!(b.inv_mass, 0.5);
        assert_eq!(b.inv_inertia, 0.25);
        assert!(!b.is_static());
    }

    #[test]
    fn static_has_zero_inverses() {
        let b = Body::new_static(Vec2::new(1.0, 2.0));
        assert_eq!(b.inv_mass, 0.0);
        assert_eq!(b.inv_inertia, 0.0);
        assert!(b.is_static());
        assert_eq!(b.pos, Vec2::new(1.0, 2.0));
    }

    #[test]
    fn impulse_scales_by_inv_mass() {
        let mut b = Body::new_dynamic(2.0, 1.0, Vec2::zero());
        b.apply_impulse(Vec2::new(4.0, 0.0));
        assert_eq!(b.vel, Vec2::new(2.0, 0.0));
        b.apply_angular_impulse(3.0);
        assert_eq!(b.ang_vel, 3.0);
    }

    #[test]
    fn impulse_on_static_is_noop() {
        let mut b = Body::new_static(Vec2::zero());
        b.apply_impulse(Vec2::new(100.0, 200.0));
        b.apply_angular_impulse(50.0);
        assert_eq!(b.vel, Vec2::zero());
        assert_eq!(b.ang_vel, 0.0);
    }

    #[test]
    #[should_panic(expected = "positive mass")]
    fn zero_mass_is_disallowed_for_dynamic() {
        let _ = Body::new_dynamic(0.0, 1.0, Vec2::zero());
    }
}
