use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    #[inline]
    pub const fn zero() -> Self {
        Self { x: 0.0, y: 0.0 }
    }

    #[inline]
    pub const fn splat(v: f32) -> Self {
        Self { x: v, y: v }
    }

    #[inline]
    pub fn dot(&self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y
    }

    /// 2D cross product, returns the scalar z-component of the 3D cross.
    /// Sign convention: `Vec2::new(1,0).cross(Vec2::new(0,1)) == 1.0`.
    #[inline]
    pub fn cross(&self, other: Self) -> f32 {
        self.x * other.y - self.y * other.x
    }

    #[inline]
    pub fn length_sq(&self) -> f32 {
        self.x * self.x + self.y * self.y
    }

    #[inline]
    pub fn length(&self) -> f32 {
        self.length_sq().sqrt()
    }

    /// Caller guarantees non-zero length; produces NaN otherwise.
    pub fn normalize(&self) -> Self {
        let len = self.length();
        Self::new(self.x / len, self.y / len)
    }

    pub fn normalize_or_zero(&self) -> Self {
        let len_sq = self.length_sq();
        if len_sq > 0.0 {
            let len = len_sq.sqrt();
            Self::new(self.x / len, self.y / len)
        } else {
            Self::zero()
        }
    }
}

impl Add for Vec2 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl Sub for Vec2 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl Mul<f32> for Vec2 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs)
    }
}

impl Mul<Vec2> for f32 {
    type Output = Vec2;
    #[inline]
    fn mul(self, rhs: Vec2) -> Vec2 {
        rhs * self
    }
}

impl Div<f32> for Vec2 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f32) -> Self {
        Self::new(self.x / rhs, self.y / rhs)
    }
}

impl Neg for Vec2 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y)
    }
}

impl AddAssign for Vec2 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
    }
}

impl SubAssign for Vec2 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
    }
}

impl MulAssign<f32> for Vec2 {
    #[inline]
    fn mul_assign(&mut self, rhs: f32) {
        self.x *= rhs;
        self.y *= rhs;
    }
}

impl DivAssign<f32> for Vec2 {
    #[inline]
    fn div_assign(&mut self, rhs: f32) {
        self.x /= rhs;
        self.y /= rhs;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() < eps
    }

    #[test]
    fn ctor_and_constants() {
        assert_eq!(Vec2::zero(), Vec2::new(0.0, 0.0));
        assert_eq!(Vec2::splat(3.0), Vec2::new(3.0, 3.0));
    }

    #[test]
    fn add_sub_table() {
        let cases = [
            (
                Vec2::new(1.0, 2.0),
                Vec2::new(3.0, 4.0),
                Vec2::new(4.0, 6.0),
                Vec2::new(-2.0, -2.0),
            ),
            (
                Vec2::zero(),
                Vec2::new(1.0, -1.0),
                Vec2::new(1.0, -1.0),
                Vec2::new(-1.0, 1.0),
            ),
            (
                Vec2::splat(2.0),
                Vec2::splat(3.0),
                Vec2::splat(5.0),
                Vec2::splat(-1.0),
            ),
        ];
        for (a, b, sum, diff) in cases {
            assert_eq!(a + b, sum);
            assert_eq!(a - b, diff);
        }
    }

    #[test]
    fn scalar_mul_div_neg() {
        let v = Vec2::new(2.0, -3.0);
        assert_eq!(v * 2.0, Vec2::new(4.0, -6.0));
        assert_eq!(2.0 * v, Vec2::new(4.0, -6.0));
        assert_eq!(v / 2.0, Vec2::new(1.0, -1.5));
        assert_eq!(-v, Vec2::new(-2.0, 3.0));
    }

    #[test]
    fn assign_ops() {
        let mut v = Vec2::new(1.0, 2.0);
        v += Vec2::new(2.0, 3.0);
        assert_eq!(v, Vec2::new(3.0, 5.0));
        v -= Vec2::new(1.0, 1.0);
        assert_eq!(v, Vec2::new(2.0, 4.0));
        v *= 2.0;
        assert_eq!(v, Vec2::new(4.0, 8.0));
        v /= 4.0;
        assert_eq!(v, Vec2::new(1.0, 2.0));
    }

    #[test]
    fn dot_orthogonal_and_parallel() {
        let a = Vec2::new(1.0, 0.0);
        let b = Vec2::new(0.0, 1.0);
        assert_eq!(a.dot(b), 0.0);
        assert_eq!(a.dot(a), 1.0);
        assert_eq!((2.0 * a).dot(3.0 * a), 6.0);
    }

    #[test]
    fn cross_anticommutes() {
        let a = Vec2::new(1.0, 0.0);
        let b = Vec2::new(0.0, 1.0);
        assert_eq!(a.cross(b), 1.0);
        assert_eq!(b.cross(a), -1.0);
        assert_eq!(a.cross(a), 0.0);
    }

    #[test]
    fn length_basic() {
        assert!(approx(Vec2::new(3.0, 4.0).length(), 5.0, 1e-6));
        assert_eq!(Vec2::new(3.0, 4.0).length_sq(), 25.0);
        assert_eq!(Vec2::zero().length(), 0.0);
    }

    #[test]
    fn normalize_unit_length() {
        let n = Vec2::new(3.0, 4.0).normalize();
        assert!(approx(n.length(), 1.0, 1e-6));
        assert!(approx(n.x, 0.6, 1e-6));
        assert!(approx(n.y, 0.8, 1e-6));
    }

    #[test]
    fn normalize_or_zero_safe_at_origin() {
        assert_eq!(Vec2::zero().normalize_or_zero(), Vec2::zero());
        assert_eq!(Vec2::new(5.0, 0.0).normalize_or_zero(), Vec2::new(1.0, 0.0));
    }
}
