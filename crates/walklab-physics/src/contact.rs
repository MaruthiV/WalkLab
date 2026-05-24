use walklab_core::Vec2;

/// Stable identifier for a contact point across frames, used as the
/// `ContactCache` key for warm-starting the PGS solver. Encoded as a packed
/// u32 so we can derive `Hash`/`Eq` cheaply.
///
/// Layout (LSB → MSB): ref_edge (8b) | inc_edge (8b) | clip_idx (8b) | flipped (1b)
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct FeaturePair(pub u32);

impl FeaturePair {
    #[inline]
    pub const fn pack(ref_edge: u8, inc_edge: u8, clip_idx: u8, flipped: bool) -> Self {
        Self(
            (ref_edge as u32)
                | ((inc_edge as u32) << 8)
                | ((clip_idx as u32) << 16)
                | ((flipped as u32) << 24),
        )
    }
}

#[derive(Copy, Clone, Debug)]
pub struct ContactPoint {
    /// Contact world position expressed in body A's local frame.
    pub local_a: Vec2,
    /// Contact world position expressed in body B's local frame.
    pub local_b: Vec2,
    /// Penetration depth, always ≥ 0.
    pub depth: f32,
    /// Accumulated normal impulse (warm-start across frames).
    pub lambda_n: f32,
    /// Accumulated tangent (friction) impulse.
    pub lambda_t: f32,
    pub feature_pair: FeaturePair,
}

impl ContactPoint {
    pub const EMPTY: Self = Self {
        local_a: Vec2::zero(),
        local_b: Vec2::zero(),
        depth: 0.0,
        lambda_n: 0.0,
        lambda_t: 0.0,
        feature_pair: FeaturePair(0),
    };
}

/// Up to two contact points produced by box-box narrow-phase clipping.
/// `normal` is world-space, pointing from body A toward body B.
#[derive(Clone, Debug)]
pub struct ContactManifold {
    pub normal: Vec2,
    pub points: [ContactPoint; 2],
    pub count: u8,
}

impl ContactManifold {
    #[inline]
    pub fn points(&self) -> &[ContactPoint] {
        &self.points[..self.count as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feature_pair_packs_components() {
        let fp = FeaturePair::pack(2, 3, 1, true);
        assert_eq!(fp.0 & 0xFF, 2);
        assert_eq!((fp.0 >> 8) & 0xFF, 3);
        assert_eq!((fp.0 >> 16) & 0xFF, 1);
        assert_eq!((fp.0 >> 24) & 0xFF, 1);
    }

    #[test]
    fn feature_pair_is_distinct_across_components() {
        let a = FeaturePair::pack(0, 0, 0, false);
        let b = FeaturePair::pack(1, 0, 0, false);
        let c = FeaturePair::pack(0, 1, 0, false);
        let d = FeaturePair::pack(0, 0, 1, false);
        let e = FeaturePair::pack(0, 0, 0, true);
        assert_ne!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, d);
        assert_ne!(a, e);
    }

    #[test]
    fn manifold_points_slice_matches_count() {
        let mut m = ContactManifold {
            normal: Vec2::new(0.0, 1.0),
            points: [ContactPoint::EMPTY; 2],
            count: 0,
        };
        assert_eq!(m.points().len(), 0);
        m.count = 1;
        assert_eq!(m.points().len(), 1);
        m.count = 2;
        assert_eq!(m.points().len(), 2);
    }
}
