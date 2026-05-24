use std::collections::HashMap;

use crate::contact::FeaturePair;
use crate::world::BodyId;

/// Identity of a contact across frames. The body pair is canonicalized so a
/// lookup is order-independent — a key from `box_box(a, b)` matches one from
/// `box_box(b, a)`. The feature pair from the manifold provides the
/// per-vertex/edge discrimination that keeps the two points of a 2-point
/// manifold distinguishable.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ContactKey {
    pub body_a: BodyId,
    pub body_b: BodyId,
    pub feature_pair: FeaturePair,
}

impl ContactKey {
    pub fn new(body_a: BodyId, body_b: BodyId, feature_pair: FeaturePair) -> Self {
        let (lo, hi) = if body_a <= body_b {
            (body_a, body_b)
        } else {
            (body_b, body_a)
        };
        Self {
            body_a: lo,
            body_b: hi,
            feature_pair,
        }
    }
}

/// Accumulated normal + tangent impulses for one contact point, persisted
/// across frames for warm-starting the PGS pass. Both are needed: M3 added
/// the tangent impulse for friction.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct CachedImpulse {
    pub lambda_n: f32,
    pub lambda_t: f32,
}

impl CachedImpulse {
    pub const ZERO: Self = Self {
        lambda_n: 0.0,
        lambda_t: 0.0,
    };
}

/// Per-contact accumulated impulses, keyed for warm-starting next frame's
/// PGS pass. Warm-starting typically buys 2–4× iteration reduction on
/// resting stacks, which is the whole point of M2.
#[derive(Default, Debug)]
pub struct ContactCache {
    entries: HashMap<ContactKey, CachedImpulse>,
}

impl ContactCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Impulses from the previous frame, or zero if this contact is new.
    pub fn lookup(&self, key: &ContactKey) -> CachedImpulse {
        self.entries
            .get(key)
            .copied()
            .unwrap_or(CachedImpulse::ZERO)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Replace the cache wholesale with this frame's `(key → impulse)` map.
    /// Keys missing from `new_entries` (contacts that disappeared) are dropped
    /// — that's the invalidation rule from the M2 spec.
    pub fn replace(&mut self, new_entries: HashMap<ContactKey, CachedImpulse>) {
        self.entries = new_entries;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fp(n: u32) -> FeaturePair {
        FeaturePair(n)
    }

    fn imp(n: f32, t: f32) -> CachedImpulse {
        CachedImpulse {
            lambda_n: n,
            lambda_t: t,
        }
    }

    #[test]
    fn empty_cache_returns_zero() {
        let c = ContactCache::new();
        assert_eq!(c.lookup(&ContactKey::new(0, 1, fp(7))), CachedImpulse::ZERO);
        assert_eq!(c.len(), 0);
        assert!(c.is_empty());
    }

    #[test]
    fn replace_makes_entries_lookupable() {
        let mut c = ContactCache::new();
        let mut next = HashMap::new();
        next.insert(ContactKey::new(0, 1, fp(7)), imp(1.25, 0.5));
        next.insert(ContactKey::new(2, 3, fp(11)), imp(0.5, -0.25));
        c.replace(next);
        assert_eq!(c.lookup(&ContactKey::new(0, 1, fp(7))), imp(1.25, 0.5));
        assert_eq!(c.lookup(&ContactKey::new(2, 3, fp(11))), imp(0.5, -0.25));
        assert_eq!(c.len(), 2);
    }

    #[test]
    fn replace_drops_missing_entries() {
        let mut c = ContactCache::new();
        let mut first = HashMap::new();
        first.insert(ContactKey::new(0, 1, fp(7)), imp(2.0, 0.1));
        first.insert(ContactKey::new(2, 3, fp(7)), imp(3.0, 0.2));
        c.replace(first);
        // Next frame, only one of the contacts persists.
        let mut next = HashMap::new();
        next.insert(ContactKey::new(0, 1, fp(7)), imp(2.5, 0.15));
        c.replace(next);
        assert_eq!(c.lookup(&ContactKey::new(0, 1, fp(7))), imp(2.5, 0.15));
        assert_eq!(c.lookup(&ContactKey::new(2, 3, fp(7))), CachedImpulse::ZERO);
        assert_eq!(c.len(), 1);
    }

    #[test]
    fn body_pair_ordering_is_canonical() {
        let k_ab = ContactKey::new(5, 9, fp(0));
        let k_ba = ContactKey::new(9, 5, fp(0));
        assert_eq!(k_ab, k_ba);

        let mut c = ContactCache::new();
        let mut entries = HashMap::new();
        entries.insert(k_ab, imp(0.75, 0.0));
        c.replace(entries);
        // Lookup via the reversed call order still hits the same entry.
        assert_eq!(c.lookup(&k_ba), imp(0.75, 0.0));
    }

    #[test]
    fn distinct_feature_pairs_are_separate_entries() {
        let mut c = ContactCache::new();
        let mut entries = HashMap::new();
        entries.insert(ContactKey::new(0, 1, fp(7)), imp(1.0, 0.0));
        entries.insert(ContactKey::new(0, 1, fp(8)), imp(2.0, 0.0));
        c.replace(entries);
        assert_eq!(c.lookup(&ContactKey::new(0, 1, fp(7))), imp(1.0, 0.0));
        assert_eq!(c.lookup(&ContactKey::new(0, 1, fp(8))), imp(2.0, 0.0));
    }
}
