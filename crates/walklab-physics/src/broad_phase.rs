use crate::body::Body;
use crate::world::BodyId;

/// O(N²) AABB sweep. The hero scene tops out at ~12 bodies in M2 and grows
/// into a humanoid + ground = 8 bodies in M4–M5, so a dynamic BVH would burn
/// complexity for no measurable win. Replace before any scene goes above ~100.
pub fn brute_force(bodies: &[Body]) -> Vec<(BodyId, BodyId)> {
    let mut pairs = Vec::new();
    let aabbs: Vec<_> = bodies.iter().map(|b| b.aabb()).collect();
    for i in 0..bodies.len() {
        for j in (i + 1)..bodies.len() {
            if aabbs[i].overlap(&aabbs[j]) {
                pairs.push((i as BodyId, j as BodyId));
            }
        }
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Shape;
    use walklab_core::Vec2;

    fn unit_box_at(x: f32, y: f32) -> Body {
        Body::new_dynamic(
            1.0,
            1.0,
            Vec2::new(x, y),
            Shape::Box {
                half_extents: Vec2::splat(0.5),
            },
        )
    }

    #[test]
    fn empty_world_yields_no_pairs() {
        assert!(brute_force(&[]).is_empty());
    }

    #[test]
    fn single_body_yields_no_pairs() {
        let bodies = [unit_box_at(0.0, 0.0)];
        assert!(brute_force(&bodies).is_empty());
    }

    #[test]
    fn overlapping_pair_is_returned() {
        let bodies = [unit_box_at(0.0, 0.0), unit_box_at(0.5, 0.0)];
        assert_eq!(brute_force(&bodies), vec![(0, 1)]);
    }

    #[test]
    fn non_overlapping_pair_is_rejected() {
        let bodies = [unit_box_at(0.0, 0.0), unit_box_at(5.0, 0.0)];
        assert!(brute_force(&bodies).is_empty());
    }

    #[test]
    fn three_bodies_one_isolated() {
        // 0 and 1 overlap, 2 is far away.
        let bodies = [
            unit_box_at(0.0, 0.0),
            unit_box_at(0.3, 0.0),
            unit_box_at(10.0, 10.0),
        ];
        assert_eq!(brute_force(&bodies), vec![(0, 1)]);
    }

    #[test]
    fn pairs_are_ordered_low_to_high() {
        // Three mutually overlapping bodies produce (0,1), (0,2), (1,2).
        let bodies = [
            unit_box_at(0.0, 0.0),
            unit_box_at(0.2, 0.0),
            unit_box_at(0.4, 0.0),
        ];
        assert_eq!(brute_force(&bodies), vec![(0, 1), (0, 2), (1, 2)]);
    }

    #[test]
    fn touching_aabbs_count_as_overlap() {
        // Aabb::overlap treats edge-touching as overlap; broad phase inherits.
        let bodies = [unit_box_at(0.0, 0.0), unit_box_at(1.0, 0.0)];
        assert_eq!(brute_force(&bodies), vec![(0, 1)]);
    }
}
