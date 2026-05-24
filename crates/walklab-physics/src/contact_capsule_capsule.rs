use walklab_core::Vec2;

use crate::body::Body;
use crate::contact::{ContactManifold, ContactPoint, FeaturePair};
use crate::shape::Shape;

/// Two capsules contact iff their axis segments come within `r_a + r_b`.
/// Single-point manifold from segment-segment closest pair (Ericson). The
/// parallel case still emits one point — fine for ragdoll-on-ground where
/// the box face dominates; revisit if humanoid limbs visibly slip.
pub fn capsule_capsule(a: &Body, b: &Body) -> Option<ContactManifold> {
    let Shape::Capsule { radius: ra, .. } = a.shape else {
        return None;
    };
    let Shape::Capsule { radius: rb, .. } = b.shape else {
        return None;
    };
    let (a1, a2) = a.capsule_endpoints()?;
    let (b1, b2) = b.capsule_endpoints()?;

    let (cp_a, cp_b, dist) = closest_segment_segment(a1, a2, b1, b2);
    let sum_r = ra + rb;
    if dist >= sum_r {
        return None;
    }

    let n = if dist > 1e-6 {
        (cp_b - cp_a) / dist
    } else {
        // Degenerate overlap — pick perpendicular to A's axis.
        let axis = (a2 - a1).normalize_or_zero();
        if axis.length_sq() > 0.0 {
            Vec2::new(-axis.y, axis.x)
        } else {
            Vec2::new(1.0, 0.0)
        }
    };

    let depth = sum_r - dist;
    let surface_a = cp_a + n * ra;
    let surface_b = cp_b - n * rb;
    let contact_world = (surface_a + surface_b) * 0.5;

    let local_a = a.rot.inverse().rotate(contact_world - a.pos);
    let local_b = b.rot.inverse().rotate(contact_world - b.pos);

    let mut points = [ContactPoint::EMPTY; 2];
    points[0] = ContactPoint {
        local_a,
        local_b,
        depth,
        lambda_n: 0.0,
        lambda_t: 0.0,
        feature_pair: FeaturePair::pack(0, 0, 0, false),
    };
    Some(ContactManifold {
        normal: n,
        points,
        count: 1,
    })
}

/// Closest pair on two segments. Returns (point_on_segment_1, point_on_segment_2, distance).
/// Christer Ericson "Real-Time Collision Detection" §5.1.9, 2D version.
fn closest_segment_segment(p1: Vec2, p2: Vec2, q1: Vec2, q2: Vec2) -> (Vec2, Vec2, f32) {
    let d1 = p2 - p1;
    let d2 = q2 - q1;
    let r = p1 - q1;
    let a = d1.length_sq();
    let e = d2.length_sq();
    let f = d2.dot(r);
    let eps = 1e-12;

    let (s, t) = if a <= eps && e <= eps {
        (0.0, 0.0)
    } else if a <= eps {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= eps {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom != 0.0 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };

    let cp1 = p1 + d1 * s;
    let cp2 = q1 + d2 * t;
    (cp1, cp2, (cp1 - cp2).length())
}

#[cfg(test)]
mod tests {
    use super::*;
    use walklab_core::Rot2;

    fn cap(pos: Vec2, half_length: f32, radius: f32, angle: f32) -> Body {
        let mut b = Body::new_dynamic(
            1.0,
            1.0,
            pos,
            Shape::Capsule {
                half_length,
                radius,
            },
        );
        b.rot = Rot2::from_angle(angle);
        b
    }

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() < eps
    }

    #[test]
    fn separated_capsules_return_none() {
        let a = cap(Vec2::new(0.0, 0.0), 0.2, 0.05, 0.0);
        let b = cap(Vec2::new(2.0, 0.0), 0.2, 0.05, 0.0);
        assert!(capsule_capsule(&a, &b).is_none());
    }

    #[test]
    fn perpendicular_cross_contact_at_center() {
        // A vertical, B horizontal — they cross at origin.
        let a = cap(Vec2::zero(), 0.3, 0.05, 0.0);
        let b = cap(Vec2::zero(), 0.3, 0.05, std::f32::consts::FRAC_PI_2);
        let m = capsule_capsule(&a, &b).expect("must contact");
        assert_eq!(m.count, 1);
        assert!(
            m.points()[0].depth > 0.09,
            "depth = {}",
            m.points()[0].depth
        );
    }

    #[test]
    fn parallel_capsules_side_by_side_one_contact() {
        // Two vertical capsules offset by 0.08 in x. Axes parallel; sum_r =
        // 0.10 > 0.08 ⇒ contact.
        let a = cap(Vec2::zero(), 0.2, 0.05, 0.0);
        let b = cap(Vec2::new(0.08, 0.0), 0.2, 0.05, 0.0);
        let m = capsule_capsule(&a, &b).expect("must contact");
        assert_eq!(m.count, 1);
        // Normal from A to B should be +x.
        assert!(approx(m.normal.x, 1.0, 1e-3), "n = {:?}", m.normal);
        assert!(approx(m.normal.y, 0.0, 1e-3));
    }

    #[test]
    fn end_to_end_contact_single_point() {
        // Two vertical capsules stacked. Top endpoint of A meets bottom of B.
        let a = cap(Vec2::new(0.0, 0.0), 0.2, 0.05, 0.0);
        let b = cap(Vec2::new(0.0, 0.42), 0.2, 0.05, 0.0);
        let m = capsule_capsule(&a, &b).expect("must contact");
        assert_eq!(m.count, 1);
        assert!(approx(m.normal.y, 1.0, 1e-3));
        assert!(m.points()[0].depth > 0.0);
    }

    #[test]
    fn coincident_capsules_yield_finite_normal() {
        let a = cap(Vec2::zero(), 0.2, 0.05, 0.0);
        let b = cap(Vec2::zero(), 0.2, 0.05, 0.0);
        let m = capsule_capsule(&a, &b).expect("must contact");
        assert!(m.normal.x.is_finite() && m.normal.y.is_finite());
        assert!(m.normal.length_sq() > 0.5);
    }

    #[test]
    fn local_points_round_trip_to_same_world() {
        let a = cap(Vec2::zero(), 0.2, 0.05, 0.0);
        let b = cap(Vec2::new(0.07, 0.05), 0.2, 0.05, 0.3);
        let m = capsule_capsule(&a, &b).expect("must contact");
        for cp in m.points() {
            let wa = a.pos + a.rot.rotate(cp.local_a);
            let wb = b.pos + b.rot.rotate(cp.local_b);
            assert!((wa - wb).length() < 1e-4);
        }
    }
}
