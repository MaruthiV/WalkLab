use walklab_core::Vec2;

use crate::body::Body;
use crate::contact::{ContactManifold, ContactPoint, FeaturePair};
use crate::shape::Shape;

/// Catto GDC 2010 "Box-Box Contact Manifold" — SAT over 4 face normals, then
/// Sutherland-Hodgman clip of the incident edge against the reference edge's
/// two side planes. Returns up to 2 contact points; `normal` points from A to B.
pub fn box_box(a: &Body, b: &Body) -> Option<ContactManifold> {
    let (Shape::Box { half_extents: ha }, Shape::Box { half_extents: hb }) = (a.shape, b.shape)
    else {
        return None;
    };

    let a_axes = [
        a.rot.rotate(Vec2::new(1.0, 0.0)),
        a.rot.rotate(Vec2::new(0.0, 1.0)),
    ];
    let b_axes = [
        b.rot.rotate(Vec2::new(1.0, 0.0)),
        b.rot.rotate(Vec2::new(0.0, 1.0)),
    ];
    let d = b.pos - a.pos;

    let proj_radius = |axis: Vec2, axes: &[Vec2; 2], h: Vec2| -> f32 {
        h.x * axes[0].dot(axis).abs() + h.y * axes[1].dot(axis).abs()
    };

    // best_sep is the *least negative* (closest to zero) signed separation.
    // sep > 0  → separating axis → no contact.
    let mut best_sep = f32::NEG_INFINITY;
    let mut best_axis = Vec2::new(1.0, 0.0);
    let mut best_owner_is_a = true;

    for axis_raw in a_axes {
        let axis = if d.dot(axis_raw) < 0.0 {
            -axis_raw
        } else {
            axis_raw
        };
        let sep =
            d.dot(axis).abs() - proj_radius(axis, &a_axes, ha) - proj_radius(axis, &b_axes, hb);
        if sep > 0.0 {
            return None;
        }
        if sep > best_sep {
            best_sep = sep;
            best_axis = axis;
            best_owner_is_a = true;
        }
    }
    for axis_raw in b_axes {
        let axis = if d.dot(axis_raw) < 0.0 {
            -axis_raw
        } else {
            axis_raw
        };
        let sep =
            d.dot(axis).abs() - proj_radius(axis, &a_axes, ha) - proj_radius(axis, &b_axes, hb);
        if sep > 0.0 {
            return None;
        }
        if sep > best_sep {
            best_sep = sep;
            best_axis = axis;
            best_owner_is_a = false;
        }
    }

    // Manifold normal points A→B. The reference face's outward normal points
    // away from the reference body's interior; that's +best_axis when A is
    // reference and -best_axis when B is reference.
    let contact_normal = best_axis;
    let (ref_body, inc_body, ref_h, inc_axes, inc_h, flipped) = if best_owner_is_a {
        (a, b, ha, b_axes, hb, false)
    } else {
        (b, a, hb, a_axes, ha, true)
    };
    let ref_outward = if best_owner_is_a {
        contact_normal
    } else {
        -contact_normal
    };

    let ref_normal_local = ref_body.rot.inverse().rotate(ref_outward);
    let ref_edge = edge_index_from_local_normal(ref_normal_local);
    let ref_endpoints_world = edge_endpoints_world(ref_body, ref_h, ref_edge);

    // Incident edge: the one on inc_body whose outward normal is most
    // anti-parallel to the reference outward normal.
    let inc_face_normals_world = [
        -inc_axes[1], // edge 0 (bottom) outward = -y_local
        inc_axes[0],  // edge 1 (right)  outward = +x_local
        inc_axes[1],  // edge 2 (top)    outward = +y_local
        -inc_axes[0], // edge 3 (left)   outward = -x_local
    ];
    let mut inc_edge = 0u8;
    let mut min_dot = f32::INFINITY;
    for (i, n) in inc_face_normals_world.iter().enumerate() {
        let dp = n.dot(ref_outward);
        if dp < min_dot {
            min_dot = dp;
            inc_edge = i as u8;
        }
    }
    let inc_endpoints_world = edge_endpoints_world(inc_body, inc_h, inc_edge);

    // Clip incident segment against the two side planes of the reference edge.
    let tangent = (ref_endpoints_world[1] - ref_endpoints_world[0]).normalize();
    let s_min = tangent.dot(ref_endpoints_world[0]);
    let s_max = tangent.dot(ref_endpoints_world[1]);

    let (clipped, n1) = clip_segment(inc_endpoints_world, tangent, s_min);
    if n1 == 0 {
        return None;
    }
    let (clipped, n2) = clip_segment_partial(clipped, n1, -tangent, -s_max);
    if n2 == 0 {
        return None;
    }

    // Keep clipped points behind (or on) the reference face plane.
    let ref_offset = ref_outward.dot(ref_endpoints_world[0]);
    let mut points = [ContactPoint::EMPTY; 2];
    let mut count = 0u8;
    for (i, pt) in clipped.iter().take(n2 as usize).copied().enumerate() {
        let signed_dist = ref_outward.dot(pt) - ref_offset;
        if signed_dist <= 0.0 {
            let local_a = a.rot.inverse().rotate(pt - a.pos);
            let local_b = b.rot.inverse().rotate(pt - b.pos);
            points[count as usize] = ContactPoint {
                local_a,
                local_b,
                depth: -signed_dist,
                lambda_n: 0.0,
                lambda_t: 0.0,
                feature_pair: FeaturePair::pack(ref_edge, inc_edge, i as u8, flipped),
            };
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }
    Some(ContactManifold {
        normal: contact_normal,
        points,
        count,
    })
}

/// Edge index given the local-frame outward normal. The normal is expected to
/// be near a coordinate axis since it came from the SAT face winner; we resolve
/// by the larger absolute component.
fn edge_index_from_local_normal(n_local: Vec2) -> u8 {
    if n_local.x.abs() > n_local.y.abs() {
        if n_local.x > 0.0 {
            1
        } else {
            3
        }
    } else if n_local.y > 0.0 {
        2
    } else {
        0
    }
}

fn edge_endpoints_local(h: Vec2, edge: u8) -> [Vec2; 2] {
    let (hx, hy) = (h.x, h.y);
    match edge {
        0 => [Vec2::new(-hx, -hy), Vec2::new(hx, -hy)], // bottom, CCW
        1 => [Vec2::new(hx, -hy), Vec2::new(hx, hy)],   // right
        2 => [Vec2::new(hx, hy), Vec2::new(-hx, hy)],   // top
        3 => [Vec2::new(-hx, hy), Vec2::new(-hx, -hy)], // left
        _ => unreachable!("box edge index must be 0..4"),
    }
}

fn edge_endpoints_world(body: &Body, h: Vec2, edge: u8) -> [Vec2; 2] {
    let local = edge_endpoints_local(h, edge);
    [
        body.pos + body.rot.rotate(local[0]),
        body.pos + body.rot.rotate(local[1]),
    ]
}

/// Clip a 2-point segment against the half-plane `dot(p, n) >= offset`.
/// Returns the kept/new points and how many are valid (0, 1, or 2).
fn clip_segment(seg: [Vec2; 2], n: Vec2, offset: f32) -> ([Vec2; 2], u8) {
    clip_segment_partial(seg, 2, n, offset)
}

fn clip_segment_partial(seg: [Vec2; 2], in_count: u8, n: Vec2, offset: f32) -> ([Vec2; 2], u8) {
    let mut out = [Vec2::zero(); 2];
    let mut count = 0u8;
    if in_count == 0 {
        return (out, 0);
    }
    let d0 = n.dot(seg[0]) - offset;
    if d0 >= 0.0 {
        out[count as usize] = seg[0];
        count += 1;
    }
    if in_count == 1 {
        return (out, count);
    }
    let d1 = n.dot(seg[1]) - offset;
    if d1 >= 0.0 {
        out[count as usize] = seg[1];
        count += 1;
    }
    if d0 * d1 < 0.0 && count < 2 {
        let t = d0 / (d0 - d1);
        out[count as usize] = seg[0] + (seg[1] - seg[0]) * t;
        count += 1;
    }
    (out, count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_4;
    use walklab_core::Rot2;

    fn body_at(x: f32, y: f32, hx: f32, hy: f32) -> Body {
        Body::new_dynamic(
            1.0,
            1.0,
            Vec2::new(x, y),
            Shape::Box {
                half_extents: Vec2::new(hx, hy),
            },
        )
    }

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() < eps
    }

    #[test]
    fn separated_in_x_returns_none() {
        let a = body_at(0.0, 0.0, 0.5, 0.5);
        let b = body_at(2.0, 0.0, 0.5, 0.5);
        assert!(box_box(&a, &b).is_none());
    }

    #[test]
    fn separated_in_y_returns_none() {
        let a = body_at(0.0, 0.0, 0.5, 0.5);
        let b = body_at(0.0, 3.0, 0.5, 0.5);
        assert!(box_box(&a, &b).is_none());
    }

    #[test]
    fn axis_aligned_overlap_two_points_normal_and_depth() {
        // A at origin, B offset 0.7 to the right. Both 1x1. Overlap depth 0.3
        // along +x; normal should point from A to B (+x).
        let a = body_at(0.0, 0.0, 0.5, 0.5);
        let b = body_at(0.7, 0.0, 0.5, 0.5);
        let m = box_box(&a, &b).expect("must contact");
        assert!(approx(m.normal.x, 1.0, 1e-5));
        assert!(approx(m.normal.y, 0.0, 1e-5));
        assert_eq!(m.count, 2);
        for cp in m.points() {
            assert!(approx(cp.depth, 0.3, 1e-5), "depth = {}", cp.depth);
        }
    }

    #[test]
    fn axis_aligned_stack_normal_points_up() {
        // A at y=0, B at y=0.8. Overlap depth 0.2 along +y; normal A→B = +y.
        let a = body_at(0.0, 0.0, 0.5, 0.5);
        let b = body_at(0.0, 0.8, 0.5, 0.5);
        let m = box_box(&a, &b).expect("must contact");
        assert!(approx(m.normal.x, 0.0, 1e-5));
        assert!(approx(m.normal.y, 1.0, 1e-5));
        assert_eq!(m.count, 2);
        for cp in m.points() {
            assert!(approx(cp.depth, 0.2, 1e-5));
        }
    }

    #[test]
    fn touching_edge_to_edge_zero_depth_two_points() {
        let a = body_at(0.0, 0.0, 0.5, 0.5);
        let b = body_at(1.0, 0.0, 0.5, 0.5);
        let m = box_box(&a, &b).expect("touching counts as contact");
        assert_eq!(m.count, 2);
        for cp in m.points() {
            assert!(cp.depth.abs() < 1e-5);
        }
    }

    #[test]
    fn diamond_into_face_one_contact_point() {
        // B rotated 45° and pushed into A's right face — corner pokes in.
        let a = body_at(0.0, 0.0, 0.5, 0.5);
        let mut b = body_at(0.5 + 0.5 * std::f32::consts::SQRT_2 - 0.1, 0.0, 0.5, 0.5);
        b.rot = Rot2::from_angle(FRAC_PI_4);
        let m = box_box(&a, &b).expect("diamond poking face must contact");
        // Single-vertex penetration: 1 contact after clipping.
        assert_eq!(m.count, 1, "got {} pts", m.count);
        assert!(approx(m.normal.x, 1.0, 1e-4));
        assert!(approx(m.points()[0].depth, 0.1, 1e-4));
    }

    #[test]
    fn local_points_round_trip_to_same_world_point() {
        let a = body_at(0.0, 0.0, 0.5, 0.5);
        let mut b = body_at(0.6, 0.1, 0.5, 0.5);
        b.rot = Rot2::from_angle(0.3);
        let m = box_box(&a, &b).expect("must contact");
        for cp in m.points() {
            let wa = a.pos + a.rot.rotate(cp.local_a);
            let wb = b.pos + b.rot.rotate(cp.local_b);
            assert!(
                (wa - wb).length() < 1e-4,
                "frames disagree: {:?} vs {:?}",
                wa,
                wb
            );
        }
    }

    #[test]
    fn warm_start_impulses_initialize_to_zero() {
        let a = body_at(0.0, 0.0, 0.5, 0.5);
        let b = body_at(0.7, 0.0, 0.5, 0.5);
        let m = box_box(&a, &b).unwrap();
        for cp in m.points() {
            assert_eq!(cp.lambda_n, 0.0);
            assert_eq!(cp.lambda_t, 0.0);
        }
    }

    #[test]
    fn separated_rotated_pair_returns_none() {
        // Both rotated 45°, far apart on a diagonal — SAT must reject.
        let mut a = body_at(0.0, 0.0, 0.5, 0.5);
        let mut b = body_at(3.0, 3.0, 0.5, 0.5);
        a.rot = Rot2::from_angle(FRAC_PI_4);
        b.rot = Rot2::from_angle(FRAC_PI_4);
        assert!(box_box(&a, &b).is_none());
    }

    #[test]
    fn order_invariance_negates_normal() {
        let a = body_at(0.0, 0.0, 0.5, 0.5);
        let b = body_at(0.0, 0.8, 0.5, 0.5);
        let m_ab = box_box(&a, &b).unwrap();
        let m_ba = box_box(&b, &a).unwrap();
        // A→B and B→A normals should be antiparallel.
        assert!(approx(m_ab.normal.x, -m_ba.normal.x, 1e-5));
        assert!(approx(m_ab.normal.y, -m_ba.normal.y, 1e-5));
        assert_eq!(m_ab.count, m_ba.count);
    }
}
