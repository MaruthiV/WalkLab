use walklab_core::Vec2;

use crate::body::Body;
use crate::contact::{ContactManifold, ContactPoint, FeaturePair};
use crate::shape::Shape;

const PARALLEL_DOT: f32 = 0.95;

/// 2D capsule vs OBB. Per-endpoint closest-point on the box — sufficient for
/// limb-on-ground; the deep-penetration segment-crosses-box case is not handled.
pub fn capsule_box(capsule: &Body, box_body: &Body) -> Option<ContactManifold> {
    let Shape::Capsule {
        half_length: _,
        radius,
    } = capsule.shape
    else {
        return None;
    };
    let Shape::Box { half_extents: hb } = box_body.shape else {
        return None;
    };

    let (p1, p2) = capsule.capsule_endpoints()?;
    let c1 = endpoint_contact(p1, box_body, hb, radius, 0);
    let c2 = endpoint_contact(p2, box_body, hb, radius, 1);

    match (c1, c2) {
        (None, None) => None,
        (Some(c), None) => Some(one_point_manifold(capsule, box_body, &c)),
        (None, Some(c)) => Some(one_point_manifold(capsule, box_body, &c)),
        (Some(c1), Some(c2)) => {
            if c1.box_outward.dot(c2.box_outward) > PARALLEL_DOT {
                Some(two_point_manifold(capsule, box_body, &c1, &c2))
            } else if c1.depth >= c2.depth {
                Some(one_point_manifold(capsule, box_body, &c1))
            } else {
                Some(one_point_manifold(capsule, box_body, &c2))
            }
        }
    }
}

#[derive(Clone, Copy)]
struct EndpointContact {
    surface_world: Vec2,
    box_outward: Vec2,
    depth: f32,
    box_edge: u8,
    endpoint_idx: u8,
}

fn endpoint_contact(
    p: Vec2,
    box_body: &Body,
    hb: Vec2,
    radius: f32,
    endpoint_idx: u8,
) -> Option<EndpointContact> {
    let (surface_world, box_outward, box_edge) = closest_box_features(p, box_body, hb);
    let v = p - surface_world;
    let dist = v.length();
    let outside = v.dot(box_outward) >= 0.0;
    let depth = if outside {
        radius - dist
    } else {
        radius + dist
    };
    if depth <= 0.0 {
        return None;
    }
    Some(EndpointContact {
        surface_world,
        box_outward,
        depth,
        box_edge,
        endpoint_idx,
    })
}

fn closest_box_features(p: Vec2, box_body: &Body, hb: Vec2) -> (Vec2, Vec2, u8) {
    let local = box_body.rot.inverse().rotate(p - box_body.pos);
    let inside_x = local.x.abs() <= hb.x;
    let inside_y = local.y.abs() <= hb.y;
    let (closest_local, normal_local, edge) = if inside_x && inside_y {
        let dx = hb.x - local.x.abs();
        let dy = hb.y - local.y.abs();
        if dx < dy {
            let sx = local.x.signum();
            (
                Vec2::new(hb.x * sx, local.y),
                Vec2::new(sx, 0.0),
                if sx > 0.0 { 1 } else { 3 },
            )
        } else {
            let sy = local.y.signum();
            (
                Vec2::new(local.x, hb.y * sy),
                Vec2::new(0.0, sy),
                if sy > 0.0 { 2 } else { 0 },
            )
        }
    } else {
        let cl = Vec2::new(local.x.clamp(-hb.x, hb.x), local.y.clamp(-hb.y, hb.y));
        let diff = local - cl;
        let n = diff.normalize_or_zero();
        let edge = if !inside_x && !inside_y {
            if diff.x.abs() > diff.y.abs() {
                if diff.x > 0.0 {
                    1
                } else {
                    3
                }
            } else if diff.y > 0.0 {
                2
            } else {
                0
            }
        } else if !inside_x {
            if local.x > 0.0 {
                1
            } else {
                3
            }
        } else if local.y > 0.0 {
            2
        } else {
            0
        };
        (cl, n, edge)
    };
    let closest_world = box_body.pos + box_body.rot.rotate(closest_local);
    let normal_world = box_body.rot.rotate(normal_local);
    (closest_world, normal_world, edge)
}

fn one_point_manifold(capsule: &Body, box_body: &Body, c: &EndpointContact) -> ContactManifold {
    let normal = -c.box_outward;
    let mut points = [ContactPoint::EMPTY; 2];
    points[0] = build_point(capsule, box_body, c, 0);
    ContactManifold {
        normal,
        points,
        count: 1,
    }
}

fn two_point_manifold(
    capsule: &Body,
    box_body: &Body,
    c1: &EndpointContact,
    c2: &EndpointContact,
) -> ContactManifold {
    let normal = if c1.depth >= c2.depth {
        -c1.box_outward
    } else {
        -c2.box_outward
    };
    let mut points = [ContactPoint::EMPTY; 2];
    points[0] = build_point(capsule, box_body, c1, 0);
    points[1] = build_point(capsule, box_body, c2, 1);
    ContactManifold {
        normal,
        points,
        count: 2,
    }
}

fn build_point(capsule: &Body, box_body: &Body, c: &EndpointContact, clip_idx: u8) -> ContactPoint {
    let local_a = capsule.rot.inverse().rotate(c.surface_world - capsule.pos);
    let local_b = box_body
        .rot
        .inverse()
        .rotate(c.surface_world - box_body.pos);
    ContactPoint {
        local_a,
        local_b,
        depth: c.depth,
        lambda_n: 0.0,
        lambda_t: 0.0,
        feature_pair: FeaturePair::pack(c.box_edge, c.endpoint_idx, clip_idx, false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use walklab_core::Rot2;

    fn ground(pos_y: f32, half_extents: Vec2) -> Body {
        Body::new_static(Vec2::new(0.0, pos_y), Shape::Box { half_extents })
    }

    fn capsule(pos: Vec2, half_length: f32, radius: f32, angle: f32) -> Body {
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
    fn separated_capsule_returns_none() {
        let g = ground(-1.0, Vec2::new(10.0, 0.5));
        let c = capsule(Vec2::new(0.0, 2.0), 0.2, 0.05, 0.0);
        assert!(capsule_box(&c, &g).is_none());
    }

    #[test]
    fn horizontal_capsule_on_ground_two_points() {
        // Ground top at y = 0. Capsule axis horizontal, COM at y = 0.04
        // (penetrating 0.01 into ground given radius 0.05).
        let g = ground(-0.5, Vec2::new(10.0, 0.5));
        let c = capsule(Vec2::new(0.0, 0.04), 0.2, 0.05, std::f32::consts::FRAC_PI_2);
        let m = capsule_box(&c, &g).expect("must contact");
        assert_eq!(m.count, 2);
        assert!(approx(m.normal.x, 0.0, 1e-5));
        assert!(approx(m.normal.y, -1.0, 1e-5));
        for cp in m.points() {
            assert!(approx(cp.depth, 0.01, 1e-5), "depth = {}", cp.depth);
        }
    }

    #[test]
    fn vertical_capsule_lower_endpoint_only() {
        // Axis along +Y, COM at y = 0.2. Top endpoint at y = 0.4 (no contact),
        // bottom endpoint at y = 0.0 (touches face). Single contact.
        let g = ground(-0.5, Vec2::new(10.0, 0.5));
        let c = capsule(Vec2::new(0.0, 0.2), 0.2, 0.05, 0.0);
        let m = capsule_box(&c, &g).expect("bottom endpoint must touch");
        assert_eq!(m.count, 1);
        assert!(approx(m.normal.y, -1.0, 1e-5));
        assert!(approx(m.points()[0].depth, 0.05, 1e-5));
    }

    #[test]
    fn corner_contact_returns_single_diagonal_point() {
        // One endpoint sits past the top-right corner at a 45° offset (0.03,
        // 0.03) — diff to the corner is diagonal, so the contact normal points
        // diagonally into the box.
        let g = Body::new_static(
            Vec2::zero(),
            Shape::Box {
                half_extents: Vec2::splat(0.05),
            },
        );
        let c = capsule(Vec2::new(0.08, 0.10), 0.02, 0.05, 0.0);
        let m = capsule_box(&c, &g).expect("must contact corner");
        assert_eq!(m.count, 1);
        let n = m.normal;
        assert!(n.x < -0.5 && n.y < -0.5, "normal {:?} not diagonal-in", n);
    }

    #[test]
    fn local_points_round_trip_to_same_world() {
        let g = ground(-0.5, Vec2::new(10.0, 0.5));
        let c = capsule(
            Vec2::new(0.1, 0.03),
            0.2,
            0.05,
            std::f32::consts::FRAC_PI_2 + 0.1,
        );
        let m = capsule_box(&c, &g).unwrap();
        for cp in m.points() {
            let wa = c.pos + c.rot.rotate(cp.local_a);
            let wb = g.pos + g.rot.rotate(cp.local_b);
            assert!((wa - wb).length() < 1e-4);
        }
    }

    #[test]
    fn endpoint_inside_box_still_produces_contact() {
        // Endpoint sunk deep into the box — depth = radius + dist-to-face.
        let g = ground(-0.5, Vec2::new(10.0, 0.5));
        let c = capsule(Vec2::new(0.0, -0.1), 0.2, 0.05, std::f32::consts::FRAC_PI_2);
        let m = capsule_box(&c, &g).expect("must contact");
        assert!(approx(m.normal.y, -1.0, 1e-5));
        for cp in m.points() {
            assert!(cp.depth > 0.05, "depth = {}", cp.depth);
        }
    }
}
