use std::f32::consts::PI;

use walklab_core::Vec2;

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Shape {
    Box {
        half_extents: Vec2,
    },
    /// 2D capsule, axis along local +Y. Endpoints at local (0, ±half_length),
    /// rounded by `radius`.
    Capsule {
        half_length: f32,
        radius: f32,
    },
}

/// Uniform-density 2D capsule moment of inertia about its center. Sums the
/// rectangle (2r × 2L) and the two half-disk caps; parallel-axis cross terms
/// cancel to `r²/2 + L² + 8Lr/(3π)` per end.
pub fn capsule_inertia(mass: f32, half_length: f32, radius: f32) -> f32 {
    let l = half_length;
    let r = radius;
    let area_rect = 4.0 * r * l;
    let area_disk = PI * r * r;
    let area = area_rect + area_disk;
    let m_rect = mass * area_rect / area;
    let m_half = mass * (area_disk * 0.5) / area;
    let i_rect = m_rect * (r * r + l * l) / 3.0;
    let i_ends = 2.0 * m_half * (r * r * 0.5 + l * l + 8.0 * l * r / (3.0 * PI));
    i_rect + i_ends
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numerical_inertia(half_length: f32, radius: f32, n: usize) -> f32 {
        let r = radius;
        let l = half_length;
        let bound = l + r;
        let step_x = 2.0 * r / n as f32;
        let step_y = 2.0 * bound / n as f32;
        let mut numer = 0.0f64;
        let mut area = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                let x = -r + (i as f32 + 0.5) * step_x;
                let y = -bound + (j as f32 + 0.5) * step_y;
                let inside = x.abs() <= r
                    && (y.abs() <= l || (y - l).hypot(x) <= r || (y + l).hypot(x) <= r);
                if inside {
                    numer += (x * x + y * y) as f64;
                    area += 1.0;
                }
            }
        }
        (numer / area) as f32
    }

    #[test]
    fn capsule_inertia_matches_pure_disk() {
        let i = capsule_inertia(1.0, 0.0, 0.5);
        let expected = 1.0 * 0.5 * 0.5 / 2.0;
        assert!((i - expected).abs() < 1e-6, "got {i}, expected {expected}");
    }

    #[test]
    fn capsule_inertia_matches_thin_rod() {
        let i = capsule_inertia(1.0, 0.5, 1e-4);
        let expected = 1.0 * 0.5 * 0.5 / 3.0;
        assert!((i - expected).abs() < 1e-4, "got {i}, expected {expected}");
    }

    #[test]
    fn capsule_inertia_matches_numerical_integration() {
        let l = 0.4;
        let r = 0.1;
        let mass = 1.0;
        let formula = capsule_inertia(mass, l, r);
        let numerical = mass * numerical_inertia(l, r, 600);
        let rel_err = (formula - numerical).abs() / formula;
        assert!(rel_err < 0.005, "formula {formula}, numerical {numerical}");
    }
}
