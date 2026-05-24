use walklab_autodiff::{Rng, Tensor};

/// Orthogonal weight init via Modified Gram-Schmidt on a Gaussian matrix.
/// Returns a `[rows, cols]` row-major weight scaled by `gain`. Matches the
/// PyTorch behaviour: orthogonalize the longer side, transpose if needed.
pub fn orthogonal(rows: usize, cols: usize, gain: f32, rng: &mut Rng) -> Tensor {
    let (a, b, transpose) = if rows >= cols {
        (rows, cols, false)
    } else {
        (cols, rows, true)
    };
    let mut columns: Vec<Vec<f32>> = (0..b)
        .map(|_| (0..a).map(|_| rng.randn()).collect())
        .collect();
    for j in 0..b {
        let prev = columns[..j].to_vec();
        let col = &mut columns[j];
        for prev_col in &prev {
            let mut dot = 0.0f32;
            for (cv, pv) in col.iter().zip(prev_col) {
                dot += cv * pv;
            }
            for (cv, pv) in col.iter_mut().zip(prev_col) {
                *cv -= dot * pv;
            }
        }
        let mut sq = 0.0f32;
        for v in col.iter() {
            sq += v * v;
        }
        let n = sq.sqrt().max(1e-9);
        for v in col.iter_mut() {
            *v /= n;
        }
    }
    let mut out = vec![0.0f32; rows * cols];
    for (j, col) in columns.iter().enumerate().take(b) {
        for (i, &v) in col.iter().enumerate().take(a) {
            let (r, c) = if transpose { (j, i) } else { (i, j) };
            out[r * cols + c] = v * gain;
        }
    }
    Tensor::from_data(out, &[rows, cols])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn columns_dot(weight: &Tensor, i: usize, j: usize) -> f32 {
        let rows = weight.shape()[0];
        let cols = weight.shape()[1];
        let mut s = 0.0f32;
        for r in 0..rows {
            s += weight.data()[r * cols + i] * weight.data()[r * cols + j];
        }
        s
    }

    #[test]
    fn orthogonal_columns_have_unit_norm_when_rows_ge_cols() {
        let mut rng = Rng::new(1);
        let w = orthogonal(8, 4, 1.0, &mut rng);
        for j in 0..4 {
            let n = columns_dot(&w, j, j).sqrt();
            assert!((n - 1.0).abs() < 1e-4, "col {j} norm = {n}");
        }
    }

    #[test]
    fn orthogonal_columns_are_orthogonal() {
        let mut rng = Rng::new(2);
        let w = orthogonal(8, 4, 1.0, &mut rng);
        for i in 0..4 {
            for j in (i + 1)..4 {
                let d = columns_dot(&w, i, j);
                assert!(d.abs() < 1e-4, "cols {i},{j} dot = {d}");
            }
        }
    }

    #[test]
    fn orthogonal_handles_more_cols_than_rows() {
        let mut rng = Rng::new(3);
        let w = orthogonal(3, 6, 1.0, &mut rng);
        // We orthogonalize the longer side (cols), then place into the
        // [rows, cols] layout via transpose. Rows of the result should be
        // unit-norm and mutually orthogonal.
        for r in 0..3 {
            let row: &[f32] = &w.data()[r * 6..(r + 1) * 6];
            let n: f32 = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((n - 1.0).abs() < 1e-4, "row {r} norm = {n}");
        }
    }

    #[test]
    fn orthogonal_gain_scales_norms() {
        let mut rng = Rng::new(4);
        let w = orthogonal(8, 4, 2.5, &mut rng);
        let n = columns_dot(&w, 0, 0).sqrt();
        assert!((n - 2.5).abs() < 1e-4, "scaled norm = {n}");
    }
}
