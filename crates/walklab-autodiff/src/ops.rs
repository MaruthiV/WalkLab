use crate::op::Op;
use crate::tensor::Tensor;

impl Tensor {
    pub fn add(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape(), other.shape(), "add: shape mismatch");
        let data = zip2(self, other, |a, b| a + b);
        Tensor::with_op(
            data,
            self.shape().to_vec(),
            Op::Add(self.clone(), other.clone()),
        )
    }

    pub fn sub(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape(), other.shape(), "sub: shape mismatch");
        let data = zip2(self, other, |a, b| a - b);
        Tensor::with_op(
            data,
            self.shape().to_vec(),
            Op::Sub(self.clone(), other.clone()),
        )
    }

    pub fn mul(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape(), other.shape(), "mul: shape mismatch");
        let data = zip2(self, other, |a, b| a * b);
        Tensor::with_op(
            data,
            self.shape().to_vec(),
            Op::Mul(self.clone(), other.clone()),
        )
    }

    pub fn neg(&self) -> Tensor {
        let data: Vec<f32> = self.data().iter().map(|x| -x).collect();
        Tensor::with_op(data, self.shape().to_vec(), Op::Neg(self.clone()))
    }

    pub fn sum(&self) -> Tensor {
        let s: f32 = self.data().iter().copied().sum();
        Tensor::with_op(vec![s], vec![], Op::Sum(self.clone()))
    }

    pub fn mean(&self) -> Tensor {
        let n = self.numel() as f32;
        let s: f32 = self.data().iter().copied().sum::<f32>() / n;
        Tensor::with_op(vec![s], vec![], Op::Mean(self.clone()))
    }

    pub fn tanh(&self) -> Tensor {
        let data: Vec<f32> = self.data().iter().map(|x| x.tanh()).collect();
        Tensor::with_op(data, self.shape().to_vec(), Op::Tanh(self.clone()))
    }

    pub fn relu(&self) -> Tensor {
        let data: Vec<f32> = self.data().iter().map(|x| x.max(0.0)).collect();
        Tensor::with_op(data, self.shape().to_vec(), Op::Relu(self.clone()))
    }

    pub fn exp(&self) -> Tensor {
        let data: Vec<f32> = self.data().iter().map(|x| x.exp()).collect();
        Tensor::with_op(data, self.shape().to_vec(), Op::Exp(self.clone()))
    }

    pub fn log(&self) -> Tensor {
        let data: Vec<f32> = self.data().iter().map(|x| x.ln()).collect();
        Tensor::with_op(data, self.shape().to_vec(), Op::Log(self.clone()))
    }

    /// 2D matmul. `self`: `[m, k]`, `other`: `[k, n]`, output `[m, n]`.
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        let (m, k) = two_dim(self.shape(), "matmul a");
        let (k2, n) = two_dim(other.shape(), "matmul b");
        assert_eq!(k, k2, "matmul: inner dim mismatch ({k} vs {k2})");
        let data = matmul_nn(self.data(), other.data(), m, k, n);
        Tensor::with_op(data, vec![m, n], Op::MatMul(self.clone(), other.clone()))
    }

    /// `index_select` along dim 0. `indices` is 1D of i64-as-f32 row indices;
    /// output rows are `self.rows[indices[i]]`.
    pub fn gather(&self, indices: &Tensor) -> Tensor {
        let (rows, cols) = two_dim(self.shape(), "gather input");
        assert_eq!(indices.shape().len(), 1, "gather: indices must be 1D");
        let n_out = indices.shape()[0];
        let src = self.data();
        let mut out = vec![0.0f32; n_out * cols];
        for (i, idx_f) in indices.data().iter().enumerate() {
            let idx = *idx_f as usize;
            assert!(
                idx < rows,
                "gather: index {idx} out of bounds (rows={rows})"
            );
            out[i * cols..(i + 1) * cols].copy_from_slice(&src[idx * cols..(idx + 1) * cols]);
        }
        Tensor::with_op(
            out,
            vec![n_out, cols],
            Op::Gather(self.clone(), indices.clone()),
        )
    }

    /// `out[b, j] = self[b, j] + bias[j]`. `self`: `[B, K]`, `bias`: `[K]`.
    pub fn add_bias(&self, bias: &Tensor) -> Tensor {
        let (batch, k) = two_dim(self.shape(), "add_bias input");
        assert_eq!(
            bias.shape(),
            &[k],
            "bias shape must be [{k}], got {:?}",
            bias.shape()
        );
        let input = self.data();
        let bias_d = bias.data();
        let mut out = vec![0.0f32; batch * k];
        for i in 0..batch {
            for j in 0..k {
                out[i * k + j] = input[i * k + j] + bias_d[j];
            }
        }
        Tensor::with_op(
            out,
            self.shape().to_vec(),
            Op::AddBias(self.clone(), bias.clone()),
        )
    }

    /// Mean softmax cross-entropy. `self`: logits `[B, C]`, `labels`: 1D length
    /// `B` (treated as integer class indices stored as f32). Returns a scalar.
    /// Numerically stable: subtracts per-row max before the exp.
    pub fn cross_entropy_with_logits(&self, labels: &Tensor) -> Tensor {
        let (batch, classes) = two_dim(self.shape(), "cross_entropy logits");
        assert_eq!(
            labels.shape(),
            &[batch],
            "cross_entropy labels must be [{batch}], got {:?}",
            labels.shape()
        );
        let logits = self.data();
        let labels_d = labels.data();
        let mut loss = 0.0f32;
        for b in 0..batch {
            let row = &logits[b * classes..(b + 1) * classes];
            let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_exp = 0.0f32;
            for &x in row {
                sum_exp += (x - max).exp();
            }
            let log_z = max + sum_exp.ln();
            let lbl = labels_d[b] as usize;
            assert!(
                lbl < classes,
                "cross_entropy: label {lbl} ≥ classes {classes}"
            );
            loss += log_z - row[lbl];
        }
        loss /= batch as f32;
        Tensor::with_op(
            vec![loss],
            vec![],
            Op::CrossEntropyWithLogits {
                logits: self.clone(),
                labels: labels.clone(),
            },
        )
    }

    /// Elementwise clamp to a scalar `[min_val, max_val]` band.
    pub fn clamp_scalar(&self, min_val: f32, max_val: f32) -> Tensor {
        assert!(
            min_val <= max_val,
            "clamp_scalar: min_val {min_val} > max_val {max_val}"
        );
        let data: Vec<f32> = self
            .data()
            .iter()
            .map(|x| x.clamp(min_val, max_val))
            .collect();
        Tensor::with_op(
            data,
            self.shape().to_vec(),
            Op::ClampScalar {
                input: self.clone(),
                min_val,
                max_val,
            },
        )
    }

    /// Elementwise `min(self, other)`. Same-shape required.
    pub fn minimum(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape(), other.shape(), "minimum: shape mismatch");
        let data: Vec<f32> = self
            .data()
            .iter()
            .zip(other.data())
            .map(|(a, b)| a.min(*b))
            .collect();
        Tensor::with_op(
            data,
            self.shape().to_vec(),
            Op::Minimum(self.clone(), other.clone()),
        )
    }

    /// Diagonal-Gaussian log-prob with state-independent log_std. `self` and
    /// `mean` are `[batch, act_dim]`; `log_std` is `[act_dim]`. Returns one
    /// log-prob per batch element, summed over the action dimension.
    pub fn gaussian_log_prob_diag(&self, mean: &Tensor, log_std: &Tensor) -> Tensor {
        let (batch, act_dim) = two_dim(self.shape(), "gaussian_log_prob_diag x");
        assert_eq!(
            mean.shape(),
            self.shape(),
            "gaussian_log_prob_diag: x/mean shape mismatch"
        );
        assert_eq!(
            log_std.shape(),
            &[act_dim],
            "gaussian_log_prob_diag: log_std must be [{act_dim}]",
        );
        const HALF_LOG_2PI: f32 = 0.918_938_5;
        let xd = self.data();
        let md = mean.data();
        let ls = log_std.data();
        let mut out = vec![0.0f32; batch];
        for b in 0..batch {
            let mut s = 0.0f32;
            for d in 0..act_dim {
                let sigma = ls[d].exp();
                let z = (xd[b * act_dim + d] - md[b * act_dim + d]) / sigma;
                s += -HALF_LOG_2PI - ls[d] - 0.5 * z * z;
            }
            out[b] = s;
        }
        Tensor::with_op(
            out,
            vec![batch],
            Op::GaussianLogProbDiag {
                x: self.clone(),
                mean: mean.clone(),
                log_std: log_std.clone(),
            },
        )
    }

    /// Diagonal Gaussian log-prob, elementwise:
    /// `log p(x | μ, σ) = -½·log(2π) − log_std − ½·((x − μ)/σ)²`, σ = exp(log_std).
    pub fn gaussian_log_prob(&self, mean: &Tensor, log_std: &Tensor) -> Tensor {
        assert_eq!(
            self.shape(),
            mean.shape(),
            "gaussian_log_prob: shape mismatch x/mean"
        );
        assert_eq!(
            self.shape(),
            log_std.shape(),
            "gaussian_log_prob: shape mismatch x/log_std"
        );
        const HALF_LOG_2PI: f32 = 0.918_938_5; // 0.5 * ln(2π)
        let data: Vec<f32> = self
            .data()
            .iter()
            .zip(mean.data())
            .zip(log_std.data())
            .map(|((x, m), ls)| {
                let s = ls.exp();
                let z = (x - m) / s;
                -HALF_LOG_2PI - ls - 0.5 * z * z
            })
            .collect();
        Tensor::with_op(
            data,
            self.shape().to_vec(),
            Op::GaussianLogProb {
                x: self.clone(),
                mean: mean.clone(),
                log_std: log_std.clone(),
            },
        )
    }
}

fn zip2<F: Fn(f32, f32) -> f32>(a: &Tensor, b: &Tensor, f: F) -> Vec<f32> {
    a.data()
        .iter()
        .zip(b.data())
        .map(|(x, y)| f(*x, *y))
        .collect()
}

pub(crate) fn two_dim(shape: &[usize], who: &str) -> (usize, usize) {
    match shape {
        [m, n] => (*m, *n),
        _ => panic!("{who} must be 2D, got shape {shape:?}"),
    }
}

pub(crate) fn matmul_nn(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for kk in 0..k {
            let a_ik = a[i * k + kk];
            let row_b = &b[kk * n..(kk + 1) * n];
            let row_out = &mut out[i * n..(i + 1) * n];
            for j in 0..n {
                row_out[j] += a_ik * row_b[j];
            }
        }
    }
    out
}

/// `a @ b^T` where `a: [m, k]`, `b: [n, k]`, out `[m, n]`.
pub(crate) fn matmul_nt(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0f32;
            let row_a = &a[i * k..(i + 1) * k];
            let row_b = &b[j * k..(j + 1) * k];
            for kk in 0..k {
                s += row_a[kk] * row_b[kk];
            }
            out[i * n + j] = s;
        }
    }
    out
}

/// `a^T @ b` where `a: [k, m]`, `b: [k, n]`, out `[m, n]`.
pub(crate) fn matmul_tn(a: &[f32], b: &[f32], k: usize, m: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for kk in 0..k {
        let row_a = &a[kk * m..(kk + 1) * m];
        let row_b = &b[kk * n..(kk + 1) * n];
        for i in 0..m {
            let a_ki = row_a[i];
            let row_out = &mut out[i * n..(i + 1) * n];
            for j in 0..n {
                row_out[j] += a_ki * row_b[j];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: &[f32], b: &[f32], eps: f32) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < eps)
    }

    #[test]
    fn add_sub_mul_neg() {
        let a = Tensor::from_data(vec![1.0, 2.0, 3.0], &[3]);
        let b = Tensor::from_data(vec![4.0, 5.0, 6.0], &[3]);
        assert_eq!(a.add(&b).data(), &[5.0, 7.0, 9.0]);
        assert_eq!(a.sub(&b).data(), &[-3.0, -3.0, -3.0]);
        assert_eq!(a.mul(&b).data(), &[4.0, 10.0, 18.0]);
        assert_eq!(a.neg().data(), &[-1.0, -2.0, -3.0]);
    }

    #[test]
    fn sum_and_mean() {
        let t = Tensor::from_data(vec![1.0, 2.0, 3.0, 4.0], &[4]);
        assert_eq!(t.sum().data(), &[10.0]);
        assert_eq!(t.mean().data(), &[2.5]);
    }

    #[test]
    fn tanh_relu_exp_log() {
        let t = Tensor::from_data(vec![-1.0, 0.0, 1.0], &[3]);
        assert!(approx_eq(
            t.tanh().data(),
            &[(-1.0_f32).tanh(), 0.0, 1.0_f32.tanh()],
            1e-6
        ));
        assert_eq!(t.relu().data(), &[0.0, 0.0, 1.0]);
        assert!(approx_eq(
            t.exp().data(),
            &[(-1.0_f32).exp(), 1.0, 1.0_f32.exp()],
            1e-6
        ));
        let p = Tensor::from_data(vec![1.0, std::f32::consts::E, 7.389056], &[3]);
        assert!(approx_eq(p.log().data(), &[0.0, 1.0, 2.0], 1e-5));
    }

    #[test]
    fn matmul_2x2_against_known() {
        let a = Tensor::from_data(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let b = Tensor::from_data(vec![5.0, 6.0, 7.0, 8.0], &[2, 2]);
        // [[1,2],[3,4]] @ [[5,6],[7,8]] = [[19,22],[43,50]]
        assert_eq!(a.matmul(&b).data(), &[19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn matmul_helpers_match_naive() {
        // 3×2 @ 2×4
        let a = (1..=6).map(|x| x as f32).collect::<Vec<_>>();
        let b = (1..=8).map(|x| x as f32).collect::<Vec<_>>();
        let c = matmul_nn(&a, &b, 3, 2, 4);
        // a^T @ a is [k, k]=2x2 with k=3, but for this test verify NT and TN identities
        // matmul_nt(a, b_as_transposed_layout) should reproduce matmul_nn
        // We test the algebraic property: nn(a, b) == nt(a, b_T) where b_T is b laid out as 4×2
        let b_t: Vec<f32> = {
            let mut out = vec![0.0; 8];
            for kk in 0..2 {
                for j in 0..4 {
                    out[j * 2 + kk] = b[kk * 4 + j];
                }
            }
            out
        };
        let c_nt = matmul_nt(&a, &b_t, 3, 2, 4);
        assert!(approx_eq(&c, &c_nt, 1e-6));
    }

    #[test]
    fn gather_picks_rows() {
        let t = Tensor::from_data(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]);
        let idx = Tensor::from_data(vec![2.0, 0.0], &[2]);
        assert_eq!(t.gather(&idx).data(), &[5.0, 6.0, 1.0, 2.0]);
    }

    #[test]
    fn gaussian_log_prob_matches_closed_form() {
        let x = Tensor::from_data(vec![0.0], &[1]);
        let mean = Tensor::from_data(vec![0.0], &[1]);
        let log_std = Tensor::from_data(vec![0.0], &[1]); // σ=1
                                                          // log p(0 | 0, 1) = -0.5*log(2π) ≈ -0.9189385
        let lp = x.gaussian_log_prob(&mean, &log_std);
        assert!((lp.data()[0] - (-0.9189385)).abs() < 1e-5);
    }
}
