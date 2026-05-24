use std::collections::{HashMap, HashSet};

use crate::op::Op;
use crate::ops::{matmul_nn, matmul_nt, matmul_tn};
use crate::tensor::{Tensor, TensorId};

/// Per-tensor accumulated gradient. `get` returns `None` for tensors not in
/// the graph reached by the last `backward`.
#[derive(Default, Debug)]
pub struct GradStore {
    grads: HashMap<TensorId, Tensor>,
}

impl GradStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, id: TensorId) -> Option<&Tensor> {
        self.grads.get(&id)
    }

    pub fn insert(&mut self, id: TensorId, t: Tensor) {
        self.grads.insert(id, t);
    }

    pub fn accumulate(&mut self, id: TensorId, delta: Tensor) {
        match self.grads.get(&id) {
            Some(existing) => {
                let sum = elem_add(existing.data(), delta.data());
                self.grads
                    .insert(id, Tensor::from_data(sum, existing.shape()));
            }
            None => {
                self.grads.insert(id, delta);
            }
        }
    }

    pub fn len(&self) -> usize {
        self.grads.len()
    }

    pub fn is_empty(&self) -> bool {
        self.grads.is_empty()
    }
}

/// Reverse-mode autodiff. `loss` is treated as the root: its grad is
/// initialised to `1` (or `ones_like` for non-scalar roots). Visits every
/// tensor reachable through `op` parents in post-order and walks backwards.
pub fn backward(loss: &Tensor) -> GradStore {
    let topo = build_topo(loss);
    let mut grads = GradStore::new();
    grads.insert(loss.id(), Tensor::ones_like(loss));
    for t in topo.iter().rev() {
        let Some(g_out) = grads.get(t.id()).cloned() else {
            continue;
        };
        if let Some(op) = t.op() {
            let parent_grads = op_backward(op, t, &g_out);
            for (parent, pg) in op.parents().iter().zip(parent_grads) {
                grads.accumulate(parent.id(), pg);
            }
        }
    }
    grads
}

fn build_topo(root: &Tensor) -> Vec<Tensor> {
    fn visit(t: &Tensor, out: &mut Vec<Tensor>, visited: &mut HashSet<TensorId>) {
        if !visited.insert(t.id()) {
            return;
        }
        if let Some(op) = t.op() {
            for p in op.parents() {
                visit(p, out, visited);
            }
        }
        out.push(t.clone());
    }
    let mut out = Vec::new();
    let mut visited = HashSet::new();
    visit(root, &mut out, &mut visited);
    out
}

fn op_backward(op: &Op, out: &Tensor, g: &Tensor) -> Vec<Tensor> {
    match op {
        Op::Add(a, _b) => vec![
            Tensor::from_data(g.data().to_vec(), a.shape()),
            Tensor::from_data(g.data().to_vec(), a.shape()),
        ],
        Op::Sub(a, _b) => vec![
            Tensor::from_data(g.data().to_vec(), a.shape()),
            Tensor::from_data(g.data().iter().map(|x| -x).collect(), a.shape()),
        ],
        Op::Mul(a, b) => vec![
            Tensor::from_data(elem_mul(g.data(), b.data()), a.shape()),
            Tensor::from_data(elem_mul(g.data(), a.data()), b.shape()),
        ],
        Op::Neg(a) => vec![Tensor::from_data(
            g.data().iter().map(|x| -x).collect(),
            a.shape(),
        )],
        Op::Sum(a) => {
            let scalar = g.data()[0];
            vec![Tensor::from_data(vec![scalar; a.numel()], a.shape())]
        }
        Op::Mean(a) => {
            let scale = g.data()[0] / a.numel() as f32;
            vec![Tensor::from_data(vec![scale; a.numel()], a.shape())]
        }
        Op::Tanh(a) => {
            let mut d = Vec::with_capacity(a.numel());
            for (gv, tv) in g.data().iter().zip(out.data()) {
                d.push(gv * (1.0 - tv * tv));
            }
            vec![Tensor::from_data(d, a.shape())]
        }
        Op::Relu(a) => {
            let mut d = Vec::with_capacity(a.numel());
            for (gv, av) in g.data().iter().zip(a.data()) {
                d.push(if *av > 0.0 { *gv } else { 0.0 });
            }
            vec![Tensor::from_data(d, a.shape())]
        }
        Op::Exp(a) => {
            let mut d = Vec::with_capacity(a.numel());
            for (gv, ev) in g.data().iter().zip(out.data()) {
                d.push(gv * ev);
            }
            vec![Tensor::from_data(d, a.shape())]
        }
        Op::Log(a) => {
            let mut d = Vec::with_capacity(a.numel());
            for (gv, av) in g.data().iter().zip(a.data()) {
                d.push(gv / av);
            }
            vec![Tensor::from_data(d, a.shape())]
        }
        Op::MatMul(a, b) => {
            let (m, k) = (a.shape()[0], a.shape()[1]);
            let n = b.shape()[1];
            let _ = matmul_nn; // suppress unused-import lint in this branch
            let grad_a = matmul_nt(g.data(), b.data(), m, n, k);
            let grad_b = matmul_tn(a.data(), g.data(), m, k, n);
            vec![
                Tensor::from_data(grad_a, &[m, k]),
                Tensor::from_data(grad_b, &[k, n]),
            ]
        }
        Op::Gather(input, indices) => {
            let cols = input.shape()[1];
            let mut grad_in = vec![0.0f32; input.numel()];
            for (out_i, idx_f) in indices.data().iter().enumerate() {
                let idx = *idx_f as usize;
                for c in 0..cols {
                    grad_in[idx * cols + c] += g.data()[out_i * cols + c];
                }
            }
            vec![
                Tensor::from_data(grad_in, input.shape()),
                Tensor::zeros_like(indices),
            ]
        }
        Op::AddBias(input, bias) => {
            let (batch, k) = (input.shape()[0], input.shape()[1]);
            let mut grad_bias = vec![0.0f32; k];
            for b in 0..batch {
                let row = &g.data()[b * k..(b + 1) * k];
                for (gb, gv) in grad_bias.iter_mut().zip(row) {
                    *gb += gv;
                }
            }
            vec![
                Tensor::from_data(g.data().to_vec(), input.shape()),
                Tensor::from_data(grad_bias, bias.shape()),
            ]
        }
        Op::CrossEntropyWithLogits { logits, labels } => {
            let (batch, classes) = (logits.shape()[0], logits.shape()[1]);
            let scale = g.data()[0] / batch as f32;
            let logits_d = logits.data();
            let labels_d = labels.data();
            let mut grad_logits = vec![0.0f32; batch * classes];
            for b in 0..batch {
                let row = &logits_d[b * classes..(b + 1) * classes];
                let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_exp = 0.0f32;
                let mut probs = vec![0.0f32; classes];
                for (j, x) in row.iter().enumerate() {
                    let e = (x - max).exp();
                    probs[j] = e;
                    sum_exp += e;
                }
                let inv = 1.0 / sum_exp;
                let lbl = labels_d[b] as usize;
                for j in 0..classes {
                    let p = probs[j] * inv;
                    grad_logits[b * classes + j] = scale * (p - if j == lbl { 1.0 } else { 0.0 });
                }
            }
            vec![
                Tensor::from_data(grad_logits, logits.shape()),
                Tensor::zeros_like(labels),
            ]
        }
        Op::ClampScalar {
            input,
            min_val,
            max_val,
        } => {
            let g_data: Vec<f32> = g
                .data()
                .iter()
                .zip(input.data())
                .map(|(gi, xi)| {
                    if *xi > *min_val && *xi < *max_val {
                        *gi
                    } else {
                        0.0
                    }
                })
                .collect();
            vec![Tensor::from_data(g_data, input.shape())]
        }
        Op::Minimum(a, b) => {
            let mut ga = Vec::with_capacity(a.numel());
            let mut gb = Vec::with_capacity(b.numel());
            for ((av, bv), gv) in a.data().iter().zip(b.data()).zip(g.data()) {
                if av <= bv {
                    ga.push(*gv);
                    gb.push(0.0);
                } else {
                    ga.push(0.0);
                    gb.push(*gv);
                }
            }
            vec![
                Tensor::from_data(ga, a.shape()),
                Tensor::from_data(gb, b.shape()),
            ]
        }
        Op::GaussianLogProbDiag { x, mean, log_std } => {
            let batch = x.shape()[0];
            let act_dim = x.shape()[1];
            let xd = x.data();
            let md = mean.data();
            let ls = log_std.data();
            let gd = g.data();
            let mut gx = vec![0.0f32; batch * act_dim];
            let mut gm = vec![0.0f32; batch * act_dim];
            let mut gls = vec![0.0f32; act_dim];
            for b in 0..batch {
                for d in 0..act_dim {
                    let sigma = ls[d].exp();
                    let z = (xd[b * act_dim + d] - md[b * act_dim + d]) / sigma;
                    let gb = gd[b];
                    gx[b * act_dim + d] = gb * (-z / sigma);
                    gm[b * act_dim + d] = gb * (z / sigma);
                    gls[d] += gb * (z * z - 1.0);
                }
            }
            vec![
                Tensor::from_data(gx, x.shape()),
                Tensor::from_data(gm, mean.shape()),
                Tensor::from_data(gls, log_std.shape()),
            ]
        }
        Op::GaussianLogProb { x, mean, log_std } => {
            let mut gx = Vec::with_capacity(x.numel());
            let mut gm = Vec::with_capacity(x.numel());
            let mut gls = Vec::with_capacity(x.numel());
            for (((xi, mi), lsi), gi) in x
                .data()
                .iter()
                .zip(mean.data())
                .zip(log_std.data())
                .zip(g.data())
            {
                let s = lsi.exp();
                let z = (xi - mi) / s;
                gx.push(gi * (-z / s));
                gm.push(gi * (z / s));
                gls.push(gi * (z * z - 1.0));
            }
            vec![
                Tensor::from_data(gx, x.shape()),
                Tensor::from_data(gm, mean.shape()),
                Tensor::from_data(gls, log_std.shape()),
            ]
        }
    }
}

fn elem_add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

fn elem_mul(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x * y).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_grad_is_ones_for_sum_loss() {
        let a = Tensor::from_data(vec![1.0, 2.0, 3.0], &[3]);
        let b = Tensor::from_data(vec![4.0, 5.0, 6.0], &[3]);
        let c = a.add(&b);
        let loss = c.sum();
        let grads = backward(&loss);
        assert_eq!(grads.get(a.id()).unwrap().data(), &[1.0, 1.0, 1.0]);
        assert_eq!(grads.get(b.id()).unwrap().data(), &[1.0, 1.0, 1.0]);
    }

    #[test]
    fn mul_grad_is_other_operand() {
        let a = Tensor::from_data(vec![1.0, 2.0, 3.0], &[3]);
        let b = Tensor::from_data(vec![4.0, 5.0, 6.0], &[3]);
        let loss = a.mul(&b).sum();
        let grads = backward(&loss);
        assert_eq!(grads.get(a.id()).unwrap().data(), b.data());
        assert_eq!(grads.get(b.id()).unwrap().data(), a.data());
    }

    #[test]
    fn diamond_reuses_node_grad_accumulates() {
        // c = a + a; loss = c.sum(); ∂loss/∂a should be 2·ones.
        let a = Tensor::from_data(vec![1.0, 2.0, 3.0], &[3]);
        let c = a.add(&a);
        let loss = c.sum();
        let grads = backward(&loss);
        assert_eq!(grads.get(a.id()).unwrap().data(), &[2.0, 2.0, 2.0]);
    }
}
