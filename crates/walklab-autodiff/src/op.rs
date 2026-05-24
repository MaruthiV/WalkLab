use crate::tensor::Tensor;

/// One per forward op; variants hold the parent tensors so backward can walk
/// the graph. Add new ops here, then a matching backward arm in [`backward`].
#[derive(Clone, Debug)]
pub enum Op {
    Add(Tensor, Tensor),
    Sub(Tensor, Tensor),
    Mul(Tensor, Tensor),
    Neg(Tensor),
    Sum(Tensor),
    Mean(Tensor),
    Tanh(Tensor),
    Relu(Tensor),
    Exp(Tensor),
    Log(Tensor),
    MatMul(Tensor, Tensor),
    Gather(Tensor, Tensor),
    GaussianLogProb {
        x: Tensor,
        mean: Tensor,
        log_std: Tensor,
    },
    /// `out[b, j] = input[b, j] + bias[j]`. Standard bias add for Linear.
    AddBias(Tensor, Tensor),
    /// Mean cross-entropy of softmax(logits) against integer-as-f32 `labels`.
    /// `labels` is 1-D length `batch`; `logits` is `[batch, classes]`.
    CrossEntropyWithLogits {
        logits: Tensor,
        labels: Tensor,
    },
    /// `out[i] = min(max(x[i], min_val), max_val)`. Backward passes the
    /// gradient through where the value is strictly inside the band.
    ClampScalar {
        input: Tensor,
        min_val: f32,
        max_val: f32,
    },
    /// Elementwise `min(a, b)`. Backward routes the upstream gradient to
    /// whichever input was smaller at each index.
    Minimum(Tensor, Tensor),
    /// Diagonal-Gaussian log-prob with state-independent log_std.
    /// `x`, `mean`: `[batch, act_dim]`; `log_std`: `[act_dim]`.
    /// Output: `[batch]` (summed over act_dim).
    GaussianLogProbDiag {
        x: Tensor,
        mean: Tensor,
        log_std: Tensor,
    },
}

impl Op {
    pub fn parents(&self) -> Vec<&Tensor> {
        match self {
            Op::Add(a, b)
            | Op::Sub(a, b)
            | Op::Mul(a, b)
            | Op::MatMul(a, b)
            | Op::Gather(a, b)
            | Op::AddBias(a, b)
            | Op::Minimum(a, b) => vec![a, b],
            Op::CrossEntropyWithLogits { logits, labels } => vec![logits, labels],
            Op::ClampScalar { input, .. } => vec![input],
            Op::GaussianLogProbDiag { x, mean, log_std } => vec![x, mean, log_std],
            Op::Neg(a)
            | Op::Sum(a)
            | Op::Mean(a)
            | Op::Tanh(a)
            | Op::Relu(a)
            | Op::Exp(a)
            | Op::Log(a) => vec![a],
            Op::GaussianLogProb { x, mean, log_std } => vec![x, mean, log_std],
        }
    }
}
