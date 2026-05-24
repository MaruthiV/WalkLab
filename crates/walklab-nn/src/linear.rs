use walklab_autodiff::{Rng, Tensor};

use crate::init::orthogonal;

/// Affine layer: `out = input @ weight + bias`. Weight is `[in, out]`, bias `[out]`.
#[derive(Clone, Debug)]
pub struct Linear {
    pub weight: Tensor,
    pub bias: Tensor,
}

impl Linear {
    /// Orthogonal-init weight + zero-init bias. `gain` defaults to 1.0 for
    /// identity layers; pass `√2` for ReLU-fronted layers (Saxe et al. 2014).
    pub fn new(in_features: usize, out_features: usize, gain: f32, rng: &mut Rng) -> Self {
        Self {
            weight: orthogonal(in_features, out_features, gain, rng),
            bias: Tensor::zeros(&[out_features]),
        }
    }

    pub fn forward(&self, input: &Tensor) -> Tensor {
        input.matmul(&self.weight).add_bias(&self.bias)
    }

    pub fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        vec![&mut self.weight, &mut self.bias]
    }
}
