use walklab_autodiff::{Rng, Tensor};

use crate::activation::Activation;
use crate::linear::Linear;

/// Sequential `Linear → activation` stack. The final layer's activation is
/// `Identity` by default — pair with `cross_entropy_with_logits` (no implicit
/// softmax) or apply tanh/sigmoid explicitly if you need a bounded head.
#[derive(Clone, Debug)]
pub struct Mlp {
    pub layers: Vec<Linear>,
    pub activations: Vec<Activation>,
}

impl Mlp {
    /// Build from `[in, h1, h2, ..., out]` sizes with one `act` between layers
    /// and `Identity` after the last. Each hidden layer gets `gain = √2` if
    /// `act == Relu`, otherwise 1.0.
    pub fn new(sizes: &[usize], act: Activation, rng: &mut Rng) -> Self {
        assert!(sizes.len() >= 2, "mlp needs at least input + output sizes");
        let hidden_gain = if act == Activation::Relu {
            std::f32::consts::SQRT_2
        } else {
            1.0
        };
        let mut layers = Vec::with_capacity(sizes.len() - 1);
        let mut activations = Vec::with_capacity(sizes.len() - 1);
        for w in sizes.windows(2).enumerate() {
            let (i, slice) = w;
            let is_last = i == sizes.len() - 2;
            let gain = if is_last { 1.0 } else { hidden_gain };
            layers.push(Linear::new(slice[0], slice[1], gain, rng));
            activations.push(if is_last { Activation::Identity } else { act });
        }
        Self {
            layers,
            activations,
        }
    }

    pub fn forward(&self, input: &Tensor) -> Tensor {
        let mut x = input.clone();
        for (layer, act) in self.layers.iter().zip(&self.activations) {
            x = act.apply(&layer.forward(&x));
        }
        x
    }

    pub fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut out = Vec::new();
        for l in &mut self.layers {
            out.extend(l.parameters_mut());
        }
        out
    }
}
