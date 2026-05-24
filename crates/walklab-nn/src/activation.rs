use walklab_autodiff::Tensor;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Activation {
    Identity,
    Tanh,
    Relu,
}

impl Activation {
    pub fn apply(self, t: &Tensor) -> Tensor {
        match self {
            Activation::Identity => t.clone(),
            Activation::Tanh => t.tanh(),
            Activation::Relu => t.relu(),
        }
    }
}
