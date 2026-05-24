use walklab_autodiff::{GradStore, Tensor};

/// Adam (Kingma & Ba 2014). Default hyperparameters match PyTorch's
/// `torch.optim.Adam`: β1=0.9, β2=0.999, eps=1e-8.
#[derive(Clone, Debug)]
pub struct Adam {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub t: u64,
    moments: Vec<Moment>,
}

#[derive(Clone, Debug, Default)]
struct Moment {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl Adam {
    pub fn new(num_params: usize, lr: f32) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            t: 0,
            moments: vec![Moment::default(); num_params],
        }
    }

    /// One Adam step. `params` and the optimizer's moment slots must align by
    /// index; gradients are looked up from `grads` by each parameter's *current*
    /// id (parameters are reassigned in place, so the id changes each step).
    pub fn step(&mut self, params: &mut [&mut Tensor], grads: &GradStore) {
        assert_eq!(
            params.len(),
            self.moments.len(),
            "adam: param/moment count mismatch ({} vs {})",
            params.len(),
            self.moments.len()
        );
        self.t += 1;
        let beta1 = self.beta1;
        let beta2 = self.beta2;
        let eps = self.eps;
        let lr = self.lr;
        let bc1 = 1.0 - beta1.powi(self.t as i32);
        let bc2 = 1.0 - beta2.powi(self.t as i32);
        for (i, p) in params.iter_mut().enumerate() {
            let g_tensor = grads
                .get(p.id())
                .expect("adam: gradient missing for a parameter");
            let g = g_tensor.data();
            let n = p.numel();
            let mom = &mut self.moments[i];
            if mom.m.is_empty() {
                mom.m = vec![0.0f32; n];
                mom.v = vec![0.0f32; n];
            }
            let pd = p.data();
            let mut next = vec![0.0f32; n];
            for j in 0..n {
                mom.m[j] = beta1 * mom.m[j] + (1.0 - beta1) * g[j];
                mom.v[j] = beta2 * mom.v[j] + (1.0 - beta2) * g[j] * g[j];
                let m_hat = mom.m[j] / bc1;
                let v_hat = mom.v[j] / bc2;
                next[j] = pd[j] - lr * m_hat / (v_hat.sqrt() + eps);
            }
            **p = Tensor::from_data(next, p.shape());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use walklab_autodiff::backward;

    #[test]
    fn adam_minimises_quadratic() {
        // f(x) = (x - 3)². Optimize over a scalar tensor; expect x ≈ 3.
        let mut x = Tensor::from_data(vec![0.0], &[1]);
        let target = Tensor::from_data(vec![3.0], &[1]);
        let mut opt = Adam::new(1, 0.05);
        for _ in 0..1000 {
            let diff = x.sub(&target);
            let loss = diff.mul(&diff).sum();
            let grads = backward(&loss);
            let mut params = vec![&mut x];
            opt.step(&mut params, &grads);
        }
        let final_x = x.data()[0];
        assert!((final_x - 3.0).abs() < 1e-3, "x = {final_x}");
    }
}
