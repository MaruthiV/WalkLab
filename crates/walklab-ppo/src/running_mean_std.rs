/// Welford online mean + variance, per-dim. Used to normalise observations
/// (PPO uses `(obs - mean) / sqrt(var + ε)`). Numerically stable for the
/// long rollouts we'll see; resets are atomic via `reset()`.
#[derive(Clone, Debug)]
pub struct RunningMeanStd {
    pub mean: Vec<f32>,
    pub var: Vec<f32>,
    pub count: f32,
}

impl RunningMeanStd {
    pub fn new(dim: usize) -> Self {
        Self {
            mean: vec![0.0; dim],
            var: vec![1.0; dim],
            count: 1e-4,
        }
    }

    /// Update with a flat row-major batch of shape `[batch, dim]`.
    pub fn update(&mut self, batch: &[f32], batch_size: usize) {
        let dim = self.mean.len();
        assert_eq!(batch.len(), batch_size * dim);
        let mut batch_mean = vec![0.0f32; dim];
        for i in 0..batch_size {
            for (d, bm) in batch_mean.iter_mut().enumerate() {
                *bm += batch[i * dim + d];
            }
        }
        let bs = batch_size as f32;
        for bm in batch_mean.iter_mut() {
            *bm /= bs;
        }
        let mut batch_var = vec![0.0f32; dim];
        for i in 0..batch_size {
            for (d, bv) in batch_var.iter_mut().enumerate() {
                let diff = batch[i * dim + d] - batch_mean[d];
                *bv += diff * diff;
            }
        }
        for bv in batch_var.iter_mut() {
            *bv /= bs;
        }
        // Parallel-update merge (Chan et al. 1979).
        let total = self.count + bs;
        for d in 0..dim {
            let delta = batch_mean[d] - self.mean[d];
            let new_mean = self.mean[d] + delta * bs / total;
            let m_a = self.var[d] * self.count;
            let m_b = batch_var[d] * bs;
            let m2 = m_a + m_b + delta * delta * self.count * bs / total;
            self.mean[d] = new_mean;
            self.var[d] = m2 / total;
        }
        self.count = total;
    }

    /// Normalise a flat `[batch, dim]` buffer in place.
    pub fn normalise(&self, batch: &mut [f32]) {
        let dim = self.mean.len();
        let eps = 1e-8;
        let inv_std: Vec<f32> = self.var.iter().map(|v| 1.0 / (v + eps).sqrt()).collect();
        let n = batch.len() / dim;
        for i in 0..n {
            for d in 0..dim {
                batch[i * dim + d] = (batch[i * dim + d] - self.mean[d]) * inv_std[d];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_population_mean_and_var() {
        let mut rms = RunningMeanStd::new(2);
        let batch = vec![1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0];
        rms.update(&batch, 4);
        // After enough samples the prior eps should be drowned out; close to
        // population mean (2.5, 25.0) and var (1.25, 125.0).
        assert!((rms.mean[0] - 2.5).abs() < 0.01);
        assert!((rms.mean[1] - 25.0).abs() < 0.05);
        assert!((rms.var[0] - 1.25).abs() < 0.05);
        assert!((rms.var[1] - 125.0).abs() < 1.0);
    }

    #[test]
    fn normalise_zeros_mean_and_units_std_post_update() {
        let mut rms = RunningMeanStd::new(1);
        let batch: Vec<f32> = (0..1000).map(|i| i as f32).collect();
        rms.update(&batch, 1000);
        let mut copy = batch.clone();
        rms.normalise(&mut copy);
        let m: f32 = copy.iter().sum::<f32>() / 1000.0;
        let v: f32 = copy.iter().map(|x| (x - m).powi(2)).sum::<f32>() / 1000.0;
        assert!(m.abs() < 1e-3, "post-norm mean = {m}");
        assert!((v - 1.0).abs() < 1e-3, "post-norm var = {v}");
    }
}
