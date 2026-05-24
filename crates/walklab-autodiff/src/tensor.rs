use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::op::Op;
use crate::rng::Rng;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct TensorId(u64);

impl TensorId {
    pub fn fresh() -> Self {
        static C: AtomicU64 = AtomicU64::new(1);
        Self(C.fetch_add(1, Ordering::Relaxed))
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu,
}

#[derive(Clone, Debug)]
pub enum Storage {
    Cpu(Arc<Vec<f32>>),
}

impl Storage {
    pub fn as_slice(&self) -> &[f32] {
        match self {
            Storage::Cpu(v) => v.as_slice(),
        }
    }
}

#[derive(Clone)]
pub struct Tensor {
    inner: Arc<TensorInner>,
}

struct TensorInner {
    id: TensorId,
    storage: Storage,
    shape: Vec<usize>,
    strides: Vec<usize>,
    device: Device,
    op: Option<Op>,
}

impl Tensor {
    pub fn id(&self) -> TensorId {
        self.inner.id
    }
    pub fn shape(&self) -> &[usize] {
        &self.inner.shape
    }
    pub fn strides(&self) -> &[usize] {
        &self.inner.strides
    }
    pub fn device(&self) -> Device {
        self.inner.device
    }
    pub fn op(&self) -> Option<&Op> {
        self.inner.op.as_ref()
    }
    pub fn data(&self) -> &[f32] {
        self.inner.storage.as_slice()
    }
    pub fn numel(&self) -> usize {
        self.inner.shape.iter().product()
    }

    pub fn from_data(data: Vec<f32>, shape: &[usize]) -> Self {
        let numel: usize = shape.iter().product();
        assert_eq!(
            data.len(),
            numel,
            "data length {} != shape product {}",
            data.len(),
            numel
        );
        Self::leaf(Arc::new(data), shape.to_vec())
    }

    pub fn zeros(shape: &[usize]) -> Self {
        let numel: usize = shape.iter().product();
        Self::from_data(vec![0.0; numel], shape)
    }

    pub fn ones(shape: &[usize]) -> Self {
        let numel: usize = shape.iter().product();
        Self::from_data(vec![1.0; numel], shape)
    }

    pub fn ones_like(other: &Tensor) -> Self {
        Self::ones(other.shape())
    }

    pub fn zeros_like(other: &Tensor) -> Self {
        Self::zeros(other.shape())
    }

    pub fn randn(shape: &[usize], mean: f32, std: f32, rng: &mut Rng) -> Self {
        let numel: usize = shape.iter().product();
        let data: Vec<f32> = (0..numel).map(|_| rng.randn() * std + mean).collect();
        Self::from_data(data, shape)
    }

    fn leaf(data: Arc<Vec<f32>>, shape: Vec<usize>) -> Self {
        let strides = compute_strides(&shape);
        Tensor {
            inner: Arc::new(TensorInner {
                id: TensorId::fresh(),
                storage: Storage::Cpu(data),
                shape,
                strides,
                device: Device::Cpu,
                op: None,
            }),
        }
    }

    pub(crate) fn with_op(data: Vec<f32>, shape: Vec<usize>, op: Op) -> Self {
        let numel: usize = shape.iter().product();
        assert_eq!(data.len(), numel);
        let strides = compute_strides(&shape);
        Tensor {
            inner: Arc::new(TensorInner {
                id: TensorId::fresh(),
                storage: Storage::Cpu(Arc::new(data)),
                shape,
                strides,
                device: Device::Cpu,
                op: Some(op),
            }),
        }
    }
}

fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tensor")
            .field("id", &self.id())
            .field("shape", &self.shape())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_data_round_trip() {
        let t = Tensor::from_data(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]);
        assert_eq!(t.shape(), &[2, 2]);
        assert_eq!(t.strides(), &[2, 1]);
        assert_eq!(t.data(), &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(t.numel(), 4);
    }

    #[test]
    fn zeros_ones_helpers() {
        assert_eq!(Tensor::zeros(&[3]).data(), &[0.0, 0.0, 0.0]);
        assert_eq!(Tensor::ones(&[2, 2]).data(), &[1.0; 4]);
    }

    #[test]
    fn fresh_ids_are_unique() {
        let a = TensorId::fresh();
        let b = TensorId::fresh();
        assert_ne!(a, b);
    }

    #[test]
    fn strides_for_3d() {
        let t = Tensor::zeros(&[2, 3, 4]);
        assert_eq!(t.strides(), &[12, 4, 1]);
    }

    #[test]
    #[should_panic]
    fn from_data_mismatched_len_panics() {
        let _ = Tensor::from_data(vec![1.0, 2.0], &[3]);
    }
}
