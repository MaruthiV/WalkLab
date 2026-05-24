use walklab_autodiff::{backward, Rng, Tensor};
use walklab_nn::{Activation, Adam, Mlp};

/// End-to-end smoke: 2-layer MLP learns a tiny synthetic binary classification
/// task (`y = 1` iff `x0 + x1 > 1`). Sanity check on the full
/// forward → loss → backward → Adam.step loop.
#[test]
fn mlp_overfits_linear_separation() {
    let mut rng = Rng::new(42);

    let n = 64;
    let mut features: Vec<f32> = Vec::with_capacity(n * 2);
    let mut labels: Vec<f32> = Vec::with_capacity(n);
    for _ in 0..n {
        let x0 = rng.uniform() * 2.0 - 1.0;
        let x1 = rng.uniform() * 2.0 - 1.0;
        features.push(x0);
        features.push(x1);
        labels.push(if x0 + x1 > 0.0 { 1.0 } else { 0.0 });
    }
    let x = Tensor::from_data(features, &[n, 2]);
    let y = Tensor::from_data(labels.clone(), &[n]);

    let mut model = Mlp::new(&[2, 16, 2], Activation::Tanh, &mut rng);
    let mut opt = Adam::new(model.parameters_mut().len(), 0.05);

    let mut last_loss = f32::INFINITY;
    for _ in 0..200 {
        let logits = model.forward(&x);
        let loss = logits.cross_entropy_with_logits(&y);
        let grads = backward(&loss);
        let mut params = model.parameters_mut();
        opt.step(&mut params, &grads);
        last_loss = loss.data()[0];
    }
    assert!(last_loss < 0.05, "final loss = {last_loss}");

    let logits = model.forward(&x);
    let mut correct = 0;
    for (b, &lbl) in labels.iter().enumerate() {
        let row = &logits.data()[b * 2..(b + 1) * 2];
        let pred = if row[1] > row[0] { 1.0 } else { 0.0 };
        if pred == lbl {
            correct += 1;
        }
    }
    assert!(correct >= n - 1, "accuracy {}/{}", correct, n);
}
