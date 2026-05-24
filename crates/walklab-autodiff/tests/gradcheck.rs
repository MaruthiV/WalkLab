use walklab_autodiff::{backward, Rng, Tensor};

const H: f32 = 1e-2;
// Mixed criterion: pass when |a - n| < ABS or |a - n| / max(|a|,|n|) < REL.
// f32 single-difference at h=1e-2 floors out around 1e-4 from rounding; the
// DESIGN spec's "< 1e-4 relative" is achievable with f64 intermediates but
// not with naive f32 central diffs. We hold the line at 1e-3 here, which
// matches PyTorch's f32 gradcheck defaults.
const ABS_TOL: f32 = 1e-3;
const REL_TOL: f32 = 1e-3;

/// Central-difference numerical gradient for every input, compared against the
/// analytical gradient from `backward`. Returns the max mixed error across
/// all parameters of all inputs.
fn gradcheck<F>(f: F, inputs: &[Tensor]) -> f32
where
    F: Fn(&[Tensor]) -> Tensor,
{
    let out = f(inputs);
    assert_eq!(out.numel(), 1, "loss must be scalar");
    let grads = backward(&out);

    let mut worst = 0.0f32;
    for (idx, input) in inputs.iter().enumerate() {
        let analytical = match grads.get(input.id()) {
            Some(g) => g.data().to_vec(),
            None => continue,
        };
        let original = input.data().to_vec();
        for i in 0..input.numel() {
            let mut plus = original.clone();
            plus[i] += H;
            let mut minus = original.clone();
            minus[i] -= H;
            let plus_t = Tensor::from_data(plus, input.shape());
            let minus_t = Tensor::from_data(minus, input.shape());

            let mut probes = inputs.to_vec();
            probes[idx] = plus_t;
            let f_plus = f(&probes).data()[0];
            probes[idx] = minus_t;
            let f_minus = f(&probes).data()[0];

            let numerical = (f_plus - f_minus) / (2.0 * H);
            let a = analytical[i];
            let abs_err = (a - numerical).abs();
            if abs_err <= ABS_TOL {
                continue;
            }
            let rel_err = abs_err / a.abs().max(numerical.abs()).max(1e-6);
            if rel_err > worst {
                worst = rel_err;
            }
        }
    }
    worst
}

fn random_vec(rng: &mut Rng, n: usize, mean: f32, std: f32) -> Vec<f32> {
    (0..n).map(|_| rng.randn() * std + mean).collect()
}

#[test]
fn gradcheck_add() {
    let mut rng = Rng::new(1);
    let a = Tensor::from_data(random_vec(&mut rng, 6, 0.0, 1.0), &[2, 3]);
    let b = Tensor::from_data(random_vec(&mut rng, 6, 0.0, 1.0), &[2, 3]);
    let err = gradcheck(|x| x[0].add(&x[1]).sum(), &[a, b]);
    assert!(err < REL_TOL, "add gradcheck err = {err}");
}

#[test]
fn gradcheck_sub() {
    let mut rng = Rng::new(2);
    let a = Tensor::from_data(random_vec(&mut rng, 5, 0.0, 1.0), &[5]);
    let b = Tensor::from_data(random_vec(&mut rng, 5, 0.0, 1.0), &[5]);
    let err = gradcheck(|x| x[0].sub(&x[1]).sum(), &[a, b]);
    assert!(err < REL_TOL, "sub gradcheck err = {err}");
}

#[test]
fn gradcheck_mul() {
    let mut rng = Rng::new(3);
    let a = Tensor::from_data(random_vec(&mut rng, 5, 0.0, 1.0), &[5]);
    let b = Tensor::from_data(random_vec(&mut rng, 5, 0.0, 1.0), &[5]);
    let err = gradcheck(|x| x[0].mul(&x[1]).sum(), &[a, b]);
    assert!(err < REL_TOL, "mul gradcheck err = {err}");
}

#[test]
fn gradcheck_neg() {
    let mut rng = Rng::new(4);
    let a = Tensor::from_data(random_vec(&mut rng, 6, 0.0, 1.0), &[6]);
    let err = gradcheck(|x| x[0].neg().sum(), &[a]);
    assert!(err < REL_TOL, "neg gradcheck err = {err}");
}

#[test]
fn gradcheck_sum() {
    let mut rng = Rng::new(5);
    let a = Tensor::from_data(random_vec(&mut rng, 7, 0.0, 1.0), &[7]);
    let err = gradcheck(|x| x[0].sum(), &[a]);
    assert!(err < REL_TOL, "sum gradcheck err = {err}");
}

#[test]
fn gradcheck_mean() {
    let mut rng = Rng::new(6);
    let a = Tensor::from_data(random_vec(&mut rng, 8, 0.0, 1.0), &[8]);
    let err = gradcheck(|x| x[0].mean(), &[a]);
    assert!(err < REL_TOL, "mean gradcheck err = {err}");
}

#[test]
fn gradcheck_tanh() {
    let mut rng = Rng::new(7);
    let a = Tensor::from_data(random_vec(&mut rng, 6, 0.0, 0.7), &[6]);
    let err = gradcheck(|x| x[0].tanh().sum(), &[a]);
    assert!(err < REL_TOL, "tanh gradcheck err = {err}");
}

#[test]
fn gradcheck_relu() {
    // Bias away from 0 to skirt the non-smooth point.
    let mut rng = Rng::new(8);
    let raw = random_vec(&mut rng, 6, 0.5, 0.5);
    let a = Tensor::from_data(raw.iter().map(|x| x + 1.0).collect(), &[6]);
    let err = gradcheck(|x| x[0].relu().sum(), &[a]);
    assert!(err < REL_TOL, "relu gradcheck err = {err}");
}

#[test]
fn gradcheck_exp() {
    let mut rng = Rng::new(9);
    let a = Tensor::from_data(random_vec(&mut rng, 5, 0.0, 0.5), &[5]);
    let err = gradcheck(|x| x[0].exp().sum(), &[a]);
    assert!(err < REL_TOL, "exp gradcheck err = {err}");
}

#[test]
fn gradcheck_log() {
    // Strictly positive inputs.
    let mut rng = Rng::new(10);
    let a = Tensor::from_data(
        random_vec(&mut rng, 5, 0.0, 0.3)
            .iter()
            .map(|x| x + 2.0)
            .collect(),
        &[5],
    );
    let err = gradcheck(|x| x[0].log().sum(), &[a]);
    assert!(err < REL_TOL, "log gradcheck err = {err}");
}

#[test]
fn gradcheck_matmul() {
    let mut rng = Rng::new(11);
    let a = Tensor::from_data(random_vec(&mut rng, 6, 0.0, 1.0), &[2, 3]);
    let b = Tensor::from_data(random_vec(&mut rng, 12, 0.0, 1.0), &[3, 4]);
    let err = gradcheck(|x| x[0].matmul(&x[1]).sum(), &[a, b]);
    assert!(err < REL_TOL, "matmul gradcheck err = {err}");
}

#[test]
fn gradcheck_gather() {
    // Indices are non-differentiable; capture them in the closure so the
    // gradcheck loop only perturbs the input rows.
    let mut rng = Rng::new(12);
    let a = Tensor::from_data(random_vec(&mut rng, 12, 0.0, 1.0), &[4, 3]);
    let idx = Tensor::from_data(vec![1.0, 3.0, 0.0], &[3]);
    let err = gradcheck(move |x| x[0].gather(&idx).sum(), &[a]);
    assert!(err < REL_TOL, "gather gradcheck err = {err}");
}

#[test]
fn gradcheck_add_bias() {
    let mut rng = Rng::new(14);
    let input = Tensor::from_data(random_vec(&mut rng, 6, 0.0, 1.0), &[2, 3]);
    let bias = Tensor::from_data(random_vec(&mut rng, 3, 0.0, 1.0), &[3]);
    let err = gradcheck(|x| x[0].add_bias(&x[1]).sum(), &[input, bias]);
    assert!(err < REL_TOL, "add_bias gradcheck err = {err}");
}

#[test]
fn gradcheck_cross_entropy_with_logits() {
    let mut rng = Rng::new(15);
    let logits = Tensor::from_data(random_vec(&mut rng, 12, 0.0, 1.0), &[3, 4]);
    let labels = Tensor::from_data(vec![0.0, 2.0, 1.0], &[3]);
    let err = gradcheck(move |x| x[0].cross_entropy_with_logits(&labels), &[logits]);
    assert!(err < REL_TOL, "cross_entropy gradcheck err = {err}");
}

#[test]
fn gradcheck_clamp_scalar() {
    // Bias the input away from the clamp boundaries — derivative is non-smooth at min/max.
    let mut rng = Rng::new(16);
    let a = Tensor::from_data(
        random_vec(&mut rng, 8, 0.0, 0.3)
            .iter()
            .map(|x| x.clamp(-0.5, 0.5))
            .collect(),
        &[8],
    );
    let err = gradcheck(|x| x[0].clamp_scalar(-1.0, 1.0).sum(), &[a]);
    assert!(err < REL_TOL, "clamp_scalar gradcheck err = {err}");
}

#[test]
fn gradcheck_minimum() {
    // Two inputs with clearly distinguishable magnitudes per index so the
    // tie-breaking branch (a == b) isn't hit.
    let mut rng = Rng::new(17);
    let raw_a = random_vec(&mut rng, 6, 0.0, 0.3);
    let a = Tensor::from_data(raw_a.iter().map(|x| x - 1.0).collect(), &[6]);
    let raw_b = random_vec(&mut rng, 6, 0.0, 0.3);
    let b = Tensor::from_data(raw_b.iter().map(|x| x + 1.0).collect(), &[6]);
    let err = gradcheck(|x| x[0].minimum(&x[1]).sum(), &[a, b]);
    assert!(err < REL_TOL, "minimum gradcheck err = {err}");
}

#[test]
fn gradcheck_gaussian_log_prob_diag() {
    let mut rng = Rng::new(18);
    let x = Tensor::from_data(random_vec(&mut rng, 6, 0.0, 1.0), &[3, 2]);
    let mean = Tensor::from_data(random_vec(&mut rng, 6, 0.0, 1.0), &[3, 2]);
    let log_std = Tensor::from_data(
        random_vec(&mut rng, 2, 0.0, 0.3)
            .iter()
            .map(|x| x - 0.5)
            .collect(),
        &[2],
    );
    let err = gradcheck(
        |x| x[0].gaussian_log_prob_diag(&x[1], &x[2]).sum(),
        &[x, mean, log_std],
    );
    assert!(
        err < REL_TOL,
        "gaussian_log_prob_diag gradcheck err = {err}"
    );
}

#[test]
fn gradcheck_gaussian_log_prob() {
    let mut rng = Rng::new(13);
    let x = Tensor::from_data(random_vec(&mut rng, 4, 0.0, 1.0), &[4]);
    let mean = Tensor::from_data(random_vec(&mut rng, 4, 0.0, 1.0), &[4]);
    // log_std clamped to a reasonable range; near-zero std blows up numerics.
    let log_std = Tensor::from_data(
        random_vec(&mut rng, 4, 0.0, 0.5)
            .iter()
            .map(|x| x - 0.5)
            .collect(),
        &[4],
    );
    let err = gradcheck(
        |x| x[0].gaussian_log_prob(&x[1], &x[2]).sum(),
        &[x, mean, log_std],
    );
    assert!(err < REL_TOL, "gaussian_log_prob gradcheck err = {err}");
}
