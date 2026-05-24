use std::fs;
use std::io;
use std::path::Path;
use std::time::Instant;

use walklab_autodiff::{backward, Rng, Tensor};
use walklab_nn::{Activation, Adam, Mlp};

const DATA_DIR: &str = "data/mnist";
const HIDDEN: usize = 128;
const BATCH: usize = 64;
const EPOCHS: usize = 5;
const LR: f32 = 1e-3;

fn main() {
    let train_images = match read_images(&format!("{DATA_DIR}/train-images-idx3-ubyte")) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: cannot read MNIST training images: {e}");
            eprintln!("download to `{DATA_DIR}/` from https://storage.googleapis.com/cvdf-datasets/mnist/");
            std::process::exit(2);
        }
    };
    let train_labels = read_labels(&format!("{DATA_DIR}/train-labels-idx1-ubyte")).unwrap();
    let test_images = read_images(&format!("{DATA_DIR}/t10k-images-idx3-ubyte")).unwrap();
    let test_labels = read_labels(&format!("{DATA_DIR}/t10k-labels-idx1-ubyte")).unwrap();
    assert_eq!(train_images.len() / 784, train_labels.len());
    assert_eq!(test_images.len() / 784, test_labels.len());
    let n_train = train_labels.len();
    let n_test = test_labels.len();
    println!("# MNIST: {n_train} train, {n_test} test");

    let mut rng = Rng::new(0xC0FFEE);
    let mut model = Mlp::new(&[784, HIDDEN, 10], Activation::Tanh, &mut rng);
    let mut opt = Adam::new(model.parameters_mut().len(), LR);

    let mut perm: Vec<usize> = (0..n_train).collect();
    let started = Instant::now();
    println!("epoch,train_loss,test_acc,seconds");

    for epoch in 0..EPOCHS {
        shuffle(&mut perm, &mut rng);
        let mut loss_sum = 0.0f32;
        let mut batches = 0usize;
        let mut batch_x = vec![0.0f32; BATCH * 784];
        let mut batch_y = vec![0.0f32; BATCH];
        let mut i = 0;
        while i + BATCH <= n_train {
            for k in 0..BATCH {
                let idx = perm[i + k];
                batch_x[k * 784..(k + 1) * 784]
                    .copy_from_slice(&train_images[idx * 784..(idx + 1) * 784]);
                batch_y[k] = train_labels[idx];
            }
            let x = Tensor::from_data(batch_x.clone(), &[BATCH, 784]);
            let y = Tensor::from_data(batch_y.clone(), &[BATCH]);
            let logits = model.forward(&x);
            let loss = logits.cross_entropy_with_logits(&y);
            let grads = backward(&loss);
            let mut params = model.parameters_mut();
            opt.step(&mut params, &grads);
            loss_sum += loss.data()[0];
            batches += 1;
            i += BATCH;
        }
        let avg_loss = loss_sum / batches as f32;
        let acc = test_accuracy(&model, &test_images, &test_labels);
        let secs = started.elapsed().as_secs_f32();
        println!("{},{:.5},{:.4},{:.1}", epoch + 1, avg_loss, acc, secs);
    }

    let acc = test_accuracy(&model, &test_images, &test_labels);
    let pass = acc > 0.95;
    println!();
    println!("final test accuracy: {:.4}", acc);
    println!(
        "M5 gate (test acc > 0.95): {}",
        if pass { "PASS" } else { "FAIL" }
    );
    if !pass {
        std::process::exit(1);
    }
}

fn test_accuracy(model: &Mlp, test_images: &[f32], test_labels: &[f32]) -> f32 {
    let n = test_labels.len();
    let mut correct = 0usize;
    let mut i = 0;
    while i < n {
        let end = (i + 256).min(n);
        let b = end - i;
        let mut bx = vec![0.0f32; b * 784];
        bx.copy_from_slice(&test_images[i * 784..end * 784]);
        let x = Tensor::from_data(bx, &[b, 784]);
        let logits = model.forward(&x);
        let logits_d = logits.data();
        for k in 0..b {
            let row = &logits_d[k * 10..(k + 1) * 10];
            let mut best = 0usize;
            for j in 1..10 {
                if row[j] > row[best] {
                    best = j;
                }
            }
            if best as f32 == test_labels[i + k] {
                correct += 1;
            }
        }
        i = end;
    }
    correct as f32 / n as f32
}

fn shuffle(perm: &mut [usize], rng: &mut Rng) {
    for i in (1..perm.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        perm.swap(i, j);
    }
}

fn read_images(path: &str) -> io::Result<Vec<f32>> {
    let bytes = fs::read(Path::new(path))?;
    if bytes.len() < 16 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "idx file too short",
        ));
    }
    let magic = u32::from_be_bytes(bytes[0..4].try_into().unwrap());
    assert_eq!(magic, 0x803, "expected IDX3 magic for images");
    let n = u32::from_be_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let rows = u32::from_be_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let cols = u32::from_be_bytes(bytes[12..16].try_into().unwrap()) as usize;
    assert_eq!((rows, cols), (28, 28));
    let expected = 16 + n * 784;
    assert_eq!(bytes.len(), expected);
    Ok(bytes[16..].iter().map(|b| *b as f32 / 255.0).collect())
}

fn read_labels(path: &str) -> io::Result<Vec<f32>> {
    let bytes = fs::read(Path::new(path))?;
    if bytes.len() < 8 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "idx file too short",
        ));
    }
    let magic = u32::from_be_bytes(bytes[0..4].try_into().unwrap());
    assert_eq!(magic, 0x801, "expected IDX1 magic for labels");
    let n = u32::from_be_bytes(bytes[4..8].try_into().unwrap()) as usize;
    assert_eq!(bytes.len(), 8 + n);
    Ok(bytes[8..].iter().map(|b| *b as f32).collect())
}
