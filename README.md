# WalkLab

A from-scratch Rust + CUDA + WebGPU reinforcement-learning stack where a 2D humanoid learns to walk in your browser tab. Every layer — physics, autodiff, PPO, GPU kernels — is hand-written. No PyTorch, no MuJoCo, no Box2D, no Stable Baselines.

## Status

Pre-alpha. Currently at M1 — 2D rigid bodies with semi-implicit Euler.

## Build

```sh
cargo test --workspace
cargo run -p falling_boxes --release
cargo bench -p walklab-physics --bench physics_step
```
