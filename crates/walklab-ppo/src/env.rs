/// `obs`, `rewards`, `dones`, `truncated` are flat row-major buffers indexed
/// per env. `obs` length is `num_envs * obs_dim`; the rest are `num_envs`.
/// `dones` means terminal (failure / success); `truncated` means time-limit
/// cutoff — both reset the env, but only `dones` zero the value bootstrap.
pub struct StepResult {
    pub obs: Vec<f32>,
    pub rewards: Vec<f32>,
    pub dones: Vec<bool>,
    pub truncated: Vec<bool>,
}

/// Vectorised RL environment. All buffers are flat row-major (`num_envs` ×
/// `obs_dim` / `act_dim`); no Tensors at the env boundary so we can swap
/// backends later without touching env code.
pub trait VecEnv {
    fn reset(&mut self) -> Vec<f32>;
    fn step(&mut self, actions: &[f32]) -> StepResult;
    fn obs_dim(&self) -> usize;
    fn act_dim(&self) -> usize;
    fn num_envs(&self) -> usize;
}
