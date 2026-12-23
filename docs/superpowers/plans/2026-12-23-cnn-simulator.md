# Simulator CNN Interaktif (Rust + React) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a 4-lab interactive Convolutional Neural Network learning simulator in beginner-friendly Bahasa Indonesia backed by a pure-Rust `axum` math/autograd API and a polished React + TypeScript + Vite frontend.

**Architecture:** The backend (`backend/`) isolates all CNN math in pure Rust `f64` modules (`tensor`, `conv2d`, `layers`, `pipeline`, `training`, `modern`) with zero ML dependencies, exposed through a thin validating `axum` REST layer (`api.rs`, `main.rs`) that also serves `frontend/dist` in production. The frontend (`frontend/`) consumes typed JSON responses (including full step traces so Prev/Next/Auto-Play and cell hovering run at 60fps with zero extra HTTP calls) across four progressive labs styled in clean light-default cards with a Dark Studio toggle.

**Tech Stack:** Rust `1.100.0` (`axum`, `tokio`, `serde`, `serde_json`, `tower-http`, dev-dep `tower`), Node `v24.18.0` (`npm.cmd`), React 18, TypeScript, Vite.

**Spec:** [2026-12-23-cnn-simulator-design.md](file:///c:/Users/omnia%20teknologi/Documents/simulator-nn/docs/superpowers/specs/2026-12-23-cnn-simulator-design.md)

## Global Constraints

- Windows environment (`x86_64-pc-windows-msvc`): run npm via `npm.cmd` (not `npm`, which hits PowerShell ExecutionPolicy on `npm.ps1`).
- Backend engine uses `f64` throughout; zero external ML crates; never panics on user input — returns HTTP `400` / `404` JSON `{ "code": "...", "error": "<pesan ramah Bahasa Indonesia>" }`.
- Backend listens on `127.0.0.1:3001` (overridable via `PORT`), enables CORS for Vite (`localhost:5173` / `127.0.0.1:5173`), and serves `../frontend/dist` (or `STATIC_DIR`) when present.
- All UI copy, controls, tooltips, dynamic *"Apa yang sedang terjadi?"* explanations, and API errors are in beginner-friendly **Bahasa Indonesia** — every ML term (*Kernel, Stride, Padding, Dilation, ReLU, Pooling, Softmax, Gradien, Backpropagation, Receptive Field, Residual*) has a plain-language gloss alongside it.
- Default UI theme is **Light Clean** matching the reference 2D convolution screenshot (white cards on `#f8fafc`, cobalt `#2563eb` active window, pastel mint positive / white zero / pastel rose negative cells, `tabular-nums`), with a header Light/Dark toggle.
- All training curves, gradients, MACs, and receptive field heatmaps are genuinely computed by the Rust engine — never hardcoded.

## Review Focus

1. **Diverging SGD weights (`NaN`/`Inf`) from high learning rate:** If `learning_rate` causes weights or loss to become non-finite during `/api/train/step`, roll back the step and return HTTP `400` (`NUMERICAL_INSTABILITY`) advising a smaller learning rate instead of corrupting the session. (Pinned in Task 3)
2. **Mid-stack spatial collapse in Lab 4 Receptive Field or Lab 2 Pooling:** When stacking layers shrinks feature map below the next layer's effective kernel size, return a clear layer-indexed Indonesian `400` error (`INVALID_DIMENSION`) without panicking. (Pinned in Task 2 & Task 4)
3. **Out-of-bounds `selected_cell` or step index after shrinking grid:** Backend clamps/validates `selected_cell` cleanly (or returns clear `400`), and frontend clamps active step index and `selected_cell` whenever output dimensions change. (Pinned in Task 4 & Task 6)
4. **Stale `session_id` after backend restart (`404 SESSION_NOT_FOUND`):** Backend returns structured `404` on unknown/evicted session; Lab 3 frontend detects `SESSION_NOT_FOUND` and auto-recovers or surfaces a one-click reset banner in Bahasa Indonesia. (Pinned in Task 3, Task 5 & Task 7)
5. **Extreme logits & all-negative ReLU (Dying ReLU):** Softmax subtracts `max(logit)` so logits like `[1000.0, 1001.0, 999.0]` stay finite and sum to `1.0`; all-negative pre-activations produce exact zero activations and finite zero gradients. (Pinned in Task 2 & Task 3)

---

### Task 1: Backend Scaffold, Tensor Core & Lab 1 Conv2D Engine

**Files:**
- Create: `backend/Cargo.toml`
- Create: `backend/src/lib.rs`
- Create: `backend/src/engine/mod.rs`
- Create: `backend/src/engine/tensor.rs`
- Create: `backend/src/engine/conv2d.rs`

**Interfaces:**
- Consumes: none (foundation crate)
- Produces:
  - `pub struct EngineError { pub code: &'static str, pub message: String, pub status: u16 }` (`INVALID_DIMENSION`, `INVALID_PARAM`, `SESSION_NOT_FOUND`, `NUMERICAL_INSTABILITY`)
  - `tensor::validate_matrix_2d(m: &[Vec<f64>], name: &str, min_size: usize, max_size: usize) -> Result<(usize, usize), EngineError>`
  - `tensor::pad_2d(input: &[Vec<f64>], padding: usize) -> Vec<Vec<f64>>`
  - `conv2d::Conv2DRequest`, `Conv2DResult`, `ConvStep`, `ConvTerm`
  - `conv2d::compute_conv2d(req: &Conv2DRequest) -> Result<Conv2DResult, EngineError>`

- [ ] **Step 1: Initialize `backend/Cargo.toml` and module stubs**

Create `backend/Cargo.toml` with package `cnn-simulator-backend` (edition `2021`), dependencies: `axum = "0.7"`, `tokio = { version = "1", features = ["rt-multi-thread", "macros", "net"] }`, `serde = { version = "1", features = ["derive"] }`, `serde_json = "1"`, `tower-http = { version = "0.5", features = ["cors", "fs"] }`; dev-dependencies: `tower = { version = "0.4", features = ["util"] }`, `http-body-util = "0.1"`. Export `pub mod engine;` in `backend/src/lib.rs`.

- [ ] **Step 2: Write failing unit tests in `backend/src/engine/conv2d.rs`**

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_vertical_edge_matches_screenshot() {
        let input = vec![
            vec![10.0, 10.0, 10.0, 0.0, 0.0],
            vec![10.0, 10.0, 10.0, 0.0, 0.0],
            vec![10.0, 10.0, 10.0, 0.0, 0.0],
            vec![10.0, 10.0, 10.0, 0.0, 0.0],
            vec![10.0, 10.0, 10.0, 0.0, 0.0],
        ];
        let kernel = vec![
            vec![1.0, 0.0, -1.0],
            vec![1.0, 0.0, -1.0],
            vec![1.0, 0.0, -1.0],
        ];
        let res = compute_conv2d(&Conv2DRequest {
            input, kernel, bias: 0.0, padding: 0, stride: 1, dilation: 1,
        }).unwrap();
        assert_eq!(res.output_shape, (3, 3));
        assert_eq!(res.output[0], vec![0.0, 30.0, 30.0]);
        assert_eq!(res.steps.len(), 9);
        assert_eq!(res.steps[0].total, 0.0);
        assert_eq!(res.steps[0].terms.len(), 9);
        assert_eq!(res.steps[1].total, 30.0);
    }

    #[test]
    fn padding_stride_dilation_output_shapes_and_values() {
        let input = vec![vec![1.0; 5]; 5];
        let kernel = vec![vec![1.0; 3]; 3];
        let padded = compute_conv2d(&Conv2DRequest {
            input: input.clone(), kernel: kernel.clone(), bias: 1.0,
            padding: 1, stride: 1, dilation: 1,
        }).unwrap();
        assert_eq!(padded.output_shape, (5, 5));
        assert_eq!(padded.output[0][0], 5.0); // 4 active ones + bias 1
        assert_eq!(padded.output[2][2], 10.0); // 9 active ones + bias 1

        let dilated = compute_conv2d(&Conv2DRequest {
            input, kernel, bias: 0.0, padding: 0, stride: 1, dilation: 2,
        }).unwrap();
        assert_eq!(dilated.effective_kernel, 5);
        assert_eq!(dilated.output_shape, (1, 1));
        assert_eq!(dilated.output[0][0], 9.0);
    }

    #[test]
    fn rejects_invalid_params_and_nan_without_panic() {
        let input = vec![vec![1.0; 5]; 5];
        let kernel = vec![vec![1.0; 3]; 3];
        assert_eq!(
            compute_conv2d(&Conv2DRequest { input: input.clone(), kernel: kernel.clone(), bias: 0.0, padding: 0, stride: 0, dilation: 1 }).unwrap_err().code,
            "INVALID_PARAM"
        );
        assert_eq!(
            compute_conv2d(&Conv2DRequest { input: input.clone(), kernel: kernel.clone(), bias: 0.0, padding: 0, stride: 1, dilation: 3 }).unwrap_err().code,
            "INVALID_PARAM"
        );
        let mut bad_input = input;
        bad_input[0][0] = f64::NAN;
        assert_eq!(
            compute_conv2d(&Conv2DRequest { input: bad_input, kernel, bias: 0.0, padding: 0, stride: 1, dilation: 1 }).unwrap_err().code,
            "INVALID_PARAM"
        );
    }
}
```

- [ ] **Step 3: Run test to verify failure**

Run: `cargo test --manifest-path backend/Cargo.toml engine::conv2d`
Expected: FAIL (unimplemented functions/types).

- [ ] **Step 4: Implement `EngineError`, `tensor.rs`, and `conv2d.rs`**

- `tensor.rs`: `EngineError` with helper constructors `invalid_param`, `invalid_dim`, `not_found`, `numerical`, `validate_finite`, `validate_matrix_2d` (rejects ragged rows, non-finite values, out-of-range sizes), `pad_2d`.
- `conv2d.rs`: validates input `3..=9`, square kernel `3` or `5`, `padding <= 2`, `stride` `1..=3`, `dilation` `1..=2`, finite bias; computes `effective_kernel = (k - 1) * dilation + 1`, checks `h + 2*p >= ek` and `w + 2*p >= ek`; returns `padded_input`, `output`, `output_shape`, `effective_kernel`, `formula_display` (concrete substitution string), and `steps: Vec<ConvStep>` with per-term `{ in_row: Option<usize>, in_col: Option<usize>, padded_row, padded_col, input_val, kernel_row, kernel_col, kernel_val, product, is_padding }`, `bias`, `total`, and a beginner-friendly Indonesian `insight` sentence explaining the step result (positive match / zero / negative).

- [ ] **Step 5: Run tests to verify pass**

Run: `cargo test --manifest-path backend/Cargo.toml`
Expected: PASS (all `conv2d` tests green).

---

### Task 2: Layers & Lab 2 Full Forward Pipeline Engine

**Files:**
- Create: `backend/src/engine/layers.rs`
- Create: `backend/src/engine/pipeline.rs`
- Modify: `backend/src/engine/mod.rs`

**Interfaces:**
- Consumes: `engine::tensor::{EngineError, pad_2d, validate_finite}`
- Produces:
  - `layers::{ActivationKind, PoolKind, PoolCellTrace, apply_activation_3d, pool_3d, flatten_3d, linear_forward, softmax}`
  - `pipeline::{FilterSpec, PipelineRequest, PipelineResult, run_pipeline}`

- [ ] **Step 1: Write failing unit tests in `backend/src/engine/pipeline.rs`**

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::layers::{softmax, ActivationKind, PoolKind};

    #[test]
    fn softmax_is_numerically_stable_for_extreme_logits() {
        let probs = softmax(&[1000.0, 1001.0, 999.0]);
        assert!(probs.iter().all(|p| p.is_finite() && *p >= 0.0));
        let sum: f64 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert!(probs[1] > probs[0] && probs[0] > probs[2]);
    }

    #[test]
    fn pipeline_grayscale_and_rgb_produce_valid_traces_and_predictions() {
        // 1-channel 6x6 vertical bar
        let mut ch = vec![vec![0.0; 6]; 6];
        for r in 0..6 { for c in 0..3 { ch[r][c] = 10.0; } }
        let filters = vec![
            FilterSpec { name: "Tepi Vertikal".into(), weights: vec![vec![vec![1.0,0.0,-1.0]; 3]], bias: 0.0 },
            FilterSpec { name: "Tepi Horizontal".into(), weights: vec![vec![vec![1.0,1.0,1.0], vec![0.0,0.0,0.0], vec![-1.0,-1.0,-1.0]]], bias: 0.0 },
        ];
        let res = run_pipeline(&PipelineRequest {
            channels: vec![ch.clone()], filters, padding: 0, stride: 1,
            activation: ActivationKind::Relu, leaky_alpha: 0.1,
            pool_type: PoolKind::Max, pool_size: 2, pool_stride: 2,
            fc_weights: None, fc_biases: None,
        }).unwrap();
        assert_eq!(res.conv_maps.len(), 2);
        assert_eq!(res.conv_maps[0].len(), 4);
        assert_eq!(res.pooled_maps[0].len(), 2);
        assert_eq!(res.flattened.len(), 8);
        assert_eq!(res.probabilities.len(), 3);
        assert!((res.probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert_eq!(res.pooled_traces[0][0][0].source_window.len(), 4);

        // 3-channel RGB 6x6
        let rgb_filter = FilterSpec {
            name: "Merah Vertikal".into(),
            weights: vec![vec![vec![1.0,0.0,-1.0]; 3], vec![vec![0.0;3];3], vec![vec![0.0;3];3]],
            bias: 0.0,
        };
        let rgb_res = run_pipeline(&PipelineRequest {
            channels: vec![ch, vec![vec![0.0;6];6], vec![vec![0.0;6];6]],
            filters: vec![rgb_filter], padding: 0, stride: 1,
            activation: ActivationKind::LeakyRelu, leaky_alpha: 0.1,
            pool_type: PoolKind::Avg, pool_size: 2, pool_stride: 2,
            fc_weights: None, fc_biases: None,
        }).unwrap();
        assert_eq!(rgb_res.conv_channel_contributions[0].len(), 3);
    }

    #[test]
    fn pipeline_rejects_pool_larger_than_feature_map_and_all_negative_relu() {
        // Feature map after 4x4 valid 3x3 stride 2 is 1x1 -> pool_size 2 must return INVALID_DIMENSION
        let err = run_pipeline(&PipelineRequest {
            channels: vec![vec![vec![1.0; 4]; 4]],
            filters: vec![FilterSpec { name: "F".into(), weights: vec![vec![vec![1.0;3];3]], bias: 0.0 }],
            padding: 0, stride: 2, activation: ActivationKind::Relu, leaky_alpha: 0.1,
            pool_type: PoolKind::Max, pool_size: 2, pool_stride: 2,
            fc_weights: None, fc_biases: None,
        }).unwrap_err();
        assert_eq!(err.code, "INVALID_DIMENSION");

        // All-negative pre-activation yields all-zero ReLU and valid uniform softmax
        let neg = run_pipeline(&PipelineRequest {
            channels: vec![vec![vec![1.0; 6]; 6]],
            filters: vec![FilterSpec { name: "Neg".into(), weights: vec![vec![vec![-1.0;3];3]], bias: 0.0 }],
            padding: 0, stride: 1, activation: ActivationKind::Relu, leaky_alpha: 0.1,
            pool_type: PoolKind::Max, pool_size: 2, pool_stride: 2,
            fc_weights: None, fc_biases: None,
        }).unwrap();
        assert!(neg.activated_maps[0].iter().flatten().all(|&v| v == 0.0));
        assert!(neg.probabilities.iter().all(|p| p.is_finite()));
    }
}
```

- [ ] **Step 2: Run test to verify failure**

Run: `cargo test --manifest-path backend/Cargo.toml engine::pipeline`
Expected: FAIL.

- [ ] **Step 3: Implement `layers.rs` and `pipeline.rs`**

- `layers.rs`: `apply_activation_3d` (ReLU / LeakyReLU), `pool_3d` (MaxPool returning winning `argmax_coord` & all window coords; AvgPool returning window coords & mean), `flatten_3d` returning `(Vec<f64>, Vec<FlattenOrigin>)`, `linear_forward`, numerically stable `softmax`.
- `pipeline.rs`: validates `channels` (`1` or `3` channels, uniform `4..=8` spatial size), `filters` (`1..=4`, each matching `C×3×3`), `padding <= 1`, `stride` `1..=2`, `pool_size == 2`, `pool_stride == 2`, checks conv output >= `pool_size`; computes per-channel conv contributions + sum + bias, activation, pooling with traces, flatten with origin map, deterministic preset FC weights for 3 classes (`Garis Vertikal`, `Garis Horizontal`, `Kotak / Pola Tengah`) when `fc_weights` omitted, logits, softmax, predicted class, and `layer_stats` (shape + parameter count per stage).

- [ ] **Step 4: Run tests to verify pass**

Run: `cargo test --manifest-path backend/Cargo.toml`
Expected: PASS.

---

### Task 3: Lab 3 Training & Backpropagation Engine (Mode A & Mode B)

**Files:**
- Create: `backend/src/engine/training.rs`
- Modify: `backend/src/engine/mod.rs`

**Interfaces:**
- Consumes: `engine::tensor::{EngineError, validate_finite}`, `engine::layers::softmax`
- Produces:
  - `training::{TrainMode, CreateSessionRequest, StepRequest, PredictRequest, TrainingSnapshot, PredictResult, SessionStore}`
  - `SessionStore::new(max_sessions: usize) -> Self` (default `32`)
  - `SessionStore::create_session(&mut self, req: CreateSessionRequest) -> Result<TrainingSnapshot, EngineError>`
  - `SessionStore::step(&mut self, req: StepRequest) -> Result<TrainingSnapshot, EngineError>`
  - `SessionStore::predict(&self, req: PredictRequest) -> Result<PredictResult, EngineError>`

- [ ] **Step 1: Write failing unit tests including numerical gradient checks in `backend/src/engine/training.rs`**

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_a_analytic_gradients_match_finite_differences() {
        let state = KernelMatchState::new("tepi_vertikal", 0.002, 42).unwrap();
        let eps = 1e-6;
        let eval = state.forward_and_backward();
        // Check d_kernel (3x3)
        for kr in 0..3 {
            for kc in 0..3 {
                let mut plus = state.clone();
                plus.kernel[kr][kc] += eps;
                let mut minus = state.clone();
                minus.kernel[kr][kc] -= eps;
                let num = (plus.loss_only() - minus.loss_only()) / (2.0 * eps);
                let ana = eval.d_kernel[kr][kc];
                let rel = (num - ana).abs() / (num.abs().max(ana.abs()).max(1e-8));
                assert!(rel < 1e-5, "dK[{kr},{kc}] num={num} ana={ana} rel={rel}");
            }
        }
        // Check d_input (5x5)
        for r in 0..5 {
            for c in 0..5 {
                let mut plus = state.clone();
                plus.input[r][c] += eps;
                let mut minus = state.clone();
                minus.input[r][c] -= eps;
                let num = (plus.loss_only() - minus.loss_only()) / (2.0 * eps);
                let ana = eval.d_input[r][c];
                let rel = (num - ana).abs() / (num.abs().max(ana.abs()).max(1e-8));
                assert!(rel < 1e-5, "dX[{r},{c}] num={num} ana={ana} rel={rel}");
            }
        }
    }

    #[test]
    fn mode_b_analytic_gradients_match_finite_differences() {
        let state = ClassifierState::new(0.1, 7);
        let eps = 1e-6;
        let grads = state.compute_batch_gradients();
        // Check all conv kernel weights (2x3x3) and FC weights (4x8)
        for f in 0..2 {
            for kr in 0..3 {
                for kc in 0..3 {
                    let mut plus = state.clone();
                    plus.kernels[f][kr][kc] += eps;
                    let mut minus = state.clone();
                    minus.kernels[f][kr][kc] -= eps;
                    let num = (plus.batch_loss() - minus.batch_loss()) / (2.0 * eps);
                    let ana = grads.d_kernels[f][kr][kc];
                    let rel = (num - ana).abs() / (num.abs().max(ana.abs()).max(1e-8));
                    assert!(rel < 1e-5, "dK[{f}][{kr},{kc}] num={num} ana={ana}");
                }
            }
        }
        for cls in 0..4 {
            for j in 0..8 {
                let mut plus = state.clone();
                plus.fc_weights[cls][j] += eps;
                let mut minus = state.clone();
                minus.fc_weights[cls][j] -= eps;
                let num = (plus.batch_loss() - minus.batch_loss()) / (2.0 * eps);
                let ana = grads.d_fc_weights[cls][j];
                let rel = (num - ana).abs() / (num.abs().max(ana.abs()).max(1e-8));
                assert!(rel < 1e-5, "dFC[{cls}][{j}] num={num} ana={ana}");
            }
        }
    }

    #[test]
    fn both_modes_converge_cleanly_and_guard_instability_and_sessions() {
        let mut store = SessionStore::new(2);
        // Mode A converges >80% loss drop in 25 steps
        let s1 = store.create_session(CreateSessionRequest {
            mode: TrainMode::KernelMatch, preset: Some("tepi_vertikal".into()),
            learning_rate: Some(0.002), seed: Some(42),
        }).unwrap();
        let initial_loss = s1.loss;
        let after = store.step(StepRequest {
            session_id: s1.session_id.clone(), steps: 25, learning_rate: None, sample_index: None,
        }).unwrap();
        assert!(after.loss < initial_loss * 0.2, "Mode A did not converge: {initial_loss} -> {}", after.loss);

        // Mode B reaches >= 90% accuracy within 50 steps & steps=0 switches sample without stepping
        let s2 = store.create_session(CreateSessionRequest {
            mode: TrainMode::Classifier, preset: None, learning_rate: Some(0.15), seed: Some(7),
        }).unwrap();
        let trained = store.step(StepRequest {
            session_id: s2.session_id.clone(), steps: 50, learning_rate: None, sample_index: Some(0),
        }).unwrap();
        assert!(trained.accuracy.unwrap() >= 0.90, "Mode B accuracy too low: {:?}", trained.accuracy);
        let inspected = store.step(StepRequest {
            session_id: s2.session_id.clone(), steps: 0, learning_rate: None, sample_index: Some(3),
        }).unwrap();
        assert_eq!(inspected.epoch, trained.epoch);

        // Session eviction when exceeding max_sessions=2
        let _s3 = store.create_session(CreateSessionRequest {
            mode: TrainMode::KernelMatch, preset: None, learning_rate: None, seed: Some(1),
        }).unwrap();
        let evicted = store.step(StepRequest {
            session_id: s1.session_id, steps: 1, learning_rate: None, sample_index: None,
        }).unwrap_err();
        assert_eq!(evicted.code, "SESSION_NOT_FOUND");

        // Diverging lr returns NUMERICAL_INSTABILITY without corrupting state
        let s_bad = store.create_session(CreateSessionRequest {
            mode: TrainMode::KernelMatch, preset: None, learning_rate: Some(2.0), seed: Some(9),
        }).unwrap();
        let div = store.step(StepRequest {
            session_id: s_bad.session_id, steps: 50, learning_rate: Some(2.0), sample_index: None,
        });
        assert!(div.is_err() && div.unwrap_err().code == "NUMERICAL_INSTABILITY");
    }
}
```

- [ ] **Step 2: Run test to verify failure**

Run: `cargo test --manifest-path backend/Cargo.toml engine::training`
Expected: FAIL.

- [ ] **Step 3: Implement `training.rs`**

- Deterministic `XorShift64` PRNG for reproducible weight init.
- **Mode A (`KernelMatchState`):** 5×5 input (`0`/`10` scaled cleanly or `0`/`1`? Use values `0.0`/`1.0` or `0.0`/`10.0`? Note: if input uses `0.0`/`10.0` like Lab 1, MSE gradients scale by `~100×`, so default `lr = 0.002` keeps SGD super smooth and prevents blow-up while letting users see familiar `0`/`10` values; document exact `lr` bounds `0.0001..=2.0` and rollback if any weight/loss becomes non-finite or `> 1e12`!). Include 4 secret kernel presets (`tepi_vertikal`, `tepi_horizontal`, `pertajam`, `deteksi_sudut`), full `d_kernel` term breakdown, `d_bias`, `d_input` (full conv with 180°-rotated kernel), and `kernel_before` / `kernel_after` snapshots.
- **Mode B (`ClassifierState`):** 12 clean, visually recognizable 6×6 patterns (4 classes: `Vertikal`, `Horizontal`, `Kotak`, `Silang` × 3 shifted/varied examples; values `0.0`/`1.0`). Architecture: `Conv2D(1→2, 3×3 valid) → ReLU → MaxPool(2×2, s=2) → Flatten(8) → FC(8→4) → Softmax + CE`. Full analytic batch backprop + SGD + `predict(input_6x6)` + `steps = 0` sample inspection + rollback on non-finite instability.
- `SessionStore`: `VecDeque<String>` insertion order + `HashMap<String, TrainerSession>` bounded to `max_sessions` (default 32), returning `404 SESSION_NOT_FOUND` for missing IDs and `400 INVALID_PARAM` if `predict` is called on a `kernel_match` session.

- [ ] **Step 4: Run tests to verify pass**

Run: `cargo test --manifest-path backend/Cargo.toml`
Expected: PASS (all gradient checks `< 1e-5`, convergence tests, instability guard, eviction test green).

---

### Task 4: Lab 4 Modern Architectures & Receptive Field Engine

**Files:**
- Create: `backend/src/engine/modern.rs`
- Modify: `backend/src/engine/mod.rs`

**Interfaces:**
- Consumes: `engine::tensor::{EngineError, validate_matrix_2d, pad_2d}`
- Produces:
  - `modern::{RfLayerKind, RfLayerSpec, ReceptiveFieldRequest, ReceptiveFieldResult, compute_receptive_field}`
  - `modern::{ConvCompareRequest, ConvCompareResult, compute_conv_compare}`
  - `modern::{ResidualRequest, ResidualResult, compute_residual}`

- [ ] **Step 1: Write failing unit tests in `backend/src/engine/modern.rs`**

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn receptive_field_handles_conv_maxpool2x2_and_dilation_accurately() {
        let res = compute_receptive_field(&ReceptiveFieldRequest {
            input_size: 9,
            layers: vec![
                RfLayerSpec { kind: RfLayerKind::Conv, kernel_size: 3, stride: 1, padding: 1, dilation: 1 },
                RfLayerSpec { kind: RfLayerKind::MaxPool, kernel_size: 2, stride: 2, padding: 0, dilation: 1 },
                RfLayerSpec { kind: RfLayerKind::Conv, kernel_size: 3, stride: 1, padding: 1, dilation: 1 },
            ],
            selected_cell: Some((1, 1)),
        }).unwrap();
        assert_eq!(res.final_output_size, 4);
        assert_eq!(res.layer_summaries[2].rf_size, 8);
        assert_eq!(res.layer_summaries[2].jump, 2);
        // Bounds for cell (1,1): conv3(p=1)->[0,2], pool2(s=2)->[0,5], conv3(p=1)->[-1,6] clamped to [0,6]
        assert_eq!(res.theoretical_bounds, Bounds { min_row: 0, max_row: 6, min_col: 0, max_col: 6 });
        assert!(res.effective_heatmap[3][3] > res.effective_heatmap[0][0]);

        // Dilated conv 3x3 (d=2) -> RF = 5
        let dil = compute_receptive_field(&ReceptiveFieldRequest {
            input_size: 9,
            layers: vec![RfLayerSpec { kind: RfLayerKind::Conv, kernel_size: 3, stride: 1, padding: 0, dilation: 2 }],
            selected_cell: None,
        }).unwrap();
        assert_eq!(dil.layer_summaries[0].rf_size, 5);
    }

    #[test]
    fn receptive_field_rejects_bad_layer_params_and_spatial_collapse() {
        // MaxPool with dilation > 1 rejected
        let err = compute_receptive_field(&ReceptiveFieldRequest {
            input_size: 9,
            layers: vec![RfLayerSpec { kind: RfLayerKind::MaxPool, kernel_size: 2, stride: 2, padding: 0, dilation: 2 }],
            selected_cell: None,
        }).unwrap_err();
        assert_eq!(err.code, "INVALID_PARAM");

        // Spatial collapse mid-stack rejected with clear layer error
        let err2 = compute_receptive_field(&ReceptiveFieldRequest {
            input_size: 7,
            layers: vec![
                RfLayerSpec { kind: RfLayerKind::Conv, kernel_size: 5, stride: 1, padding: 0, dilation: 1 },
                RfLayerSpec { kind: RfLayerKind::Conv, kernel_size: 5, stride: 1, padding: 0, dilation: 1 },
            ],
            selected_cell: None,
        }).unwrap_err();
        assert_eq!(err2.code, "INVALID_DIMENSION");
    }

    #[test]
    fn conv_compare_macs_and_residual_gradient_flow() {
        let cmp = compute_conv_compare(&ConvCompareRequest {
            height: 8, width: 8, in_channels: 16, out_channels: 32, kernel_size: 3, sample_input: None,
        }).unwrap();
        // Standard params: 3*3*16*32 + 32 = 4640; MACs: 8*8*3*3*16*32 = 294912
        assert_eq!(cmp.standard.macs, 294_912);
        // Depthwise separable MACs: 8*8*(3*3*16 + 16*32) = 64*(144+512) = 41984 (~7.02x faster)
        assert_eq!(cmp.depthwise_separable.macs, 41_984);
        assert!(cmp.depthwise_separable.speedup_ratio > 7.0);
        assert_eq!(cmp.sample_demo.depthwise_maps.len(), 3);

        let res = compute_residual(&ResidualRequest {
            input: vec![vec![2.0; 5]; 5], depth: 8, weight_scale: 0.5,
        }).unwrap();
        assert_eq!(res.gradient_flow.len(), 8);
        let earliest = &res.gradient_flow[0];
        assert!(earliest.residual_grad > earliest.plain_grad * 10.0);
    }
}
```

- [ ] **Step 2: Run test to verify failure**

Run: `cargo test --manifest-path backend/Cargo.toml engine::modern`
Expected: FAIL.

- [ ] **Step 3: Implement `modern.rs`**

- `compute_receptive_field`: validates `input_size` `7..=15`, `layers` `1..=6`, per-kind `kernel_size`/`dilation` (`conv`: `k ∈ {1,3,5}, d ∈ {1,2,3}`; `maxpool`: `k ∈ {2,3}, d == 1`), `stride ∈ {1,2}`, `padding ∈ {0,1,2}`; tracks spatial sizes checking collapse at every layer; computes `RF_l`, `jump_l`, exact backward interval propagation (`min_prev = min_cur * s - p`, `max_prev = max_cur * s + k_eff - 1 - p`, clamped to `[0, input_size - 1]`), and uniform unit-weight backward pass normalized to `[0, 1]` for `effective_heatmap`. Clamps default/provided `selected_cell` safely or returns `INVALID_PARAM` if explicitly out of bounds (wait: clamping `selected_cell` when out-of-bounds vs error — better: clamp silently when `selected_cell` exceeds `final_output_size - 1` so UI layer-editing never flashes transient errors while shrinking!).
- `compute_conv_compare`: validates `height`/`width` `4..=64`, `in_channels` `1..=128`, `out_channels` `1..=256`, `kernel_size ∈ {3,5}`; computes exact params & MACs with *same padding* for Standard Conv, 1×1 Pointwise, Depthwise Separable (`depthwise + pointwise`), plus runs real same-padded demo convolutions on a 3×5×5 sample tensor.
- `compute_residual`: validates `5×5` finite input, `depth` `1..=12`, `weight_scale` `0.2..=1.5`; runs real `5×5` same-padded 2-conv residual block (`x → Conv1 → ReLU → Conv2 = F(x) → F(x)+x → ReLU`) alongside `plain_out = ReLU(F(x))`, and computes backward gradient magnitude per block (`1..=depth`) comparing Plain ($\prod w$) vs Residual ($\prod (1 + w)$ or normalized stable skip path using `1.0 + 0.5 * w` with real per-layer derivative norms) so users see both vanishing gradient (`w < 1`) and gradient retention via the identity `+1` shortcut!

- [ ] **Step 4: Run tests to verify pass**

Run: `cargo test --manifest-path backend/Cargo.toml`
Expected: PASS.

---

### Task 5: Axum HTTP API Server, Validation & Static Serving

**Files:**
- Create: `backend/src/api.rs`
- Create: `backend/src/main.rs`
- Modify: `backend/src/lib.rs`
- Create: `backend/tests/http_api.rs`

**Interfaces:**
- Consumes: all `engine::*` modules from Tasks 1–4
- Produces:
  - `api::build_router(state: AppState, static_dir: Option<PathBuf>) -> axum::Router`
  - HTTP endpoints:
    - `GET /api/health`
    - `POST /api/conv2d`
    - `POST /api/pipeline/forward`
    - `POST /api/train/session`
    - `POST /api/train/step`
    - `POST /api/train/predict`
    - `POST /api/modern/receptive-field`
    - `POST /api/modern/conv-compare`
    - `POST /api/modern/residual`

- [ ] **Step 1: Write failing integration tests in `backend/tests/http_api.rs`**

Test via `tower::ServiceExt::oneshot`:
- `GET /api/health` returns `200` with `engine == "rust-cnn"`.
- `POST /api/conv2d` valid payload returns `200` and expected `output`; invalid `stride: 0` returns `400` with `{ "code": "INVALID_PARAM", "error": ... }`.
- `POST /api/pipeline/forward` valid payload returns `200` with 3 probabilities summing to 1.
- `POST /api/train/session` → `POST /api/train/step` → `POST /api/train/predict` happy flow returns `200`; unknown `session_id` returns `404` with `code == "SESSION_NOT_FOUND"`.
- `POST /api/modern/receptive-field`, `/api/modern/conv-compare`, `/api/modern/residual` return `200`.

- [ ] **Step 2: Run integration tests to verify failure**

Run: `cargo test --manifest-path backend/Cargo.toml --test http_api`
Expected: FAIL.

- [ ] **Step 3: Implement `backend/src/api.rs` and `backend/src/main.rs`**

- `api.rs`: `AppState { sessions: Arc<RwLock<SessionStore>> }`, `IntoResponse` for `EngineError` mapping status `400`/`404` to JSON `{ "code", "error" }`, all 9 handlers, permissive localhost CORS (`tower_http::cors::CorsLayer`), optional `ServeDir` + `ServeFile(index.html)` fallback when `static_dir` exists.
- `main.rs`: reads `PORT` (default `3001`) and `STATIC_DIR` (default `../frontend/dist` if directory exists), binds `127.0.0.1:{port}`, prints startup banner in Bahasa Indonesia.

- [ ] **Step 4: Run full Rust test suite**

Run: `cargo test --manifest-path backend/Cargo.toml`
Expected: PASS (unit + integration tests all green).

---

### Task 6: Frontend Scaffold, Design System, Typed Client & Lab 1 (Dasar Konvolusi 2D)

**Files:**
- Create: `frontend/package.json`, `frontend/tsconfig.json`, `frontend/vite.config.ts`, `frontend/index.html`
- Create: `frontend/src/main.tsx`, `frontend/src/App.tsx`
- Create: `frontend/src/styles/tokens.css`, `frontend/src/styles/global.css`
- Create: `frontend/src/types/cnn.ts`, `frontend/src/api/client.ts`
- Create: `frontend/src/components/MatrixGrid.tsx`, `frontend/src/components/LearningBanner.tsx`, `frontend/src/components/FormulaCard.tsx`
- Create: `frontend/src/labs/BasicConvLab.tsx`

**Interfaces:**
- Consumes: Rust API endpoints from Task 5 (proxied via Vite `/api` -> `http://127.0.0.1:3001` during dev)
- Produces:
  - Reusable UI primitives (`MatrixGrid`, `LearningBanner`, `FormulaCard`)
  - Typed API functions (`api.health`, `api.conv2d`, `api.pipelineForward`, `api.createTrainSession`, `api.trainStep`, `api.trainPredict`, `api.receptiveField`, `api.convCompare`, `api.residual`)
  - Complete interactive `BasicConvLab` matching the user's reference screenshot + Padding/Stride/Dilation + beginner-friendly Bahasa Indonesia explanations.

- [ ] **Step 1: Scaffold `frontend/` with Vite + React + TypeScript**

Create `frontend/package.json` (`react`, `react-dom`, devDeps `vite`, `@vitejs/plugin-react`, `typescript`, `@types/react`, `@types/react-dom`), `tsconfig.json` (`strict: true`), `vite.config.ts` (proxy `/api` to `http://127.0.0.1:3001`), `index.html` (Indonesian title `Simulator CNN Interaktif — Dasar hingga Advanced`, clean Inter/JetBrains Mono font fallback stack). Install packages via `npm.cmd install` in `frontend/`.

- [ ] **Step 2: Implement design tokens, global styles, types, and API client**

- `tokens.css` & `global.css`: Light Clean default matching screenshot (`--bg: #f8fafc`, `--card: #ffffff`, `--accent: #2563eb`, `--pos-bg: #dcfce7`, `--neg-bg: #fce7f3`, `--zero-bg: #f1f5f9`, `font-variant-numeric: tabular-nums`) + `[data-theme="dark"]` Dark Studio theme with crisp contrast.
- `types/cnn.ts` & `api/client.ts`: Strict TypeScript interfaces matching all Rust DTOs, typed `ApiError` carrying `code` and friendly Indonesian `message`.

- [ ] **Step 3: Implement shared components (`MatrixGrid`, `LearningBanner`, `FormulaCard`) and `App.tsx`**

- `MatrixGrid`: clickable/editable numeric grid with optional sliding-window highlight cells, padding badge styling (`P=0`), positive/zero/negative color tinting or intensity heatmap, and hover callbacks.
- `LearningBanner`: friendly *"Apa yang sedang terjadi?"* callout box with plain-Indonesian explanation & glossary tooltips.
- `App.tsx`: Header with title, live Rust backend status indicator, Light/Dark toggle, and 4 progressive lab tabs (`1. Dasar Konvolusi`, `2. Pipeline Forward`, `3. Training & Backprop`, `4. Arsitektur Modern`), placeholder wrappers for Labs 2–4 until Tasks 7–8.

- [ ] **Step 4: Implement `BasicConvLab.tsx`**

- Opens directly on 5×5 `Batas Vertikal` + 3×3 `Tepi Vertikal` (exact reference layout).
- Click input cell toggles `0 ↔ 10`; editable kernel cells; click any output cell jumps directly to that step; blue highlight frame tracks active receptive cells (including dilated spacing and padded border cells).
- `Rincian Perkalian Elemen` card shows `Langkah X / N · Output[r, c]`, all elementwise equations, `Total = ...`, and dynamic Indonesian insight.
- Playback bar (`< Sebelumnya`, `▷ Putar Otomatis` / `❚❚ Jeda`, `Berikutnya >`), Input presets (`Batas Vertikal`, `Batas Horizontal`, `Kotak di Tengah`, `Diagonal`), Kernel presets (`Tepi Vertikal`, `Tepi Horizontal`, `Pertajam`, `Blur Rata`), and inline **Padding (0–2), Stride (1–3), Dilation (1–2)** controls with plain-Indonesian descriptions and live output-size formula. Clamps active step safely whenever output dimensions shrink.

- [ ] **Step 5: Verify TypeScript & Vite build**

Run (in `frontend/`): `npx.cmd tsc --noEmit; npm.cmd run build`
Expected: 0 TypeScript errors, `dist/` built cleanly.

---

### Task 7: Lab 2 (Pipeline Forward Pass) & Lab 3 (Training & Backpropagation)

**Files:**
- Create: `frontend/src/components/LossChart.tsx`
- Create: `frontend/src/labs/PipelineLab.tsx`
- Create: `frontend/src/labs/TrainingLab.tsx`
- Modify: `frontend/src/App.tsx`

**Interfaces:**
- Consumes: `api/*`, `types/cnn.ts`, `MatrixGrid`, `LearningBanner`, `FormulaCard` from Task 6
- Produces: Complete `PipelineLab`, `TrainingLab`, and reusable SVG `LossChart`.

- [ ] **Step 1: Implement `LossChart.tsx`**

Clean responsive SVG line chart plotting `loss` (and optional `accuracy` 0–100%) over epochs with hoverable data points, clear Indonesian axis labels, and empty-state handling.

- [ ] **Step 2: Implement `PipelineLab.tsx`**

- Mode toggle: `Grayscale (1 Channel)` vs `RGB (3 Channel)` with click-to-toggle 6×6 input presets (`Garis Vertikal`, `Garis Horizontal`, `Kotak Tengah`).
- Controls with plain-Indonesian glosses: Pilih filter aktif (`Tepi Vertikal`, `Tepi Horizontal`, `Deteksi Kotak`), Padding (`0`/`1`), Aktivasi (`ReLU` vs `Leaky ReLU`), Pooling (`MaxPool 2×2` vs `AvgPool 2×2`).
- Connected visual pipeline stages: `Input` → `Conv2D` → `Aktivasi` → `Pooling` → `Flatten` → `Fully Connected & Softmax` (probability bars with winning class highlight).
- Clicking any cell in Conv, Activation, Pooling, or Flatten highlights its exact upstream source cells (including MaxPool winning cell & RGB per-channel breakdown) and updates the plain-Indonesian *"Apa yang sedang terjadi?"* explanation + arithmetic breakdown below.

- [ ] **Step 3: Implement `TrainingLab.tsx`**

- 2-mode switcher:
  1. **Mode 1 — Belajar 1 Kernel (Paling Mudah Dipahami):** Shows `Input 5×5`, `Kernel Saat Ini 3×3`, `Prediksi` vs `Target`, `Error`, `Gradien dL/dK`, `Gradien Input dL/dX`, and an explicit visual update equation **`K_baru = K_lama − η × dL/dK`** after every step! Preset selector (`Tepi Vertikal`, `Tepi Horizontal`, `Pertajam`, `Deteksi Sudut`).
  2. **Mode 2 — Mini-CNN Classifier (End-to-End):** Shows the 12 built-in 6×6 dataset thumbnails (clickable via `steps: 0` to inspect any sample's forward feature maps & prediction without advancing epochs), live evolution of both 3×3 kernels + their gradients, live `LossChart` (Loss + Akurasi %), and an interactive **Kanvas Uji 6×6** where the user draws their own pattern and clicks *"Prediksi Gambarku"* (`/api/train/predict`) to test the trained CNN live!
- Controls: Learning rate slider (`η`) with beginner tip, `1 Langkah`, `+10 Langkah`, `Latih Otomatis` / `Jeda`, `Reset`.
- Graceful recovery: if backend returns `SESSION_NOT_FOUND` (e.g., server restarted), automatically offer/trigger fresh session creation with a friendly Indonesian notice; if `NUMERICAL_INSTABILITY`, display clear Indonesian warning advising a smaller learning rate.

- [ ] **Step 4: Wire Labs 2 & 3 in `App.tsx` and verify build**

Run (in `frontend/`): `npx.cmd tsc --noEmit; npm.cmd run build`
Expected: 0 TypeScript errors, `dist/` built cleanly.

---

### Task 8: Lab 4 (Arsitektur Modern & Receptive Field), Docs & End-to-End Verification

**Files:**
- Create: `frontend/src/labs/ModernLab.tsx`
- Modify: `frontend/src/App.tsx`
- Create: `README.md`

**Interfaces:**
- Consumes: `api.receptiveField`, `api.convCompare`, `api.residual`, `MatrixGrid`, `LearningBanner`, `FormulaCard`
- Produces: Complete `ModernLab` (3 sub-tabs), Indonesian `README.md`, and verified single-binary / dev-mode app.

- [ ] **Step 1: Implement `ModernLab.tsx` with 3 beginner-friendly sub-tabs**

1. **Receptive Field Explorer:** Interactive layer stack builder (preset stacks like *2× Conv 3×3*, *Conv + MaxPool 2×2 + Conv*, *Dilated Conv d=2* + add/remove layer controls enforcing valid kernel/dilation per kind), clickable Output grid, side-by-side Input grid showing both the dashed theoretical RF bounding box AND the normalized Effective Receptive Field heatmap, plus step-by-step Indonesian RF & jump table. Clamps `selected_cell` when stack shrinks and shows friendly error if stack collapses spatially.
2. **1×1 & Depthwise Separable Conv:** Sliders for `H/W`, `C_in`, `C_out`, `Kernel (3×3 / 5×5)` with visual comparison bars for Parameters & MACs, exact Indonesian formulas, speedup badge (e.g. `~7.5× lebih ringan`), and the real 3×5×5 numerical walkthrough showing how Depthwise separates spatial filtering from Pointwise 1×1 channel mixing.
3. **Residual / Skip Connection ($F(x) + x$):** Editable 5×5 input passing through a real visual `x → Conv1 → ReLU → Conv2 = F(x) → + x (Jalur Pintas) → ReLU` diagram alongside `Plain ReLU(F(x))`, plus `Kedalaman Layer (1–12)` and `Skala Bobot (0.2–1.5)` sliders driving an SVG chart comparing Plain vs Residual gradient magnitude across depth with plain-Indonesian explanation of *vanishing gradient*.

- [ ] **Step 2: Wire Lab 4 in `App.tsx` and write concise Indonesian `README.md`**

Include clear commands for running in dev mode (`cargo run` + `npm.cmd run dev`), production single-server mode (`npm.cmd run build` then `cargo run` -> open `http://127.0.0.1:3001`), and running tests (`cargo test`).

- [ ] **Step 3: Full verification suite (Rust + TypeScript + Live Browser E2E)**

1. Run `cargo test --manifest-path backend/Cargo.toml` — verify all unit, gradient-check, convergence, and HTTP integration tests pass.
2. Run `npx.cmd tsc --noEmit` and `npm.cmd run build` in `frontend/` — verify clean build into `frontend/dist`.
3. Start `backend` serving `frontend/dist` and verify all 4 labs live in browser (checking rendered UI, Light/Dark toggle, Lab 1 stepping, Lab 2 RGB pipeline click-trace, Lab 3 Mode A & Mode B training + custom draw predict, Lab 4 all 3 sub-tabs, and zero console/network errors).
