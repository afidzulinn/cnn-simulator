use std::collections::{HashMap, VecDeque};

use serde::{Deserialize, Serialize};

use super::layers::softmax;
use super::tensor::{clean_zero, validate_finite, validate_matrix_2d, EngineError};

const WEIGHT_EXPLOSION_LIMIT: f64 = 1e8;
const LOSS_EXPLOSION_LIMIT: f64 = 1e12;
const MAX_HISTORY_LEN: usize = 300;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainMode {
    KernelMatch,
    Classifier,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CreateSessionRequest {
    pub mode: TrainMode,
    pub preset: Option<String>,
    pub learning_rate: Option<f64>,
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct StepRequest {
    pub session_id: String,
    #[serde(default = "default_one")]
    pub steps: usize,
    pub learning_rate: Option<f64>,
    pub sample_index: Option<usize>,
}

fn default_one() -> usize {
    1
}

#[derive(Debug, Clone, Deserialize)]
pub struct PredictRequest {
    pub session_id: String,
    pub input: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct HistoryPoint {
    pub epoch: usize,
    pub loss: f64,
    pub accuracy: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct KernelMatchView {
    pub preset: String,
    pub preset_label: String,
    pub input: Vec<Vec<f64>>,
    pub target_kernel: Vec<Vec<f64>>,
    pub target_output: Vec<Vec<f64>>,
    pub kernel: Vec<Vec<f64>>,
    pub kernel_before: Vec<Vec<f64>>,
    pub bias: f64,
    pub bias_before: f64,
    pub prediction: Vec<Vec<f64>>,
    pub error_map: Vec<Vec<f64>>,
    pub d_out: Vec<Vec<f64>>,
    pub d_kernel: Vec<Vec<f64>>,
    pub d_kernel_last_step: Vec<Vec<f64>>,
    pub d_bias: f64,
    pub d_input: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SamplePreview {
    pub index: usize,
    pub label: String,
    pub class_idx: usize,
    pub input: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SampleTrace {
    pub sample_index: usize,
    pub true_class: usize,
    pub true_label: String,
    pub predicted_class: usize,
    pub predicted_label: String,
    pub input: Vec<Vec<f64>>,
    pub conv_maps: Vec<Vec<Vec<f64>>>,
    pub relu_maps: Vec<Vec<Vec<f64>>>,
    pub pool_maps: Vec<Vec<Vec<f64>>>,
    pub probabilities: Vec<f64>,
    pub d_input: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClassifierView {
    pub class_labels: Vec<String>,
    pub kernels: Vec<Vec<Vec<f64>>>,
    pub kernels_before: Vec<Vec<Vec<f64>>>,
    pub conv_biases: Vec<f64>,
    pub d_kernels: Vec<Vec<Vec<f64>>>,
    pub d_kernels_last_step: Vec<Vec<Vec<f64>>>,
    pub fc_weights: Vec<Vec<f64>>,
    pub fc_biases: Vec<f64>,
    pub d_fc_weights: Vec<Vec<f64>>,
    pub dataset: Vec<SamplePreview>,
    pub sample_trace: SampleTrace,
}

#[derive(Debug, Clone, Serialize)]
pub struct TrainingSnapshot {
    pub session_id: String,
    pub mode: TrainMode,
    pub epoch: usize,
    pub learning_rate: f64,
    pub loss: f64,
    pub accuracy: Option<f64>,
    pub history: Vec<HistoryPoint>,
    pub insight: String,
    pub kernel_match: Option<KernelMatchView>,
    pub classifier: Option<ClassifierView>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PredictResult {
    pub input: Vec<Vec<f64>>,
    pub conv_maps: Vec<Vec<Vec<f64>>>,
    pub relu_maps: Vec<Vec<Vec<f64>>>,
    pub pool_maps: Vec<Vec<Vec<f64>>>,
    pub logits: Vec<f64>,
    pub probabilities: Vec<f64>,
    pub class_labels: Vec<String>,
    pub predicted_class: usize,
    pub predicted_label: String,
    pub insight: String,
}

#[derive(Clone)]
struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        let s = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
        Self { state: s }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Uniform float in [-scale, scale]
    fn next_signed(&mut self, scale: f64) -> f64 {
        let u = (self.next_u64() as f64) / (u64::MAX as f64);
        (u * 2.0 - 1.0) * scale
    }
}

fn conv_valid_3x3(input: &[Vec<f64>], kernel: &[Vec<f64>], bias: f64) -> Vec<Vec<f64>> {
    let h = input.len();
    let w = input[0].len();
    let out_h = h - 2;
    let out_w = w - 2;
    let mut out = vec![vec![0.0; out_w]; out_h];
    for r in 0..out_h {
        for c in 0..out_w {
            let mut sum = bias;
            for kr in 0..3 {
                for kc in 0..3 {
                    sum += input[r + kr][c + kc] * kernel[kr][kc];
                }
            }
            out[r][c] = clean_zero(sum);
        }
    }
    out
}

fn preset_kernel_match(preset: &str) -> Result<(&'static str, Vec<Vec<f64>>, Vec<Vec<f64>>), EngineError> {
    // Rich 5x5 input with edges in multiple orientations so SGD identifies kernel weights clearly.
    let input = vec![
        vec![10.0, 10.0, 10.0, 0.0, 0.0],
        vec![10.0, 10.0, 5.0, 0.0, 0.0],
        vec![10.0, 5.0, 10.0, 0.0, 5.0],
        vec![0.0, 0.0, 10.0, 10.0, 10.0],
        vec![0.0, 5.0, 10.0, 10.0, 0.0],
    ];
    match preset {
        "tepi_vertikal" => Ok((
            "Deteksi Tepi Vertikal",
            input,
            vec![
                vec![1.0, 0.0, -1.0],
                vec![1.0, 0.0, -1.0],
                vec![1.0, 0.0, -1.0],
            ],
        )),
        "tepi_horizontal" => Ok((
            "Deteksi Tepi Horizontal",
            input,
            vec![
                vec![1.0, 1.0, 1.0],
                vec![0.0, 0.0, 0.0],
                vec![-1.0, -1.0, -1.0],
            ],
        )),
        "pertajam" => Ok((
            "Pertajam (Sharpen)",
            input,
            vec![
                vec![0.0, -1.0, 0.0],
                vec![-1.0, 5.0, -1.0],
                vec![0.0, -1.0, 0.0],
            ],
        )),
        "deteksi_sudut" => Ok((
            "Deteksi Sudut / Diagonal",
            input,
            vec![
                vec![1.0, 0.0, -1.0],
                vec![0.0, 2.0, 0.0],
                vec![-1.0, 0.0, 1.0],
            ],
        )),
        other => Err(EngineError::invalid_param(format!(
            "Preset '{other}' tidak dikenal. Pilih: tepi_vertikal, tepi_horizontal, pertajam, atau deteksi_sudut."
        ))),
    }
}

#[derive(Clone)]
struct KernelMatchState {
    preset: String,
    preset_label: String,
    input: Vec<Vec<f64>>,
    target_kernel: Vec<Vec<f64>>,
    target_output: Vec<Vec<f64>>,
    kernel: Vec<Vec<f64>>,
    kernel_before: Vec<Vec<f64>>,
    bias: f64,
    bias_before: f64,
    d_kernel_last_step: Vec<Vec<f64>>,
    learning_rate: f64,
    epoch: usize,
    history: Vec<HistoryPoint>,
}

struct KernelMatchEval {
    prediction: Vec<Vec<f64>>,
    error_map: Vec<Vec<f64>>,
    d_out: Vec<Vec<f64>>,
    d_kernel: Vec<Vec<f64>>,
    d_bias: f64,
    d_input: Vec<Vec<f64>>,
    loss: f64,
}

impl KernelMatchState {
    fn new(preset: &str, lr: f64, seed: u64) -> Result<Self, EngineError> {
        let (label, input, target_kernel) = preset_kernel_match(preset)?;
        let target_output = conv_valid_3x3(&input, &target_kernel, 0.0);
        let mut rng = XorShift64::new(seed);
        let mut kernel = vec![vec![0.0; 3]; 3];
        for row in kernel.iter_mut() {
            for w in row.iter_mut() {
                *w = (rng.next_signed(0.5) * 100.0).round() / 100.0;
            }
        }
        let bias = 0.0;
        let mut state = Self {
            preset: preset.to_string(),
            preset_label: label.to_string(),
            input,
            target_kernel,
            target_output,
            kernel_before: kernel.clone(),
            kernel,
            bias,
            bias_before: bias,
            d_kernel_last_step: vec![vec![0.0; 3]; 3],
            learning_rate: lr,
            epoch: 0,
            history: Vec::new(),
        };
        let eval = state.forward_and_backward();
        state.history.push(HistoryPoint {
            epoch: 0,
            loss: eval.loss,
            accuracy: None,
        });
        Ok(state)
    }

    #[cfg(test)]
    fn loss_only(&self) -> f64 {
        self.forward_and_backward().loss
    }

    fn forward_and_backward(&self) -> KernelMatchEval {
        let prediction = conv_valid_3x3(&self.input, &self.kernel, self.bias);
        let mut error_map = vec![vec![0.0; 3]; 3];
        let mut d_out = vec![vec![0.0; 3]; 3];
        let mut sum_sq = 0.0;
        let n = 9.0;

        for r in 0..3 {
            for c in 0..3 {
                let err = prediction[r][c] - self.target_output[r][c];
                error_map[r][c] = clean_zero(err);
                d_out[r][c] = clean_zero((2.0 / n) * err);
                sum_sq += err * err;
            }
        }
        let loss = sum_sq / n;

        let mut d_kernel = vec![vec![0.0; 3]; 3];
        let mut d_bias = 0.0;
        let mut d_input = vec![vec![0.0; 5]; 5];

        for r in 0..3 {
            for c in 0..3 {
                let g = d_out[r][c];
                d_bias += g;
                for kr in 0..3 {
                    for kc in 0..3 {
                        d_kernel[kr][kc] += g * self.input[r + kr][c + kc];
                        d_input[r + kr][c + kc] += g * self.kernel[kr][kc];
                    }
                }
            }
        }

        for row in d_kernel.iter_mut() {
            for v in row.iter_mut() {
                *v = clean_zero(*v);
            }
        }
        for row in d_input.iter_mut() {
            for v in row.iter_mut() {
                *v = clean_zero(*v);
            }
        }

        KernelMatchEval {
            prediction,
            error_map,
            d_out,
            d_kernel,
            d_bias: clean_zero(d_bias),
            d_input,
            loss,
        }
    }

    fn step_once(&mut self) -> Result<(), EngineError> {
        let eval = self.forward_and_backward();
        self.kernel_before = self.kernel.clone();
        self.bias_before = self.bias;
        self.d_kernel_last_step = eval.d_kernel.clone();

        for kr in 0..3 {
            for kc in 0..3 {
                let next_w = self.kernel[kr][kc] - self.learning_rate * eval.d_kernel[kr][kc];
                if !next_w.is_finite() || next_w.abs() > WEIGHT_EXPLOSION_LIMIT {
                    return Err(EngineError::numerical(
                        "Bobot kernel meledak (tidak stabil) karena learning rate terlalu besar. Coba turunkan nilai learning rate (misalnya 0.002).",
                    ));
                }
                self.kernel[kr][kc] = clean_zero(next_w);
            }
        }
        let next_b = self.bias - self.learning_rate * eval.d_bias;
        if !next_b.is_finite() || next_b.abs() > WEIGHT_EXPLOSION_LIMIT {
            return Err(EngineError::numerical(
                "Nilai bias meledak karena learning rate terlalu besar. Turunkan learning rate lalu coba lagi.",
            ));
        }
        self.bias = clean_zero(next_b);

        let after_eval = self.forward_and_backward();
        if !after_eval.loss.is_finite() || after_eval.loss > LOSS_EXPLOSION_LIMIT {
            return Err(EngineError::numerical(
                "Loss melonjak tak terkendali karena learning rate terlalu besar. Turunkan learning rate lalu ulangi langkah ini.",
            ));
        }
        self.epoch += 1;
        if self.history.len() >= MAX_HISTORY_LEN {
            self.history.remove(0);
        }
        self.history.push(HistoryPoint {
            epoch: self.epoch,
            loss: after_eval.loss,
            accuracy: None,
        });
        Ok(())
    }

    fn snapshot(&self, session_id: String) -> TrainingSnapshot {
        let eval = self.forward_and_backward();
        let insight = if self.epoch == 0 {
            format!(
                "Epoch 0 (belum dilatih): kernel masih acak sehingga MSE Loss = {:.2}. Klik \"1 Langkah Update\" untuk melihat bagaimana gradien menggeser bobot mendekati target '{}'.",
                eval.loss, self.preset_label
            )
        } else if eval.loss < 1.0 {
            format!(
                "Epoch {}: mantap! MSE Loss sudah sangat kecil ({:.4}). Kernel berhasil belajar meniru pola '{}' hampir sempurna.",
                self.epoch, eval.loss, self.preset_label
            )
        } else {
            format!(
                "Epoch {}: bobot diperbarui memakai K_baru = K_lama − {:.4} × dL/dK. MSE Loss saat ini = {:.2}. Lanjutkan latihan untuk melihat error makin mengecil.",
                self.epoch, self.learning_rate, eval.loss
            )
        };

        TrainingSnapshot {
            session_id,
            mode: TrainMode::KernelMatch,
            epoch: self.epoch,
            learning_rate: self.learning_rate,
            loss: eval.loss,
            accuracy: None,
            history: self.history.clone(),
            insight,
            kernel_match: Some(KernelMatchView {
                preset: self.preset.clone(),
                preset_label: self.preset_label.clone(),
                input: self.input.clone(),
                target_kernel: self.target_kernel.clone(),
                target_output: self.target_output.clone(),
                kernel: self.kernel.clone(),
                kernel_before: self.kernel_before.clone(),
                bias: self.bias,
                bias_before: self.bias_before,
                prediction: eval.prediction,
                error_map: eval.error_map,
                d_out: eval.d_out,
                d_kernel: eval.d_kernel,
                d_kernel_last_step: self.d_kernel_last_step.clone(),
                d_bias: eval.d_bias,
                d_input: eval.d_input,
            }),
            classifier: None,
        }
    }
}

fn class_labels() -> Vec<String> {
    vec![
        "Vertikal".to_string(),
        "Horizontal".to_string(),
        "Kotak".to_string(),
        "Silang".to_string(),
    ]
}

fn build_mini_dataset() -> Vec<(usize, String, Vec<Vec<f64>>)> {
    let mut items = Vec::with_capacity(12);

    // Class 0: Vertikal (3 variations)
    for (i, cols) in [(1, [1usize, 2]), (2, [2, 3]), (3, [3, 4])] {
        let mut g = vec![vec![0.0; 6]; 6];
        for r in 0..6 {
            g[r][cols[0]] = 1.0;
            g[r][cols[1]] = 1.0;
        }
        items.push((0, format!("Vertikal #{i}"), g));
    }

    // Class 1: Horizontal (3 variations)
    for (i, rows) in [(1, [1usize, 2]), (2, [2, 3]), (3, [3, 4])] {
        let mut g = vec![vec![0.0; 6]; 6];
        for c in 0..6 {
            g[rows[0]][c] = 1.0;
            g[rows[1]][c] = 1.0;
        }
        items.push((1, format!("Horizontal #{i}"), g));
    }

    // Class 2: Kotak (3 variations)
    let boxes = [(1usize, 4usize), (0, 4), (1, 5)];
    for (idx, (lo, hi)) in boxes.into_iter().enumerate() {
        let mut g = vec![vec![0.0; 6]; 6];
        for r in lo..=hi {
            for c in lo..=hi {
                if r == lo || r == hi || c == lo || c == hi {
                    g[r][c] = 1.0;
                }
            }
        }
        items.push((2, format!("Kotak #{}", idx + 1), g));
    }

    // Class 3: Silang / X (3 variations)
    let mut x1 = vec![vec![0.0; 6]; 6];
    for i in 0..6 {
        x1[i][i] = 1.0;
        x1[i][5 - i] = 1.0;
    }
    items.push((3, "Silang #1".into(), x1));

    let mut x2 = vec![vec![0.0; 6]; 6];
    for i in 1..5 {
        x2[i][i] = 1.0;
        x2[i][5 - i] = 1.0;
    }
    x2[0][0] = 1.0;
    x2[5][5] = 1.0;
    items.push((3, "Silang #2".into(), x2));

    let mut x3 = vec![vec![0.0; 6]; 6];
    for i in 0..6 {
        x3[i][i] = 1.0;
        x3[i][5 - i] = 1.0;
    }
    x3[2][3] = 1.0;
    x3[3][2] = 1.0;
    items.push((3, "Silang #3".into(), x3));

    items
}

#[derive(Clone)]
struct ClassifierState {
    kernels: Vec<Vec<Vec<f64>>>,        // 2 x 3 x 3
    kernels_before: Vec<Vec<Vec<f64>>>, // 2 x 3 x 3
    conv_biases: Vec<f64>,              // 2
    fc_weights: Vec<Vec<f64>>,          // 4 x 8
    fc_biases: Vec<f64>,                // 4
    d_kernels_last_step: Vec<Vec<Vec<f64>>>,
    learning_rate: f64,
    epoch: usize,
    sample_index: usize,
    history: Vec<HistoryPoint>,
    dataset: Vec<(usize, String, Vec<Vec<f64>>)>,
}

struct SampleForward {
    conv_maps: Vec<Vec<Vec<f64>>>,
    relu_maps: Vec<Vec<Vec<f64>>>,
    pool_maps: Vec<Vec<Vec<f64>>>,
    argmax: Vec<Vec<Vec<(usize, usize)>>>,
    flat: Vec<f64>,
    logits: Vec<f64>,
    probs: Vec<f64>,
}

struct ClassifierGrads {
    d_kernels: Vec<Vec<Vec<f64>>>,
    d_conv_biases: Vec<f64>,
    d_fc_weights: Vec<Vec<f64>>,
    d_fc_biases: Vec<f64>,
    loss: f64,
    accuracy: f64,
    selected_trace: SampleTrace,
}

impl ClassifierState {
    fn new(lr: f64, seed: u64) -> Self {
        let mut rng = XorShift64::new(seed);
        let mut kernels = vec![vec![vec![0.0; 3]; 3]; 2];
        for f in 0..2 {
            for r in 0..3 {
                for c in 0..3 {
                    kernels[f][r][c] = rng.next_signed(0.45);
                }
            }
        }
        // Small positive conv bias helps prevent dying ReLU at epoch 0.
        let conv_biases = vec![0.12, 0.12];
        let mut fc_weights = vec![vec![0.0; 8]; 4];
        for cls in 0..4 {
            for j in 0..8 {
                fc_weights[cls][j] = rng.next_signed(0.35);
            }
        }
        let fc_biases = vec![0.0; 4];
        let dataset = build_mini_dataset();

        let mut state = Self {
            kernels_before: kernels.clone(),
            kernels,
            conv_biases,
            fc_weights,
            fc_biases,
            d_kernels_last_step: vec![vec![vec![0.0; 3]; 3]; 2],
            learning_rate: lr,
            epoch: 0,
            sample_index: 0,
            history: Vec::new(),
            dataset,
        };
        let g = state.compute_batch_gradients();
        state.history.push(HistoryPoint {
            epoch: 0,
            loss: g.loss,
            accuracy: Some(g.accuracy),
        });
        state
    }

    fn forward_sample(&self, input: &[Vec<f64>]) -> SampleForward {
        let mut conv_maps = Vec::with_capacity(2);
        let mut relu_maps = Vec::with_capacity(2);
        let mut pool_maps = Vec::with_capacity(2);
        let mut argmax = Vec::with_capacity(2);
        let mut flat = Vec::with_capacity(8);

        for f in 0..2 {
            let conv = conv_valid_3x3(input, &self.kernels[f], self.conv_biases[f]);
            let mut relu = vec![vec![0.0; 4]; 4];
            for r in 0..4 {
                for c in 0..4 {
                    relu[r][c] = conv[r][c].max(0.0);
                }
            }
            let mut pool = vec![vec![0.0; 2]; 2];
            let mut am = vec![vec![(0usize, 0usize); 2]; 2];
            for pr in 0..2 {
                for pc in 0..2 {
                    let mut best = f64::NEG_INFINITY;
                    let mut best_coord = (pr * 2, pc * 2);
                    for dr in 0..2 {
                        for dc in 0..2 {
                            let rr = pr * 2 + dr;
                            let cc = pc * 2 + dc;
                            if relu[rr][cc] > best {
                                best = relu[rr][cc];
                                best_coord = (rr, cc);
                            }
                        }
                    }
                    pool[pr][pc] = clean_zero(best);
                    am[pr][pc] = best_coord;
                    flat.push(clean_zero(best));
                }
            }
            conv_maps.push(conv);
            relu_maps.push(relu);
            pool_maps.push(pool);
            argmax.push(am);
        }

        let mut logits = vec![0.0; 4];
        for cls in 0..4 {
            let mut z = self.fc_biases[cls];
            for j in 0..8 {
                z += self.fc_weights[cls][j] * flat[j];
            }
            logits[cls] = clean_zero(z);
        }
        let probs = softmax(&logits);
        SampleForward {
            conv_maps,
            relu_maps,
            pool_maps,
            argmax,
            flat,
            logits,
            probs,
        }
    }

    #[cfg(test)]
    fn batch_loss(&self) -> f64 {
        self.compute_batch_gradients().loss
    }

    fn compute_batch_gradients(&self) -> ClassifierGrads {
        let n = self.dataset.len() as f64;
        let labels = class_labels();
        let mut d_kernels = vec![vec![vec![0.0; 3]; 3]; 2];
        let mut d_conv_biases = vec![0.0; 2];
        let mut d_fc_weights = vec![vec![0.0; 8]; 4];
        let mut d_fc_biases = vec![0.0; 4];
        let mut total_loss = 0.0;
        let mut correct = 0usize;
        let mut selected_trace: Option<SampleTrace> = None;

        for (idx, (true_class, _name, input)) in self.dataset.iter().enumerate() {
            let fwd = self.forward_sample(input);
            let p_true = fwd.probs[*true_class].max(1e-15);
            total_loss += -p_true.ln();

            let pred_class = fwd
                .probs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(c, _)| c);
            if pred_class == *true_class {
                correct += 1;
            }

            let mut d_logits = vec![0.0; 4];
            for cls in 0..4 {
                let target = if cls == *true_class { 1.0 } else { 0.0 };
                d_logits[cls] = (fwd.probs[cls] - target) / n;
                d_fc_biases[cls] += d_logits[cls];
            }

            let mut d_flat = vec![0.0; 8];
            for cls in 0..4 {
                for j in 0..8 {
                    d_fc_weights[cls][j] += d_logits[cls] * fwd.flat[j];
                    d_flat[j] += d_logits[cls] * self.fc_weights[cls][j];
                }
            }

            let mut d_input_sample = vec![vec![0.0; 6]; 6];
            for f in 0..2 {
                let mut d_relu = vec![vec![0.0; 4]; 4];
                for pr in 0..2 {
                    for pc in 0..2 {
                        let grad_p = d_flat[f * 4 + pr * 2 + pc];
                        let (mr, mc) = fwd.argmax[f][pr][pc];
                        d_relu[mr][mc] += grad_p;
                    }
                }
                for r in 0..4 {
                    for c in 0..4 {
                        let d_conv = if fwd.conv_maps[f][r][c] > 0.0 {
                            d_relu[r][c]
                        } else {
                            0.0
                        };
                        if d_conv == 0.0 {
                            continue;
                        }
                        d_conv_biases[f] += d_conv;
                        for kr in 0..3 {
                            for kc in 0..3 {
                                d_kernels[f][kr][kc] += d_conv * input[r + kr][c + kc];
                                d_input_sample[r + kr][c + kc] += d_conv * self.kernels[f][kr][kc];
                            }
                        }
                    }
                }
            }

            if idx == self.sample_index {
                for row in d_input_sample.iter_mut() {
                    for v in row.iter_mut() {
                        *v = clean_zero(*v);
                    }
                }
                selected_trace = Some(SampleTrace {
                    sample_index: idx,
                    true_class: *true_class,
                    true_label: labels[*true_class].clone(),
                    predicted_class: pred_class,
                    predicted_label: labels[pred_class].clone(),
                    input: input.clone(),
                    conv_maps: fwd.conv_maps,
                    relu_maps: fwd.relu_maps,
                    pool_maps: fwd.pool_maps,
                    probabilities: fwd.probs,
                    d_input: d_input_sample,
                });
            }
        }

        let loss = total_loss / n;
        let accuracy = correct as f64 / n;
        ClassifierGrads {
            d_kernels,
            d_conv_biases,
            d_fc_weights,
            d_fc_biases,
            loss,
            accuracy,
            selected_trace: selected_trace.expect("sample_index always in bounds"),
        }
    }

    fn step_once(&mut self) -> Result<(), EngineError> {
        let grads = self.compute_batch_gradients();
        self.kernels_before = self.kernels.clone();
        self.d_kernels_last_step = grads.d_kernels.clone();

        for f in 0..2 {
            for kr in 0..3 {
                for kc in 0..3 {
                    let v = self.kernels[f][kr][kc] - self.learning_rate * grads.d_kernels[f][kr][kc];
                    if !v.is_finite() || v.abs() > WEIGHT_EXPLOSION_LIMIT {
                        return Err(EngineError::numerical(
                            "Bobot kernel menjadi tidak stabil karena learning rate terlalu besar. Turunkan learning rate (mis. 0.15).",
                        ));
                    }
                    self.kernels[f][kr][kc] = clean_zero(v);
                }
            }
            let cb = self.conv_biases[f] - self.learning_rate * grads.d_conv_biases[f];
            if !cb.is_finite() || cb.abs() > WEIGHT_EXPLOSION_LIMIT {
                return Err(EngineError::numerical(
                    "Bias konvolusi tidak stabil karena learning rate terlalu besar.",
                ));
            }
            self.conv_biases[f] = clean_zero(cb);
        }

        for cls in 0..4 {
            for j in 0..8 {
                let w = self.fc_weights[cls][j] - self.learning_rate * grads.d_fc_weights[cls][j];
                if !w.is_finite() || w.abs() > WEIGHT_EXPLOSION_LIMIT {
                    return Err(EngineError::numerical(
                        "Bobot Fully Connected tidak stabil karena learning rate terlalu besar.",
                    ));
                }
                self.fc_weights[cls][j] = clean_zero(w);
            }
            let b = self.fc_biases[cls] - self.learning_rate * grads.d_fc_biases[cls];
            if !b.is_finite() || b.abs() > WEIGHT_EXPLOSION_LIMIT {
                return Err(EngineError::numerical(
                    "Bias Fully Connected tidak stabil karena learning rate terlalu besar.",
                ));
            }
            self.fc_biases[cls] = clean_zero(b);
        }

        let after = self.compute_batch_gradients();
        if !after.loss.is_finite() || after.loss > LOSS_EXPLOSION_LIMIT {
            return Err(EngineError::numerical(
                "Cross-Entropy Loss meledak karena learning rate terlalu besar. Turunkan learning rate lalu coba lagi.",
            ));
        }

        self.epoch += 1;
        if self.history.len() >= MAX_HISTORY_LEN {
            self.history.remove(0);
        }
        self.history.push(HistoryPoint {
            epoch: self.epoch,
            loss: after.loss,
            accuracy: Some(after.accuracy),
        });
        Ok(())
    }

    fn predict(&self, input: &[Vec<f64>]) -> Result<PredictResult, EngineError> {
        let (h, w) = validate_matrix_2d(input, "gambar uji 6×6", 6, 6)?;
        if h != 6 || w != 6 {
            return Err(EngineError::invalid_dim(
                "Gambar uji Mini-CNN harus berukuran 6×6.",
            ));
        }
        let fwd = self.forward_sample(input);
        let labels = class_labels();
        let predicted_class = fwd
            .probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(c, _)| c);
        let predicted_label = labels[predicted_class].clone();
        let conf = fwd.probs[predicted_class] * 100.0;
        let insight = format!(
            "Model saat ini (Epoch {}) menebak gambar Anda sebagai \"{}\" dengan keyakinan {:.1}%. Jika masih kurang akurat, latih model beberapa langkah lagi!",
            self.epoch, predicted_label, conf
        );

        Ok(PredictResult {
            input: input.to_vec(),
            conv_maps: fwd.conv_maps,
            relu_maps: fwd.relu_maps,
            pool_maps: fwd.pool_maps,
            logits: fwd.logits,
            probabilities: fwd.probs,
            class_labels: labels,
            predicted_class,
            predicted_label,
            insight,
        })
    }

    fn snapshot(&self, session_id: String) -> TrainingSnapshot {
        let grads = self.compute_batch_gradients();
        let acc_pct = grads.accuracy * 100.0;
        let insight = if self.epoch == 0 {
            format!(
                "Epoch 0: bobot masih acak sehingga akurasi baru {:.0}% (Loss {:.3}). Tekan \"1 Langkah\" atau \"Latih Otomatis\" untuk melihat CNN belajar membedakan 4 bentuk pola!",
                acc_pct, grads.loss
            )
        } else if grads.accuracy >= 0.99 {
            format!(
                "Epoch {}: CNN berhasil mengenali seluruh 12 pola (Akurasi 100%, Loss {:.3})! Coba gambar pola buatan Anda sendiri di Kanvas Uji 6×6.",
                self.epoch, grads.loss
            )
        } else {
            format!(
                "Epoch {}: gradien mengalir mundur dari Softmax → FC → MaxPool → ReLU → Conv2D. Loss = {:.3}, Akurasi = {:.0}%.",
                self.epoch, grads.loss, acc_pct
            )
        };

        let dataset = self
            .dataset
            .iter()
            .enumerate()
            .map(|(index, (class_idx, label, input))| SamplePreview {
                index,
                label: label.clone(),
                class_idx: *class_idx,
                input: input.clone(),
            })
            .collect();

        TrainingSnapshot {
            session_id,
            mode: TrainMode::Classifier,
            epoch: self.epoch,
            learning_rate: self.learning_rate,
            loss: grads.loss,
            accuracy: Some(grads.accuracy),
            history: self.history.clone(),
            insight,
            kernel_match: None,
            classifier: Some(ClassifierView {
                class_labels: class_labels(),
                kernels: self.kernels.clone(),
                kernels_before: self.kernels_before.clone(),
                conv_biases: self.conv_biases.clone(),
                d_kernels: grads.d_kernels,
                d_kernels_last_step: self.d_kernels_last_step.clone(),
                fc_weights: self.fc_weights.clone(),
                fc_biases: self.fc_biases.clone(),
                d_fc_weights: grads.d_fc_weights,
                dataset,
                sample_trace: grads.selected_trace,
            }),
        }
    }
}

#[derive(Clone)]
enum TrainerSession {
    KernelMatch(KernelMatchState),
    Classifier(ClassifierState),
}

pub struct SessionStore {
    max_sessions: usize,
    next_id: u64,
    order: VecDeque<String>,
    sessions: HashMap<String, TrainerSession>,
}

impl SessionStore {
    pub fn new(max_sessions: usize) -> Self {
        Self {
            max_sessions: max_sessions.max(1),
            next_id: 1,
            order: VecDeque::new(),
            sessions: HashMap::new(),
        }
    }

    fn validate_lr(lr: f64) -> Result<(), EngineError> {
        validate_finite(lr, "learning_rate")?;
        if !(0.0001..=2.0).contains(&lr) {
            return Err(EngineError::invalid_param(format!(
                "Learning rate ({lr}) harus antara 0.0001 sampai 2.0."
            )));
        }
        Ok(())
    }

    pub fn create_session(
        &mut self,
        req: CreateSessionRequest,
    ) -> Result<TrainingSnapshot, EngineError> {
        let seed = req.seed.unwrap_or(42);
        let session = match req.mode {
            TrainMode::KernelMatch => {
                let lr = req.learning_rate.unwrap_or(0.002);
                Self::validate_lr(lr)?;
                let preset = req.preset.as_deref().unwrap_or("tepi_vertikal");
                TrainerSession::KernelMatch(KernelMatchState::new(preset, lr, seed)?)
            }
            TrainMode::Classifier => {
                let lr = req.learning_rate.unwrap_or(0.15);
                Self::validate_lr(lr)?;
                TrainerSession::Classifier(ClassifierState::new(lr, seed))
            }
        };

        while self.sessions.len() >= self.max_sessions {
            if let Some(oldest) = self.order.pop_front() {
                self.sessions.remove(&oldest);
            } else {
                break;
            }
        }

        let id = format!("sess-{}", self.next_id);
        self.next_id += 1;
        let snapshot = match &session {
            TrainerSession::KernelMatch(s) => s.snapshot(id.clone()),
            TrainerSession::Classifier(s) => s.snapshot(id.clone()),
        };
        self.order.push_back(id.clone());
        self.sessions.insert(id, session);
        Ok(snapshot)
    }

    pub fn step(&mut self, req: StepRequest) -> Result<TrainingSnapshot, EngineError> {
        if req.steps > 50 {
            return Err(EngineError::invalid_param(
                "Maksimal 50 langkah per permintaan agar animasi tetap responsif.",
            ));
        }
        if let Some(lr) = req.learning_rate {
            Self::validate_lr(lr)?;
        }

        let current = self.sessions.get(&req.session_id).ok_or_else(|| {
            EngineError::not_found(
                "Sesi latihan tidak ditemukan (mungkin server baru dimulai ulang). Klik Reset untuk memulai sesi baru.",
            )
        })?;

        // Work on a clone first so numerical instability rolls back cleanly without corrupting stored state.
        let mut candidate = current.clone();
        match &mut candidate {
            TrainerSession::KernelMatch(s) => {
                if let Some(lr) = req.learning_rate {
                    s.learning_rate = lr;
                }
                for _ in 0..req.steps {
                    s.step_once()?;
                }
            }
            TrainerSession::Classifier(s) => {
                if let Some(lr) = req.learning_rate {
                    s.learning_rate = lr;
                }
                if let Some(idx) = req.sample_index {
                    if idx >= s.dataset.len() {
                        return Err(EngineError::invalid_param(format!(
                            "Indeks sampel ({idx}) di luar jangkauan dataset (0..{}).",
                            s.dataset.len() - 1
                        )));
                    }
                    s.sample_index = idx;
                }
                for _ in 0..req.steps {
                    s.step_once()?;
                }
            }
        }

        let snapshot = match &candidate {
            TrainerSession::KernelMatch(s) => s.snapshot(req.session_id.clone()),
            TrainerSession::Classifier(s) => s.snapshot(req.session_id.clone()),
        };
        self.sessions.insert(req.session_id, candidate);
        Ok(snapshot)
    }

    pub fn predict(&self, req: PredictRequest) -> Result<PredictResult, EngineError> {
        let session = self.sessions.get(&req.session_id).ok_or_else(|| {
            EngineError::not_found(
                "Sesi latihan tidak ditemukan. Buat sesi Classifier baru terlebih dahulu.",
            )
        })?;
        match session {
            TrainerSession::Classifier(s) => s.predict(&req.input),
            TrainerSession::KernelMatch(_) => Err(EngineError::invalid_param(
                "Prediksi gambar uji 6×6 hanya tersedia pada mode Klasifikasi Mini-CNN.",
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_a_analytic_gradients_match_finite_differences() {
        let state = KernelMatchState::new("tepi_vertikal", 0.002, 42).unwrap();
        let eps = 1e-6;
        let eval = state.forward_and_backward();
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
        let mut b_plus = state.clone();
        b_plus.bias += eps;
        let mut b_minus = state.clone();
        b_minus.bias -= eps;
        let num_b = (b_plus.loss_only() - b_minus.loss_only()) / (2.0 * eps);
        assert!(
            (num_b - eval.d_bias).abs() / (num_b.abs().max(eval.d_bias.abs()).max(1e-8)) < 1e-5
        );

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
                    assert!(
                        rel < 1e-5,
                        "dK[{f}][{kr},{kc}] num={num} ana={ana} rel={rel}"
                    );
                }
            }
            let mut bp = state.clone();
            bp.conv_biases[f] += eps;
            let mut bm = state.clone();
            bm.conv_biases[f] -= eps;
            let num = (bp.batch_loss() - bm.batch_loss()) / (2.0 * eps);
            let ana = grads.d_conv_biases[f];
            let rel = (num - ana).abs() / (num.abs().max(ana.abs()).max(1e-8));
            assert!(rel < 1e-5, "dConvB[{f}] num={num} ana={ana}");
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
            let mut bp = state.clone();
            bp.fc_biases[cls] += eps;
            let mut bm = state.clone();
            bm.fc_biases[cls] -= eps;
            let num = (bp.batch_loss() - bm.batch_loss()) / (2.0 * eps);
            let ana = grads.d_fc_biases[cls];
            let rel = (num - ana).abs() / (num.abs().max(ana.abs()).max(1e-8));
            assert!(rel < 1e-5, "dFCB[{cls}] num={num} ana={ana}");
        }
    }

    #[test]
    fn both_modes_converge_cleanly_and_guard_instability_and_sessions() {
        let mut store = SessionStore::new(2);
        let s1 = store
            .create_session(CreateSessionRequest {
                mode: TrainMode::KernelMatch,
                preset: Some("tepi_vertikal".into()),
                learning_rate: Some(0.002),
                seed: Some(42),
            })
            .unwrap();
        let initial_loss = s1.loss;
        let after = store
            .step(StepRequest {
                session_id: s1.session_id.clone(),
                steps: 25,
                learning_rate: None,
                sample_index: None,
            })
            .unwrap();
        assert!(
            after.loss < initial_loss * 0.2,
            "Mode A did not converge: {initial_loss} -> {}",
            after.loss
        );

        let s2 = store
            .create_session(CreateSessionRequest {
                mode: TrainMode::Classifier,
                preset: None,
                learning_rate: Some(0.15),
                seed: Some(7),
            })
            .unwrap();
        let trained = store
            .step(StepRequest {
                session_id: s2.session_id.clone(),
                steps: 50,
                learning_rate: None,
                sample_index: Some(0),
            })
            .unwrap();
        assert!(
            trained.accuracy.unwrap() >= 0.90,
            "Mode B accuracy too low: {:?}",
            trained.accuracy
        );
        let inspected = store
            .step(StepRequest {
                session_id: s2.session_id.clone(),
                steps: 0,
                learning_rate: None,
                sample_index: Some(3),
            })
            .unwrap();
        assert_eq!(inspected.epoch, trained.epoch);

        let pred = store
            .predict(PredictRequest {
                session_id: s2.session_id.clone(),
                input: vec![
                    vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
                    vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
                    vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
                    vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
                    vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
                    vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
                ],
            })
            .unwrap();
        assert_eq!(pred.probabilities.len(), 4);

        let _s3 = store
            .create_session(CreateSessionRequest {
                mode: TrainMode::KernelMatch,
                preset: None,
                learning_rate: None,
                seed: Some(1),
            })
            .unwrap();
        let evicted = store
            .step(StepRequest {
                session_id: s1.session_id,
                steps: 1,
                learning_rate: None,
                sample_index: None,
            })
            .unwrap_err();
        assert_eq!(evicted.code, "SESSION_NOT_FOUND");

        let s_bad = store
            .create_session(CreateSessionRequest {
                mode: TrainMode::KernelMatch,
                preset: None,
                learning_rate: Some(2.0),
                seed: Some(9),
            })
            .unwrap();
        let bad_id = s_bad.session_id.clone();
        let bad_init_loss = s_bad.loss;
        let bad_init_kernel = s_bad.kernel_match.as_ref().unwrap().kernel.clone();
        let div = store.step(StepRequest {
            session_id: bad_id.clone(),
            steps: 50,
            learning_rate: Some(2.0),
            sample_index: None,
        });
        assert!(div.is_err() && div.unwrap_err().code == "NUMERICAL_INSTABILITY");
        // Verify atomic rollback preserved epoch 0, loss, and kernel weights.
        let rolled_back = store
            .step(StepRequest {
                session_id: bad_id,
                steps: 0,
                learning_rate: None,
                sample_index: None,
            })
            .unwrap();
        assert_eq!(rolled_back.epoch, 0);
        assert_eq!(rolled_back.loss, bad_init_loss);
        assert_eq!(rolled_back.kernel_match.unwrap().kernel, bad_init_kernel);
    }

    #[test]
    fn mode_b_dying_relu_produces_exact_zero_conv_grads_and_finite_fc_grads() {
        let mut state = ClassifierState::new(0.1, 7);
        state.conv_biases = vec![-100.0, -100.0];
        let grads = state.compute_batch_gradients();
        assert!(grads.loss.is_finite());
        assert!(grads.d_kernels.iter().flatten().flatten().all(|&v| v == 0.0));
        assert!(grads.d_conv_biases.iter().all(|&v| v == 0.0));
        assert!(grads.d_fc_weights.iter().flatten().all(|v| v.is_finite()));
        assert!(grads.d_fc_biases.iter().all(|v| v.is_finite()));
    }
}
