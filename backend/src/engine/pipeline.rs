use serde::{Deserialize, Serialize};

use super::layers::{
    apply_activation_3d, flatten_3d, linear_forward, pool_3d, softmax, ActivationKind,
    FlattenOrigin, PoolCellTrace, PoolKind,
};
use super::tensor::{clean_zero, pad_2d, validate_finite, validate_matrix_2d, EngineError};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FilterSpec {
    pub name: String,
    pub weights: Vec<Vec<Vec<f64>>>,
    #[serde(default)]
    pub bias: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PipelineRequest {
    pub channels: Vec<Vec<Vec<f64>>>,
    pub filters: Vec<FilterSpec>,
    #[serde(default)]
    pub padding: usize,
    #[serde(default = "default_one")]
    pub stride: usize,
    #[serde(default = "default_activation")]
    pub activation: ActivationKind,
    #[serde(default = "default_leaky_alpha")]
    pub leaky_alpha: f64,
    #[serde(default = "default_pool")]
    pub pool_type: PoolKind,
    #[serde(default = "default_two")]
    pub pool_size: usize,
    #[serde(default = "default_two")]
    pub pool_stride: usize,
    pub fc_weights: Option<Vec<Vec<f64>>>,
    pub fc_biases: Option<Vec<f64>>,
}

fn default_one() -> usize {
    1
}
fn default_two() -> usize {
    2
}
fn default_activation() -> ActivationKind {
    ActivationKind::Relu
}
fn default_leaky_alpha() -> f64 {
    0.1
}
fn default_pool() -> PoolKind {
    PoolKind::Max
}

#[derive(Debug, Clone, Serialize)]
pub struct LayerStat {
    pub stage: String,
    pub shape: String,
    pub params: usize,
    pub explanation: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct PipelineResult {
    pub input: Vec<Vec<Vec<f64>>>,
    pub padded_input: Vec<Vec<Vec<f64>>>,
    pub filter_names: Vec<String>,
    pub conv_maps: Vec<Vec<Vec<f64>>>,
    pub conv_channel_contributions: Vec<Vec<Vec<Vec<f64>>>>,
    pub activated_maps: Vec<Vec<Vec<f64>>>,
    pub pooled_maps: Vec<Vec<Vec<f64>>>,
    pub pooled_traces: Vec<Vec<Vec<PoolCellTrace>>>,
    pub flattened: Vec<f64>,
    pub flatten_origins: Vec<FlattenOrigin>,
    pub fc_weights: Vec<Vec<f64>>,
    pub fc_biases: Vec<f64>,
    pub logits: Vec<f64>,
    pub probabilities: Vec<f64>,
    pub class_labels: Vec<String>,
    pub predicted_index: usize,
    pub layer_stats: Vec<LayerStat>,
    pub summary: String,
}

fn build_preset_fc(
    origins: &[FlattenOrigin],
    num_filters: usize,
) -> (Vec<Vec<f64>>, Vec<f64>, Vec<String>) {
    let labels = vec![
        "Garis Vertikal".to_string(),
        "Garis Horizontal".to_string(),
        "Kotak / Pola Tengah".to_string(),
    ];
    let n = origins.len();
    let mut weights = vec![vec![0.0; n]; 3];
    // Scale weights cleanly relative to map count so logits remain readable and intuitive.
    let per_filter = (n / num_filters.max(1)).max(1) as f64;
    let strong = 0.22 / per_filter.sqrt();
    let mild_neg = -0.09 / per_filter.sqrt();
    let combo = 0.085 / per_filter.sqrt();

    for (idx, origin) in origins.iter().enumerate() {
        match origin.filter_idx {
            0 => {
                weights[0][idx] = strong;
                weights[1][idx] = mild_neg;
                weights[2][idx] = if num_filters >= 3 { 0.04 / per_filter.sqrt() } else { combo };
            }
            1 => {
                weights[0][idx] = mild_neg;
                weights[1][idx] = strong;
                weights[2][idx] = if num_filters >= 3 { 0.04 / per_filter.sqrt() } else { combo };
            }
            2 => {
                weights[0][idx] = -0.03 / per_filter.sqrt();
                weights[1][idx] = -0.03 / per_filter.sqrt();
                weights[2][idx] = strong * 1.15;
            }
            _ => {
                weights[0][idx] = 0.02;
                weights[1][idx] = 0.02;
                weights[2][idx] = 0.05;
            }
        }
    }

    let biases = vec![0.0, 0.0, -0.35];
    (weights, biases, labels)
}

pub fn run_pipeline(req: &PipelineRequest) -> Result<PipelineResult, EngineError> {
    let num_channels = req.channels.len();
    if num_channels != 1 && num_channels != 3 {
        return Err(EngineError::invalid_dim(format!(
            "Input Pipeline harus 1 channel (Grayscale) atau 3 channel (RGB), diterima {num_channels} channel."
        )));
    }
    let (h, w) = validate_matrix_2d(&req.channels[0], "input channel 1", 4, 8)?;
    for (c_idx, ch) in req.channels.iter().enumerate().skip(1) {
        let (ch_h, ch_w) =
            validate_matrix_2d(ch, &format!("input channel {}", c_idx + 1), 4, 8)?;
        if ch_h != h || ch_w != w {
            return Err(EngineError::invalid_dim(format!(
                "Ukuran channel ke-{} ({ch_h}×{ch_w}) harus sama dengan channel 1 ({h}×{w}).",
                c_idx + 1
            )));
        }
    }

    if req.filters.is_empty() || req.filters.len() > 4 {
        return Err(EngineError::invalid_param(format!(
            "Jumlah filter harus antara 1 sampai 4 (diterima {}).",
            req.filters.len()
        )));
    }
    if req.padding > 1 {
        return Err(EngineError::invalid_param(
            "Padding pada Pipeline dibatasi 0 atau 1.",
        ));
    }
    if req.stride < 1 || req.stride > 2 {
        return Err(EngineError::invalid_param(
            "Stride pada Pipeline dibatasi 1 atau 2.",
        ));
    }
    validate_finite(req.leaky_alpha, "leaky_alpha")?;
    if req.pool_size != 2 || req.pool_stride != 2 {
        return Err(EngineError::invalid_param(
            "Pooling pada Pipeline menggunakan jendela 2×2 dengan stride 2.",
        ));
    }

    for (f_idx, filter) in req.filters.iter().enumerate() {
        validate_finite(filter.bias, &format!("bias filter {}", f_idx + 1))?;
        if filter.weights.len() != num_channels {
            return Err(EngineError::invalid_dim(format!(
                "Filter '{}' memiliki {} channel, padahal input memiliki {num_channels} channel.",
                filter.name,
                filter.weights.len()
            )));
        }
        for (c_idx, kmat) in filter.weights.iter().enumerate() {
            let (kh, kw) = validate_matrix_2d(
                kmat,
                &format!("kernel filter '{}' channel {}", filter.name, c_idx + 1),
                3,
                3,
            )?;
            if kh != 3 || kw != 3 {
                return Err(EngineError::invalid_dim(
                    "Semua kernel pada Pipeline harus berukuran 3×3.",
                ));
            }
        }
    }

    let padded_input: Vec<Vec<Vec<f64>>> = req
        .channels
        .iter()
        .map(|ch| pad_2d(ch, req.padding))
        .collect();
    let ph = h + 2 * req.padding;
    let pw = w + 2 * req.padding;
    if ph < 3 || pw < 3 {
        return Err(EngineError::invalid_dim(
            "Input terlalu kecil untuk kernel 3×3.",
        ));
    }
    let out_h = (ph - 3) / req.stride + 1;
    let out_w = (pw - 3) / req.stride + 1;

    let mut conv_maps = Vec::with_capacity(req.filters.len());
    let mut conv_channel_contributions = Vec::with_capacity(req.filters.len());
    let mut filter_names = Vec::with_capacity(req.filters.len());

    for filter in &req.filters {
        filter_names.push(filter.name.clone());
        let mut per_channel_maps = Vec::with_capacity(num_channels);
        let mut combined = vec![vec![clean_zero(filter.bias); out_w]; out_h];

        for c in 0..num_channels {
            let mut ch_out = vec![vec![0.0; out_w]; out_h];
            for r in 0..out_h {
                for col in 0..out_w {
                    let r0 = r * req.stride;
                    let c0 = col * req.stride;
                    let mut sum = 0.0;
                    for kr in 0..3 {
                        for kc in 0..3 {
                            sum += padded_input[c][r0 + kr][c0 + kc] * filter.weights[c][kr][kc];
                        }
                    }
                    let val = clean_zero(sum);
                    ch_out[r][col] = val;
                    combined[r][col] = clean_zero(combined[r][col] + val);
                }
            }
            per_channel_maps.push(ch_out);
        }

        conv_maps.push(combined);
        conv_channel_contributions.push(per_channel_maps);
    }

    let activated_maps = apply_activation_3d(&conv_maps, req.activation, req.leaky_alpha);
    let (pooled_maps, pooled_traces) =
        pool_3d(&activated_maps, req.pool_type, req.pool_size, req.pool_stride)?;
    let (flattened, flatten_origins) = flatten_3d(&pooled_maps);

    let (fc_weights, fc_biases, class_labels) = match (&req.fc_weights, &req.fc_biases) {
        (Some(w_mat), Some(b_vec)) => {
            let labels = (0..w_mat.len())
                .map(|i| format!("Kelas {}", i + 1))
                .collect();
            (w_mat.clone(), b_vec.clone(), labels)
        }
        _ => build_preset_fc(&flatten_origins, req.filters.len()),
    };

    let logits = linear_forward(&flattened, &fc_weights, &fc_biases)?;
    let probabilities = softmax(&logits);
    let predicted_index = probabilities
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(idx, _)| idx);

    let pool_h = pooled_maps[0].len();
    let pool_w = pooled_maps[0][0].len();
    let conv_params = req.filters.len() * (num_channels * 9 + 1);
    let fc_params = fc_weights.len() * flattened.len() + fc_biases.len();

    let layer_stats = vec![
        LayerStat {
            stage: "Input".into(),
            shape: format!("{num_channels}×{h}×{w}"),
            params: 0,
            explanation: if num_channels == 3 {
                "Gambar warna dipisah menjadi 3 lapis angka: Merah (R), Hijau (G), dan Biru (B).".into()
            } else {
                "Gambar skala abu-abu direpresentasikan sebagai 1 matriks angka intensitas.".into()
            },
        },
        LayerStat {
            stage: "Conv2D".into(),
            shape: format!("{}×{out_h}×{out_w}", req.filters.len()),
            params: conv_params,
            explanation: format!(
                "{} filter masing-masing memindai seluruh channel input lalu menjumlahkan hasilnya + bias.",
                req.filters.len()
            ),
        },
        LayerStat {
            stage: match req.activation {
                ActivationKind::Relu => "Aktivasi (ReLU)".into(),
                ActivationKind::LeakyRelu => "Aktivasi (Leaky ReLU)".into(),
            },
            shape: format!("{}×{out_h}×{out_w}", req.filters.len()),
            params: 0,
            explanation: match req.activation {
                ActivationKind::Relu => "Mengubah semua angka negatif menjadi 0 agar pola yang cocok saja yang diteruskan.".into(),
                ActivationKind::LeakyRelu => format!("Menjaga angka positif dan mengecilkan angka negatif ({}×) agar neuron tidak mati total.", req.leaky_alpha),
            },
        },
        LayerStat {
            stage: match req.pool_type {
                PoolKind::Max => "Max Pooling 2×2".into(),
                PoolKind::Avg => "Avg Pooling 2×2".into(),
            },
            shape: format!("{}×{pool_h}×{pool_w}", req.filters.len()),
            params: 0,
            explanation: match req.pool_type {
                PoolKind::Max => "Mengambil nilai paling kuat di tiap kotak 2×2 agar ukuran mengecil tapi fitur utama tetap tajam.".into(),
                PoolKind::Avg => "Mengambil rata-rata tiap kotak 2×2 agar peta fitur lebih ringkas dan halus.".into(),
            },
        },
        LayerStat {
            stage: "Flatten".into(),
            shape: format!("{} angka", flattened.len()),
            params: 0,
            explanation: "Meratakan seluruh kotak fitur 2D menjadi satu barisan angka panjang agar bisa dibaca lapisan klasifikasi.".into(),
        },
        LayerStat {
            stage: "FC + Softmax".into(),
            shape: format!("{} kelas", probabilities.len()),
            params: fc_params,
            explanation: "Menggabungkan semua fitur untuk memberi skor tiap kelas, lalu Softmax mengubahnya menjadi peluang (total 100%).".into(),
        },
    ];

    let predicted_label = class_labels
        .get(predicted_index)
        .cloned()
        .unwrap_or_else(|| format!("Kelas {}", predicted_index + 1));
    let confidence_pct = probabilities.get(predicted_index).copied().unwrap_or(0.0) * 100.0;
    let summary = format!(
        "Pipeline memproses gambar {num_channels}×{h}×{w} melewati {} filter, merangkumnya menjadi {} fitur, dan memprediksi \"{predicted_label}\" dengan keyakinan {:.1}%.",
        req.filters.len(),
        flattened.len(),
        confidence_pct
    );

    Ok(PipelineResult {
        input: req.channels.clone(),
        padded_input,
        filter_names,
        conv_maps,
        conv_channel_contributions,
        activated_maps,
        pooled_maps,
        pooled_traces,
        flattened,
        flatten_origins,
        fc_weights,
        fc_biases,
        logits,
        probabilities,
        class_labels,
        predicted_index,
        layer_stats,
        summary,
    })
}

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
        let mut ch = vec![vec![0.0; 6]; 6];
        for row in ch.iter_mut() {
            for cell in row.iter_mut().take(3) {
                *cell = 10.0;
            }
        }
        let filters = vec![
            FilterSpec {
                name: "Tepi Vertikal".into(),
                weights: vec![vec![vec![1.0, 0.0, -1.0]; 3]],
                bias: 0.0,
            },
            FilterSpec {
                name: "Tepi Horizontal".into(),
                weights: vec![vec![
                    vec![1.0, 1.0, 1.0],
                    vec![0.0, 0.0, 0.0],
                    vec![-1.0, -1.0, -1.0],
                ]],
                bias: 0.0,
            },
        ];
        let res = run_pipeline(&PipelineRequest {
            channels: vec![ch.clone()],
            filters,
            padding: 0,
            stride: 1,
            activation: ActivationKind::Relu,
            leaky_alpha: 0.1,
            pool_type: PoolKind::Max,
            pool_size: 2,
            pool_stride: 2,
            fc_weights: None,
            fc_biases: None,
        })
        .unwrap();
        assert_eq!(res.conv_maps.len(), 2);
        assert_eq!(res.conv_maps[0].len(), 4);
        assert_eq!(res.pooled_maps[0].len(), 2);
        assert_eq!(res.flattened.len(), 8);
        assert_eq!(res.probabilities.len(), 3);
        assert!((res.probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert_eq!(res.pooled_traces[0][0][0].source_window.len(), 4);

        let rgb_filter = FilterSpec {
            name: "Merah Vertikal".into(),
            weights: vec![
                vec![vec![1.0, 0.0, -1.0]; 3],
                vec![vec![0.0; 3]; 3],
                vec![vec![0.0; 3]; 3],
            ],
            bias: 0.0,
        };
        let rgb_res = run_pipeline(&PipelineRequest {
            channels: vec![ch, vec![vec![0.0; 6]; 6], vec![vec![0.0; 6]; 6]],
            filters: vec![rgb_filter],
            padding: 0,
            stride: 1,
            activation: ActivationKind::LeakyRelu,
            leaky_alpha: 0.1,
            pool_type: PoolKind::Avg,
            pool_size: 2,
            pool_stride: 2,
            fc_weights: None,
            fc_biases: None,
        })
        .unwrap();
        assert_eq!(rgb_res.conv_channel_contributions[0].len(), 3);
    }

    #[test]
    fn pipeline_rejects_pool_larger_than_feature_map_and_handles_all_negative_relu() {
        let err = run_pipeline(&PipelineRequest {
            channels: vec![vec![vec![1.0; 4]; 4]],
            filters: vec![FilterSpec {
                name: "F".into(),
                weights: vec![vec![vec![1.0; 3]; 3]],
                bias: 0.0,
            }],
            padding: 0,
            stride: 2,
            activation: ActivationKind::Relu,
            leaky_alpha: 0.1,
            pool_type: PoolKind::Max,
            pool_size: 2,
            pool_stride: 2,
            fc_weights: None,
            fc_biases: None,
        })
        .unwrap_err();
        assert_eq!(err.code, "INVALID_DIMENSION");

        let neg = run_pipeline(&PipelineRequest {
            channels: vec![vec![vec![1.0; 6]; 6]],
            filters: vec![FilterSpec {
                name: "Neg".into(),
                weights: vec![vec![vec![-1.0; 3]; 3]],
                bias: 0.0,
            }],
            padding: 0,
            stride: 1,
            activation: ActivationKind::Relu,
            leaky_alpha: 0.1,
            pool_type: PoolKind::Max,
            pool_size: 2,
            pool_stride: 2,
            fc_weights: None,
            fc_biases: None,
        })
        .unwrap();
        assert!(neg.activated_maps[0].iter().flatten().all(|&v| v == 0.0));
        assert!(neg.probabilities.iter().all(|p| p.is_finite()));
    }
}
