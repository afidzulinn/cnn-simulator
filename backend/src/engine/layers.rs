use serde::{Deserialize, Serialize};

use super::tensor::{clean_zero, validate_finite, EngineError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivationKind {
    Relu,
    LeakyRelu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolKind {
    Max,
    Avg,
}

#[derive(Debug, Clone, Serialize)]
pub struct PoolCellTrace {
    pub out_row: usize,
    pub out_col: usize,
    pub source_window: Vec<(usize, usize)>,
    pub argmax_coord: Option<(usize, usize)>,
    pub value: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct FlattenOrigin {
    pub index: usize,
    pub filter_idx: usize,
    pub row: usize,
    pub col: usize,
    pub value: f64,
}

pub fn apply_activation_3d(
    maps: &[Vec<Vec<f64>>],
    kind: ActivationKind,
    leaky_alpha: f64,
) -> Vec<Vec<Vec<f64>>> {
    maps.iter()
        .map(|map| {
            map.iter()
                .map(|row| {
                    row.iter()
                        .map(|&v| {
                            let out = match kind {
                                ActivationKind::Relu => v.max(0.0),
                                ActivationKind::LeakyRelu => {
                                    if v >= 0.0 {
                                        v
                                    } else {
                                        v * leaky_alpha
                                    }
                                }
                            };
                            clean_zero(out)
                        })
                        .collect()
                })
                .collect()
        })
        .collect()
}

pub fn pool_3d(
    maps: &[Vec<Vec<f64>>],
    kind: PoolKind,
    pool_size: usize,
    pool_stride: usize,
) -> Result<(Vec<Vec<Vec<f64>>>, Vec<Vec<Vec<PoolCellTrace>>>), EngineError> {
    if pool_size < 1 || pool_stride < 1 {
        return Err(EngineError::invalid_param(
            "Ukuran pooling dan stride pooling minimal 1.",
        ));
    }
    let mut pooled_maps = Vec::with_capacity(maps.len());
    let mut all_traces = Vec::with_capacity(maps.len());

    for (f_idx, map) in maps.iter().enumerate() {
        let h = map.len();
        let w = map.first().map_or(0, Vec::len);
        if h < pool_size || w < pool_size {
            return Err(EngineError::invalid_dim(format!(
                "Ukuran feature map filter ke-{} ({h}×{w}) terlalu kecil untuk jendela Pooling {pool_size}×{pool_size}. Kurangi stride atau tambah padding pada Conv2D.",
                f_idx + 1
            )));
        }
        let out_h = (h - pool_size) / pool_stride + 1;
        let out_w = (w - pool_size) / pool_stride + 1;
        let mut out_map = vec![vec![0.0; out_w]; out_h];
        let mut traces = Vec::with_capacity(out_h);

        for out_r in 0..out_h {
            let mut row_traces = Vec::with_capacity(out_w);
            for out_c in 0..out_w {
                let r0 = out_r * pool_stride;
                let c0 = out_c * pool_stride;
                let mut window = Vec::with_capacity(pool_size * pool_size);
                let mut best_val = f64::NEG_INFINITY;
                let mut best_coord = (r0, c0);
                let mut sum = 0.0;

                for dr in 0..pool_size {
                    for dc in 0..pool_size {
                        let rr = r0 + dr;
                        let cc = c0 + dc;
                        let val = map[rr][cc];
                        window.push((rr, cc));
                        sum += val;
                        if val > best_val {
                            best_val = val;
                            best_coord = (rr, cc);
                        }
                    }
                }

                let (value, argmax_coord) = match kind {
                    PoolKind::Max => (clean_zero(best_val), Some(best_coord)),
                    PoolKind::Avg => (clean_zero(sum / (pool_size * pool_size) as f64), None),
                };
                out_map[out_r][out_c] = value;
                row_traces.push(PoolCellTrace {
                    out_row: out_r,
                    out_col: out_c,
                    source_window: window,
                    argmax_coord,
                    value,
                });
            }
            traces.push(row_traces);
        }

        pooled_maps.push(out_map);
        all_traces.push(traces);
    }

    Ok((pooled_maps, all_traces))
}

pub fn flatten_3d(maps: &[Vec<Vec<f64>>]) -> (Vec<f64>, Vec<FlattenOrigin>) {
    let mut flat = Vec::new();
    let mut origins = Vec::new();
    for (filter_idx, map) in maps.iter().enumerate() {
        for (row, r_vals) in map.iter().enumerate() {
            for (col, &val) in r_vals.iter().enumerate() {
                let index = flat.len();
                let clean = clean_zero(val);
                flat.push(clean);
                origins.push(FlattenOrigin {
                    index,
                    filter_idx,
                    row,
                    col,
                    value: clean,
                });
            }
        }
    }
    (flat, origins)
}

pub fn linear_forward(
    input: &[f64],
    weights: &[Vec<f64>],
    biases: &[f64],
) -> Result<Vec<f64>, EngineError> {
    if weights.len() != biases.len() || weights.is_empty() {
        return Err(EngineError::invalid_dim(
            "Jumlah baris bobot Fully Connected harus sama dengan jumlah bias dan tidak boleh kosong.",
        ));
    }
    let mut logits = Vec::with_capacity(weights.len());
    for (cls, (w_row, &b)) in weights.iter().zip(biases.iter()).enumerate() {
        if w_row.len() != input.len() {
            return Err(EngineError::invalid_dim(format!(
                "Panjang bobot FC kelas ke-{} ({}) tidak cocok dengan panjang vektor Flatten ({}).",
                cls + 1,
                w_row.len(),
                input.len()
            )));
        }
        validate_finite(b, "bias FC")?;
        let mut acc = b;
        for (&x, &w) in input.iter().zip(w_row.iter()) {
            validate_finite(w, "bobot FC")?;
            acc += x * w;
        }
        logits.push(clean_zero(acc));
    }
    Ok(logits)
}

pub fn softmax(logits: &[f64]) -> Vec<f64> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_logit = logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|&z| (z - max_logit).exp()).collect();
    let sum: f64 = exps.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        let uniform = 1.0 / logits.len() as f64;
        return vec![uniform; logits.len()];
    }
    exps.into_iter().map(|e| e / sum).collect()
}
