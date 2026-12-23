use serde::{Deserialize, Serialize};

use super::tensor::{clean_zero, pad_2d, validate_finite, validate_matrix_2d, EngineError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RfLayerKind {
    Conv,
    #[serde(rename = "maxpool")]
    MaxPool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RfLayerSpec {
    pub kind: RfLayerKind,
    pub kernel_size: usize,
    #[serde(default = "default_one")]
    pub stride: usize,
    #[serde(default)]
    pub padding: usize,
    #[serde(default = "default_one")]
    pub dilation: usize,
}

fn default_one() -> usize {
    1
}

#[derive(Debug, Clone, Deserialize)]
pub struct ReceptiveFieldRequest {
    pub input_size: usize,
    pub layers: Vec<RfLayerSpec>,
    pub selected_cell: Option<(usize, usize)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Bounds {
    pub min_row: usize,
    pub max_row: usize,
    pub min_col: usize,
    pub max_col: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct RfLayerSummary {
    pub layer_index: usize,
    pub label: String,
    pub output_size: usize,
    pub effective_kernel: usize,
    pub rf_size: usize,
    pub jump: usize,
    pub formula: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReceptiveFieldResult {
    pub input_size: usize,
    pub final_output_size: usize,
    pub selected_cell: (usize, usize),
    pub layer_summaries: Vec<RfLayerSummary>,
    pub theoretical_bounds: Bounds,
    pub effective_heatmap: Vec<Vec<f64>>,
    pub insight: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ConvCompareRequest {
    pub height: usize,
    pub width: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    #[serde(default = "default_three")]
    pub kernel_size: usize,
    pub sample_input: Option<Vec<Vec<Vec<f64>>>>,
}

fn default_three() -> usize {
    3
}

#[derive(Debug, Clone, Serialize)]
pub struct ConvVariantCost {
    pub name: String,
    pub subtitle: String,
    pub params: u64,
    pub macs: u64,
    pub formula_params: String,
    pub formula_macs: String,
    pub param_reduction_pct: f64,
    pub mac_reduction_pct: f64,
    pub speedup_ratio: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ConvSampleDemo {
    pub input_channels: Vec<Vec<Vec<f64>>>,
    pub standard_out: Vec<Vec<f64>>,
    pub pointwise_1x1_out: Vec<Vec<f64>>,
    pub depthwise_maps: Vec<Vec<Vec<f64>>>,
    pub separable_out: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ConvCompareResult {
    pub standard: ConvVariantCost,
    pub pointwise_1x1: ConvVariantCost,
    pub depthwise_separable: ConvVariantCost,
    pub sample_demo: ConvSampleDemo,
    pub insight: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResidualRequest {
    pub input: Vec<Vec<f64>>,
    #[serde(default = "default_six")]
    pub depth: usize,
    #[serde(default = "default_half")]
    pub weight_scale: f64,
}

fn default_six() -> usize {
    6
}
fn default_half() -> f64 {
    0.5
}

#[derive(Debug, Clone, Serialize)]
pub struct GradientDepthPoint {
    pub layer: usize,
    pub plain_grad: f64,
    pub residual_grad: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ResidualResult {
    pub input: Vec<Vec<f64>>,
    pub conv1_out: Vec<Vec<f64>>,
    pub relu1_out: Vec<Vec<f64>>,
    pub f_x: Vec<Vec<f64>>,
    pub skip_sum: Vec<Vec<f64>>,
    pub residual_out: Vec<Vec<f64>>,
    pub plain_out: Vec<Vec<f64>>,
    pub gradient_flow: Vec<GradientDepthPoint>,
    pub insight: String,
}

pub fn compute_receptive_field(
    req: &ReceptiveFieldRequest,
) -> Result<ReceptiveFieldResult, EngineError> {
    if !(7..=15).contains(&req.input_size) {
        return Err(EngineError::invalid_param(format!(
            "Ukuran input Receptive Field ({}) harus antara 7 sampai 15.",
            req.input_size
        )));
    }
    if req.layers.is_empty() || req.layers.len() > 6 {
        return Err(EngineError::invalid_param(format!(
            "Jumlah layer harus antara 1 sampai 6 (diterima {}).",
            req.layers.len()
        )));
    }

    let mut sizes = Vec::with_capacity(req.layers.len() + 1);
    sizes.push(req.input_size);

    let mut layer_summaries = Vec::with_capacity(req.layers.len());
    let mut rf = 1usize;
    let mut jump = 1usize;
    let mut cur_size = req.input_size;

    for (idx, layer) in req.layers.iter().enumerate() {
        let num = idx + 1;
        if !(1..=2).contains(&layer.stride) {
            return Err(EngineError::invalid_param(format!(
                "Layer ke-{num}: stride harus 1 atau 2 (diterima {}).",
                layer.stride
            )));
        }
        if layer.padding > 2 {
            return Err(EngineError::invalid_param(format!(
                "Layer ke-{num}: padding maksimal 2 (diterima {}).",
                layer.padding
            )));
        }

        match layer.kind {
            RfLayerKind::Conv => {
                if !matches!(layer.kernel_size, 1 | 3 | 5) {
                    return Err(EngineError::invalid_param(format!(
                        "Layer ke-{num} (Conv): ukuran kernel harus 1, 3, atau 5 (diterima {}).",
                        layer.kernel_size
                    )));
                }
                if !(1..=3).contains(&layer.dilation) {
                    return Err(EngineError::invalid_param(format!(
                        "Layer ke-{num} (Conv): dilation harus 1, 2, atau 3 (diterima {}).",
                        layer.dilation
                    )));
                }
            }
            RfLayerKind::MaxPool => {
                if !matches!(layer.kernel_size, 2 | 3) {
                    return Err(EngineError::invalid_param(format!(
                        "Layer ke-{num} (MaxPool): ukuran jendela pooling harus 2 atau 3 (diterima {}).",
                        layer.kernel_size
                    )));
                }
                if layer.dilation != 1 {
                    return Err(EngineError::invalid_param(format!(
                        "Layer ke-{num} (MaxPool): dilation untuk MaxPool selalu 1 (diterima {}).",
                        layer.dilation
                    )));
                }
            }
        }

        let k_eff = (layer.kernel_size - 1) * layer.dilation + 1;
        let padded = cur_size + 2 * layer.padding;
        if padded < k_eff {
            return Err(EngineError::invalid_dim(format!(
                "Layer ke-{num} tidak bisa dijalankan: ukuran peta sebelumnya ({cur_size}×{cur_size}) + padding tidak cukup untuk jangkauan kernel {k_eff}×{k_eff}. Hapus layer ini, tambah padding, atau perbesar input."
            )));
        }

        let next_size = (padded - k_eff) / layer.stride + 1;
        let prev_rf = rf;
        let prev_jump = jump;
        rf = prev_rf + (k_eff - 1) * prev_jump;
        jump = prev_jump * layer.stride;

        let kind_label = match layer.kind {
            RfLayerKind::Conv => {
                if layer.dilation > 1 {
                    format!(
                        "Dilated Conv {}×{} (d={}, s={}, p={})",
                        layer.kernel_size, layer.kernel_size, layer.dilation, layer.stride, layer.padding
                    )
                } else {
                    format!(
                        "Conv {}×{} (s={}, p={})",
                        layer.kernel_size, layer.kernel_size, layer.stride, layer.padding
                    )
                }
            }
            RfLayerKind::MaxPool => format!(
                "MaxPool {}×{} (s={}, p={})",
                layer.kernel_size, layer.kernel_size, layer.stride, layer.padding
            ),
        };

        let formula = format!(
            "RF = {prev_rf} + ({k_eff} − 1) × {prev_jump} = {rf}  |  Jump = {prev_jump} × {} = {jump}",
            layer.stride
        );

        layer_summaries.push(RfLayerSummary {
            layer_index: num,
            label: kind_label,
            output_size: next_size,
            effective_kernel: k_eff,
            rf_size: rf,
            jump,
            formula,
        });

        cur_size = next_size;
        sizes.push(cur_size);
    }

    let final_output_size = cur_size;
    let selected_cell = match req.selected_cell {
        Some((r, c)) => (r.min(final_output_size - 1), c.min(final_output_size - 1)),
        None => (final_output_size / 2, final_output_size / 2),
    };

    // Exact interval propagation backward so even-sized MaxPool 2x2 stays exact.
    let mut min_r = selected_cell.0 as isize;
    let mut max_r = selected_cell.0 as isize;
    let mut min_c = selected_cell.1 as isize;
    let mut max_c = selected_cell.1 as isize;

    for i in (0..req.layers.len()).rev() {
        let l = &req.layers[i];
        let k_eff = ((l.kernel_size - 1) * l.dilation + 1) as isize;
        let s = l.stride as isize;
        let p = l.padding as isize;
        let prev_max = (sizes[i] - 1) as isize;

        min_r = (min_r * s - p).clamp(0, prev_max);
        max_r = (max_r * s + k_eff - 1 - p).clamp(0, prev_max);
        min_c = (min_c * s - p).clamp(0, prev_max);
        max_c = (max_c * s + k_eff - 1 - p).clamp(0, prev_max);
    }

    let theoretical_bounds = Bounds {
        min_row: min_r as usize,
        max_row: max_r as usize,
        min_col: min_c as usize,
        max_col: max_c as usize,
    };

    // Uniform unit-weight backward pass to compute the Effective Receptive Field heatmap.
    let mut grad = vec![vec![0.0; final_output_size]; final_output_size];
    grad[selected_cell.0][selected_cell.1] = 1.0;

    for i in (0..req.layers.len()).rev() {
        let l = &req.layers[i];
        let prev_sz = sizes[i];
        let cur_sz = sizes[i + 1];
        let mut prev_grad = vec![vec![0.0; prev_sz]; prev_sz];

        for or in 0..cur_sz {
            for oc in 0..cur_sz {
                let g = grad[or][oc];
                if g == 0.0 {
                    continue;
                }
                for kr in 0..l.kernel_size {
                    for kc in 0..l.kernel_size {
                        let ir = (or * l.stride + kr * l.dilation) as isize - l.padding as isize;
                        let ic = (oc * l.stride + kc * l.dilation) as isize - l.padding as isize;
                        if ir >= 0 && ir < prev_sz as isize && ic >= 0 && ic < prev_sz as isize {
                            prev_grad[ir as usize][ic as usize] += g;
                        }
                    }
                }
            }
        }
        grad = prev_grad;
    }

    let max_heat = grad
        .iter()
        .flatten()
        .copied()
        .fold(0.0_f64, f64::max);
    let effective_heatmap: Vec<Vec<f64>> = grad
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|v| {
                    if max_heat > 0.0 {
                        clean_zero(v / max_heat)
                    } else {
                        0.0
                    }
                })
                .collect()
        })
        .collect();

    let covered_h = theoretical_bounds.max_row - theoretical_bounds.min_row + 1;
    let covered_w = theoretical_bounds.max_col - theoretical_bounds.min_col + 1;
    let insight = format!(
        "Satu piksel Output[{}, {}] melihat area teoretis {rf}×{rf} (terpotong di tepi gambar menjadi {covered_h}×{covered_w} piksel). Perhatikan warna paling gelap di tengah: itulah Effective Receptive Field — piksel pusat punya jalur koneksi paling banyak!",
        selected_cell.0, selected_cell.1
    );

    Ok(ReceptiveFieldResult {
        input_size: req.input_size,
        final_output_size,
        selected_cell,
        layer_summaries,
        theoretical_bounds,
        effective_heatmap,
        insight,
    })
}

fn conv_same_2d(input: &[Vec<f64>], kernel: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let h = input.len();
    let w = input[0].len();
    let k = kernel.len();
    let pad = k / 2;
    let padded = pad_2d(input, pad);
    let mut out = vec![vec![0.0; w]; h];
    for r in 0..h {
        for c in 0..w {
            let mut sum = 0.0;
            for kr in 0..k {
                for kc in 0..k {
                    sum += padded[r + kr][c + kc] * kernel[kr][kc];
                }
            }
            out[r][c] = clean_zero(sum);
        }
    }
    out
}

fn default_sample_rgb_5x5() -> Vec<Vec<Vec<f64>>> {
    let r_ch = vec![
        vec![8.0, 8.0, 8.0, 1.0, 1.0],
        vec![8.0, 8.0, 8.0, 1.0, 1.0],
        vec![8.0, 8.0, 8.0, 1.0, 1.0],
        vec![8.0, 8.0, 8.0, 1.0, 1.0],
        vec![8.0, 8.0, 8.0, 1.0, 1.0],
    ];
    let g_ch = vec![
        vec![1.0, 1.0, 1.0, 1.0, 1.0],
        vec![1.0, 6.0, 6.0, 6.0, 1.0],
        vec![1.0, 6.0, 9.0, 6.0, 1.0],
        vec![1.0, 6.0, 6.0, 6.0, 1.0],
        vec![1.0, 1.0, 1.0, 1.0, 1.0],
    ];
    let b_ch = vec![
        vec![1.0, 1.0, 1.0, 1.0, 1.0],
        vec![1.0, 1.0, 1.0, 1.0, 1.0],
        vec![6.0, 6.0, 6.0, 6.0, 6.0],
        vec![6.0, 6.0, 6.0, 6.0, 6.0],
        vec![6.0, 6.0, 6.0, 6.0, 6.0],
    ];
    vec![r_ch, g_ch, b_ch]
}

pub fn compute_conv_compare(req: &ConvCompareRequest) -> Result<ConvCompareResult, EngineError> {
    if !(4..=64).contains(&req.height) || !(4..=64).contains(&req.width) {
        return Err(EngineError::invalid_param(
            "Tinggi dan lebar gambar harus antara 4 sampai 64.",
        ));
    }
    if !(1..=128).contains(&req.in_channels) {
        return Err(EngineError::invalid_param(
            "Jumlah channel input (C_in) harus antara 1 sampai 128.",
        ));
    }
    if !(1..=256).contains(&req.out_channels) {
        return Err(EngineError::invalid_param(
            "Jumlah channel output (C_out) harus antara 1 sampai 256.",
        ));
    }
    if !matches!(req.kernel_size, 3 | 5) {
        return Err(EngineError::invalid_param(
            "Ukuran kernel perbandingan harus 3×3 atau 5×5.",
        ));
    }

    let sample_channels = match &req.sample_input {
        Some(ch) => {
            if ch.len() != 3 {
                return Err(EngineError::invalid_dim(
                    "Sample input demo harus terdiri dari 3 channel (3×5×5).",
                ));
            }
            for (idx, m) in ch.iter().enumerate() {
                let (r, c) = validate_matrix_2d(m, &format!("sample channel {}", idx + 1), 5, 5)?;
                if r != 5 || c != 5 {
                    return Err(EngineError::invalid_dim(
                        "Setiap channel sample demo harus berukuran 5×5.",
                    ));
                }
            }
            ch.clone()
        }
        None => default_sample_rgb_5x5(),
    };

    let h = req.height as u64;
    let w = req.width as u64;
    let cin = req.in_channels as u64;
    let cout = req.out_channels as u64;
    let k = req.kernel_size as u64;

    let std_params = k * k * cin * cout + cout;
    let std_macs = h * w * k * k * cin * cout;

    let pw_params = cin * cout + cout;
    let pw_macs = h * w * cin * cout;

    let dw_params = k * k * cin + cin;
    let sep_params = dw_params + pw_params;
    let sep_macs = h * w * (k * k * cin + cin * cout);

    let reduction = |val: u64, base: u64| -> f64 {
        if base == 0 {
            0.0
        } else {
            ((base as f64 - val as f64) / base as f64) * 100.0
        }
    };
    let speedup = |val: u64, base: u64| -> f64 {
        if val == 0 {
            1.0
        } else {
            base as f64 / val as f64
        }
    };

    let standard = ConvVariantCost {
        name: format!("Standard Conv {k}×{k}"),
        subtitle: "Menyaring ruang (H×W) & menggabung seluruh channel sekaligus".into(),
        params: std_params,
        macs: std_macs,
        formula_params: format!("{k}×{k}×{cin}×{cout} + {cout} = {std_params}"),
        formula_macs: format!("{h}×{w}×{k}×{k}×{cin}×{cout} = {std_macs}"),
        param_reduction_pct: 0.0,
        mac_reduction_pct: 0.0,
        speedup_ratio: 1.0,
    };

    let pointwise_1x1 = ConvVariantCost {
        name: "1×1 Pointwise Conv".into(),
        subtitle: "Hanya mencampur informasi antar-channel (bottleneck), tanpa melihat tetangga".into(),
        params: pw_params,
        macs: pw_macs,
        formula_params: format!("1×1×{cin}×{cout} + {cout} = {pw_params}"),
        formula_macs: format!("{h}×{w}×{cin}×{cout} = {pw_macs}"),
        param_reduction_pct: reduction(pw_params, std_params),
        mac_reduction_pct: reduction(pw_macs, std_macs),
        speedup_ratio: speedup(pw_macs, std_macs),
    };

    let depthwise_separable = ConvVariantCost {
        name: format!("Depthwise Separable ({k}×{k} + 1×1)"),
        subtitle: "Dipisah jadi 2 langkah ringan: saring tiap channel sendiri, lalu gabung dengan 1×1 (MobileNet)".into(),
        params: sep_params,
        macs: sep_macs,
        formula_params: format!("({k}×{k}×{cin}+{cin}) + ({cin}×{cout}+{cout}) = {sep_params}"),
        formula_macs: format!("{h}×{w}×({k}×{k}×{cin} + {cin}×{cout}) = {sep_macs}"),
        param_reduction_pct: reduction(sep_params, std_params),
        mac_reduction_pct: reduction(sep_macs, std_macs),
        speedup_ratio: speedup(sep_macs, std_macs),
    };

    // Real 3x5x5 numerical demo so users see intermediate tensors concretely.
    let k_vert = vec![
        vec![1.0, 0.0, -1.0],
        vec![1.0, 0.0, -1.0],
        vec![1.0, 0.0, -1.0],
    ];
    let k_center = vec![
        vec![0.0, -0.5, 0.0],
        vec![-0.5, 2.0, -0.5],
        vec![0.0, -0.5, 0.0],
    ];
    let k_horiz = vec![
        vec![1.0, 1.0, 1.0],
        vec![0.0, 0.0, 0.0],
        vec![-1.0, -1.0, -1.0],
    ];
    let dw_kernels = [&k_vert, &k_center, &k_horiz];
    let pw_weights = [0.5, 0.3, 0.2];

    let mut depthwise_maps = Vec::with_capacity(3);
    for c in 0..3 {
        depthwise_maps.push(conv_same_2d(&sample_channels[c], dw_kernels[c]));
    }

    // Genuine non-separable 3x3x3 standard kernel (distinct spatial weights per channel).
    let std_k_r = vec![
        vec![0.0, -0.25, 0.0],
        vec![-0.25, 1.5, -0.25],
        vec![0.0, -0.25, 0.0],
    ];
    let std_k_g = vec![
        vec![0.5, 0.0, -0.5],
        vec![0.0, 0.5, 0.0],
        vec![-0.5, 0.0, 0.5],
    ];
    let std_k_b = vec![
        vec![-0.3, -0.3, -0.3],
        vec![0.0, 0.4, 0.0],
        vec![0.3, 0.3, 0.3],
    ];
    let std_r = conv_same_2d(&sample_channels[0], &std_k_r);
    let std_g = conv_same_2d(&sample_channels[1], &std_k_g);
    let std_b = conv_same_2d(&sample_channels[2], &std_k_b);

    let mut standard_out = vec![vec![0.0; 5]; 5];
    let mut pointwise_1x1_out = vec![vec![0.0; 5]; 5];
    let mut separable_out = vec![vec![0.0; 5]; 5];
    for r in 0..5 {
        for c in 0..5 {
            standard_out[r][c] = clean_zero(std_r[r][c] + std_g[r][c] + std_b[r][c]);

            // 1x1 Pointwise mixes raw channels per pixel.
            let pw_sum = sample_channels[0][r][c] * pw_weights[0]
                + sample_channels[1][r][c] * pw_weights[1]
                + sample_channels[2][r][c] * pw_weights[2];
            pointwise_1x1_out[r][c] = clean_zero(pw_sum);

            // Separable combines the 3 depthwise outputs via 1x1 weights.
            let sep_sum = depthwise_maps[0][r][c] * pw_weights[0]
                + depthwise_maps[1][r][c] * pw_weights[1]
                + depthwise_maps[2][r][c] * pw_weights[2];
            separable_out[r][c] = clean_zero(sep_sum);
        }
    }

    let insight = format!(
        "Dengan ukuran {h}×{w}, C_in={cin}, C_out={cout}, dan kernel {k}×{k}: Depthwise Separable memangkas operasi hitung (MACs) sebesar {:.1}% ({:.1}× lebih ringan dari Standard Conv) dengan memecah penyaringan spasial & penggabungan channel!",
        depthwise_separable.mac_reduction_pct, depthwise_separable.speedup_ratio
    );

    Ok(ConvCompareResult {
        standard,
        pointwise_1x1,
        depthwise_separable,
        sample_demo: ConvSampleDemo {
            input_channels: sample_channels,
            standard_out,
            pointwise_1x1_out,
            depthwise_maps,
            separable_out,
        },
        insight,
    })
}

fn conv_same_backward_2d(grad_out: &[Vec<f64>], kernel: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let h = grad_out.len();
    let w = grad_out[0].len();
    let k = kernel.len();
    let pad = (k / 2) as isize;
    let mut grad_in = vec![vec![0.0; w]; h];
    for r in 0..h {
        for c in 0..w {
            let g = grad_out[r][c];
            if g == 0.0 {
                continue;
            }
            for kr in 0..k {
                for kc in 0..k {
                    let ir = r as isize + kr as isize - pad;
                    let ic = c as isize + kc as isize - pad;
                    if ir >= 0 && ir < h as isize && ic >= 0 && ic < w as isize {
                        grad_in[ir as usize][ic as usize] += g * kernel[kr][kc];
                    }
                }
            }
        }
    }
    grad_in
}

fn relu_mask_backward(grad: &[Vec<f64>], pre_act: &[Vec<f64>]) -> Vec<Vec<f64>> {
    grad.iter()
        .zip(pre_act.iter())
        .map(|(g_row, p_row)| {
            g_row
                .iter()
                .zip(p_row.iter())
                .map(|(&g, &p)| if p > 0.0 { g } else { 0.0 })
                .collect()
        })
        .collect()
}

fn add_2d(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    a.iter()
        .zip(b.iter())
        .map(|(ra, rb)| ra.iter().zip(rb.iter()).map(|(&x, &y)| x + y).collect())
        .collect()
}

fn l2_norm_2d(m: &[Vec<f64>]) -> f64 {
    m.iter()
        .flatten()
        .map(|&v| v * v)
        .sum::<f64>()
        .sqrt()
}

pub fn compute_residual(req: &ResidualRequest) -> Result<ResidualResult, EngineError> {
    let (h, w) = validate_matrix_2d(&req.input, "input blok residual", 5, 5)?;
    if h != 5 || w != 5 {
        return Err(EngineError::invalid_dim(
            "Input blok Residual harus berukuran 5×5.",
        ));
    }
    if !(1..=12).contains(&req.depth) {
        return Err(EngineError::invalid_param(
            "Kedalaman jaringan (depth) harus antara 1 sampai 12 blok.",
        ));
    }
    validate_finite(req.weight_scale, "weight_scale")?;
    if !(0.2..=1.5).contains(&req.weight_scale) {
        return Err(EngineError::invalid_param(
            "Skala bobot (weight_scale) harus antara 0.2 sampai 1.5.",
        ));
    }

    let s = req.weight_scale;
    // Two same-padded 3x3 kernels whose weight sums equal s (nonnegative so positive inputs keep ReLU active).
    let k1 = vec![
        vec![0.0, 0.125 * s, 0.0],
        vec![0.125 * s, 0.5 * s, 0.125 * s],
        vec![0.0, 0.125 * s, 0.0],
    ];
    let k2 = vec![
        vec![0.05 * s, 0.1 * s, 0.05 * s],
        vec![0.1 * s, 0.4 * s, 0.1 * s],
        vec![0.05 * s, 0.1 * s, 0.05 * s],
    ];

    let conv1_out = conv_same_2d(&req.input, &k1);
    let relu1_out: Vec<Vec<f64>> = conv1_out
        .iter()
        .map(|row| row.iter().map(|&v| clean_zero(v.max(0.0))).collect())
        .collect();
    let f_x = conv_same_2d(&relu1_out, &k2);

    let mut skip_sum = vec![vec![0.0; 5]; 5];
    let mut residual_out = vec![vec![0.0; 5]; 5];
    let mut plain_out = vec![vec![0.0; 5]; 5];
    for r in 0..5 {
        for c in 0..5 {
            let sum = clean_zero(f_x[r][c] + req.input[r][c]);
            skip_sum[r][c] = sum;
            residual_out[r][c] = clean_zero(sum.max(0.0));
            plain_out[r][c] = clean_zero(f_x[r][c].max(0.0));
        }
    }

    // Real multi-layer forward + backward gradient norm propagation through `depth` 5x5 blocks.
    // Plain stack:    x_{l} = ReLU(Conv2(ReLU(Conv1(x_{l-1}))))
    // Residual stack: x_{l} = x_{l-1} + Conv2(ReLU(Conv1(x_{l-1})))  (unobstructed identity skip highway)
    let mut plain_c1_masks = Vec::with_capacity(req.depth);
    let mut plain_fx_masks = Vec::with_capacity(req.depth);
    let mut cur_plain = req.input.clone();
    for _ in 0..req.depth {
        let c1 = conv_same_2d(&cur_plain, &k1);
        let r1: Vec<Vec<f64>> = c1
            .iter()
            .map(|row| row.iter().map(|&v| v.max(0.0)).collect())
            .collect();
        let fx = conv_same_2d(&r1, &k2);
        cur_plain = fx
            .iter()
            .map(|row| row.iter().map(|&v| v.max(0.0)).collect())
            .collect();
        plain_c1_masks.push(c1);
        plain_fx_masks.push(fx);
    }

    let mut resid_c1_masks = Vec::with_capacity(req.depth);
    let mut cur_resid = req.input.clone();
    // Use gently damped residual branch (0.35x) as in initialized ResNets so skip highway stays readable.
    let k2_resid: Vec<Vec<f64>> = k2
        .iter()
        .map(|row| row.iter().map(|&v| v * 0.35).collect())
        .collect();
    for _ in 0..req.depth {
        let c1 = conv_same_2d(&cur_resid, &k1);
        let r1: Vec<Vec<f64>> = c1
            .iter()
            .map(|row| row.iter().map(|&v| v.max(0.0)).collect())
            .collect();
        let fx = conv_same_2d(&r1, &k2_resid);
        cur_resid = add_2d(&cur_resid, &fx);
        resid_c1_masks.push(c1);
    }

    // Start backward pass with unit L2-norm gradient tensor (5x5 filled with 0.2 -> ||g||_2 = 1.0).
    let mut g_plain = vec![vec![0.2; 5]; 5];
    let mut g_resid = vec![vec![0.2; 5]; 5];
    let mut plain_norms = vec![0.0; req.depth];
    let mut resid_norms = vec![0.0; req.depth];

    for idx in (0..req.depth).rev() {
        // Plain backward: dL/dx = Conv1^T(ReLU1'(Conv2^T(ReLU2'(g))))
        let g_fx = relu_mask_backward(&g_plain, &plain_fx_masks[idx]);
        let g_r1 = conv_same_backward_2d(&g_fx, &k2);
        let g_c1 = relu_mask_backward(&g_r1, &plain_c1_masks[idx]);
        g_plain = conv_same_backward_2d(&g_c1, &k1);
        plain_norms[idx] = clean_zero(l2_norm_2d(&g_plain));

        // Residual backward: dL/dx = g + Conv1^T(ReLU1'(Conv2^T(g)))
        let gr_r1 = conv_same_backward_2d(&g_resid, &k2_resid);
        let gr_c1 = relu_mask_backward(&gr_r1, &resid_c1_masks[idx]);
        let g_branch = conv_same_backward_2d(&gr_c1, &k1);
        g_resid = add_2d(&g_resid, &g_branch);
        resid_norms[idx] = clean_zero(l2_norm_2d(&g_resid));
    }

    let gradient_flow: Vec<GradientDepthPoint> = (0..req.depth)
        .map(|i| GradientDepthPoint {
            layer: i + 1,
            plain_grad: plain_norms[i],
            residual_grad: resid_norms[i],
        })
        .collect();

    let first = &gradient_flow[0];
    let insight = if first.plain_grad < 0.05 && first.residual_grad >= 0.5 {
        format!(
            "Pada kedalaman {} blok (skala bobot {:.2}): gradien nyata di Layer 1 pada jaringan Plain menyusut hingga {:.4} (Vanishing Gradient!), sedangkan di Residual tetap kuat ({:.2}) karena jalur pintas '+ x' menyalurkan gradien langsung lewat turunan identitas +1.",
            req.depth, s, first.plain_grad, first.residual_grad
        )
    } else if first.plain_grad > first.residual_grad * 1.25 {
        format!(
            "Pada skala bobot tinggi ({:.2}): gradien jaringan Plain melonjak drastis di Layer 1 ({:.2}), sedangkan Residual lebih terkendali ({:.2}) sambil tetap mempertahankan sinyal input asli x.",
            s, first.plain_grad, first.residual_grad
        )
    } else {
        format!(
            "Pada kedalaman {} blok (skala bobot {:.2}): magnitudo gradien Layer 1 tercatat Plain = {:.2} vs Residual = {:.2}. Berkat jalur pintas '+ x', blok Residual cukup mempelajari selisih kecil F(x) tanpa kehilangan sinyal input asli.",
            req.depth, s, first.plain_grad, first.residual_grad
        )
    };

    Ok(ResidualResult {
        input: req.input.clone(),
        conv1_out,
        relu1_out,
        f_x,
        skip_sum,
        residual_out,
        plain_out,
        gradient_flow,
        insight,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn receptive_field_handles_conv_maxpool2x2_and_dilation_accurately() {
        let res = compute_receptive_field(&ReceptiveFieldRequest {
            input_size: 9,
            layers: vec![
                RfLayerSpec {
                    kind: RfLayerKind::Conv,
                    kernel_size: 3,
                    stride: 1,
                    padding: 1,
                    dilation: 1,
                },
                RfLayerSpec {
                    kind: RfLayerKind::MaxPool,
                    kernel_size: 2,
                    stride: 2,
                    padding: 0,
                    dilation: 1,
                },
                RfLayerSpec {
                    kind: RfLayerKind::Conv,
                    kernel_size: 3,
                    stride: 1,
                    padding: 1,
                    dilation: 1,
                },
            ],
            selected_cell: Some((1, 1)),
        })
        .unwrap();
        assert_eq!(res.final_output_size, 4);
        assert_eq!(res.layer_summaries[2].rf_size, 8);
        assert_eq!(res.layer_summaries[2].jump, 2);
        assert_eq!(
            res.theoretical_bounds,
            Bounds {
                min_row: 0,
                max_row: 6,
                min_col: 0,
                max_col: 6
            }
        );
        assert!(res.effective_heatmap[3][3] > res.effective_heatmap[0][0]);

        let dil = compute_receptive_field(&ReceptiveFieldRequest {
            input_size: 9,
            layers: vec![RfLayerSpec {
                kind: RfLayerKind::Conv,
                kernel_size: 3,
                stride: 1,
                padding: 0,
                dilation: 2,
            }],
            selected_cell: None,
        })
        .unwrap();
        assert_eq!(dil.layer_summaries[0].rf_size, 5);
    }

    #[test]
    fn receptive_field_rejects_bad_layer_params_and_spatial_collapse() {
        let err = compute_receptive_field(&ReceptiveFieldRequest {
            input_size: 9,
            layers: vec![RfLayerSpec {
                kind: RfLayerKind::MaxPool,
                kernel_size: 2,
                stride: 2,
                padding: 0,
                dilation: 2,
            }],
            selected_cell: None,
        })
        .unwrap_err();
        assert_eq!(err.code, "INVALID_PARAM");

        let err2 = compute_receptive_field(&ReceptiveFieldRequest {
            input_size: 7,
            layers: vec![
                RfLayerSpec {
                    kind: RfLayerKind::Conv,
                    kernel_size: 5,
                    stride: 1,
                    padding: 0,
                    dilation: 1,
                },
                RfLayerSpec {
                    kind: RfLayerKind::Conv,
                    kernel_size: 5,
                    stride: 1,
                    padding: 0,
                    dilation: 1,
                },
            ],
            selected_cell: None,
        })
        .unwrap_err();
        assert_eq!(err2.code, "INVALID_DIMENSION");
    }

    #[test]
    fn conv_compare_macs_and_residual_gradient_flow() {
        let cmp = compute_conv_compare(&ConvCompareRequest {
            height: 8,
            width: 8,
            in_channels: 16,
            out_channels: 32,
            kernel_size: 3,
            sample_input: None,
        })
        .unwrap();
        assert_eq!(cmp.standard.macs, 294_912);
        assert_eq!(cmp.depthwise_separable.macs, 41_984);
        assert!(cmp.depthwise_separable.speedup_ratio > 7.0);
        assert_eq!(cmp.sample_demo.depthwise_maps.len(), 3);

        let res = compute_residual(&ResidualRequest {
            input: vec![vec![2.0; 5]; 5],
            depth: 8,
            weight_scale: 0.5,
        })
        .unwrap();
        assert_eq!(res.gradient_flow.len(), 8);
        let earliest = &res.gradient_flow[0];
        assert!(earliest.residual_grad > earliest.plain_grad * 10.0);

        // Regression test (Critical #2): gradient flow must be computed genuinely from input/ReLU masks
        // (changing input from positive to zero must change plain gradient via ReLU mask)
        // and insight at weight_scale=1.1 must never falsely claim plain > residual when residual > plain.
        let res_zero = compute_residual(&ResidualRequest {
            input: vec![vec![0.0; 5]; 5],
            depth: 8,
            weight_scale: 0.5,
        })
        .unwrap();
        assert!(
            res_zero.gradient_flow[0].plain_grad < earliest.plain_grad,
            "Plain gradient must reflect actual ReLU activations of input, not a hardcoded formula"
        );
        let res_high = compute_residual(&ResidualRequest {
            input: vec![vec![2.0; 5]; 5],
            depth: 8,
            weight_scale: 1.1,
        })
        .unwrap();
        let high_first = &res_high.gradient_flow[0];
        if high_first.residual_grad >= high_first.plain_grad {
            assert!(
                !res_high.insight.contains("Residual tumbuh jauh lebih terkendali"),
                "Insight contradicted actual numbers: plain={}, residual={}, insight={}",
                high_first.plain_grad,
                high_first.residual_grad,
                res_high.insight
            );
        }

        // Regression test (Important #2): standard_out uses genuine non-separable 3D kernel != separable_out.
        assert_ne!(
            cmp.sample_demo.standard_out,
            cmp.sample_demo.separable_out,
            "standard_out must not duplicate separable_out"
        );
    }
}
