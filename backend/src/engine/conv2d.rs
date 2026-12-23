use serde::{Deserialize, Serialize};

use super::tensor::{clean_zero, pad_2d, validate_finite, validate_matrix_2d, EngineError};

#[derive(Debug, Clone, Deserialize)]
pub struct Conv2DRequest {
    pub input: Vec<Vec<f64>>,
    pub kernel: Vec<Vec<f64>>,
    #[serde(default)]
    pub bias: f64,
    #[serde(default)]
    pub padding: usize,
    #[serde(default = "default_one")]
    pub stride: usize,
    #[serde(default = "default_one")]
    pub dilation: usize,
}

fn default_one() -> usize {
    1
}

#[derive(Debug, Clone, Serialize)]
pub struct ConvTerm {
    pub in_row: Option<usize>,
    pub in_col: Option<usize>,
    pub padded_row: usize,
    pub padded_col: usize,
    pub input_val: f64,
    pub kernel_row: usize,
    pub kernel_col: usize,
    pub kernel_val: f64,
    pub product: f64,
    pub is_padding: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ConvStep {
    pub step_index: usize,
    pub out_row: usize,
    pub out_col: usize,
    pub terms: Vec<ConvTerm>,
    pub bias: f64,
    pub total: f64,
    pub insight: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Conv2DResult {
    pub padded_input: Vec<Vec<f64>>,
    pub output: Vec<Vec<f64>>,
    pub output_shape: (usize, usize),
    pub effective_kernel: usize,
    pub formula_display: String,
    pub steps: Vec<ConvStep>,
}

fn build_step_insight(out_row: usize, out_col: usize, total: f64, pad_hits: usize) -> String {
    let pad_note = if pad_hits > 0 {
        format!(" ({pad_hits} sel berasal dari bingkai padding 0)")
    } else {
        String::new()
    };

    if total.abs() < 1e-9 {
        format!(
            "Hasil Output[{out_row}, {out_col}] = 0: kontribusi positif dan negatif saling meniadakan (area rata / tidak cocok pola kernel){pad_note}."
        )
    } else if total > 0.0 {
        format!(
            "Hasil Output[{out_row}, {out_col}] = {:.2} (positif): area input di jendela ini cocok dengan pola yang dicari kernel{pad_note}.",
            total
        )
    } else {
        format!(
            "Hasil Output[{out_row}, {out_col}] = {:.2} (negatif): area input memiliki pola berlawanan arah dengan bobot kernel{pad_note}.",
            total
        )
    }
}

pub fn compute_conv2d(req: &Conv2DRequest) -> Result<Conv2DResult, EngineError> {
    let (h, w) = validate_matrix_2d(&req.input, "matriks input", 3, 9)?;
    let (kh, kw) = validate_matrix_2d(&req.kernel, "kernel", 3, 5)?;
    if kh != kw || (kh != 3 && kh != 5) {
        return Err(EngineError::invalid_dim(format!(
            "Kernel harus berbentuk persegi 3×3 atau 5×5 (diterima {kh}×{kw})."
        )));
    }
    validate_finite(req.bias, "bias")?;
    if req.padding > 2 {
        return Err(EngineError::invalid_param(format!(
            "Padding ({}) maksimal 2 agar visualisasi tetap mudah dibaca.",
            req.padding
        )));
    }
    if req.stride < 1 || req.stride > 3 {
        return Err(EngineError::invalid_param(format!(
            "Stride (langkah geser) harus antara 1 sampai 3 (diterima {}).",
            req.stride
        )));
    }
    if req.dilation < 1 || req.dilation > 2 {
        return Err(EngineError::invalid_param(format!(
            "Dilation (jarak renggang kernel) harus 1 atau 2 (diterima {}).",
            req.dilation
        )));
    }

    let k = kh;
    let effective_kernel = (k - 1) * req.dilation + 1;
    let ph = h + 2 * req.padding;
    let pw = w + 2 * req.padding;
    if ph < effective_kernel || pw < effective_kernel {
        return Err(EngineError::invalid_dim(format!(
            "Jangkauan kernel efektif ({effective_kernel}×{effective_kernel}) lebih besar dari input ter-padding ({ph}×{pw}). Kurangi dilation/kernel atau tambah padding."
        )));
    }

    let out_h = (ph - effective_kernel) / req.stride + 1;
    let out_w = (pw - effective_kernel) / req.stride + 1;
    let padded_input = pad_2d(&req.input, req.padding);
    let mut output = vec![vec![0.0; out_w]; out_h];
    let mut steps = Vec::with_capacity(out_h * out_w);

    for out_row in 0..out_h {
        for out_col in 0..out_w {
            let start_r = out_row * req.stride;
            let start_c = out_col * req.stride;
            let mut terms = Vec::with_capacity(k * k);
            let mut sum = 0.0;
            let mut pad_hits = 0usize;

            for kr in 0..k {
                for kc in 0..k {
                    let pr = start_r + kr * req.dilation;
                    let pc = start_c + kc * req.dilation;
                    let is_padding = pr < req.padding
                        || pr >= req.padding + h
                        || pc < req.padding
                        || pc >= req.padding + w;
                    if is_padding {
                        pad_hits += 1;
                    }
                    let in_row = if is_padding { None } else { Some(pr - req.padding) };
                    let in_col = if is_padding { None } else { Some(pc - req.padding) };
                    let input_val = clean_zero(padded_input[pr][pc]);
                    let kernel_val = clean_zero(req.kernel[kr][kc]);
                    let product = clean_zero(input_val * kernel_val);
                    sum += product;
                    terms.push(ConvTerm {
                        in_row,
                        in_col,
                        padded_row: pr,
                        padded_col: pc,
                        input_val,
                        kernel_row: kr,
                        kernel_col: kc,
                        kernel_val,
                        product,
                        is_padding,
                    });
                }
            }

            let total = clean_zero(sum + req.bias);
            output[out_row][out_col] = total;
            steps.push(ConvStep {
                step_index: steps.len(),
                out_row,
                out_col,
                terms,
                bias: clean_zero(req.bias),
                total,
                insight: build_step_insight(out_row, out_col, total, pad_hits),
            });
        }
    }

    let formula_display = if h == w {
        format!(
            "⌊({h} + 2×{} − ({k}−1)×{} − 1) / {}⌋ + 1 = {out_h}  →  Output {out_h}×{out_w}",
            req.padding, req.dilation, req.stride
        )
    } else {
        format!(
            "Tinggi: ⌊({h}+2×{}−{effective_kernel})/{}⌋+1 = {out_h}, Lebar: ⌊({w}+2×{}−{effective_kernel})/{}⌋+1 = {out_w}",
            req.padding, req.stride, req.padding, req.stride
        )
    };

    Ok(Conv2DResult {
        padded_input,
        output,
        output_shape: (out_h, out_w),
        effective_kernel,
        formula_display,
        steps,
    })
}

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
            input,
            kernel,
            bias: 0.0,
            padding: 0,
            stride: 1,
            dilation: 1,
        })
        .unwrap();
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
            input: input.clone(),
            kernel: kernel.clone(),
            bias: 1.0,
            padding: 1,
            stride: 1,
            dilation: 1,
        })
        .unwrap();
        assert_eq!(padded.output_shape, (5, 5));
        assert_eq!(padded.output[0][0], 5.0);
        assert_eq!(padded.output[2][2], 10.0);

        let dilated = compute_conv2d(&Conv2DRequest {
            input,
            kernel,
            bias: 0.0,
            padding: 0,
            stride: 1,
            dilation: 2,
        })
        .unwrap();
        assert_eq!(dilated.effective_kernel, 5);
        assert_eq!(dilated.output_shape, (1, 1));
        assert_eq!(dilated.output[0][0], 9.0);
    }

    #[test]
    fn rejects_invalid_params_and_nan_without_panic() {
        let input = vec![vec![1.0; 5]; 5];
        let kernel = vec![vec![1.0; 3]; 3];
        assert_eq!(
            compute_conv2d(&Conv2DRequest {
                input: input.clone(),
                kernel: kernel.clone(),
                bias: 0.0,
                padding: 0,
                stride: 0,
                dilation: 1
            })
            .unwrap_err()
            .code,
            "INVALID_PARAM"
        );
        assert_eq!(
            compute_conv2d(&Conv2DRequest {
                input: input.clone(),
                kernel: kernel.clone(),
                bias: 0.0,
                padding: 0,
                stride: 1,
                dilation: 3
            })
            .unwrap_err()
            .code,
            "INVALID_PARAM"
        );
        let mut bad_input = input;
        bad_input[0][0] = f64::NAN;
        assert_eq!(
            compute_conv2d(&Conv2DRequest {
                input: bad_input,
                kernel,
                bias: 0.0,
                padding: 0,
                stride: 1,
                dilation: 1
            })
            .unwrap_err()
            .code,
            "INVALID_PARAM"
        );
    }
}
