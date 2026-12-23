use serde::Serialize;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EngineError {
    pub code: &'static str,
    #[serde(rename = "error")]
    pub message: String,
    #[serde(skip)]
    pub status: u16,
}

impl EngineError {
    pub fn invalid_param(message: impl Into<String>) -> Self {
        Self {
            code: "INVALID_PARAM",
            message: message.into(),
            status: 400,
        }
    }

    pub fn invalid_dim(message: impl Into<String>) -> Self {
        Self {
            code: "INVALID_DIMENSION",
            message: message.into(),
            status: 400,
        }
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self {
            code: "SESSION_NOT_FOUND",
            message: message.into(),
            status: 404,
        }
    }

    pub fn numerical(message: impl Into<String>) -> Self {
        Self {
            code: "NUMERICAL_INSTABILITY",
            message: message.into(),
            status: 400,
        }
    }
}

pub fn clean_zero(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

pub fn validate_finite(value: f64, name: &str) -> Result<(), EngineError> {
    if !value.is_finite() {
        return Err(EngineError::invalid_param(format!(
            "Nilai {name} tidak valid (NaN atau tak hingga). Gunakan angka biasa."
        )));
    }
    Ok(())
}

pub fn validate_matrix_2d(
    matrix: &[Vec<f64>],
    name: &str,
    min_size: usize,
    max_size: usize,
) -> Result<(usize, usize), EngineError> {
    let rows = matrix.len();
    if rows < min_size || rows > max_size {
        return Err(EngineError::invalid_dim(format!(
            "Jumlah baris {name} ({rows}) harus di antara {min_size} sampai {max_size}."
        )));
    }
    let cols = matrix[0].len();
    if cols < min_size || cols > max_size {
        return Err(EngineError::invalid_dim(format!(
            "Jumlah kolom {name} ({cols}) harus di antara {min_size} sampai {max_size}."
        )));
    }
    for (r, row) in matrix.iter().enumerate() {
        if row.len() != cols {
            return Err(EngineError::invalid_dim(format!(
                "Baris ke-{} pada {name} panjangnya berbeda ({} vs {}). Semua baris harus sama panjang.",
                r + 1,
                row.len(),
                cols
            )));
        }
        for (c, &val) in row.iter().enumerate() {
            if !val.is_finite() {
                return Err(EngineError::invalid_param(format!(
                    "Nilai {name}[{r}, {c}] tidak valid (NaN/Inf). Masukkan angka biasa."
                )));
            }
        }
    }
    Ok((rows, cols))
}

pub fn pad_2d(input: &[Vec<f64>], padding: usize) -> Vec<Vec<f64>> {
    if padding == 0 {
        return input.to_vec();
    }
    let h = input.len();
    let w = input.first().map_or(0, Vec::len);
    let mut padded = vec![vec![0.0; w + 2 * padding]; h + 2 * padding];
    for r in 0..h {
        for c in 0..w {
            padded[r + padding][c + padding] = input[r][c];
        }
    }
    padded
}
