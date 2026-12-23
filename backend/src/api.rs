use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Serialize;
use tower_http::cors::CorsLayer;
use tower_http::services::{ServeDir, ServeFile};

use crate::engine::conv2d::{compute_conv2d, Conv2DRequest, Conv2DResult};
use crate::engine::modern::{
    compute_conv_compare, compute_receptive_field, compute_residual, ConvCompareRequest,
    ConvCompareResult, ReceptiveFieldRequest, ReceptiveFieldResult, ResidualRequest,
    ResidualResult,
};
use crate::engine::pipeline::{run_pipeline, PipelineRequest, PipelineResult};
use crate::engine::tensor::EngineError;
use crate::engine::training::{
    CreateSessionRequest, PredictRequest, PredictResult, SessionStore, StepRequest,
    TrainingSnapshot,
};

#[derive(Clone)]
pub struct AppState {
    pub sessions: Arc<RwLock<SessionStore>>,
}

impl Default for AppState {
    fn default() -> Self {
        Self {
            sessions: Arc::new(RwLock::new(SessionStore::new(32))),
        }
    }
}

pub struct ApiError(pub EngineError);

impl From<EngineError> for ApiError {
    fn from(value: EngineError) -> Self {
        Self(value)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = match self.0.status {
            404 => StatusCode::NOT_FOUND,
            _ => StatusCode::BAD_REQUEST,
        };
        (status, Json(self.0)).into_response()
    }
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    engine: &'static str,
    version: &'static str,
}

async fn health_handler() -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        engine: "rust-cnn",
        version: env!("CARGO_PKG_VERSION"),
    })
}

async fn conv2d_handler(Json(req): Json<Conv2DRequest>) -> Result<Json<Conv2DResult>, ApiError> {
    Ok(Json(compute_conv2d(&req)?))
}

async fn pipeline_handler(
    Json(req): Json<PipelineRequest>,
) -> Result<Json<PipelineResult>, ApiError> {
    Ok(Json(run_pipeline(&req)?))
}

async fn train_session_handler(
    State(state): State<AppState>,
    Json(req): Json<CreateSessionRequest>,
) -> Result<Json<TrainingSnapshot>, ApiError> {
    let mut store = state
        .sessions
        .write()
        .unwrap_or_else(|poison| poison.into_inner());
    Ok(Json(store.create_session(req)?))
}

async fn train_step_handler(
    State(state): State<AppState>,
    Json(req): Json<StepRequest>,
) -> Result<Json<TrainingSnapshot>, ApiError> {
    let mut store = state
        .sessions
        .write()
        .unwrap_or_else(|poison| poison.into_inner());
    Ok(Json(store.step(req)?))
}

async fn train_predict_handler(
    State(state): State<AppState>,
    Json(req): Json<PredictRequest>,
) -> Result<Json<PredictResult>, ApiError> {
    let store = state
        .sessions
        .read()
        .unwrap_or_else(|poison| poison.into_inner());
    Ok(Json(store.predict(req)?))
}

async fn receptive_field_handler(
    Json(req): Json<ReceptiveFieldRequest>,
) -> Result<Json<ReceptiveFieldResult>, ApiError> {
    Ok(Json(compute_receptive_field(&req)?))
}

async fn conv_compare_handler(
    Json(req): Json<ConvCompareRequest>,
) -> Result<Json<ConvCompareResult>, ApiError> {
    Ok(Json(compute_conv_compare(&req)?))
}

async fn residual_handler(
    Json(req): Json<ResidualRequest>,
) -> Result<Json<ResidualResult>, ApiError> {
    Ok(Json(compute_residual(&req)?))
}

pub fn build_router(state: AppState, static_dir: Option<PathBuf>) -> Router {
    let api_router = Router::new()
        .route("/api/health", get(health_handler))
        .route("/api/conv2d", post(conv2d_handler))
        .route("/api/pipeline/forward", post(pipeline_handler))
        .route("/api/train/session", post(train_session_handler))
        .route("/api/train/step", post(train_step_handler))
        .route("/api/train/predict", post(train_predict_handler))
        .route("/api/modern/receptive-field", post(receptive_field_handler))
        .route("/api/modern/conv-compare", post(conv_compare_handler))
        .route("/api/modern/residual", post(residual_handler))
        .with_state(state)
        .layer(CorsLayer::permissive());

    if let Some(dir) = static_dir {
        if dir.is_dir() {
            let index = dir.join("index.html");
            let serve = ServeDir::new(&dir).fallback(ServeFile::new(index));
            return api_router.fallback_service(serve);
        }
    }

    api_router
}
