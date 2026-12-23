use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

use cnn_simulator_backend::api::{build_router, AppState};

async fn send_json(
    app: &axum::Router,
    method: &str,
    uri: &str,
    payload: Option<Value>,
) -> (StatusCode, Value) {
    let builder = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json");
    let body = match payload {
        Some(v) => Body::from(v.to_string()),
        None => Body::empty(),
    };
    let req = builder.body(body).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let json_val: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, json_val)
}

#[tokio::test]
async fn health_and_conv2d_endpoints_work_and_validate() {
    let app = build_router(AppState::default(), None);

    let (status, health) = send_json(&app, "GET", "/api/health", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(health["engine"], "rust-cnn");

    let (status, res) = send_json(
        &app,
        "POST",
        "/api/conv2d",
        Some(json!({
            "input": [
                [10,10,10,0,0],
                [10,10,10,0,0],
                [10,10,10,0,0],
                [10,10,10,0,0],
                [10,10,10,0,0]
            ],
            "kernel": [
                [1,0,-1],
                [1,0,-1],
                [1,0,-1]
            ],
            "padding": 0,
            "stride": 1,
            "dilation": 1
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(res["output"][0], json!([0.0, 30.0, 30.0]));

    let (bad_status, bad_body) = send_json(
        &app,
        "POST",
        "/api/conv2d",
        Some(json!({
            "input": [[1,1,1],[1,1,1],[1,1,1]],
            "kernel": [[1,1,1],[1,1,1],[1,1,1]],
            "stride": 0
        })),
    )
    .await;
    assert_eq!(bad_status, StatusCode::BAD_REQUEST);
    assert_eq!(bad_body["code"], "INVALID_PARAM");
}

#[tokio::test]
async fn pipeline_training_and_modern_endpoints_succeed_and_return_404_for_missing_session() {
    let app = build_router(AppState::default(), None);

    // Pipeline
    let (status, pipe) = send_json(
        &app,
        "POST",
        "/api/pipeline/forward",
        Some(json!({
            "channels": [[[10,10,10,0,0,0],[10,10,10,0,0,0],[10,10,10,0,0,0],[10,10,10,0,0,0],[10,10,10,0,0,0],[10,10,10,0,0,0]]],
            "filters": [{
                "name": "Tepi Vertikal",
                "weights": [[[1,0,-1],[1,0,-1],[1,0,-1]]],
                "bias": 0.0
            }]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(pipe["probabilities"].as_array().unwrap().len(), 3);

    // Training session -> step -> predict -> missing session 404
    let (status, sess) = send_json(
        &app,
        "POST",
        "/api/train/session",
        Some(json!({ "mode": "classifier", "learning_rate": 0.15, "seed": 7 })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let sid = sess["session_id"].as_str().unwrap().to_string();

    let (status, stepped) = send_json(
        &app,
        "POST",
        "/api/train/step",
        Some(json!({ "session_id": sid, "steps": 5 })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(stepped["epoch"], 5);

    let (status, pred) = send_json(
        &app,
        "POST",
        "/api/train/predict",
        Some(json!({
            "session_id": sid,
            "input": [[0,0,1,1,0,0],[0,0,1,1,0,0],[0,0,1,1,0,0],[0,0,1,1,0,0],[0,0,1,1,0,0],[0,0,1,1,0,0]]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(pred["probabilities"].as_array().unwrap().len(), 4);

    let (nf_status, nf_body) = send_json(
        &app,
        "POST",
        "/api/train/step",
        Some(json!({ "session_id": "does-not-exist", "steps": 1 })),
    )
    .await;
    assert_eq!(nf_status, StatusCode::NOT_FOUND);
    assert_eq!(nf_body["code"], "SESSION_NOT_FOUND");

    // Modern endpoints
    let (status, rf) = send_json(
        &app,
        "POST",
        "/api/modern/receptive-field",
        Some(json!({
            "input_size": 9,
            "layers": [
                { "kind": "conv", "kernel_size": 3, "stride": 1, "padding": 1, "dilation": 1 },
                { "kind": "maxpool", "kernel_size": 2, "stride": 2, "padding": 0, "dilation": 1 }
            ]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(rf["final_output_size"], 4);

    let (status, cmp) = send_json(
        &app,
        "POST",
        "/api/modern/conv-compare",
        Some(json!({ "height": 8, "width": 8, "in_channels": 16, "out_channels": 32, "kernel_size": 3 })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(cmp["standard"]["macs"], 294912);

    let (status, resid) = send_json(
        &app,
        "POST",
        "/api/modern/residual",
        Some(json!({
            "input": [[2,2,2,2,2],[2,5,5,5,2],[2,5,8,5,2],[2,5,5,5,2],[2,2,2,2,2]],
            "depth": 6,
            "weight_scale": 0.5
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(resid["gradient_flow"].as_array().unwrap().len(), 6);
}
