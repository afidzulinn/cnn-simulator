use std::net::SocketAddr;
use std::path::PathBuf;

use cnn_simulator_backend::api::{build_router, AppState};

#[tokio::main]
async fn main() {
    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3001);

    let static_dir = std::env::var("STATIC_DIR")
        .map(PathBuf::from)
        .ok()
        .or_else(|| {
            let default_dist = PathBuf::from("../frontend/dist");
            if default_dist.is_dir() {
                Some(default_dist)
            } else {
                let cwd_dist = PathBuf::from("frontend/dist");
                if cwd_dist.is_dir() {
                    Some(cwd_dist)
                } else {
                    None
                }
            }
        });

    let serving_static = static_dir.as_ref().map(|p| p.display().to_string());
    let app = build_router(AppState::default(), static_dir);

    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    println!("==============================================");
    println!("  Simulator CNN Backend (Rust / Axum)");
    println!("  API aktif di: http://{addr}/api/health");
    if let Some(path) = serving_static {
        println!("  Frontend statis dilayani dari: {path}");
        println!("  Buka simulator di: http://{addr}");
    } else {
        println!("  Mode API saja (jalankan Vite frontend di port 5173)");
    }
    println!("==============================================");

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .expect("Gagal membuka port server backend");
    axum::serve(listener, app)
        .await
        .expect("Server Axum berhenti secara tak terduga");
}
