mod db;
mod models;
mod pdf;
mod worker;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{mpsc, Arc};
use std::time::Duration;

use axum::body::Body;
use axum::extract::{Path, Query, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post, put};
use axum::{Json, Router};
use rust_embed::RustEmbed;
use serde_json::{json, Value};
use tower_http::cors::CorsLayer;

use crate::db::Database;
use crate::models::{
    BulkIdsRequest, ExportPdfPayload, SaveScentRequest, ScentListQuery, UpsertLabMoleculeRequest,
};
use crate::pdf::generate_scent_pdf;
use crate::worker::WorkerManager;

#[derive(RustEmbed)]
#[folder = "assets/"]
struct StudioAssets;

#[derive(Clone)]
struct AppState {
    db: Arc<Database>,
    worker: WorkerManager,
    http: reqwest::Client,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let headless = args.iter().any(|a| a == "--headless")
        || std::env::var("AURASENSE_HEADLESS")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);

    let db_path = resolve_db_path();
    let db = Arc::new(Database::open(&db_path).expect("Failed to open SQLite database"));

    if headless {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("Failed to create Tokio runtime");
        rt.block_on(async move {
            let (studio_url, worker, listener, app) = init_server(db, &db_path).await;
            println!("  Mode       : Headless Server ({studio_url})");
            println!("=============================================================");
            let worker_shutdown = worker.clone();
            axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = tokio::signal::ctrl_c().await;
                    worker_shutdown.shutdown();
                })
                .await
                .expect("Studio server exited unexpectedly");
            worker.shutdown();
        });
        return;
    }

    // GUI mode: run Tokio + Axum + ML worker on background thread; Tao/Wry event loop on main thread
    let (tx, rx) = mpsc::channel::<(String, WorkerManager)>();
    let db_clone = db.clone();
    let db_path_clone = db_path.clone();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("Failed to create Tokio runtime");
        rt.block_on(async move {
            let (studio_url, worker, listener, app) = init_server(db_clone, &db_path_clone).await;
            println!("  Mode       : Standalone Desktop Window");
            println!("=============================================================");
            let _ = tx.send((studio_url, worker.clone()));
            let _ = axum::serve(listener, app).await;
            worker.shutdown();
        });
    });

    let (studio_url, worker) = rx.recv().expect("Failed to initialize Studio server");
    run_native_window(&studio_url, worker);
}

async fn init_server(
    db: Arc<Database>,
    db_path: &PathBuf,
) -> (String, WorkerManager, tokio::net::TcpListener, Router) {
    let worker = WorkerManager::start_or_attach();
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(180))
        .build()
        .expect("Failed to build HTTP client");

    let state = AppState {
        db,
        worker: worker.clone(),
        http,
    };

    let app = Router::new()
        .route("/api/health", get(handle_health))
        .route("/api/weights/status", get(handle_weights_status))
        .route("/api/weights/download", post(handle_weights_download))
        .route("/api/observers", get(handle_observers))
        .route("/api/validate-smiles", post(handle_validate_smiles))
        .route("/api/trajectory", post(handle_trajectory))
        .route("/api/evaluate", post(handle_evaluate))
        .route("/api/batch-evaluate", post(handle_evaluate))
        // Lab Molecule Library
        .route("/api/lab-molecules", get(handle_list_lab_molecules).post(handle_create_lab_molecule))
        .route("/api/lab-molecules/bulk-delete", post(handle_bulk_delete_lab_molecules))
        .route(
            "/api/lab-molecules/:id",
            put(handle_update_lab_molecule).delete(handle_delete_lab_molecule),
        )
        // Scents Dashboard & Persistence
        .route("/api/scents", get(handle_list_scents).post(handle_save_scent))
        .route("/api/scents/bulk-delete", post(handle_bulk_delete_scents))
        .route("/api/scents/bulk-export", post(handle_bulk_export_scents))
        .route("/api/scents/:id", get(handle_get_scent).delete(handle_delete_scent))
        .route("/api/scents/:id/export/json", get(handle_export_scent_json))
        .route("/api/scents/:id/export/pdf", get(handle_export_scent_pdf))
        .route("/api/export/pdf", post(handle_export_live_pdf))
        .route("/api/scents/:id/native-save/json", get(handle_native_save_scent_json))
        .route("/api/scents/:id/native-save/pdf", get(handle_native_save_scent_pdf))
        .route("/api/native/save-pdf", post(handle_native_save_live_pdf))
        .route("/api/native/save-json", post(handle_native_save_live_json))
        // Embedded Studio UI
        .route("/", get(serve_index))
        .route("/assets/*path", get(serve_asset))
        .layer(CorsLayer::permissive())
        .with_state(state);

    let host = std::env::var("HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(0);
    let addr: SocketAddr = format!("{host}:{port}")
        .parse()
        .unwrap_or_else(|_| SocketAddr::from(([127, 0, 0, 1], 0)));

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .expect("Failed to bind Studio HTTP listener");
    let local_addr = listener.local_addr().expect("Failed to read local addr");
    let studio_url = format!("http://{local_addr}");

    println!("=============================================================");
    println!("  AuraSense Olfactory Studio (Native Rust Desktop App)");
    println!("  Studio URL : {studio_url}");
    println!("  Database   : {}", db_path.display());
    println!("  ML Worker  : {}", worker.base_url);

    (studio_url, worker, listener, app)
}

fn resolve_db_path() -> PathBuf {
    if let Ok(explicit) = std::env::var("AURASENSE_DATA_DIR") {
        return PathBuf::from(explicit).join("aurasense_studio.db");
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("aurasense-studio")
            .join("aurasense_studio.db");
    }
    PathBuf::from("aurasense_studio.db")
}

fn resolve_downloads_dir() -> PathBuf {
    if let Ok(home) = std::env::var("HOME") {
        let dl = PathBuf::from(&home).join("Downloads");
        if dl.exists() {
            return dl;
        }
        return PathBuf::from(home);
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn unique_download_path(dir: &PathBuf, filename: &str) -> PathBuf {
    let candidate = dir.join(filename);
    if !candidate.exists() {
        return candidate;
    }
    let stem = candidate
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("aurasense_export");
    let ext = candidate.extension().and_then(|e| e.to_str()).unwrap_or("");
    for i in 1..1000 {
        let name = if ext.is_empty() {
            format!("{stem}_{i}")
        } else {
            format!("{stem}_{i}.{ext}")
        };
        let p = dir.join(name);
        if !p.exists() {
            return p;
        }
    }
    candidate
}

fn run_native_window(studio_url: &str, worker: WorkerManager) {
    use tao::dpi::LogicalSize;
    use tao::event::{Event, WindowEvent};
    use tao::event_loop::{ControlFlow, EventLoop};
    use tao::window::WindowBuilder;
    use wry::WebViewBuilder;

    let event_loop = EventLoop::new();
    let window = WindowBuilder::new()
        .with_title("AuraSense | Olfactory Formulation Studio")
        .with_inner_size(LogicalSize::new(1420.0, 900.0))
        .with_min_inner_size(LogicalSize::new(1040.0, 680.0))
        .build(&event_loop)
        .expect("Failed to create desktop window");

    let dl_dir = resolve_downloads_dir();
    let builder = WebViewBuilder::new()
        .with_url(studio_url)
        .with_download_started_handler(move |_uri, dest| {
            let fname = dest
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("aurasense_export")
                .to_string();
            *dest = unique_download_path(&dl_dir, &fname);
            true
        })
        .with_download_completed_handler(|_uri, dest, success| {
            if success {
                if let Some(p) = dest {
                    println!("[AuraSense Studio] Saved file to {}", p.display());
                }
            }
        });

    #[cfg(target_os = "linux")]
    let _webview = {
        use tao::platform::unix::WindowExtUnix;
        use wry::WebViewBuilderExtUnix;
        let vbox = window
            .default_vbox()
            .expect("Failed to access GTK default vbox");
        builder
            .build_gtk(vbox)
            .expect("Failed to initialize WebKitGTK WebView")
    };

    #[cfg(not(target_os = "linux"))]
    let _webview = builder
        .build(&window)
        .expect("Failed to initialize OS WebView");

    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;
        if let Event::WindowEvent {
            event: WindowEvent::CloseRequested,
            ..
        } = event
        {
            worker.shutdown();
            *control_flow = ControlFlow::Exit;
        }
    });
}

// ---------------- Static Embedded Assets ----------------

async fn serve_index() -> impl IntoResponse {
    serve_embedded("index.html")
}

async fn serve_asset(Path(path): Path<String>) -> impl IntoResponse {
    serve_embedded(path.trim_start_matches('/'))
}

fn serve_embedded(rel_path: &str) -> Response {
    match StudioAssets::get(rel_path) {
        Some(content) => {
            let mime = mime_guess::from_path(rel_path).first_or_octet_stream();
            Response::builder()
                .status(StatusCode::OK)
                .header(
                    header::CONTENT_TYPE,
                    HeaderValue::from_str(mime.as_ref())
                        .unwrap_or_else(|_| HeaderValue::from_static("application/octet-stream")),
                )
                .header(header::CACHE_CONTROL, "no-cache, no-store, must-revalidate")
                .body(Body::from(content.data.into_owned()))
                .unwrap()
        }
        None => (StatusCode::NOT_FOUND, "Asset not found").into_response(),
    }
}

// ---------------- Health & ML Proxy ----------------

async fn handle_health(State(state): State<AppState>) -> impl IntoResponse {
    let worker_ok = state.worker.is_ready();
    let (engine_progress, engine_stage) = state.worker.startup_progress();
    let mut payload = json!({
        "status": "online",
        "system": "AuraSense Olfactory Studio",
        "engine_ready": worker_ok,
        "engine_progress": engine_progress,
        "engine_stage": engine_stage,
    });
    if let (Some(dst), Some(ws)) = (payload.as_object_mut(), state.worker.weights_status()) {
        for key in [
            "weights_ready",
            "weights_downloading",
            "weights_missing_count",
            "weights_total_count",
            "weights_progress_pct",
            "weights_error",
            "weights_message",
            "weights_repo_id",
        ] {
            if let Some(val) = ws.get(key) {
                dst.insert(key.to_string(), val.clone());
            }
        }
    }
    Json(payload)
}

async fn handle_weights_status(State(state): State<AppState>) -> impl IntoResponse {
    proxy_get(&state, "/api/weights/status").await
}

async fn handle_weights_download(
    State(state): State<AppState>,
    body: Option<Json<Value>>,
) -> impl IntoResponse {
    let payload = body.map(|b| b.0).unwrap_or_else(|| json!({}));
    proxy_post(&state, "/api/weights/download", payload).await
}

async fn handle_observers(State(state): State<AppState>) -> impl IntoResponse {
    proxy_get(&state, "/api/observers").await
}

async fn handle_validate_smiles(
    State(state): State<AppState>,
    Json(body): Json<Value>,
) -> impl IntoResponse {
    proxy_post(&state, "/api/validate-smiles", body).await
}

async fn handle_trajectory(
    State(state): State<AppState>,
    Json(body): Json<Value>,
) -> impl IntoResponse {
    proxy_post(&state, "/api/trajectory", body).await
}

async fn handle_evaluate(
    State(state): State<AppState>,
    Json(body): Json<Value>,
) -> impl IntoResponse {
    proxy_post(&state, "/api/evaluate", body).await
}

async fn proxy_get(state: &AppState, path: &str) -> Response {
    let url = format!("{}{}", state.worker.base_url, path);
    match state.http.get(&url).send().await {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16())
                .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            match resp.json::<Value>().await {
                Ok(v) => (status, Json(v)).into_response(),
                Err(e) => (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({"status": "error", "message": e.to_string()})),
                )
                    .into_response(),
            }
        }
        Err(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "initializing", "message": "Analytical engine is starting up. Please retry in a moment."})),
        )
            .into_response(),
    }
}

async fn proxy_post(state: &AppState, path: &str, body: Value) -> Response {
    let url = format!("{}{}", state.worker.base_url, path);
    match state.http.post(&url).json(&body).send().await {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16())
                .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            match resp.json::<Value>().await {
                Ok(v) => (status, Json(v)).into_response(),
                Err(e) => (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({"status": "error", "message": e.to_string()})),
                )
                    .into_response(),
            }
        }
        Err(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "initializing", "message": "Analytical engine is still warming up. Please try again in a few seconds."})),
        )
            .into_response(),
    }
}

// ---------------- Lab Molecule Library Handlers ----------------

#[derive(serde::Deserialize)]
struct LabMolQuery {
    q: Option<String>,
}

async fn handle_list_lab_molecules(
    State(state): State<AppState>,
    Query(query): Query<LabMolQuery>,
) -> impl IntoResponse {
    match state.db.list_lab_molecules(query.q.as_deref()) {
        Ok(items) => (StatusCode::OK, Json(json!({"status": "success", "molecules": items}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"status": "error", "message": e}))).into_response(),
    }
}

async fn handle_create_lab_molecule(
    State(state): State<AppState>,
    Json(mut req): Json<UpsertLabMoleculeRequest>,
) -> impl IntoResponse {
    if req.name.trim().is_empty() || req.smiles.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"status": "error", "message": "Both material name and SMILES are required."})),
        )
            .into_response();
    }

    // Validate & enrich SMILES via ML worker when ready
    if state.worker.is_ready() {
        let val_url = format!("{}/api/validate-smiles", state.worker.base_url);
        if let Ok(resp) = state
            .http
            .post(&val_url)
            .json(&json!({"smiles": req.smiles}))
            .send()
            .await
        {
            if let Ok(v) = resp.json::<Value>().await {
                if v.get("valid").and_then(|b| b.as_bool()) == Some(false) {
                    let msg = v
                        .get("message")
                        .and_then(|m| m.as_str())
                        .unwrap_or("Invalid SMILES string.");
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({"status": "error", "message": msg})),
                    )
                        .into_response();
                }
                if let Some(can) = v.get("canonical_smiles").and_then(|s| s.as_str()) {
                    req.smiles = can.to_string();
                }
                if req.mw.is_none() {
                    req.mw = v.get("mw").and_then(|x| x.as_f64());
                }
                if req.bp_celsius.is_none() {
                    req.bp_celsius = v.get("bp_celsius").and_then(|x| x.as_f64());
                }
                if req.tier.trim().is_empty() {
                    if let Some(t) = v.get("suggested_tier").and_then(|s| s.as_str()) {
                        req.tier = t.to_string();
                    }
                }
            }
        }
    }

    match state.db.create_lab_molecule(&req) {
        Ok(mol) => (StatusCode::CREATED, Json(json!({"status": "success", "molecule": mol}))).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"status": "error", "message": e}))).into_response(),
    }
}

async fn handle_update_lab_molecule(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(req): Json<UpsertLabMoleculeRequest>,
) -> impl IntoResponse {
    match state.db.update_lab_molecule(&id, &req) {
        Ok(Some(mol)) => (StatusCode::OK, Json(json!({"status": "success", "molecule": mol}))).into_response(),
        Ok(None) => (StatusCode::NOT_FOUND, Json(json!({"status": "error", "message": "Material not found"}))).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"status": "error", "message": e}))).into_response(),
    }
}

async fn handle_delete_lab_molecule(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    match state.db.delete_lab_molecule(&id) {
        Ok(true) => (StatusCode::OK, Json(json!({"status": "success"}))).into_response(),
        Ok(false) => (StatusCode::NOT_FOUND, Json(json!({"status": "error", "message": "Material not found"}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"status": "error", "message": e}))).into_response(),
    }
}

async fn handle_bulk_delete_lab_molecules(
    State(state): State<AppState>,
    Json(req): Json<BulkIdsRequest>,
) -> impl IntoResponse {
    match state.db.bulk_delete_lab_molecules(&req.ids) {
        Ok(deleted) => (StatusCode::OK, Json(json!({"status": "success", "deleted": deleted}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"status": "error", "message": e}))).into_response(),
    }
}

// ---------------- Scents Dashboard & Export Handlers ----------------

async fn handle_list_scents(
    State(state): State<AppState>,
    Query(query): Query<ScentListQuery>,
) -> impl IntoResponse {
    match state.db.list_scents(&query) {
        Ok(items) => (StatusCode::OK, Json(json!({"status": "success", "scents": items}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"status": "error", "message": e}))).into_response(),
    }
}

async fn handle_get_scent(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    match state.db.get_scent(&id) {
        Ok(Some(scent)) => (StatusCode::OK, Json(json!({"status": "success", "scent": scent}))).into_response(),
        Ok(None) => (StatusCode::NOT_FOUND, Json(json!({"status": "error", "message": "Scent not found"}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"status": "error", "message": e}))).into_response(),
    }
}

async fn handle_save_scent(
    State(state): State<AppState>,
    Json(req): Json<SaveScentRequest>,
) -> impl IntoResponse {
    if req.name.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"status": "error", "message": "Scent name cannot be empty."})),
        )
            .into_response();
    }
    if req.ingredients.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"status": "error", "message": "At least one ingredient is required."})),
        )
            .into_response();
    }
    match state.db.save_scent(&req) {
        Ok(scent) => (StatusCode::OK, Json(json!({"status": "success", "scent": scent}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"status": "error", "message": e}))).into_response(),
    }
}

async fn handle_delete_scent(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    match state.db.delete_scent(&id) {
        Ok(true) => (StatusCode::OK, Json(json!({"status": "success"}))).into_response(),
        Ok(false) => (StatusCode::NOT_FOUND, Json(json!({"status": "error", "message": "Scent not found"}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"status": "error", "message": e}))).into_response(),
    }
}

async fn handle_bulk_delete_scents(
    State(state): State<AppState>,
    Json(req): Json<BulkIdsRequest>,
) -> impl IntoResponse {
    match state.db.bulk_delete_scents(&req.ids) {
        Ok(deleted) => (StatusCode::OK, Json(json!({"status": "success", "deleted": deleted}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"status": "error", "message": e}))).into_response(),
    }
}

async fn handle_bulk_export_scents(
    State(state): State<AppState>,
    Json(req): Json<BulkIdsRequest>,
) -> impl IntoResponse {
    match state.db.get_scents_by_ids(&req.ids) {
        Ok(scents) => {
            let body = serde_json::to_vec_pretty(&json!({
                "exported_at": chrono::Utc::now().to_rfc3339(),
                "count": scents.len(),
                "scents": scents
            }))
            .unwrap_or_default();
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "application/json")
                .header(
                    header::CONTENT_DISPOSITION,
                    "attachment; filename=\"aurasense_scents_bundle.json\"",
                )
                .body(Body::from(body))
                .unwrap()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"status": "error", "message": e}))).into_response(),
    }
}

async fn handle_export_scent_json(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    match state.db.get_scent(&id) {
        Ok(Some(scent)) => {
            let safe_name = sanitize_filename(&scent.name);
            let body = serde_json::to_vec_pretty(&scent).unwrap_or_default();
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "application/json")
                .header(
                    header::CONTENT_DISPOSITION,
                    format!("attachment; filename=\"{safe_name}.json\""),
                )
                .body(Body::from(body))
                .unwrap()
        }
        Ok(None) => (StatusCode::NOT_FOUND, "Scent not found").into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e).into_response(),
    }
}

async fn handle_export_scent_pdf(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    match state.db.get_scent(&id) {
        Ok(Some(scent)) => {
            let payload = ExportPdfPayload {
                name: scent.name.clone(),
                description: scent.description,
                application_type: scent.application_type,
                gender: scent.gender,
                age_group: scent.age_group,
                substrate: scent.substrate,
                observer_id: scent.observer_id,
                ingredients: scent.ingredients,
                summary_top: scent.summary_top,
                summary_heart: scent.summary_heart,
                summary_base: scent.summary_base,
                summary_text: scent.summary_text,
                longevity_hours: scent.longevity_hours,
                prediction: scent.last_prediction,
            };
            pdf_response(&payload)
        }
        Ok(None) => (StatusCode::NOT_FOUND, "Scent not found").into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e).into_response(),
    }
}

async fn handle_export_live_pdf(Json(payload): Json<ExportPdfPayload>) -> impl IntoResponse {
    pdf_response(&payload)
}

#[derive(serde::Deserialize)]
struct NativeSaveJsonRequest {
    filename: String,
    data: Value,
}

async fn save_with_native_dialog(default_name: &str, filter_name: &str, ext: &str, bytes: Vec<u8>) -> Response {
    let dir = resolve_downloads_dir();
    let handle = rfd::AsyncFileDialog::new()
        .set_directory(&dir)
        .set_file_name(default_name)
        .add_filter(filter_name, &[ext])
        .save_file()
        .await;

    let Some(file) = handle else {
        return (StatusCode::OK, Json(json!({"status": "cancelled"}))).into_response();
    };
    let path = file.path().to_path_buf();
    if let Err(e) = std::fs::write(&path, &bytes) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"status": "error", "message": format!("Failed to write file: {e}")})),
        )
            .into_response();
    }
    (
        StatusCode::OK,
        Json(json!({"status": "saved", "path": path.to_string_lossy()})),
    )
        .into_response()
}

async fn handle_native_save_live_pdf(Json(payload): Json<ExportPdfPayload>) -> impl IntoResponse {
    match generate_scent_pdf(&payload) {
        Ok(bytes) => {
            let safe_name = sanitize_filename(&payload.name);
            save_with_native_dialog(&format!("{safe_name}_dossier.pdf"), "PDF Document", "pdf", bytes).await
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"status": "error", "message": e})),
        )
            .into_response(),
    }
}

async fn handle_native_save_live_json(Json(req): Json<NativeSaveJsonRequest>) -> impl IntoResponse {
    let safe_name = sanitize_filename(&req.filename);
    let fname = if safe_name.ends_with(".json") {
        safe_name
    } else {
        format!("{safe_name}.json")
    };
    let bytes = serde_json::to_vec_pretty(&req.data).unwrap_or_default();
    save_with_native_dialog(&fname, "JSON Document", "json", bytes).await
}

async fn handle_native_save_scent_pdf(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    match state.db.get_scent(&id) {
        Ok(Some(scent)) => {
            let safe_name = sanitize_filename(&scent.name);
            let payload = ExportPdfPayload {
                name: scent.name.clone(),
                description: scent.description,
                application_type: scent.application_type,
                gender: scent.gender,
                age_group: scent.age_group,
                substrate: scent.substrate,
                observer_id: scent.observer_id,
                ingredients: scent.ingredients,
                summary_top: scent.summary_top,
                summary_heart: scent.summary_heart,
                summary_base: scent.summary_base,
                summary_text: scent.summary_text,
                longevity_hours: scent.longevity_hours,
                prediction: scent.last_prediction,
            };
            match generate_scent_pdf(&payload) {
                Ok(bytes) => {
                    save_with_native_dialog(&format!("{safe_name}_dossier.pdf"), "PDF Document", "pdf", bytes).await
                }
                Err(e) => (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({"status": "error", "message": e})),
                )
                    .into_response(),
            }
        }
        Ok(None) => (StatusCode::NOT_FOUND, Json(json!({"status": "error", "message": "Scent not found"}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"status": "error", "message": e}))).into_response(),
    }
}

async fn handle_native_save_scent_json(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    match state.db.get_scent(&id) {
        Ok(Some(scent)) => {
            let safe_name = sanitize_filename(&scent.name);
            let bytes = serde_json::to_vec_pretty(&scent).unwrap_or_default();
            save_with_native_dialog(&format!("{safe_name}.json"), "JSON Document", "json", bytes).await
        }
        Ok(None) => (StatusCode::NOT_FOUND, Json(json!({"status": "error", "message": "Scent not found"}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"status": "error", "message": e}))).into_response(),
    }
}

fn pdf_response(payload: &ExportPdfPayload) -> Response {
    match generate_scent_pdf(payload) {
        Ok(bytes) => {
            let safe_name = sanitize_filename(&payload.name);
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "application/pdf")
                .header(
                    header::CONTENT_DISPOSITION,
                    format!("attachment; filename=\"{safe_name}_dossier.pdf\""),
                )
                .body(Body::from(bytes))
                .unwrap()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"status": "error", "message": e})),
        )
            .into_response(),
    }
}

fn sanitize_filename(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    let trimmed = cleaned.trim_matches('_');
    if trimmed.is_empty() {
        "aurasense_scent".to_string()
    } else {
        trimmed.to_string()
    }
}
