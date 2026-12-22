use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Clone)]
pub struct WorkerManager {
    pub base_url: String,
    child: Arc<Mutex<Option<Child>>>,
    ready: Arc<Mutex<bool>>,
    progress: Arc<Mutex<(u8, String)>>,
    weights_status: Arc<Mutex<Option<serde_json::Value>>>,
}

fn update_progress_state(progress: &Arc<Mutex<(u8, String)>>, pct: u8, stage: &str) {
    if let Ok(mut guard) = progress.lock() {
        if pct > guard.0 {
            guard.0 = pct.min(100);
            guard.1 = stage.to_string();
        } else if pct == guard.0 && guard.1 != stage {
            guard.1 = stage.to_string();
        }
    }
}

fn update_progress_from_log(progress: &Arc<Mutex<(u8, String)>>, line: &str) {
    if line.contains("Starting AuraSense Web Studio") {
        update_progress_state(progress, 12, "Starting local inference server...");
    } else if line.contains("Initializing Stage 1 Master Simulator") {
        update_progress_state(progress, 18, "Loading Stage 1 physical escape predictor...");
    } else if line.contains("Stage 1 Master Simulator initialized") {
        update_progress_state(progress, 30, "Loading Stage 2 sensory manifold...");
    } else if line.contains("Stage 2 model loaded") {
        update_progress_state(progress, 42, "Loading ZCA whitening & conformal prototypes...");
    } else if line.contains("hierarchical conformal prototypes") {
        update_progress_state(progress, 52, "Loading Pillar 2 semantic classifier...");
    } else if line.contains("v4 semantic classifier") {
        update_progress_state(progress, 66, "Loading Level 2 quantum super-ensemble...");
    } else if line.contains("Loading Level 2 Quantum Super-Ensemble") {
        update_progress_state(progress, 72, "Loading GF-PaiNN & Q-GraphGPS checkpoints...");
    } else if line.contains("Loaded successfully on device") {
        update_progress_state(progress, 80, "Calibrating perfumer prototypes...");
    } else if line.contains("Registered tag") {
        if let Ok(mut guard) = progress.lock() {
            let next = (guard.0.max(80) + 1).min(95);
            guard.0 = next;
            guard.1 = "Calibrating perfumer prototypes...".to_string();
        }
    } else if line.contains("Loaded 6 real empirical DREAM observers")
        || line.contains("Engine initialized")
    {
        update_progress_state(progress, 97, "Starting inference API...");
    } else if line.contains("Running on http://") {
        update_progress_state(progress, 99, "Finalizing health check...");
    }
}

impl WorkerManager {
    pub fn start_or_attach() -> Self {
        if let Ok(external_url) = std::env::var("AURASENSE_WORKER_URL") {
            let trimmed = external_url.trim_end_matches('/').to_string();
            return Self {
                base_url: trimmed,
                child: Arc::new(Mutex::new(None)),
                ready: Arc::new(Mutex::new(false)),
                progress: Arc::new(Mutex::new((
                    15,
                    "Connecting to external ML worker...".to_string(),
                ))),
                weights_status: Arc::new(Mutex::new(None)),
            };
        }

        let port = pick_free_port().unwrap_or(18081);
        let base_url = format!("http://127.0.0.1:{port}");

        let (project_root, script_path) = resolve_worker_script();
        let python_bin = resolve_python_bin(&project_root);
        let progress = Arc::new(Mutex::new((
            5u8,
            "Launching local ML runtime...".to_string(),
        )));

        let child_opt = match (&python_bin, &script_path) {
            (Some(py), Some(script)) => {
                let mut cmd = Command::new(py);
                cmd.arg(script)
                    .current_dir(&project_root)
                    .env("HOST", "127.0.0.1")
                    .env("PORT", port.to_string())
                    .env("PYTHONUNBUFFERED", "1")
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped());
                match cmd.spawn() {
                    Ok(mut c) => {
                        if let Some(stdout) = c.stdout.take() {
                            let prog = progress.clone();
                            std::thread::spawn(move || {
                                for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                                    println!("{line}");
                                    update_progress_from_log(&prog, &line);
                                }
                            });
                        }
                        if let Some(stderr) = c.stderr.take() {
                            let prog = progress.clone();
                            std::thread::spawn(move || {
                                for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                                    eprintln!("{line}");
                                    update_progress_from_log(&prog, &line);
                                }
                            });
                        }
                        Some(c)
                    }
                    Err(e) => {
                        eprintln!("[AuraSense Studio] Failed to spawn inference worker ({py:?}): {e}");
                        None
                    }
                }
            }
            _ => {
                eprintln!(
                    "[AuraSense Studio] Inference worker not found (python={python_bin:?}, script={script_path:?})."
                );
                None
            }
        };

        let mgr = Self {
            base_url,
            child: Arc::new(Mutex::new(child_opt)),
            ready: Arc::new(Mutex::new(false)),
            progress,
            weights_status: Arc::new(Mutex::new(None)),
        };

        // Background health monitor so startup is non-blocking and status flips automatically when ready
        let mgr_clone = mgr.clone();
        tokio::spawn(async move {
            let client = reqwest::Client::builder()
                .timeout(Duration::from_secs(2))
                .build()
                .unwrap_or_default();
            let mut ticks: u32 = 0;
            loop {
                let health_url = format!("{}/api/health", mgr_clone.base_url);
                let (ok, weights_json, stage_override) = match client.get(&health_url).send().await {
                    Ok(resp) if resp.status().is_success() => {
                        match resp.json::<serde_json::Value>().await {
                            Ok(val) => {
                                let eng_ready = val
                                    .get("engine_ready")
                                    .and_then(|v| v.as_bool())
                                    .unwrap_or(true);
                                let stage = val
                                    .get("engine_stage")
                                    .and_then(|v| v.as_str())
                                    .map(|s| s.to_string());
                                (eng_ready, Some(val), stage)
                            }
                            Err(_) => (true, None, None),
                        }
                    }
                    _ => (false, None, None),
                };
                if let Some(ref wv) = weights_json {
                    if let Ok(mut wg) = mgr_clone.weights_status.lock() {
                        *wg = Some(wv.clone());
                    }
                }
                if let Ok(mut guard) = mgr_clone.ready.lock() {
                    *guard = ok;
                }
                if ok {
                    if let Ok(mut p) = mgr_clone.progress.lock() {
                        p.0 = 100;
                        p.1 = "Engine Ready".to_string();
                    }
                    tokio::time::sleep(Duration::from_secs(10)).await;
                } else {
                    let weights_missing = weights_json
                        .as_ref()
                        .and_then(|v| v.get("weights_ready"))
                        .and_then(|v| v.as_bool())
                        == Some(false);
                    if weights_missing {
                        if let Ok(mut p) = mgr_clone.progress.lock() {
                            if let Some(wpct) = weights_json
                                .as_ref()
                                .and_then(|v| v.get("weights_progress_pct"))
                                .and_then(|v| v.as_u64())
                            {
                                p.0 = wpct.min(100) as u8;
                            }
                            if let Some(s) = stage_override {
                                p.1 = s;
                            }
                        }
                        tokio::time::sleep(Duration::from_millis(800)).await;
                    } else {
                        ticks = ticks.wrapping_add(1);
                        if ticks % 4 == 0 {
                            if let Ok(mut p) = mgr_clone.progress.lock() {
                                if p.0 < 92 {
                                    p.0 += 1;
                                }
                            }
                        }
                        tokio::time::sleep(Duration::from_millis(350)).await;
                    }
                }
            }
        });

        mgr
    }

    pub fn weights_status(&self) -> Option<serde_json::Value> {
        self.weights_status.lock().ok().and_then(|g| g.clone())
    }

    pub fn is_ready(&self) -> bool {
        self.ready.lock().map(|g| *g).unwrap_or(false)
    }

    pub fn startup_progress(&self) -> (u8, String) {
        if self.is_ready() {
            return (100, "Engine Ready".to_string());
        }
        self.progress
            .lock()
            .map(|g| g.clone())
            .unwrap_or((5, "Launching local ML runtime...".to_string()))
    }

    pub fn shutdown(&self) {
        if let Ok(mut guard) = self.child.lock() {
            if let Some(mut child) = guard.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

impl Drop for WorkerManager {
    fn drop(&mut self) {
        if Arc::strong_count(&self.child) <= 1 {
            self.shutdown();
        }
    }
}

fn pick_free_port() -> Option<u16> {
    TcpListener::bind("127.0.0.1:0")
        .ok()
        .and_then(|l| l.local_addr().ok())
        .map(|a| a.port())
}

fn resolve_worker_script() -> (PathBuf, Option<PathBuf>) {
    if let Ok(explicit) = std::env::var("AURASENSE_WORKER_SCRIPT") {
        let p = PathBuf::from(explicit);
        if p.exists() {
            let root = p
                .parent()
                .and_then(|x| x.parent())
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf();
            return (root, Some(p));
        }
    }

    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.clone());
        if let Some(p) = cwd.parent() {
            candidates.push(p.to_path_buf());
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().take(6) {
            candidates.push(anc.to_path_buf());
        }
    }

    for root in &candidates {
        let script = root.join("web_app").join("server.py");
        if script.exists() {
            return (root.clone(), Some(script));
        }
    }
    (
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
        None,
    )
}

fn resolve_python_bin(project_root: &Path) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("AURASENSE_PYTHON") {
        let p = PathBuf::from(explicit);
        if p.exists() {
            return Some(p);
        }
    }
    let bundled_candidates = [
        project_root.join("runtime").join("bin").join("python"),
        project_root.join("runtime").join("python.exe"),
        PathBuf::from("/d-drive/venv/bin/python"),
        project_root.join(".venv").join("bin").join("python"),
        project_root.join("venv").join("bin").join("python"),
    ];
    for c in bundled_candidates {
        if c.exists() {
            return Some(c);
        }
    }
    Some(PathBuf::from("python3"))
}
