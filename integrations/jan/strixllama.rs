//! strixllama management over native IPC; the helper never exposes a network port.
use serde_json::{json, Value};
use std::{
    collections::{HashMap, VecDeque},
    io::Write,
    path::PathBuf,
    process::{Command, Stdio},
    sync::{atomic::{AtomicU64, Ordering}, Mutex, OnceLock},
};

static SERVER_LOCK: Mutex<()> = Mutex::new(());

const PREVIEW_MAX_ENTRIES: usize = 16;
const PREVIEW_MAX_BYTES: usize = 8 * 1024 * 1024;
static PREVIEW_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
struct PreviewEntry {
    html: String,
    is_svg: bool,
}

#[derive(Default)]
struct PreviewStore {
    order: VecDeque<String>,
    entries: HashMap<String, PreviewEntry>,
}

impl PreviewStore {
    fn insert(&mut self, id: String, entry: PreviewEntry) {
        if let Some(pos) = self.order.iter().position(|x| x == &id) {
            self.order.remove(pos);
        }
        self.order.push_back(id.clone());
        self.entries.insert(id, entry);
        while self.order.len() > PREVIEW_MAX_ENTRIES {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            }
        }
    }

    fn get(&self, id: &str) -> Option<PreviewEntry> {
        self.entries.get(id).cloned()
    }

    fn remove(&mut self, id: &str) {
        if let Some(pos) = self.order.iter().position(|x| x == id) {
            self.order.remove(pos);
        }
        self.entries.remove(id);
    }

    fn clear(&mut self) {
        self.order.clear();
        self.entries.clear();
    }
}

fn preview_store() -> &'static Mutex<PreviewStore> {
    static STORE: OnceLock<Mutex<PreviewStore>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(PreviewStore::default()))
}

fn is_valid_preview_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-')
}

/// Anti-Exfiltration Wall 2: strict offline Content-Security-Policy headers served on every preview response.
/// Blocks all network egress (`connect-src 'none'`, `default-src 'none'`), form submissions, base-tag hijacks,
/// and cross-frame embedding outside Citric Inference itself.
fn preview_csp(is_svg: bool) -> &'static str {
    if is_svg {
        "default-src 'none'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:; connect-src 'none'; form-action 'none'; base-uri 'none'; frame-ancestors http://tauri.localhost http://localhost:1420"
    } else {
        "default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:; media-src data: blob:; connect-src 'none'; form-action 'none'; base-uri 'none'; frame-ancestors http://tauri.localhost http://localhost:1420"
    }
}

const PREVIEW_DIAG_SCRIPT: &str = r#"<script>(function(){
  var MAX_ERR = 20, count = 0;
  function post(msg){ try { window.parent.postMessage(Object.assign({__strixPreview:true}, msg), '*'); } catch(_){} }
  function clip(s){ s = String(s == null ? '' : s); return s.length > 300 ? s.slice(0, 300) + '...' : s; }
  function reportErr(message){ if (count >= MAX_ERR) return; count++; post({kind:'error', message: clip(message)}); }
  window.addEventListener('error', function(e){
    var msg = e && e.message ? e.message : (e && e.target && e.target.tagName ? ('Failed to load <' + e.target.tagName.toLowerCase() + '>') : 'Script error');
    if (e && e.lineno) msg += ' (line ' + e.lineno + ')';
    reportErr(msg);
  }, true);
  window.addEventListener('unhandledrejection', function(e){
    var r = e && e.reason;
    reportErr('Unhandled promise rejection: ' + (r && r.message ? r.message : r));
  });
  var origErr = console.error;
  console.error = function(){
    try { reportErr(Array.prototype.map.call(arguments, clip).join(' ')); } catch(_){}
    if (origErr) return origErr.apply(console, arguments);
  };
  var layoutTimer = null;
  function reportLayout(){
    try {
      var doc = document.documentElement;
      var body = document.body;
      var sw = Math.max(doc ? doc.scrollWidth : 0, body ? body.scrollWidth : 0);
      var sh = Math.max(doc ? doc.scrollHeight : 0, body ? body.scrollHeight : 0);
      var vw = window.innerWidth || 0;
      var vh = window.innerHeight || 0;
      var broken = 0;
      var imgs = document.querySelectorAll('img');
      for (var i = 0; i < imgs.length; i++) {
        if (imgs[i].complete && imgs[i].naturalWidth === 0) broken++;
      }
      post({
        kind: 'layout',
        scrollWidth: sw,
        scrollHeight: sh,
        innerWidth: vw,
        innerHeight: vh,
        overflowX: sw > vw + 2,
        overflowY: sh > vh + 2,
        brokenImages: broken
      });
    } catch(_){}
  }
  function scheduleLayout(){ if (layoutTimer) clearTimeout(layoutTimer); layoutTimer = setTimeout(reportLayout, 150); }
  window.addEventListener('load', scheduleLayout);
  window.addEventListener('resize', scheduleLayout);
  if (typeof ResizeObserver !== 'undefined') {
    window.addEventListener('DOMContentLoaded', function(){
      try { new ResizeObserver(scheduleLayout).observe(document.documentElement); } catch(_){}
      scheduleLayout();
    });
  } else {
    window.addEventListener('DOMContentLoaded', scheduleLayout);
  }
})();</script>"#;

fn inject_preview_wrapper(code: &str, is_svg: bool) -> String {
    if is_svg {
        return format!(
            "<!doctype html><html><head><meta charset=\"utf-8\"><meta name=\"referrer\" content=\"no-referrer\">\
             <style>html,body{{margin:0;padding:12px;box-sizing:border-box;width:100%;height:100%;display:flex;align-items:center;justify-content:center;background:transparent;overflow:auto;}}svg{{max-width:100%;max-height:100%;height:auto;width:auto;display:block;}}</style>\
             </head><body>{}</body></html>",
            code
        );
    }
    let meta = "<meta charset=\"utf-8\"><meta name=\"referrer\" content=\"no-referrer\">";
    format!(
        "<!doctype html><html><head>{}{}{}</head><body>{}</body></html>",
        meta, PREVIEW_DIAG_SCRIPT, "", code
    )
}

fn build_preview_response(entry: Option<PreviewEntry>) -> tauri::http::Response<Vec<u8>> {
    match entry {
        Some(e) => tauri::http::Response::builder()
            .status(200)
            .header("Content-Type", "text/html; charset=utf-8")
            .header("Content-Security-Policy", preview_csp(e.is_svg))
            .header("Referrer-Policy", "no-referrer")
            .header("X-Content-Type-Options", "nosniff")
            .header("Cache-Control", "no-store")
            .body(e.html.into_bytes())
            .unwrap_or_else(|_| {
                tauri::http::Response::builder()
                    .status(500)
                    .body(b"Failed to build preview response".to_vec())
                    .expect("static response")
            }),
        None => tauri::http::Response::builder()
            .status(404)
            .header("Content-Type", "text/plain; charset=utf-8")
            .header("X-Content-Type-Options", "nosniff")
            .header("Cache-Control", "no-store")
            .body(b"Preview not found".to_vec())
            .expect("static response"),
    }
}

pub fn handle_preview_protocol(
    _ctx: tauri::UriSchemeContext<'_, tauri::Wry>,
    request: tauri::http::Request<Vec<u8>>,
) -> tauri::http::Response<Vec<u8>> {
    let raw_id = request.uri().path().trim_matches('/');
    if !is_valid_preview_id(raw_id) {
        return build_preview_response(None);
    }
    let entry = preview_store()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(raw_id);
    build_preview_response(entry)
}

#[tauri::command]
pub fn strixllama_preview_register(code: String, is_svg: bool) -> Result<String, String> {
    if code.len() > PREVIEW_MAX_BYTES {
        return Err("Preview content exceeds 8 MiB limit".into());
    }
    let seq = PREVIEW_SEQ.fetch_add(1, Ordering::Relaxed);
    let id = format!("{:x}-{:x}", std::process::id(), seq);
    let html = inject_preview_wrapper(&code, is_svg);
    preview_store()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(id.clone(), PreviewEntry { html, is_svg });
    Ok(id)
}

#[tauri::command]
pub fn strixllama_preview_clear(id: Option<String>) -> Result<(), String> {
    let mut store = preview_store().lock().unwrap_or_else(|e| e.into_inner());
    match id {
        Some(ref key) if is_valid_preview_id(key) => store.remove(key),
        Some(_) => {}
        None => store.clear(),
    }
    Ok(())
}

#[cfg(windows)]
#[tauri::command]
pub async fn strixllama_capture_preview(
    window: tauri::WebviewWindow,
    x: f64,
    y: f64,
    width: f64,
    height: f64,
) -> Result<String, String> {
    if !x.is_finite()
        || !y.is_finite()
        || !width.is_finite()
        || !height.is_finite()
        || width < 1.0
        || height < 1.0
    {
        return Err("Invalid preview capture bounds".into());
    }
    let clip_x = x.max(0.0);
    let clip_y = y.max(0.0);
    let clip_w = width.min(4096.0);
    let clip_h = height.min(4096.0);
    let params = serde_json::json!({
        "format": "png",
        "fromSurface": true,
        "clip": {
            "x": clip_x,
            "y": clip_y,
            "width": clip_w,
            "height": clip_h,
            "scale": 1.0
        }
    })
    .to_string();

    let (tx, rx) = tokio::sync::oneshot::channel::<Result<String, String>>();
    let tx_slot = std::sync::Arc::new(Mutex::new(Some(tx)));
    let tx_err = tx_slot.clone();

    window
        .with_webview(move |webview| {
            use webview2_com::CallDevToolsProtocolMethodCompletedHandler;
            use windows::core::{w, HSTRING};
            let result = (|| -> Result<(), String> {
                unsafe {
                    let core = webview
                        .controller()
                        .CoreWebView2()
                        .map_err(|e| format!("CoreWebView2 unavailable: {e}"))?;
                    let params_h = HSTRING::from(params);
                    let tx_cb = tx_slot.clone();
                    let handler = CallDevToolsProtocolMethodCompletedHandler::create(Box::new(
                        move |hr, json_str| {
                            if let Some(sender) =
                                tx_cb.lock().unwrap_or_else(|e| e.into_inner()).take()
                            {
                                if let Err(e) = hr {
                                    let _ = sender.send(Err(format!("CDP capture failed: {e}")));
                                } else {
                                    let _ = sender.send(Ok(json_str));
                                }
                            }
                            Ok(())
                        },
                    ));
                    core.CallDevToolsProtocolMethod(w!("Page.captureScreenshot"), &params_h, &handler)
                        .map_err(|e| format!("CallDevToolsProtocolMethod failed: {e}"))?;
                }
                Ok(())
            })();
            if let Err(err) = result {
                if let Some(sender) = tx_err.lock().unwrap_or_else(|e| e.into_inner()).take() {
                    let _ = sender.send(Err(err));
                }
            }
        })
        .map_err(|e| format!("with_webview failed: {e}"))?;

    let raw = tokio::time::timeout(std::time::Duration::from_secs(5), rx)
        .await
        .map_err(|_| "Preview capture timed out".to_string())?
        .map_err(|_| "Preview capture channel closed".to_string())??;

    let parsed: Value =
        serde_json::from_str(&raw).map_err(|e| format!("Invalid CDP capture JSON: {e}"))?;
    let data = parsed
        .get("data")
        .and_then(Value::as_str)
        .ok_or("Missing image data in CDP capture response")?;
    Ok(format!("data:image/png;base64,{data}"))
}

#[cfg(not(windows))]
#[tauri::command]
pub async fn strixllama_capture_preview(
    _window: tauri::WebviewWindow,
    _x: f64,
    _y: f64,
    _width: f64,
    _height: f64,
) -> Result<String, String> {
    Err("Native preview capture is only supported on Windows WebView2".into())
}

/// The text of a document dropped on the chat box. An HTML5 drop hands the webview the file's bytes but not its path
/// (Jan turns Tauri's own drop handling off, since its image drops need the HTML5 events), so the bytes come here raw
/// and are read by the parser Jan's file picker reaches (tauri-plugin-rag), through a temporary file that is removed
/// again. The header x-file-type is the extension, as the picker passes it.
#[tauri::command]
pub async fn strixllama_parse_dropped(request: tauri::ipc::Request<'_>) -> Result<String, String> {
    let bytes: Vec<u8> = match request.body() {
        tauri::ipc::InvokeBody::Raw(bytes) => bytes.clone(),
        // the IPC's postMessage fallback carries them as a JSON array of numbers
        tauri::ipc::InvokeBody::Json(Value::Array(items)) => items.iter()
            .map(|v| v.as_u64().and_then(|n| u8::try_from(n).ok()))
            .collect::<Option<Vec<u8>>>().ok_or("Expected the file's bytes")?,
        _ => return Err("Expected the file's bytes".into()),
    };
    if bytes.len() as u64 > tauri_plugin_rag::MAX_PARSE_FILE_SIZE {
        return Err("File too large (max 200MB)".into());
    }
    // also the temporary file's extension, so nothing but letters and digits
    let file_type: String = request.headers().get("x-file-type").and_then(|v| v.to_str().ok()).unwrap_or("")
        .chars().filter(char::is_ascii_alphanumeric).take(16).collect::<String>().to_ascii_lowercase();
    tauri::async_runtime::spawn_blocking(move || {
        let dir = std::env::temp_dir().join("strixllama-drops");
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let path = dir.join(format!("{}-{nanos}.{}", std::process::id(), if file_type.is_empty() { "bin" } else { &file_type }));
        std::fs::write(&path, &bytes).map_err(|e| e.to_string())?;
        let parsed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || tauri_plugin_rag::parser::parse_document(&path.to_string_lossy(), &file_type)));
        let _ = std::fs::remove_file(&path);
        match parsed {
            Ok(result) => result.map_err(|e| e.to_string()),
            Err(_) => Err("Document parsing failed unexpectedly".into()),
        }
    }).await.map_err(|e| e.to_string())?
}

/// A file the page hands over for saving (issue #5): a code block's download button, a table's CSV, the Logs page. The
/// webview's own download of a blob link saved nowhere visible, so the bytes come here and go into the Downloads
/// folder under the name the page gave (x-file-name, percent-encoded UTF-8), numbered when that name is taken.
/// Returns the path written.
#[tauri::command]
pub async fn strixllama_save_download<R: tauri::Runtime>(app: tauri::AppHandle<R>, request: tauri::ipc::Request<'_>)
        -> Result<String, String> {
    use tauri::Manager;
    let bytes: Vec<u8> = match request.body() {
        tauri::ipc::InvokeBody::Raw(bytes) => bytes.clone(),
        tauri::ipc::InvokeBody::Json(Value::Array(items)) => items.iter()
            .map(|v| v.as_u64().and_then(|n| u8::try_from(n).ok()))
            .collect::<Option<Vec<u8>>>().ok_or("Expected the file's bytes")?,
        _ => return Err("Expected the file's bytes".into()),
    };
    let raw = request.headers().get("x-file-name").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
    let name = percent_decode(&raw);
    // a file name only: no folders, nothing Windows refuses in a name
    let mut clean: String = name.chars()
        .map(|c| if c.is_control() || "<>:\"/\\|?*".contains(c) { '_' } else { c }).collect();
    clean = clean.trim().trim_end_matches(['.', ' ']).to_string();
    if clean.is_empty() || clean.chars().all(|c| c == '.') { clean = "download".into(); }
    let dir = app.path().download_dir().map_err(|e| e.to_string())?;
    tauri::async_runtime::spawn_blocking(move || {
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let (stem, ext) = match clean.rfind('.') {
            Some(i) if i > 0 => (clean[..i].to_string(), clean[i..].to_string()),
            _ => (clean.clone(), String::new()),
        };
        // create_new, so two saves of one name at once cannot land on the same file
        for n in 0..10000 {
            let path = if n == 0 { dir.join(&clean) } else { dir.join(format!("{stem} ({n}){ext}")) };
            match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(mut f) => {
                    f.write_all(&bytes).map_err(|e| e.to_string())?;
                    return Ok(path.to_string_lossy().to_string());
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.to_string()),
            }
        }
        Err("No free name for the file in Downloads".into())
    }).await.map_err(|e| e.to_string())?
}

fn percent_decode(s: &str) -> String {
    let hex = |c: u8| (c as char).to_digit(16).map(|d| d as u8);
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(h), Some(l)) = (hex(b[i + 1]), hex(b[i + 2])) {
                out.push(h * 16 + l);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[tauri::command]
pub async fn strixllama_request(request: Value) -> Result<Value, String> {
    let op = request.get("op").and_then(Value::as_str).ok_or("Missing operation")?;
    if !["catalog", "status", "logs", "slots", "profile", "roots", "save", "start", "stop", "network", "save_network",
         // Downloads (0.6.0): the catalog, a repository's files, and the one download job
         "dl_catalog", "dl_search", "dl_repo", "dl_readme", "dl_info", "dl_start", "dl_status", "dl_pause", "dl_resume",
         "dl_cancel"].contains(&op) {
        return Err("Unsupported strixllama operation".into());
    }
    let op = op.to_owned();
    tauri::async_runtime::spawn_blocking(move || {
        if op == "status" {
            let result = helper(&request);
            if let Ok(ref v) = result {
                if let Some(reason) = v["replacement_needed"].as_str() {
                    if let Ok(_guard) = SERVER_LOCK.try_lock() {
                        let _ = helper(&json!({"op": "replace", "data": {"reason": reason}}));
                    }
                }
            }
            return result;
        }
        if matches!(op.as_str(), "start" | "stop" | "save") {
            let _guard = SERVER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            return helper(&request);
        }
        helper(&request)
    }).await
        .map_err(|_| "The manager stopped unexpectedly".to_owned())?
}

pub fn prepare_uninstall() -> Result<(), String> {
    let _guard = SERVER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    helper(&json!({"op": "stop", "data": {}})).map(|_| ())
}

pub async fn prepare_exit() -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(prepare_uninstall).await
        .map_err(|_| "The manager stopped unexpectedly".to_owned())?
}

pub(crate) fn root() -> PathBuf {
    std::env::var_os("STRIX_ROOT").map(PathBuf::from)
        .or_else(|| std::env::current_exe().ok()?.parent().map(|dir| dir.join("runtime"))
            .filter(|r| r.join("tools/manager.py").is_file()))
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).ancestors().nth(3).unwrap().to_path_buf())
}

pub(crate) fn helper(request: &Value) -> Result<Value, String> {
    use std::io::Read;
    let input = serde_json::to_vec(request).map_err(|_| "Malformed request")?;
    if input.len() > 65536 { return Err(r#"{"code":"request_too_large","error":"The request is too large.","params":{}}"#.into()); }
    let root = root();
    let bundled = root.join("python/python.exe");
    let python = std::env::var_os("STRIX_PYTHON").map(PathBuf::from)
        .unwrap_or_else(|| if bundled.is_file() { bundled } else { "python".into() });
    let mut cmd = Command::new(python);
    cmd.args(["-I","-B","-S"]).arg(root.join("tools/manager.py"));
    cmd.current_dir(&root).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
    #[cfg(windows)] {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let mut child = cmd.spawn().map_err(|_| "The bundled manager could not start")?;
    let outcome = (|| {
        let mut pipe = child.stdin.take().ok_or("Manager pipe unavailable")?;
        pipe.write_all(&input).map_err(|_| "Manager pipe closed")?;
        drop(pipe);
        let mut out = Vec::new();
        child.stdout.take().ok_or("Manager pipe unavailable")?.take((64<<20)+1)
            .read_to_end(&mut out).map_err(|_| "Manager pipe closed")?;
        if out.len()>64<<20 { return Err(r#"{"code":"response_too_large","error":"The response is too large.","params":{}}"#.into()); }
        let v: Value = serde_json::from_slice(&out).map_err(|_| "Malformed manager response")?;
        if v["ok"] != true { return Err(v.to_string()); }
        Ok(v["data"].clone())
    })();
    if outcome.is_err() { let _ = child.kill(); }
    let _ = child.wait();
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_store_register_lookup_evict_and_clear() {
        let mut store = PreviewStore::default();
        for i in 0..(PREVIEW_MAX_ENTRIES + 3) {
            store.insert(
                format!("a-{i:x}"),
                PreviewEntry {
                    html: format!("<p>{i}</p>"),
                    is_svg: false,
                },
            );
        }
        assert_eq!(store.entries.len(), PREVIEW_MAX_ENTRIES);
        assert!(store.get("a-0").is_none());
        assert!(store.get("a-1").is_none());
        assert!(store.get("a-2").is_none());
        assert!(store.get(&format!("a-{:x}", PREVIEW_MAX_ENTRIES + 2)).is_some());

        store.remove(&format!("a-{:x}", PREVIEW_MAX_ENTRIES + 2));
        assert!(store.get(&format!("a-{:x}", PREVIEW_MAX_ENTRIES + 2)).is_none());

        store.clear();
        assert!(store.entries.is_empty());
        assert!(store.order.is_empty());
    }

    #[test]
    fn preview_response_sets_strict_offline_csp_and_rejects_bad_ids() {
        assert!(!is_valid_preview_id("../secret"));
        assert!(!is_valid_preview_id("abc/def"));
        assert!(!is_valid_preview_id(""));
        assert!(is_valid_preview_id("1a2b-3c"));

        let missing = build_preview_response(None);
        assert_eq!(missing.status(), 404);

        let html_res = build_preview_response(Some(PreviewEntry {
            html: inject_preview_wrapper("<h1>hi</h1>", false),
            is_svg: false,
        }));
        assert_eq!(html_res.status(), 200);
        let html_csp = html_res
            .headers()
            .get("Content-Security-Policy")
            .unwrap()
            .to_str()
            .unwrap();
        assert!(html_csp.contains("default-src 'none'"));
        assert!(html_csp.contains("connect-src 'none'"));
        assert!(html_csp.contains("form-action 'none'"));
        assert!(html_csp.contains("script-src 'unsafe-inline' 'unsafe-eval'"));
        assert!(html_csp.contains("frame-ancestors http://tauri.localhost http://localhost:1420"));

        let svg_res = build_preview_response(Some(PreviewEntry {
            html: inject_preview_wrapper("<svg></svg>", true),
            is_svg: true,
        }));
        assert_eq!(svg_res.status(), 200);
        let svg_csp = svg_res
            .headers()
            .get("Content-Security-Policy")
            .unwrap()
            .to_str()
            .unwrap();
        assert!(svg_csp.contains("default-src 'none'"));
        assert!(svg_csp.contains("connect-src 'none'"));
        assert!(!svg_csp.contains("script-src"));
        assert_eq!(
            svg_res.headers().get("Referrer-Policy").unwrap().to_str().unwrap(),
            "no-referrer"
        );
    }
}
