"""Apply the strixllama management pages to a Jan v0.8.4 source tree.

    python integrations/jan/apply.py [path to a Jan checkout] [--keep-data-dir]

Every edit is anchored against upstream Jan text and fails loudly rather than guessing if an anchor
has moved, so a Jan version this was not written for is a clear error and not a half-applied tree.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# The name people see, and the one machines use. The package, the binary, the provider id and the
# data directory are the slug; the window, the sidebar, the credits and the installer show the name.
# Up to 0.3.5 the app was Strix Llama (LEGACY_NAME, the name an existing install is found by); it was
# renamed in 0.3.6 so as not to be confused with halo-box/strix-llama.cpp, and the slug stayed, so the
# data, the settings and the app's identity carry over unchanged.
NAME = 'Citric Inference'
LEGACY_NAME = 'Strix Llama'
SLUG = 'strixllama'
# The exe, named after the product since 0.6.2 (it was the slug, strixllama.exe); the install folder is the
# product name, and the setup moves an install from the old folder (NSIS_HOOKS: STRIX_MOVE_TO_PRODUCT_DIR).
BINARY = 'citric-inference'
# The repository on GitHub for this fork (forked from rulith-dev/rulith-inference).
REPO = 'CitrusSquid/Citric-Inference'
# The publisher the installer registers the app under (Jan's configuration names Menlo Research, which
# made Jan, not this build); the uninstall entry and the install-location key go under it.
PUBLISHER = 'Citrus Squid'
# Ours, not Jan's: the installer's file name, the uninstall entry and Settings › General show it.
VERSION = '0.10.0'
ARGS = [a for a in sys.argv[1:] if not a.startswith('-')]
KEEP_DATA_DIR = '--keep-data-dir' in sys.argv
JAN = Path(ARGS[0]).resolve() if ARGS else ROOT / 'src/jan'
# The model pages (StrixLlamaPage lays out the three views), the welcome screen that replaces Jan's
# setup screen, the chat header's model state, the app-wide status poll, and the canned answers the
# browser preview uses (fixtures.ts, imported only by development builds).
UI_FILES = ('StrixLlamaPage.tsx', 'ModelsView.tsx', 'DownloadsView.tsx', 'ConfigurationView.tsx', 'LogsView.tsx', 'Welcome.tsx',
            'ModelState.tsx', 'Sidebar.tsx', 'StrixLlamaSync.tsx', 'parts.tsx', 'store.ts', 'status.ts', 'modelPrefs.ts',
            'attachments.ts', 'compact.ts', 'dates.ts', 'pictures.ts', 'downloads.ts', 'externalLinks.ts',
            'telemetry.ts', 'ChatTelemetry.tsx', 'previewStore.ts', 'previewTools.ts', 'ArtifactPreviewPane.tsx',
            'fixtures.ts', 'tray.ts', 'strixllama.css', 'rulith-theme.css')
# NSIS setup hooks (Tauri's bundle.windows.nsis.installerHooks), run before the files are laid down
NSIS_HOOKS = r"""Var LegacyDir
Var MovedFrom

; An install made before the rename (up to 0.3.5, as Strix Llama). The installer names the folder, the
; uninstall entry, the install-location key and the shortcuts after the product, so the new name's setup
; would install a second copy beside the old one - and the model server's settings and prompt cache live
; under runtime\config in the install folder, tens of GB. So the new version goes into the old folder, as
; an update would, and the old name's entries give way to the new name's (NSIS_HOOK_POSTINSTALL).
!macro STRIX_FIND_LEGACY
  ReadRegStr $LegacyDir HKCU "Software\Menlo Research Pte. Ltd.\@LEGACY@" ""
  ${If} $LegacyDir == ""
    ; the uninstall entry's copy is quoted
    ReadRegStr $LegacyDir HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\@LEGACY@" "InstallLocation"
    StrCpy $0 $LegacyDir 1
    ${If} $0 == '"'
      StrCpy $LegacyDir $LegacyDir "" 1
      StrCpy $LegacyDir $LegacyDir -1
    ${EndIf}
  ${EndIf}
  ${IfNot} ${FileExists} "$LegacyDir\@SLUG@.exe"
    StrCpy $LegacyDir ""
  ${EndIf}
!macroend

; a shortcut under the old name, renamed (it points at the same exe, which has not moved)
!macro STRIX_RENAME_SHORTCUT DIR
  ${If} ${FileExists} "${DIR}\@LEGACY@.lnk"
    ${If} ${FileExists} "${DIR}\${PRODUCTNAME}.lnk"
      Delete "${DIR}\@LEGACY@.lnk"
    ${Else}
      Rename "${DIR}\@LEGACY@.lnk" "${DIR}\${PRODUCTNAME}.lnk"
    ${EndIf}
  ${EndIf}
!macroend

; 0.6.2: the install folder takes the product's name. Up to 0.6.1 it kept the old one, %LOCALAPPDATA%\@LEGACY@
; (the setup is told the folder by the install-location key, and an install made as @LEGACY@ was updated in
; place). A folder named @LEGACY@ is renamed to the product's name beside it - not copied: the same volume, one
; step, and runtime\config - the settings and the prompt cache, tens of GB - goes with it. Only to a name
; nothing else uses, and if anything still holds a file in it the rename fails and the install stays where it
; is, as before.
!macro STRIX_MOVE_TO_PRODUCT_DIR
  Push $R6
  Push $R7
  ${GetFileName} $INSTDIR $R6
  ${GetParent} $INSTDIR $R7
  ${If} $R6 == "@LEGACY@"
  ${AndIf} $R7 != ""
  ${AndIf} ${FileExists} "$INSTDIR\*.*"
    ; an empty folder under the new name (one the setup made itself) does not stand in the way
    RMDir "$R7\${PRODUCTNAME}"
    ${IfNot} ${FileExists} "$R7\${PRODUCTNAME}\*.*"
      ; the setup's working folder is the one to rename: step out of it
      SetOutPath "$R7"
      ClearErrors
      Rename "$INSTDIR" "$R7\${PRODUCTNAME}"
      ${IfNot} ${Errors}
        StrCpy $MovedFrom $INSTDIR
        StrCpy $INSTDIR "$R7\${PRODUCTNAME}"
      ${EndIf}
      SetOutPath $INSTDIR
    ${EndIf}
  ${EndIf}
  Pop $R7
  Pop $R6
!macroend

; a shortcut to the old exe (in the old folder, or in this one under its old name) now opens the new one. The
; setup re-points the Start menu's and the desktop's only when the folder stays; a taskbar pin is a shortcut
; Windows keeps in the user's profile, re-pointed the same way.
!macro STRIX_REPOINT_SHORTCUT LNK
  ${If} ${FileExists} "${LNK}"
    !insertmacro IsShortcutTarget "${LNK}" "$MovedFrom\@SLUG@.exe"
    Pop $0
    ${If} $0 <> 1
      !insertmacro IsShortcutTarget "${LNK}" "$INSTDIR\@SLUG@.exe"
      Pop $0
    ${EndIf}
    ${If} $0 = 1
      CreateShortcut "${LNK}" "$INSTDIR\${MAINBINARYNAME}.exe"
      !insertmacro SetLnkAppUserModelId "${LNK}"
    ${EndIf}
  ${EndIf}
!macroend

; The installed host verifies process ownership and completes its save barrier.
; An older installation must finish running before its files can be replaced.
!macro RULITH_PREPARE_REMOVAL
  ${If} ${FileExists} "$INSTDIR\citric-inference.exe"
  ${AndIf} ${FileExists} "$INSTDIR\runtime\tools\manager.py"
    nsExec::Exec '"$INSTDIR\citric-inference.exe" --prepare-uninstall'
    Pop $0
    ${If} $0 != 0
      Abort "Citric Inference could not finish saving. Retry from the application."
    ${EndIf}
  ${ElseIf} ${FileExists} "$INSTDIR\runtime\tools\manager.py"
    System::Call 'kernel32::SetEnvironmentVariable(t "RULITH_SETUP_ROOT", t "$INSTDIR") i.r0'
    ${If} $0 = 0
      Abort "Citric Inference could not check the existing installation."
    ${EndIf}
    nsExec::Exec `powershell -NoProfile -Command "exit [int][bool](Get-CimInstance Win32_Process -ErrorAction Stop | Where-Object { $$_.ExecutablePath -and $$_.ExecutablePath.StartsWith([IO.Path]::Combine($$env:RULITH_SETUP_ROOT,'runtime') + [IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase) })"`
    Pop $0
    ${If} $0 != 0
      Abort "Stop the running processes in this Citric Inference installation, then retry."
    ${EndIf}
  ${EndIf}
!macroend

!macro NSIS_HOOK_PREUNINSTALL
  !insertmacro RULITH_PREPARE_REMOVAL
!macroend

!macro NSIS_HOOK_PREINSTALL
  !insertmacro STRIX_FIND_LEGACY
  ; only in place of the default folder: a folder chosen on the directory page is kept
  ${If} $LegacyDir != ""
  ${AndIf} $INSTDIR == "$LOCALAPPDATA\${PRODUCTNAME}"
    ; Section Install made the default folder already; it is empty
    SetOutPath "$LOCALAPPDATA"
    RMDir "$INSTDIR"
    StrCpy $INSTDIR $LegacyDir
    SetOutPath $INSTDIR
  ${EndIf}
  !insertmacro RULITH_PREPARE_REMOVAL
  !insertmacro STRIX_MOVE_TO_PRODUCT_DIR
!macroend

!macro NSIS_HOOK_POSTINSTALL
  ; Windows keeps a shortcut's old icon in its icon cache after an update replaces the exe (0.6.1's new icon
  ; stayed the old one on the desktop): rebuild the cache for this user
  ; the exe under its old name (the setup deletes the one the uninstall entry names, which a test install or a
  ; reinstall of an older version may have changed)
  Delete "$INSTDIR\@SLUG@.exe"
  !insertmacro STRIX_REPOINT_SHORTCUT "$SMPROGRAMS\${PRODUCTNAME}.lnk"
  !insertmacro STRIX_REPOINT_SHORTCUT "$DESKTOP\${PRODUCTNAME}.lnk"
  !insertmacro STRIX_REPOINT_SHORTCUT "$APPDATA\Microsoft\Internet Explorer\Quick Launch\User Pinned\TaskBar\${PRODUCTNAME}.lnk"
  nsExec::Exec 'ie4uinit.exe -show'
  ; the old name's uninstall entry and install-location key, now that the new name's cover the same folder
  ; (two entries would uninstall one folder), and its shortcuts, renamed. A taskbar pin is left as it is: it
  ; points at the same exe and keeps working.
  ${If} $LegacyDir != ""
  ${AndIf} $LegacyDir == $INSTDIR
    DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\@LEGACY@"
    DeleteRegKey HKCU "Software\Menlo Research Pte. Ltd.\@LEGACY@"
    DeleteRegKey /ifempty HKCU "Software\Menlo Research Pte. Ltd."
    !insertmacro STRIX_RENAME_SHORTCUT "$SMPROGRAMS"
    !insertmacro STRIX_RENAME_SHORTCUT "$DESKTOP"
  ${EndIf}
!macroend

!macro NSIS_HOOK_POSTUNINSTALL
  ; A model or memory root may be nested anywhere under the install folder.
  ; Remove only empty directories after setup has removed its own inventoried files.
  ${If} $UpdateMode <> 1
    RMDir "$INSTDIR\runtime\logs"
    RMDir "$INSTDIR\runtime\tools\__pycache__"
    RMDir "$INSTDIR\runtime\config"
    RMDir "$INSTDIR\runtime\tools"
    RMDir "$INSTDIR\runtime"
    RMDir "$INSTDIR"
  ${EndIf}
!macroend
""".replace('@LEGACY@', LEGACY_NAME).replace('@SLUG@', SLUG)

def replace_once(path, old, new):
    text = path.read_text(encoding='utf-8')
    if new in text:
        return
    if text.count(old) != 1:
        raise RuntimeError(f'Upstream source changed: {path}')
    path.write_text(text.replace(old, new, 1), encoding='utf-8', newline='\n')


def replace_any_once(path, olds, new):
    text = path.read_text(encoding='utf-8')
    if new in text:
        return
    for old in olds:
        if text.count(old) == 1:
            path.write_text(text.replace(old, new, 1), encoding='utf-8', newline='\n')
            return
    raise RuntimeError(f'Upstream source changed: {path}')

def desktop_lock_files(native):
    """Keep desktop lock checks working when Windows denies process listing."""
    source = native / 'src/core/mcp/lockfile.rs'
    cargo = native / 'Cargo.toml'
    previous = 'features = ["Win32_Storage_FileSystem", "Win32_System_Threading"]'
    old = previous if previous in cargo.read_text(encoding='utf-8') else 'features = ["Win32_Storage_FileSystem"]'
    replace_once(cargo, old, 'features = ["Win32_Storage_FileSystem", "Win32_System_Threading", "Win32_System_Pipes", "Win32_System_RemoteDesktop"]')
    old = source.read_text(encoding='utf-8')
    marker = '        let mut cmd = Command::new("tasklist");'
    if marker in old:
        start = old.rindex('        use std::process::Command;', 0, old.index(marker))
        end = old.index('\n    }', old.index(marker))
        replace_once(source, old[start:end], """        use windows_sys::Win32::{
            Foundation::{CloseHandle, GetLastError, ERROR_ACCESS_DENIED, WAIT_OBJECT_0},
            System::Threading::{OpenProcess, WaitForSingleObject, PROCESS_SYNCHRONIZE},
        };
        unsafe {
            let handle = OpenProcess(PROCESS_SYNCHRONIZE, 0, pid);
            if handle.is_null() {
                return GetLastError() == ERROR_ACCESS_DENIED;
            }
            let exited = WaitForSingleObject(handle, 0) == WAIT_OBJECT_0;
            CloseHandle(handle);
            !exited
        }""")
    # Each test app owns a temporary lock directory for its lifetime.
    folder = """app
        .path()
        .app_data_dir()
        .expect("Failed to get app data dir")"""
    text = source.read_text(encoding='utf-8')
    if 'fn lock_directory' not in text:
        if text.count(folder) != 3:
            raise RuntimeError(f'Upstream lock directories changed: {source}')
        text = text.replace(folder, 'lock_directory(app)')
        helper = """pub(super) fn lock_directory<R: Runtime>(app: &AppHandle<R>) -> PathBuf {
    #[cfg(test)]
    {
        if app.try_state::<tempfile::TempDir>().is_none() {
            app.manage(tempfile::tempdir().expect("temporary lock directory"));
        }
        app.state::<tempfile::TempDir>().path().to_owned()
    }
    #[cfg(not(test))]
    app.path().app_data_dir().expect("Failed to get app data dir")
}

"""
        source.write_text(text.replace('fn get_lock_file_path', helper + 'fn get_lock_file_path'),
                          encoding='utf-8', newline='\n')
    tests = native / 'src/core/mcp/tests.rs'
    text = tests.read_text(encoding='utf-8')
    direct = 'app.handle().path().app_data_dir().expect("app data dir")'
    if direct in text:
        tests.write_text(text.replace(direct, 'super::lockfile::lock_directory(app.handle())'),
                         encoding='utf-8', newline='\n')


def desktop_lifecycle():
    native = JAN / 'src-tauri'
    lib = native / 'src/lib.rs'
    for stale in (
        native / 'src/brain_host.rs',
        JAN / 'web-app/src/routes/brain.tsx',
        native / 'capabilities/brain-host.json',
        native / 'permissions/brain-host.json',
        native / 'capabilities/desktop-commands.json',
        native / 'permissions/desktop-commands.json',
        JAN / 'web-app/src/components/strixllama/BrainHost.tsx',
        JAN / 'web-app/src/components/strixllama/brainBridge.ts',
    ):
        if stale.is_file():
            stale.unlink()

    def write_config(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8', newline='\n')

    path = native / 'tauri.conf.json'
    config = json.loads(path.read_text(encoding='utf-8'))
    security = config['app']['security']
    if isinstance(security.get('csp'), dict) and security['csp'].get('frame-src') == 'https://brain-ui.rulith.invalid':
        del security['csp']['frame-src']
    if isinstance(security.get('capabilities'), list):
        security['capabilities'] = [c for c in security['capabilities'] if c not in ('brain-host', 'desktop-commands')]
    write_config(path, config)

    # Remove any prior Brain registrations before applying the direct lifecycle command.
    text = lib.read_text(encoding='utf-8')
    text = text.replace('#[cfg(windows)]\nmod brain_host;\n', '')
    for cmd in ('brain_host_mode', 'brain_host_setup', 'brain_host_mount', 'brain_host_unmount', 'brain_host_call'):
        text = text.replace(f'        brain_host::{cmd},\n', '')
    text = text.replace('        brain_host_prepare_update,\n', '        strixllama_prepare_update,\n')
    lib.write_text(text, encoding='utf-8', newline='\n')

    update_command = 'strixllama_prepare_update'
    marker = '    // Desktop: include updater commands\n'
    text = lib.read_text(encoding='utf-8')
    if update_command not in text:
        replace_once(lib, marker + '    #[cfg(not(any(target_os = "android", target_os = "ios")))]',
                     '    #[cfg(windows)]\n'
                     '    let app_builder = app_builder.invoke_handler(invoke_commands_with_extras![\n'
                     f'        {update_command},\n'
                     '        core::updater::commands::check_for_app_updates,\n'
                     '        core::updater::commands::is_update_available,\n'
                     '    ]);\n' + marker + '    #[cfg(not(any(windows, target_os = "android", target_os = "ios")))]')

    cargo = native / 'Cargo.toml'
    cargo_text = cargo.read_text(encoding='utf-8')
    if 'webview2-com = "0.38"' not in cargo_text:
        replace_once(cargo, "[target.'cfg(windows)'.dependencies]\n",
                     "[target.'cfg(windows)'.dependencies]\n"
                     'webview2-com = "0.38"\n')
    if 'windows = { version = "0.61"' not in cargo.read_text(encoding='utf-8'):
        replace_once(cargo, "[target.'cfg(windows)'.dependencies]\n",
                     "[target.'cfg(windows)'.dependencies]\n"
                     'windows = { version = "0.61", features = ["Data_Xml_Dom", "UI_Notifications"] }\n')
    else:
        cargo_text = cargo.read_text(encoding='utf-8')
        cargo_text = cargo_text.replace(
            'windows = { version = "0.61", features = ["Win32_System_Com", "Data_Xml_Dom", "UI_Notifications"] }',
            'windows = { version = "0.61", features = ["Data_Xml_Dom", "UI_Notifications"] }',
        )
        cargo_text = cargo_text.replace(
            'windows = { version = "0.61", features = ["Win32_System_Com"] }',
            'windows = { version = "0.61", features = ["Data_Xml_Dom", "UI_Notifications"] }',
        )
        cargo.write_text(cargo_text, encoding='utf-8', newline='\n')
    desktop_lock_files(native)

    # Keep the actual main window and its port alive until the server stops cleanly.
    helpers = '''#[cfg(windows)]
async fn prepare_desktop_exit(app: &tauri::AppHandle, _reason: &'static str) -> Result<(), String> {
    let result = strixllama::prepare_exit().await;
    if result.is_err() {
        desktop_tray::show(app);
        let _ = app.emit_to("main", "strixllama-exit-failed", ());
    } else {
        core::app::settings_store::flush_settings();
    }
    result
}

#[cfg(windows)]
#[tauri::command]
async fn strixllama_prepare_update(app: tauri::AppHandle) -> Result<(), String> {
    prepare_desktop_exit(&app, "update").await
}

#[cfg(windows)]
async fn save_for_quit(app: &tauri::AppHandle) -> bool {
    use std::sync::atomic::Ordering;
    if GRACEFUL_IN_PROGRESS.swap(true, Ordering::SeqCst) { return false; }
    if prepare_desktop_exit(app, "quit").await.is_ok() {
        SHUTTING_DOWN.store(true, Ordering::SeqCst);
        true
    } else {
        GRACEFUL_IN_PROGRESS.store(false, Ordering::SeqCst);
        false
    }
}

#[cfg(windows)]
fn request_saved_exit(app: &tauri::AppHandle, code: i32) {
    let app = app.clone();
    tauri::async_runtime::spawn(async move {
        if save_for_quit(&app).await { app.exit(code); }
    });
}

'''
    anchor = '#[cfg(not(feature = "cli"))]\n#[tauri::command]\nasync fn confirm_exit'
    text = lib.read_text(encoding='utf-8')
    start = text.find('#[cfg(windows)]\nasync fn prepare_desktop_exit(')
    previous = text[start:text.index(anchor)] if start >= 0 else ''
    # Replace an older Brain save helper if present, but refuse unrelated edits.
    if previous and previous != helpers and 'brain_host::' not in previous and hashlib.sha256(previous.encode()).hexdigest() != \
            '27e769329a851d96c4dcdc390329ba55d040e610135490481191d7307378a0bf':
        raise RuntimeError(f'Desktop exit helpers changed: {lib}')
    replace_once(lib, previous + anchor, helpers + anchor)
    replace_once(lib, '    SHUTTING_DOWN.store(true, std::sync::atomic::Ordering::SeqCst);\n    tokio::spawn',
                 '    #[cfg(windows)]\n    { _app_handle.exit(0); return; }\n'
                 '    #[cfg(not(windows))]\n    SHUTTING_DOWN.store(true, std::sync::atomic::Ordering::SeqCst);\n'
                 '    #[cfg(not(windows))]\n    tokio::spawn')
    anchor = '            }\n        }\n        #[cfg(target_os = "macos")]\n        if let RunEvent::Reopen'
    replace_once(lib, anchor, '                #[cfg(windows)]\n                {\n'
                 '                    api.prevent_close();\n                    request_saved_exit(app, 0);\n'
                 '                    return;\n                }\n' + anchor)
    anchor = '        if let RunEvent::ExitRequested { api, code, .. } = &event {'
    replace_once(lib, anchor, '        #[cfg(windows)]\n' + anchor + '\n'
                 '            if !SHUTTING_DOWN.load(Ordering::SeqCst) {\n'
                 '                api.prevent_exit();\n                request_saved_exit(app, code.unwrap_or(0));\n'
                 '            }\n            return;\n        }\n        #[cfg(not(windows))]\n' + anchor)
    uninstall = 'std::process::exit(if brain_host::prepare_uninstall().is_ok()'
    if uninstall in lib.read_text(encoding='utf-8'):
        replace_once(lib, uninstall, uninstall.replace('brain_host::prepare_uninstall', 'setup_exit::prepare'))
    replace_once(lib, 'pub fn run() {\n    let mut builder', 'pub fn run() {\n'
                 '    #[cfg(windows)]\n    if std::env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("--prepare-uninstall")) {\n'
                 '        std::process::exit(if setup_exit::prepare().is_ok() { 0 } else { 1 });\n'
                 '    }\n    let mut builder')
    # The framework cannot veto restart() in ExitRequested. Guard its two
    # normal entry points before either one closes the window.
    system = native / 'src/core/system/commands.rs'
    old = '''#[tauri::command]
pub fn factory_reset<R: Runtime>(
    app_handle: tauri::AppHandle<R>,
    state: State<'_, AppState>,
    keep_app_data: Option<bool>,
    keep_models_and_configs: Option<bool>,
    clear_web_data: Option<bool>,
) {'''
    replace_once(system, old, '''#[cfg(windows)]
#[tauri::command]
pub async fn factory_reset(
    app_handle: tauri::AppHandle,
    keep_app_data: Option<bool>,
    keep_models_and_configs: Option<bool>,
    clear_web_data: Option<bool>,
) -> Result<(), String> {
    crate::prepare_desktop_exit(&app_handle, "quit").await?;
    crate::SHUTTING_DOWN.store(true, std::sync::atomic::Ordering::SeqCst);
    tauri::async_runtime::spawn_blocking(move || {
        let state = app_handle.state::<AppState>();
        reset_desktop(app_handle.clone(), state, keep_app_data, keep_models_and_configs, clear_web_data)
    }).await.map_err(|e| e.to_string())
}

#[cfg(not(windows))]
''' + old + '''
    reset_desktop(app_handle, state, keep_app_data, keep_models_and_configs, clear_web_data)
}

''' + old.replace('#[tauri::command]\npub fn factory_reset', 'fn reset_desktop'))
    old = '#[tauri::command]\npub fn relaunch<R: Runtime>(app: AppHandle<R>) {'
    replace_once(system, old, '''#[cfg(windows)]
#[tauri::command]
pub async fn relaunch(app: AppHandle) -> Result<(), String> {
    crate::prepare_desktop_exit(&app, "quit").await?;
    crate::SHUTTING_DOWN.store(true, std::sync::atomic::Ordering::SeqCst);
    app.restart()
}

#[cfg(not(windows))]
''' + old)
    updater = JAN / 'web-app/src/services/updater/tauri.ts'
    anchor = '// Store key for nonce seed'
    text = updater.read_text(encoding='utf-8')
    if 'brain_host_prepare_update' in text:
        text = text.replace("invoke('brain_host_prepare_update')", "invoke('strixllama_prepare_update')")
        text = text.replace("  try {\n    await update.install()\n  } catch (error) {\n    window.dispatchEvent(new Event('brain-host-update-failed'))\n    throw error\n  }\n",
                            "  await update.install()\n")
        updater.write_text(text, encoding='utf-8', newline='\n')
    replace_once(updater, anchor, '''async function installUpdate(update: Update, onProgress?: Parameters<Update['download']>[0]) {
  if (!IS_WINDOWS) return update.downloadAndInstall(onProgress)
  await update.download(onProgress)
  await invoke('strixllama_prepare_update')
  await update.install()
}

''' + anchor)
    replace_once(updater, '        await update.downloadAndInstall()', '        await installUpdate(update)')
    replace_once(updater, '      await update.downloadAndInstall((event) => {', '      await installUpdate(update, (event) => {')
    hook = JAN / 'web-app/src/hooks/useAppUpdater.ts'
    old = ('      await getServiceHub().models().stopAllModels()\n'
           '      getServiceHub().events().emit(SystemEvent.KILL_SIDECAR)\n'
           '      await new Promise((resolve) => setTimeout(resolve, 1000))')
    replace_once(hook, old, '      if (!IS_WINDOWS) {\n' + '\n'.join('  ' + line for line in old.splitlines()) + '\n      }')


def desktop_tray():
    native = JAN / 'src-tauri'
    lib = native / 'src/lib.rs'
    setup = native / 'src/core/setup.rs'
    for module in ('desktop_tray', 'setup_exit'):
        shutil.copyfile(HERE / (module + '.rs'), native / 'src' / (module + '.rs'))
    replace_once(lib, 'mod strixllama;', 'mod strixllama;\n#[cfg(windows)]\nmod desktop_tray;\n#[cfg(windows)]\nmod setup_exit;')

    # Keep the same desktop tray ID, icon, left-click listener and explicit Quit.
    for anchor in ('use tauri::{\n    menu::{Menu, MenuItem, PredefinedMenuItem},',
                   'pub fn setup_tray(app: &App)'):
        replace_once(setup, '#[cfg(feature = "desktop")]\n' + anchor,
                     '#[cfg(any(windows, feature = "desktop"))]\n' + anchor)
    menu = '    let menu = Menu::with_items(app.handle(), &[&show_i, &separator_i, &quit_i])?;'
    replace_once(setup, menu, '''    #[cfg(windows)]
    let menu = {
        let unload = MenuItem::with_id(app.handle(), "unload", "Unload model", false, None::<&str>)?;
        let menu = Menu::with_items(app.handle(), &[&show_i, &unload, &separator_i, &quit_i])?;
        crate::desktop_tray::bind_menu(app.handle(), show_i, unload, quit_i);
        menu
    };
    #[cfg(not(windows))]
''' + menu)
    replace_once(setup, '            "open" => {\n', '''            #[cfg(windows)]
            "unload" => { let _ = app.emit_to("main", "rulith-tray-unload", ()); }
            #[cfg(windows)]
            "open" => crate::desktop_tray::show(app),
            #[cfg(not(windows))]
            "open" => {
''')
    anchor = '            #[cfg(feature = "desktop")]\n            if option_env!("ENABLE_SYSTEM_TRAY_ICON")'
    if '.on_navigation(' not in lib.read_text(encoding='utf-8'):
        replace_once(lib, anchor, '''            #[cfg(windows)]
            {
                setup_exit::listen(app.handle())?;
                let tray = setup::setup_tray(app);
                if let Err(ref error) = tray { log::error!("Could not create the tray: {error}"); }
                let visible = tray.is_err() || !desktop_tray::start_hidden();
                let config = app.config().app.windows.iter().find(|w| w.label == "main").expect("main window config");
                let nav_app = app.handle().clone();
                tauri::WebviewWindowBuilder::from_config(app, config)?
                    .visible(visible)
                    .focused(visible)
                    .on_navigation(move |url| {
                        let scheme = url.scheme();
                        let is_internal = scheme == "tauri"
                            || scheme == "about"
                            || scheme == "blob"
                            || (matches!(scheme, "http" | "https")
                                && matches!(url.host_str(), Some("tauri.localhost" | "localhost" | "127.0.0.1")));
                        if is_internal {
                            return true;
                        }
                        if matches!(scheme, "http" | "https" | "mailto") {
                            let _ = tauri_plugin_opener::OpenerExt::opener(&nav_app)
                                .open_url(url.as_str(), None::<&str>);
                        }
                        false
                    })
                    .build()?;
            }
            #[cfg(all(not(windows), feature = "desktop"))]
            if option_env!("ENABLE_SYSTEM_TRAY_ICON")''')
    replace_once(lib, '          // when defining deep link schemes', '          #[cfg(windows)]\n'
                 '          desktop_tray::show(_app);\n          // when defining deep link schemes')
    replace_once(lib, '#[cfg(all(not(feature = "cli"), not(target_os = "macos")))]\nfn is_proxy_server_running',
                 '#[cfg(all(not(feature = "cli"), not(any(windows, target_os = "macos"))))]\nfn is_proxy_server_running')
    anchor = '                #[cfg(not(target_os = "macos"))]\n                if is_proxy_server_running(app)'
    replace_once(lib, anchor, '''                #[cfg(windows)]
                if !GRACEFUL_IN_PROGRESS.load(Ordering::SeqCst) && desktop_tray::hide_on_close(app) {
                    api.prevent_close();
                    return;
                }
                #[cfg(not(any(windows, target_os = "macos")))]
                if is_proxy_server_running(app)''')
    # Tao delivers a confirmed Windows end-session directly as Exit. At that
    # point the UI loop is ending; never wait for a WebView acknowledgement.
    anchor = '        if let RunEvent::Exit = event {\n'
    replace_once(lib, anchor, anchor + '''            #[cfg(windows)]
            if !SHUTTING_DOWN.swap(true, Ordering::SeqCst) {
                if let Err(error) = strixllama::prepare_uninstall() {
                    log::warn!("Session ended before the engine finished saving: {error}");
                }
            }
''')

    # Tauri otherwise creates the window before setup can read its preference
    # or subscribe to the first model state. Keep the same configured WebView
    # and Wry args, including status polling when hidden for a long time.
    path = native / 'tauri.windows.conf.json'
    config = json.loads(path.read_bytes())
    main = next(w for w in config['app']['windows'] if w['label'] == 'main')
    main['create'] = False
    args = main.get('additionalBrowserArgs', '--disable-features=msWebOOUI,msPdfOOUI,msSmartScreenProtection')
    if '--disable-background-timer-throttling' not in args.split():
        args += ' --disable-background-timer-throttling'
    main['additionalBrowserArgs'] = args
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')

    hook = JAN / 'web-app/src/hooks/useGeneralSetting.ts'
    general = JAN / 'web-app/src/routes/settings/general.tsx'
    fields = [('closeToTray', 'true'), ('startInTray', 'false')]
    for anchor, line in [
        ('  autoUpdateCheck: boolean\n', '  {key}: boolean\n  {setter}: (value: boolean) => void\n'),
        ('      autoUpdateCheck: true,\n', '      {key}: {default},\n      {setter}: (value) => set({{ {key}: value }}),\n'),
        ('        autoUpdateCheck: state.autoUpdateCheck,\n', '        {key}: state.{key},\n'),
    ]:
        extra = ''.join(line.format(key=key, default=default, setter='set' + key[0].upper() + key[1:])
                        for key, default in fields)
        replace_once(hook, anchor, extra + anchor)
    anchor = '    autoUpdateCheck,\n    setAutoUpdateCheck,\n'
    replace_once(general, anchor, anchor + '    closeToTray, setCloseToTray,\n    startInTray, setStartInTray,\n')
    anchor = "              {!AUTO_UPDATER_DISABLED && (\n"
    items = ''.join(f'''                <CardItem title={{t('strixllama:tray.{key}')}} className="items-center flex-row gap-y-2"
                  actions={{<Switch aria-label={{t('strixllama:tray.{key}')}} checked={{{key}}} onCheckedChange={{set{key[0].upper() + key[1:]}}} />}} />
''' for key, _ in fields)
    replace_once(general, anchor, '              {IS_TAURI && IS_WINDOWS && (<>\n' + items + '              </>)}\n' + anchor)


def main():
    shutil.copyfile(HERE / 'strixllama.rs', JAN / 'src-tauri/src/strixllama.rs')
    ui = JAN / 'web-app/src/components/strixllama'
    ui.mkdir(parents=True, exist_ok=True)
    for name in UI_FILES:
        shutil.copyfile(HERE / name, ui / name)
    # StrixLlamaSync polls the manager for the whole app and registers the one provider Jan's chat
    # needs, so a fresh install can chat without first naming an endpoint in a dialog.
    root = JAN / 'web-app/src/routes/__root.tsx'
    replace_once(root, "import { DataProvider } from '@/providers/DataProvider'\n",
                 "import { DataProvider } from '@/providers/DataProvider'\n"
                 "import { StrixLlamaSync } from '@/components/strixllama/StrixLlamaSync'\n")
    replace_once(root, "            <DataProvider />\n", "            <DataProvider />\n            <StrixLlamaSync />\n")
    # Jan's i18n discovers namespaces with import.meta.glob over locales/**/*.json, so dropping the
    # files in is enough - no registration to patch. A language Jan has but we do not falls back to
    # its own fallbackLng, which is en.
    for locale in sorted(p.name for p in (HERE / 'locales').iterdir() if p.is_dir()):
        target = JAN / 'web-app/src/locales' / locale
        if not target.is_dir():
            raise RuntimeError(f'Jan has no locale {locale}; update integrations/jan/locales')
        shutil.copyfile(HERE / 'locales' / locale / 'strixllama.json', target / 'strixllama.json')
    routes = JAN / 'web-app/src/routes/strixllama'
    routes.mkdir(parents=True, exist_ok=True)
    for view in ('models', 'downloads', 'configuration', 'logs'):
        (routes / f'{view}.tsx').write_text(
            "import { createFileRoute } from '@tanstack/react-router'\n"
            "import StrixLlamaPage from '@/components/strixllama/StrixLlamaPage'\n"
            f"export const Route = createFileRoute('/strixllama/{view}')({{\n"
            f"  component: () => <StrixLlamaPage view=\"{view}\" />,\n}})\n", encoding='utf-8')
    # the sidebar links to /strixllama, so its one entry is active on all three views
    (routes / 'index.tsx').write_text(
        "import { createFileRoute, redirect } from '@tanstack/react-router'\n"
        "export const Route = createFileRoute('/strixllama/')({\n"
        "  beforeLoad: () => { throw redirect({ to: '/strixllama/models' }) },\n})\n", encoding='utf-8')
    # the log view was /strixllama/developer up to 0.2.4; the file is ours, written by this script
    stale = routes / 'developer.tsx'
    if stale.is_file() and "createFileRoute('/strixllama/developer')" in stale.read_text(encoding='utf-8'):
        stale.unlink()
    lib = JAN / 'src-tauri/src/lib.rs'
    replace_once(lib, 'pub mod core;', 'pub mod core;\nmod strixllama;')
    replace_once(lib, 'tauri::generate_handler![', 'tauri::generate_handler![\n            strixllama::strixllama_request,')
    replace_once(lib, '            strixllama::strixllama_request,\n',
                 '            strixllama::strixllama_request,\n            strixllama::strixllama_parse_dropped,\n')
    replace_once(lib, '            strixllama::strixllama_parse_dropped,\n',
                 '            strixllama::strixllama_parse_dropped,\n            strixllama::strixllama_save_download,\n')
    replace_once(JAN / 'src-tauri/src/main.rs', '#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]', '#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]')
    # The chat goes through the app's Rust HTTP client (reqwest), which picks up the Windows
    # system proxy but not its "bypass for 127.*" list - so with Clash or similar on, every
    # request to the local server was handed to the proxy, and when the proxy could not reach it
    # the chat failed with "Bad Gateway" (seen in app.log: proxy(http://127.0.0.1:7897/) intercepts
    # 'http://127.0.0.1:8080/'). reqwest does honour NO_PROXY, for the registry proxy as well.
    replace_once(JAN / 'src-tauri/src/main.rs', "    app_lib::run();\n", """    // strixllama: the model server is on loopback and must never be routed through a proxy
    let mut no_proxy = String::from("127.0.0.1,localhost,::1");
    if let Ok(existing) = std::env::var("NO_PROXY") {
        if !existing.is_empty() {
            no_proxy.push(',');
            no_proxy.push_str(&existing);
        }
    }
    std::env::set_var("NO_PROXY", &no_proxy);

    app_lib::run();
""")
    nav = JAN / 'web-app/src/components/left-sidebar/NavMain.tsx'
    # a tree this script patched before has entries of its own in the main list - the three model pages up
    # to 0.2.4, one model entry in the first 0.2.5 builds - and their imports: take them out first. The model
    # pages are a sidebar group of their own now (Sidebar.tsx), and Settings moved to the sidebar's foot.
    text = nav.read_text(encoding='utf-8')
    for old_line in ("  { title: 'strixllama:tabs.models', url: '/strixllama/models', icon: Database },\n",
                     "  { title: 'strixllama:tabs.configuration', url: '/strixllama/configuration', icon: SlidersHorizontal },\n",
                     "  { title: 'strixllama:tabs.developer', url: '/strixllama/developer', icon: Terminal },\n",
                     "  { title: 'strixllama:title', url: '/strixllama', icon: Cpu, shortcut: <NavStatus /> },\n"):
        text = text.replace(old_line, '')
    text = text.replace("import { LucideIcon, Database, SlidersHorizontal, Terminal } from 'lucide-react'",
                        "import { LucideIcon } from 'lucide-react'")
    text = text.replace("import { LucideIcon, Cpu } from 'lucide-react'\n"
                        "import { NavStatus } from '@/components/strixllama/ModelState'", "import { LucideIcon } from 'lucide-react'")
    nav.write_text(text, encoding='utf-8', newline='\n')
    # Jan never marks the section you are in: an entry with a URL is active on every page under it
    # (Settings on all of /settings, the model entry on all of /strixllama)
    replace_once(nav, "import { Link, useNavigate } from '@tanstack/react-router'",
                 "import { Link, useNavigate, useRouterState } from '@tanstack/react-router'")
    replace_once(nav, "  ).filter((item) => item.title !== 'common:newAgentChat')\n",
                 "  ).filter((item) => item.title !== 'common:newAgentChat')\n"
                 "    .map((item) => ({ ...item, isActive: item.isActive ?? (!!item.url && pathname.startsWith(item.url.replace(/\\/general$/, ''))) }))\n")
    replace_once(nav, "  const navigate = useNavigate()\n",
                 "  const navigate = useNavigate()\n"
                 "  const pathname = useRouterState({ select: (s) => s.location.pathname })\n")
    # Jan's setup screen offers to download Jan's own model; ours finds the model files and loads one
    home = JAN / 'web-app/src/routes/index.tsx'
    thread = JAN / 'web-app/src/routes/threads/$threadId.tsx'
    for page in (home, thread):   # the first 0.2.5 builds put a pill beside the model picker
        text = page.read_text(encoding='utf-8')
        text = (text.replace("import { ModelState } from '@/components/strixllama/ModelState'\n", '')
                    .replace("          <ModelState />\n", ''))
        page.write_text(text, encoding='utf-8', newline='\n')
    replace_once(home, "import SetupScreen from '@/containers/SetupScreen'\n",
                 "import Welcome from '@/components/strixllama/Welcome'\n"
                 "import { ModelBanner } from '@/components/strixllama/ModelState'\n")
    replace_once(home, "    return <SetupScreen />\n", "    return <Welcome />\n")
    # above a new chat and a thread, as Rulith's desktop app has it: why the model cannot answer, and the fix
    replace_once(home, '    <div className="flex h-full flex-col justify-center">\n      <HeaderPage>',
                 '    <div className="flex h-full flex-col justify-center">\n      <ModelBanner />\n      <HeaderPage>')
    replace_once(thread, "import DropdownModelProvider from '@/containers/DropdownModelProvider'\n",
                 "import DropdownModelProvider from '@/containers/DropdownModelProvider'\n"
                 "import { ModelBanner } from '@/components/strixllama/ModelState'\n")
    replace_once(thread, '      <HeaderPage>\n        <div className="flex items-center justify-between w-full pr-2">',
                 '      <ModelBanner />\n      <HeaderPage>\n        <div className="flex items-center justify-between w-full pr-2">')
    # the sidebar in Rulith's shape: flush with a hairline instead of a floating card, the model pages as a
    # group under the chat entries, the loaded model and Settings at its foot (brand() puts the brand block in)
    side = JAN / 'web-app/src/components/left-sidebar/index.tsx'
    replace_once(side, "import { NavProjects } from './NavProjects'\n",
                 "import { NavProjects } from './NavProjects'\n"
                 "import { ModelNav, ModelPanel, SidebarBrand } from '@/components/strixllama/Sidebar'\n")
    replace_once(side, "  SidebarContent,\n", "  SidebarContent,\n  SidebarFooter,\n")
    replace_once(side, '<Sidebar variant="floating" collapsible="offcanvas">', '<Sidebar variant="sidebar" collapsible="offcanvas">')
    replace_once(side, "          <NavMain />\n        </SidebarHeader>", "          <NavMain />\n          <ModelNav />\n        </SidebarHeader>")
    replace_once(side, "        <SidebarRail />", '        <SidebarFooter className="p-0">\n          <ModelPanel />\n        </SidebarFooter>\n        <SidebarRail />')
    drop_nav_entries(nav)
    # Rulith's palette is fixed (rulith-theme.css overrides --primary and --sidebar), so Jan's accent colour
    # picker would change nothing: it goes, kept in the source behind a constant
    interface = JAN / 'web-app/src/routes/settings/interface.tsx'
    replace_once(interface, """              <CardItem
                title="Accent color"
                description="Customize the accent color of the application."
                className="flex-col sm:flex-row items-start sm:items-center sm:justify-between gap-y-2"
                actions={<AccentColorPicker />}
              />""", """              {/* strixllama: Rulith's palette is fixed, see rulith-theme.css */}
              {false && (
              <CardItem
                title="Accent color"
                description="Customize the accent color of the application."
                className="flex-col sm:flex-row items-start sm:items-center sm:justify-between gap-y-2"
                actions={<AccentColorPicker />}
              />
              )}""")
    # Settings in the model pages' layout: the card's name as a small caps label above a bordered card,
    # 13 px titles over 12 px descriptions (Jan's are 16 and 14 px with the name inside the card)
    card = JAN / 'web-app/src/containers/Card.tsx'
    replace_once(card, """        <div className="space-y-1.5">
          <h1 className="font-medium text-foreground">{title}</h1>
          {description && (
            <span className="text-muted-foreground leading-normal">""", """        <div className="space-y-1">
          <h1 className="text-[13px] font-medium text-foreground">{title}</h1>
          {description && (
            <span className="text-xs text-muted-foreground leading-normal">""")
    replace_once(card, """    <div className="bg-card p-4 rounded-lg text-muted-foreground w-full">
      {title && (
        <h1 className="text-foreground font-studio font-medium text-base mb-4">
          {title}
        </h1>
      )}
      {header && header}
      {children}
    </div>""", """    <div className="w-full not-first:mt-2">
      {title && (
        <h1 className="mb-2 text-[11px] font-semibold uppercase tracking-[0.06em] text-[var(--rl-label)]">
          {title}
        </h1>
      )}
      <div className="bg-card border px-4 py-3 rounded-lg text-[13px] text-muted-foreground w-full">
        {header && header}
        {children}
      </div>
    </div>""")
    # "Colored user message bubble" filled your messages with the accent, which is white on dark in Rulith's
    # palette: a blue tint instead (Rulith's link colour; green means a state), the plain grey one when off
    replace_once(JAN / 'web-app/src/containers/MessageItem.tsx', "? 'bg-primary text-primary-foreground'",
                 "? 'bg-[var(--rl-bubble)] text-foreground'")
    # Our provider is llama-server, but Jan builds its requests as for any OpenAI-compatible endpoint, which drops
    # the llama.cpp-only sampling keys: Repeat Penalty, its window and Min P were shown in the chat's parameter panel
    # and never sent. Send them, with the rest of what Jan asserts for its own llama-server (cache_prompt, progress).
    factory = JAN / 'web-app/src/lib/model-factory.ts'
    replace_once(factory,
                 ": createCustomFetch(getRuntimeFetch(), parameters, false, undefined, true)",
                 ": createCustomFetch(getRuntimeFetch(), parameters, provider.provider === 'strixllama', undefined, true)")
    # Both streaming replies and summaries pass through this hook after conversion to request parts.
    anchor = "import { hasVideoSentinel, splitVideoSentinels } from './video-sentinel'\n"
    replace_once(factory, anchor, anchor + "import { picturesFirst } from '@/components/strixllama/pictures'\n")
    anchor = "      includeUsage: true,\n      fetch: fetchImpl,\n"
    replace_once(factory, anchor, anchor +
                 "      transformRequestBody: provider.provider === 'strixllama' ? picturesFirst : undefined,\n")
    # A reply the server ended with an error - every answer in flight when an allocation failed - was saved as an
    # ordinary finished message, cut off mid-sentence and without a Continue button; later turns then copied the
    # cut-off text. It is saved as a stopped turn now, like one the user stopped: marked, and continued in place.
    thread_page = JAN / 'web-app/src/routes/threads/$threadId.tsx'
    # A thread keeps its own copy of the assistant it was started with (thread.json), and that copy is what the chat
    # sends - so the date line brand_text() removes from the default assistant stayed in every existing conversation.
    # It is dropped when the prompt is built: an existing conversation's prefix changes once, then never again.
    replace_once(thread_page, """  const systemMessage = threadAssistant?.instructions
    ? renderInstructions(threadAssistant.instructions)
    : undefined""", """  // strixllama: without the date line Jan's default instructions ended with (see brand_text in apply.py)
  const threadInstructions =
    threadAssistant?.id === 'jan' && threadAssistant.instructions
      ? threadAssistant.instructions.replace(/\\s*Current date: \\{\\{\\s*current_date\\s*\\}\\}\\s*$/, '')
      : threadAssistant?.instructions
  const systemMessage = threadInstructions
    ? renderInstructions(threadInstructions)
    : undefined""")
    replace_once(thread_page, "    onFinish: ({ message, isAbort }) => {\n",
                 "    onFinish: ({ message, isAbort, isError, isDisconnect }) => {\n")
    replace_once(thread_page, "      const isStoppedTurn = isAbort || finishReason === 'length'\n",
                 "      // strixllama: an error or a dropped connection mid-reply leaves a partial too\n"
                 "      const isStoppedTurn = isAbort || isError || isDisconnect || finishReason === 'length'\n")
    converge_settings()
    drop_integrations()
    documents()
    web_tools()
    chat_width()
    compaction()
    date_notes()
    concurrent_tools()
    brand(KEEP_DATA_DIR)
    brand_text()
    desktop_lifecycle()
    desktop_tray()
    security_hardening()
    main_screen_features()
    # Jan's own llama.cpp engine is not loaded at all. Left in, its extension downloads a Vulkan
    # backend on first start (llamacpp-b9967-win-vulkan..., seen in the download tray), starts an
    # embedding server, and registers the provider the picker then has to filter out. Everything
    # that looks it up does so by name with a fallback, as on the platforms where it is absent.
    replace_once(JAN / 'web-app/src/services/core/bundled-extensions.ts', """  {
    load: () => import('@janhq/llamacpp-extension'),
    name: '@janhq/llamacpp-extension',
    productName: 'llama.cpp Inference Engine',
    version: '1.0.1',
    description: 'This extension enables llama.cpp chat completion API calls',
  },
""", """  // strixllama: no llama.cpp engine of Jan's - inference is the server tools/manager.py starts
""")
    from apply_test_overlay import apply_test_overlay
    apply_test_overlay(JAN)
    print('strixllama: native command, pages, sidebar, settings and branding applied to %s' % JAN)


def cut_lines(path, first_line, last_line, expect_first, expect_last):
    """Delete an inclusive 1-based line range, refusing unless both anchors still match.

    apply.py is run again by every build, so this has to be idempotent: once the range is gone the
    file is shorter and the anchors no longer line up, and the call becomes a no-op.
    """
    lines = path.read_text(encoding='utf-8').split('\n')
    if last_line > len(lines):
        return False                       # already cut
    if expect_first not in lines[first_line - 1] or expect_last not in lines[last_line - 1]:
        return False                       # already cut, or upstream moved
    del lines[first_line - 1:last_line]
    path.write_text('\n'.join(lines), encoding='utf-8', newline='\n')
    return True


def cut_block(path, start_marker):
    """Delete the statement beginning at start_marker, through its matching closing brace.

    Anchor-based rather than by line number, because each cut shifts everything after it.
    """
    text = path.read_text(encoding='utf-8')
    if start_marker not in text:
        return False                       # already cut
    start = text.index(start_marker)
    depth, i, seen = 0, start, False
    while i < len(text):
        if text[i] == '{':
            depth += 1
            seen = True
        elif text[i] == '}':
            depth -= 1
            if seen and depth == 0:
                break
        i += 1
    end = text.index('\n', i) + 1          # take the rest of the closing line, e.g. "}, [])"
    path.write_text(text[:start] + text[end:], encoding='utf-8', newline='\n')
    return True


def drop_declarations(path, names):
    """Delete named import specifiers and whole single-line declarations.

    The web app builds with noUnusedLocals, so every card and menu entry removed here takes its
    icon import - and sometimes a constant - down with it.
    """
    lines = path.read_text(encoding='utf-8').split('\n')
    out = []
    for line in lines:
        stripped = line.strip()
        # a specifier on its own line inside a multi-line import
        if any(stripped in (f'{n},', n) for n in names):
            continue
        # a whole single-line import or const
        if any(stripped.startswith(f'import {{ {n} }}') or stripped.startswith(f'const {n} =')
               for n in names):
            continue
        out.append(line)
    path.write_text('\n'.join(out), encoding='utf-8', newline='\n')


def brand(keep_data_dir=False):
    """Make the built app strixllama's rather than Jan's: name, window title, icon, data directory.

    Jan keeps its data in %APPDATA%/<Cargo package name>/data - the threads, the settings, the
    providers - and names the binary after the package too, so the package is renamed along with
    the identifier. That gives this build its own directory instead of sharing an installed Jan's,
    which is what you want for a separate product: two apps writing one settings directory is how
    you lose a conversation history. It does mean an existing Jan install's data is not carried
    over. --keep-data-dir leaves both the package name and the identifier alone.

    This renames a *build* of Jan, which Apache-2.0 allows. NOTICE.md states what it is; do not
    imply that Jan endorses it.
    """
    icons = HERE / 'icons'
    if not (icons / 'icon.ico').is_file():
        subprocess.run([sys.executable, str(HERE / 'make_icons.py')], check=True)
    # A clean Jan checkout ships only icon.png; the other sizes are generated at build time. We
    # write the whole set, because tauri.conf.json's bundle.icon names several of them explicitly
    # and a missing one fails the bundle rather than falling back.
    dst = JAN / 'src-tauri/icons'
    dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    for f in sorted(icons.iterdir()):
        if f.suffix in ('.png', '.ico', '.icns'):
            shutil.copyfile(f, dst / f.name)
            copied += 1

    conf = JAN / 'src-tauri/tauri.conf.json'
    data = json.loads(conf.read_text(encoding='utf-8'))
    data['productName'] = NAME
    data['mainBinaryName'] = BINARY    # rulith-inference.exe (strixllama.exe up to 0.6.1)
    data.setdefault('bundle', {})['publisher'] = PUBLISHER
    data['version'] = VERSION
    # Settings › General reads the web app's package version
    web_pkg = JAN / 'web-app/package.json'
    web = json.loads(web_pkg.read_text(encoding='utf-8'))
    # ...and its build type-checks before Vite runs, against the committed routeTree.gen.ts, which does
    # not list the /strixllama routes: a fresh checkout failed there. Vite's router plugin writes the
    # tree as the build starts, so type-check after it.
    build = web.get('scripts', {}).get('build')
    if web.get('version') != VERSION or build == 'tsc -b && vite build':
        web['version'] = VERSION
        if build == 'tsc -b && vite build':
            web['scripts']['build'] = 'vite build && tsc -b'
        web_pkg.write_text(json.dumps(web, indent=2, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    cargo = JAN / 'src-tauri/Cargo.toml'
    if not keep_data_dir:
        data['identifier'] = 'dev.citrussquid.citric-inference'
        replace_once(cargo, '[package]\nname = "Jan"\n', '[package]\nname = "strixllama"\n')
        replace_once(cargo, 'default-run = "Jan"\n', 'default-run = "strixllama"\n')
    text = cargo.read_text(encoding='utf-8')
    start = text.index('[package]')
    end = text.index('\n[', start + 1)
    section, count = re.subn(r'(?m)^version = "[^"\n]*"$', f'version = "{VERSION}"', text[start:end])
    if count != 1:
        raise RuntimeError(f'Upstream source changed: {cargo}')
    if section != text[start:end]:
        cargo.write_text(text[:start] + section + text[end:], encoding='utf-8', newline='\n')
    lock = cargo.with_name('Cargo.lock')
    if lock.is_file():
        package = re.search(r'(?m)^name = "(Jan|strixllama)"$', section)[1]
        original = lock.read_bytes()
        newline = '\r\n' if b'\r\n' in original else '\n'
        updated, count = re.subn(r'(?m)^\[\[package\]\]\nname = "(?:Jan|strixllama)"\nversion = "[^"\n]+"$',
                                 f'[[package]]\nname = "{package}"\nversion = "{VERSION}"', lock.read_text(encoding='utf-8'))
        if count != 1:
            raise RuntimeError(f'Upstream source changed: {lock}')
        if updated.replace('\n', newline).encode('utf-8') != original:
            lock.write_text(updated, encoding='utf-8', newline=newline)
    if not keep_data_dir:
        # No jan-cli: it serves Jan's engine, brand() already stops installing it, and Tauri
        # bundles every [[bin]] of the package - so an unbuilt one fails the bundle outright.
        cli_bin = '[[bin]]\nname = "jan-cli"\npath = "src/bin/jan-cli.rs"\nrequired-features = ["cli"]\n'
        text = cargo.read_text(encoding='utf-8')
        if cli_bin in text:
            cargo.write_text(text.replace(cli_bin, '', 1), encoding='utf-8', newline='\n')
        # ...and without the explicit target cargo would auto-discover src/bin/jan-cli.rs and try
        # to compile it without its feature. Discovery off covers src/main.rs too, so the one
        # binary is declared explicitly.
        replace_once(cargo, '[package]\nname = "strixllama"\n', '[package]\nname = "strixllama"\nautobins = false\n')
        replace_once(cargo, '[lib]\nname = "app_lib"\n',
                     '[[bin]]\nname = "strixllama"\npath = "src/main.rs"\n\n[lib]\nname = "app_lib"\n')
        # The Tauri CLI has its own discovery too: it bundles every file under src/bin whatever
        # Cargo.toml says, and fails when the binary was never built. The source goes.
        cli_src = JAN / 'src-tauri/src/bin/jan-cli.rs'
        if cli_src.is_file():
            cli_src.unlink()
            if not any(cli_src.parent.iterdir()):
                cli_src.parent.rmdir()
        # The bundle-identifier constant is only used to look for a legacy settings file to
        # migrate, and the migration deletes the file it copies. Pointed at Jan's directory, a
        # first run would carry off - and remove - an installed Jan's settings.
        constants = JAN / 'src-tauri/src/core/app/constants.rs'
        replace_any_once(constants,
                         ['pub const TAURI_BUNDLE_IDENTIFIER: &str = "jan.ai.app";',
                          'pub const TAURI_BUNDLE_IDENTIFIER: &str = "dev.rulith.strixllama";'],
                         'pub const TAURI_BUNDLE_IDENTIFIER: &str = "dev.citrussquid.citric-inference";')
        replace_any_once(constants,
                         ['assert_eq!(TAURI_BUNDLE_IDENTIFIER, "jan.ai.app");',
                          'assert_eq!(TAURI_BUNDLE_IDENTIFIER, "dev.rulith.strixllama");'],
                         'assert_eq!(TAURI_BUNDLE_IDENTIFIER, "dev.citrussquid.citric-inference");')
    # The updater, pointed at this project's releases and this project's key. Jan's configuration named
    # Jan's endpoints and carried Jan's signing key, so an upstream release would have verified and installed
    # over this build - runtime and model pages gone - and up to 0.2.4 the updater was simply off. Since 0.2.5
    # every release carries latest.json and a signature made with the key whose public half is updater.pub;
    # an update is installed only if it verifies against that. The private key never enters the repository:
    # a build signs only when TAURI_SIGNING_PRIVATE_KEY is set, and one without it still checks for, verifies
    # and installs official releases (tools/make_update_manifest.py writes latest.json at release time).
    plugins = data.get('plugins') or {}
    plugins['updater'] = {
        'pubkey': (HERE / 'updater.pub').read_text(encoding='utf-8').strip(),
        'endpoints': [f'https://github.com/{REPO}/releases/latest/download/latest.json'],
        'windows': {'installMode': 'passive'},
    }
    data['plugins'] = plugins
    bundle = data.get('bundle') or {}
    bundle['createUpdaterArtifacts'] = bool(os.environ.get('TAURI_SIGNING_PRIVATE_KEY'))
    data['bundle'] = bundle
    # The runtime bundle, when one has been made (tools/make_runtime_bundle.py): the server, the
    # ROCm DLLs it needs, the manager and an embedded Python, installed under <app>/runtime so a
    # user needs nothing but the model files. Without one, the build is a development build that
    # runs the repository it was compiled in.
    runtime = ROOT / 'dist' / 'runtime'
    resources = bundle.get('resources') or []
    if isinstance(resources, list):
        resources = {r: r for r in resources}
    resources = {k: v for k, v in resources.items() if not v.startswith('runtime/') and 'jan-cli' not in k}
    staged = JAN / 'src-tauri' / 'runtime'
    if (runtime / 'BUNDLE.json').is_file():
        # Copied into the Tauri project and mapped as a directory: Tauri walks a directory into
        # the target preserving its structure (a glob flattens every match by file name), and a
        # path that climbs out of the project was silently left out of the bundle.
        if staged.is_dir():
            shutil.rmtree(staged)
        shutil.copytree(runtime, staged)
        resources['runtime'] = 'runtime/'
        print('  brand: runtime bundle from %s' % runtime)
    bundle['resources'] = resources
    data['bundle'] = bundle
    conf.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')

    # No `jan` command on the user's PATH. Jan copies its CLI into resources/bin at every launch
    # and appends that directory to the Windows user PATH; the CLI serves Jan's engine, which this
    # build never loads, and an application editing the user's environment on startup is not
    # something to inherit. The settings card that offered it went in converge_settings().
    replace_once(JAN / 'src-tauri/src/lib.rs',
                 "            setup::setup_jan_cli(app.handle().clone(), stored_version != app_version);\n",
                 "            // strixllama: no `jan` CLI install - it serves Jan's engine and edits the user's PATH\n"
                 "            let _ = (&stored_version, &app_version);\n")

    # The tray icon's menu and tooltip are Rust string literals: "Open Jan" was still there in 0.2.5's first builds
    tray = JAN / 'src-tauri/src/core/setup.rs'
    replace_any_once(tray,
                     ['MenuItem::with_id(app.handle(), "open", "Open Jan", true, None::<&str>)?',
                      'MenuItem::with_id(app.handle(), "open", "Open Rulith Inference", true, None::<&str>)?'],
                     f'MenuItem::with_id(app.handle(), "open", "Open {NAME}", true, None::<&str>)?')
    replace_any_once(tray,
                     ['        .icon(app.default_window_icon().unwrap().clone())\n        .menu(&menu)\n',
                      '        .icon(app.default_window_icon().unwrap().clone())\n        .tooltip("Rulith Inference")\n        .menu(&menu)\n'],
                     f'        .icon(app.default_window_icon().unwrap().clone())\n        .tooltip("{NAME}")\n        .menu(&menu)\n')

    # The window title lives in the per-platform config, not in index.html and not in the main one -
    # this is the name in the title bar, which is the first thing anyone sees.
    for name in ('tauri.windows.conf.json', 'tauri.macos.conf.json', 'tauri.linux.conf.json'):
        platform = JAN / 'src-tauri' / name
        if not platform.is_file():
            continue
        pdata = json.loads(platform.read_text(encoding='utf-8'))
        windows = pdata.get('app', {}).get('windows') or []
        changed = False
        for w in windows:
            if w.get('title') in ('Jan', 'Rulith Inference'):
                w['title'] = NAME
                changed = True
        # The runtime's folder was runtime\bin\hip-rocm101 up to 0.2.4 and is runtime\bin\hip since: a hook
        # removes the old one before the files are laid down, so an upgrade cannot leave 340 MB behind.
        if name == 'tauri.windows.conf.json':
            hooks = JAN / 'src-tauri' / 'windows' / 'strixllama-hooks.nsh'
            hooks.parent.mkdir(exist_ok=True)
            hooks.write_text(NSIS_HOOKS, encoding='utf-8', newline='\r\n')
            nsis = pdata.setdefault('bundle', {}).setdefault('windows', {}).setdefault('nsis', {})
            if nsis.get('installerHooks') != './windows/strixllama-hooks.nsh':
                nsis['installerHooks'] = './windows/strixllama-hooks.nsh'
                changed = True
        # One installer. Jan also builds an MSI, which needs the WiX toolset fetched from GitHub
        # at bundle time and adds nothing the NSIS setup does not already do.
        targets = pdata.get('bundle', {}).get('targets')
        if isinstance(targets, list) and 'msi' in targets:
            pdata['bundle']['targets'] = [t for t in targets if t != 'msi']
            changed = True
        # The platform file's own bundle.resources replaces the main one wholesale, so the runtime
        # bundle has to be declared here too or the installer quietly ships without it.
        presources = pdata.get('bundle', {}).get('resources')
        if presources is not None:
            if isinstance(presources, list):
                presources = {r: r for r in presources}
            presources = {k: v for k, v in presources.items() if v != 'runtime/' and 'jan-cli' not in k}
            if 'runtime' in resources:
                presources['runtime'] = 'runtime/'
            if presources != pdata['bundle'].get('resources'):
                pdata['bundle']['resources'] = presources
                changed = True
        if not changed:
            continue
        platform.write_text(json.dumps(pdata, indent=2, ensure_ascii=False) + '\n',
                            encoding='utf-8', newline='\n')

    # build:tauri starts with `tauri icon`, which regenerates every size from icon.png by plain
    # downscaling, while make_icons.py renders each size from the vector paths (a crisper 16 px).
    # We ship the whole set already, so drop that step and keep the rendered sizes.
    pkg = JAN / 'package.json'
    scripts = json.loads(pkg.read_text(encoding='utf-8'))
    tauri = scripts['scripts'].get('build:tauri', '')
    if scripts.get('version') != VERSION or 'build:icon &&' in tauri:
        scripts['version'] = VERSION
        scripts['scripts']['build:tauri'] = tauri.replace('yarn build:icon && ', '', 1)
        pkg.write_text(json.dumps(scripts, indent=2, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')

    # Ensure WindowControls (_/□/X) are never tree-shaken out on borderless Windows/Linux builds
    # when `vite build` runs without TAURI_ENV_PLATFORM set in the environment.
    vite_cfg = JAN / 'web-app/vite.config.ts'
    if vite_cfg.is_file():
        replace_once(vite_cfg,
                     "      IS_MACOS: JSON.stringify(\n"
                     "        process.env.TAURI_ENV_PLATFORM?.includes('darwin') ?? false\n"
                     "      ),\n"
                     "      IS_WINDOWS: JSON.stringify(\n"
                     "        process.env.TAURI_ENV_PLATFORM?.includes('windows') ?? false\n"
                     "      ),\n"
                     "      IS_LINUX: JSON.stringify(\n"
                     "        process.env.TAURI_ENV_PLATFORM?.includes('linux') ?? false\n"
                     "      ),",
                     "      IS_MACOS: JSON.stringify(\n"
                     "        (process.env.TAURI_ENV_PLATFORM?.includes('darwin')) ?? (process.platform === 'darwin')\n"
                     "      ),\n"
                     "      IS_WINDOWS: JSON.stringify(\n"
                     "        (process.env.TAURI_ENV_PLATFORM?.includes('windows')) ?? (process.platform === 'win32')\n"
                     "      ),\n"
                     "      IS_LINUX: JSON.stringify(\n"
                     "        (process.env.TAURI_ENV_PLATFORM?.includes('linux')) ?? (process.platform === 'linux')\n"
                     "      ),")

    html = JAN / 'web-app/index.html'
    replace_any_once(html, ['<title>Jan</title>', '<title>Rulith Inference</title>'], f'<title>{NAME}</title>')
    # The splash: index.html shows /images/jan-logo.png (the waving hand) until the app mounts,
    # and two other places use the same file. One image replaces all three.
    shutil.copyfile(icons / 'icon.png', JAN / 'web-app/public/images/jan-logo.png')
    # The sidebar and the welcome page show the Citrus Squid avatar icon.
    if (icons / 'citric-icon.png').is_file():
        shutil.copyfile(icons / 'citric-icon.png', JAN / 'web-app/public/images/citric-icon.png')
    shutil.copyfile(icons / 'rulith-icon.svg', JAN / 'web-app/public/images/rulith-icon.svg')
    replace_any_once(html,
                     ['<img src="/images/jan-logo.png" alt="Jan Logo" data-tauri-drag-region />',
                      '<img src="/images/jan-logo.png" alt="Rulith Inference" data-tauri-drag-region />'],
                     f'<img src="/images/jan-logo.png" alt="{NAME}" data-tauri-drag-region />')
    replace_any_once(html, ['Booting up Jan…', 'Starting Rulith Inference…'], f'Starting {NAME}…')
    replace_once(html, '        animation: wave 2s ease-in-out 2.5s infinite;\n',
                 '        animation: none;   /* strixllama: an owl does not wave */\n')
    # The name at the top of the sidebar - the native title bar is hidden behind Jan's own window
    # chrome, so this is the name people actually see.
    sidebar = JAN / 'web-app/src/components/left-sidebar/index.tsx'
    replace_once(sidebar, '<span className="ml-2 font-medium font-studio">Jan</span>', '<SidebarBrand />')
    replace_once(sidebar, '<span className="mr-2 font-medium font-studio">Jan</span>', '<SidebarBrand />')
    # The download tray beside it managed Hub models and engine backends, neither of which this
    # build fetches; models come from the catalog on disk.
    replace_once(sidebar, "              {isLeftPanelOpen && <DownloadManagement />}\n",
                 "              {/* strixllama: no download tray - nothing here is downloaded */}\n")
    text = sidebar.read_text(encoding='utf-8')
    text = text.replace("import { DownloadManagement } from '@/containers/DownloadManegement'\n", "", 1)
    if text.count('isLeftPanelOpen') == 1:   # only its declaration is left, and the app builds with noUnusedLocals
        text = (text.replace("  const { open: isLeftPanelOpen } = useLeftPanel()\n", "", 1)
                    .replace("import { useLeftPanel } from '@/hooks/useLeftPanel'\n", "", 1))
    sidebar.write_text(text, encoding='utf-8', newline='\n')
    # ...and its twin in the page header, shown beside the sidebar toggle while the sidebar is closed
    header = JAN / 'web-app/src/containers/HeaderPage.tsx'
    replace_once(header, "            <DownloadManagement />\n", "            {/* strixllama: no download tray */}\n")
    replace_once(header, "import { DownloadManagement } from '@/containers/DownloadManegement'\n",
                 "// strixllama: no download tray, so no DownloadManagement\n")
    # Jan capitalises a provider it has no title for: give ours its name.
    replace_any_once(JAN / 'web-app/src/lib/utils.ts',
                     [f"    case '{SLUG}':\n      return 'Rulith Inference'\n    case 'llamacpp':\n      return 'Llama.cpp'\n",
                      "    case 'llamacpp':\n      return 'Llama.cpp'\n"],
                     f"    case '{SLUG}':\n      return '{NAME}'\n    case 'llamacpp':\n      return 'Llama.cpp'\n")
    # Two cards Jan shows a fresh install: "download Jan V3.5 for your device" fetches a model for
    # Jan's engine, which this build never loads, and the analytics consent asks about telemetry
    # that is not configured (no PostHog key) and would go to Jan's project if it were.
    root = JAN / 'web-app/src/routes/__root.tsx'
    for line in ("import { useAnalytic } from '@/hooks/useAnalytic'\n",
                 "import { PromptAnalytic } from '@/containers/analytics/PromptAnalytic'\n",
                 "import { useJanModelPrompt } from '@/hooks/useJanModelPrompt'\n",
                 "import { PromptJanModel } from '@/containers/PromptJanModel'\n",
                 "  const { productAnalyticPrompt } = useAnalytic()\n",
                 "  const { showJanModelPrompt } = useJanModelPrompt()\n",
                 "        {productAnalyticPrompt && <PromptAnalytic />}\n",
                 "        {showJanModelPrompt && <PromptJanModel />}\n"):
        text = root.read_text(encoding='utf-8')
        if line in text:
            root.write_text(text.replace(line, '', 1), encoding='utf-8', newline='\n')
    print('  brand: %d icons, productName=%s, binary=%s, identifier=%s' % (copied, NAME, BINARY, data['identifier']))


import re

# The product name wherever a locale string names the product. Not \b: Japanese and Chinese run
# straight into the word, and \w counts their characters as word characters.
PRODUCT_WORD = re.compile(r'(?<![A-Za-z])Jan(?![A-Za-z])|Rulith Inference')
CREDITS = {
    'en': (f"{NAME} by {PUBLISHER} is a fork of Rulith Inference (MIT, Copyright (c) 2026 Victor Shaw / Rulith) with Rulith Brain removed, "
           "built on Jan by Menlo Research (Apache-2.0) with its own inference runtime and management pages in place of Jan's engines and providers.",
           "It runs on llama.cpp, TheRock ROCm and Tauri. NOTICE.md and the licence texts are in "
           "the runtime\\licenses folder of the install."),
    'zh-CN': (f"{NAME}（{PUBLISHER}）是 Rulith Inference（MIT，Copyright (c) 2026 Victor Shaw / Rulith）移除 Rulith Brain 后的分叉，"
              "基于 Menlo Research 的 Jan（Apache-2.0）构建，用自己的推理运行时和管理页面取代了 Jan 的引擎与模型提供商。",
              "底层依赖 llama.cpp、TheRock ROCm 与 Tauri。NOTICE.md 与各许可全文位于安装目录的 runtime\\licenses 文件夹。"),
}


def brand_text():
    """The name where the app says it: the default assistant, the credits, every locale string.

    Attribution is the one thing not renamed. The credits say what this is built on rather than
    claiming Jan's sentence about its own team, and the other strings that describe Jan itself
    (documentation, release notes, GitHub) belong to cards converge_settings() already removed.
    """
    # The default assistant: seeded by the assistant extension on first run, and the web app's
    # own fallback when no extension answers. Both carry the name and a sentence about Jan.
    sentence = re.compile(r"Jan is a helpful desktop assistant that can reason through complex tasks "
                          r"and use tools to complete them on the user.s behalf\.")
    # a curly apostrophe survives both the single- and the double-quoted string it lands in
    description = ("A local assistant that reasons through complex tasks and uses tools to "
                   "complete them on the user’s behalf.")
    # The default instructions end with "Current date: {{current_date}}", which Jan renders into the system prompt -
    # the first tokens of every conversation. At local midnight the rendered date changes, and with it every cached
    # prefix: a 51K-token conversation continued after midnight shared 226 tokens with its stored state and was
    # processed again from the start (44 s). The date line goes; an assistant a user wrote keeps whatever it asks for.
    date_line = "\n\nCurrent date: {{current_date}}`"
    # Jan's default parameters also set a repeat penalty of 1.12. Jan dropped it for our provider (an OpenAI-compatible
    # endpoint gets no llama.cpp-only keys), so the model always ran without one; now that the panel's settings are
    # sent, it would apply - and on this model it costs MTP a tenth of its acceptance and a tenth of the speed
    # (Chinese prose, 400 tokens, two seeds: acceptance 0.49/0.54 -> 0.40/0.44, 32.3/33.9 -> 28.9/30.3 tok/s). The
    # default goes, here and in saved assistants and conversations; a penalty someone sets is sent as set.
    for path in (JAN / 'extensions/assistant-extension/src/index.ts',
                 JAN / 'web-app/src/hooks/useAssistant.ts'):
        text = path.read_text(encoding='utf-8')
        new = sentence.sub(description, text.replace("name: 'Jan',", f"name: '{NAME}',", 1)
                           .replace("name: 'Rulith Inference',", f"name: '{NAME}',", 1)
                           .replace("a.name = 'Rulith Inference'", f"a.name = '{NAME}'", 1)
                           .replace("avatar: '👋',", "avatar: '🦉',", 1)
                           .replace(date_line, "`")
                           .replace("          repeat_penalty: 1.12,\n", "")
                           .replace("      repeat_penalty: 1.12,\n", ""))
        if new != text:
            path.write_text(new, encoding='utf-8', newline='\n')
    # conversations keep their own copy of the assistant's parameters (thread.json), which the chat sends
    replace_once(JAN / 'web-app/src/hooks/useThreads.ts', "  setThreads: (threads) => {\n",
                 "  setThreads: (threads) => {\n"
                 "    // strixllama: Jan's default repeat penalty, which the model never ran with (see brand_text in apply.py)\n"
                 "    for (const t of threads) {\n"
                 "      const a = t.assistants?.[0] as { id?: string; parameters?: Record<string, unknown> } | undefined\n"
                 "      if (a?.id === 'jan' && a.parameters?.repeat_penalty === 1.12) {\n"
                 "        delete a.parameters.repeat_penalty\n"
                 "      }\n"
                 "    }\n")
    # ...and an assistant.json a Jan build wrote before the rename still says Jan: rename it as
    # it is read, in the store, so an existing data directory shows the same name as a new one.
    store = JAN / 'web-app/src/hooks/useAssistant.ts'
    replace_once(store, """  setAssistants: (assistants) => {
    if (assistants) {
      assistants.forEach((a) => (a.id = a.id?.toString())) // new String("id") !== "id"
""", """  setAssistants: (assistants) => {
    if (assistants) {
      assistants.forEach((a) => (a.id = a.id?.toString())) // new String("id") !== "id"
      // strixllama: the default assistant as a Jan build wrote it keeps Jan's name and wave on disk
      assistants.forEach((a) => {
        if (a.id === 'jan' && (a.name === 'Jan' || a.name === 'Rulith Inference')) {
          a.name = '""" + NAME + """'
          a.description = '""" + description + """'
        }
        if (a.id === 'jan' && a.avatar === '👋') {
          a.avatar = '🦉'
        }
        // and the date line Jan's default instructions ended with (see brand_text: it changed the prompt's first
        // tokens at every midnight, so no conversation's cache survived the day)
        if (a.id === 'jan' && typeof a.instructions === 'string') {
          a.instructions = a.instructions.replace(/\\s*Current date: \\{\\{\\s*current_date\\s*\\}\\}\\s*$/, '')
        }
        // and Jan's default repeat penalty (see brand_text)
        if (a.id === 'jan' && a.parameters?.repeat_penalty === 1.12) {
          delete a.parameters.repeat_penalty
        }
      })
""")

    # The update prompt's release notes come from GitHub's list of releases: this project's, not Jan's
    replace_any_once(JAN / 'web-app/src/hooks/useReleaseNotes.ts',
                     ["'https://api.github.com/repos/janhq/jan/releases'",
                      "'https://api.github.com/repos/rulith-dev/rulith-inference/releases'",
                      "'https://api.github.com/repos/rulith-dev/strixllama/releases'"],
                     f"'https://api.github.com/repos/{REPO}/releases'")
    # Installing an update replaces runtime\bin\hip, which the model server holds open: stop it first, through
    # the manager, so the conversations in memory are written to the disk tier as on any unload. The setup's
    # pre-install hook stops one that is still running (a manual install over a running app).
    updater = JAN / 'web-app/src/hooks/useAppUpdater.ts'
    anchor = "  const downloadAndInstallUpdate = useCallback(async () => {\n"
    previous = anchor + ("    // strixllama: the update replaces the runtime the model server runs from\n"
                         "    await stopModelServer()\n")
    old = previous if previous in updater.read_text(encoding='utf-8') else anchor
    replace_once(updater, old, anchor +
                 "    // On Windows the native save barrier runs after download, immediately before install.\n"
                 "    if (!IS_WINDOWS) await stopModelServer()\n")
    replace_once(updater, "import { getServiceHub } from '@/hooks/useServiceHub'\n",
                 "import { getServiceHub } from '@/hooks/useServiceHub'\n"
                 "import { stopModelServer } from '@/components/strixllama/status'\n")
    # The download's state lived in the instance of the hook that started it (the update prompt), so the sidebar's
    # instance never saw it: the panel stayed on "New version", and the prompt said "Downloading..." with no number
    # while a 122 MB installer came in at 30 KB/s. Every change now reaches the other instances too (Jan's own
    # onAppUpdateStateSync), the progress at most four times a second, and the prompt shows the percentage.
    replace_once(updater, "      let downloaded = 0\n",
                 "      let downloaded = 0\n"
                 "      let lastSync = 0\n")
    replace_once(updater, "        isDownloading: true,\n      }))\n",
                 "        isDownloading: true,\n      }))\n"
                 "      syncStateToOtherInstances({ isDownloading: true, downloadProgress: 0, downloadedBytes: 0 })\n")
    replace_once(updater, "            console.log(`Started downloading ${contentLength} bytes`)\n",
                 "            console.log(`Started downloading ${contentLength} bytes`)\n"
                 "            syncStateToOtherInstances({ totalBytes: contentLength })\n")
    replace_once(updater, "            console.log(`Downloaded ${downloaded} from ${contentLength}`)\n",
                 "            if (Date.now() - lastSync > 250) {\n"
                 "              lastSync = Date.now()\n"
                 "              syncStateToOtherInstances({ isDownloading: true, downloadProgress: progress, downloadedBytes: downloaded })\n"
                 "            }\n")
    replace_once(updater, "              isDownloading: false,\n              downloadProgress: 1,\n            }))\n",
                 "              isDownloading: false,\n              downloadProgress: 1,\n            }))\n"
                 "            syncStateToOtherInstances({ isDownloading: false, downloadProgress: 1 })\n")
    replace_once(updater, "        isDownloading: false,\n      }))\n\n      // Emit app update download error event\n",
                 "        isDownloading: false,\n      }))\n"
                 "      syncStateToOtherInstances({ isDownloading: false })\n\n      // Emit app update download error event\n")
    replace_once(JAN / 'web-app/src/containers/dialogs/AppUpdater.tsx',
                 "                    {updateState.isDownloading\n                      ? t('updater:downloading')\n",
                 "                    {updateState.isDownloading\n"
                 "                      ? `${t('updater:downloading')} ${Math.round(updateState.downloadProgress * 100)}%`\n")
    # Telemetry: there is no key, so nothing is collected, and the consent card would be asking
    # on Jan's behalf. Gated on a constant rather than cut, for the same reason as SHOW_PROVIDERS.
    privacy = JAN / 'web-app/src/routes/settings/privacy.tsx'
    replace_once(privacy, "  return (\n", "  const SHOW_ANALYTICS = false   // strixllama: no telemetry is configured\n  return (\n")
    card = """            <Card
              header={
                <div className="flex items-center justify-between mb-4">
                  <h1 className="font-medium text-foreground text-base">
                    {t('settings:privacy.analytics')}"""
    text = privacy.read_text(encoding='utf-8')
    if 'SHOW_ANALYTICS && (' not in text:
        if text.count(card) != 1:
            raise RuntimeError(f'Upstream source changed: {privacy}')
        start = text.index(card)
        end = text.index('            </Card>\n', start) + len('            </Card>\n')
        text = text[:start] + '            {SHOW_ANALYTICS && (\n' + text[start:end] + '            )}\n' + text[end:]
        privacy.write_text(text, encoding='utf-8', newline='\n')

    # Every locale: the product's name in strings, the credits replaced (English and Chinese
    # written here; the others drop the keys and fall back to English, which is Jan's own
    # fallback rule) rather than reworded into a claim about who built Jan.
    def walk(node, locale):
        if isinstance(node, dict):
            for key in list(node):
                if key in ('creditsDesc1', 'creditsDesc2'):
                    if locale in CREDITS:
                        node[key] = CREDITS[locale][int(key[-1]) - 1]
                    else:
                        del node[key]
                else:
                    node[key] = walk(node[key], locale)
            return node
        if isinstance(node, list):
            return [walk(x, locale) for x in node]
        if isinstance(node, str):
            return PRODUCT_WORD.sub(NAME, node)
        return node
    for path in sorted((JAN / 'web-app/src/locales').glob('*/*.json')):
        if path.name == 'strixllama.json':
            continue
        original = path.read_text(encoding='utf-8')
        data = walk(json.loads(original), path.parent.name)
        text = json.dumps(data, ensure_ascii=False, indent=2) + '\n'
        if json.loads(text) != json.loads(original):
            path.write_text(text, encoding='utf-8', newline='\n')


def converge_settings():
    """Strip the settings surfaces this build has no path through.

    Everything here is either dead (it drives Jan's own llama.cpp engine or the Hub, neither of
    which this build ever loads) or actively wrong (the updater would replace a custom binary, and
    the Resources/Community links point at upstream Jan rather than at this fork).
    """
    general = JAN / 'web-app/src/routes/settings/general.tsx'
    # Resources + Community cards: upstream Jan's docs, release notes, GitHub and Discord
    cut_lines(general, 554, 643, '{/* Resources */}', '</Card>')
    # HuggingFace token: only ever used by the Hub downloads that the sidebar no longer exposes
    cut_lines(general, 473, 551, '<CardItem', '/>')
    # Jan CLI install/uninstall: serves models through Jan's engine, which is never loaded here
    cut_lines(general, 409, 439, '{IS_TAURI && (', ')}')
    # and the state, effects and handlers the two removed cards were the only readers of.
    # These are anchor-based: line numbers shift as soon as the first cut lands.
    cut_block(general, "  useEffect(() => {\n    if (!IS_TAURI) return")   # CLI status probe
    cut_block(general, "  const handleInstallCli = async () => {")
    cut_block(general, "  const handleUninstallCli = async () => {")
    drop_declarations(general, ('IconBrandDiscord', 'IconBrandGithub', 'IconExternalLink',
                                'Input', 'TOKEN_VALIDATION_TIMEOUT_MS',
                                'huggingfaceToken', 'setHuggingfaceToken', 'invoke'))
    for decl in ('  const [isValidatingToken, setIsValidatingToken] = useState(false)\n',
                 '  const [cliInstalled, setCliInstalled] = useState<boolean | null>(null)\n',
                 '  const [cliPath, setCliPath] = useState<string | null>(null)\n',
                 '  const [isCliLoading, setIsCliLoading] = useState(false)\n'):
        general.write_text(general.read_text(encoding='utf-8').replace(decl, '', 1),
                           encoding='utf-8', newline='\n')

    # The model picker in the chat header lists every active provider, so Jan's own llama.cpp
    # engine and the remote APIs (Anthropic, Azure, Gemini, ...) show up there even after the
    # settings section is gone. Filter at the source, so all five uses in that file follow.
    # Exclusions rather than a name allow-list: a provider you configured yourself keeps working
    # whatever you called it.
    picker = JAN / 'web-app/src/containers/DropdownModelProvider.tsx'
    replace_once(picker, """    providers,
    getProviderByName,""", """    providers: allProviders,
    getProviderByName,""")
    unmemoized = """  // strixllama: this build serves one local endpoint from tools/manager.py. Jan's bundled
  // engines never load a model here, and the remote APIs are not what it is for.
  const providers = allProviders.filter(
    (p) =>
      p.provider !== 'llamacpp' &&
      p.provider !== 'mlx' &&
      !predefinedProviders.some((e) => e.provider.includes(p.provider))
  )
"""
    # Memoised, and it matters: the list is a dependency of the effect that selects a thread's
    # model. A fresh array every render re-ran that effect, which set state, which rendered again -
    # React error #185 the moment any existing thread was opened.
    memoized = """  // strixllama: this build serves one local endpoint from tools/manager.py. Jan's bundled
  // engines never load a model here, and the remote APIs are not what it is for. Memoised because
  // the list feeds the effect that selects a thread's model; a new array per render loops it.
  const providers = useMemo(
    () =>
      allProviders.filter(
        (p) =>
          p.provider !== 'llamacpp' &&
          p.provider !== 'mlx' &&
          !predefinedProviders.some((e) => e.provider.includes(p.provider))
      ),
    [allProviders]
  )
"""
    text = picker.read_text(encoding='utf-8')
    if memoized not in text:
        if unmemoized in text:             # a tree an earlier apply.py left with the looping array
            text = text.replace(unmemoized, memoized, 1)
        else:
            anchor = "  const [displayModel, setDisplayModel] = useState<string>('')"
            if text.count(anchor) != 1:
                raise RuntimeError(f'Upstream source changed: {picker}')
            text = text.replace(anchor, memoized + anchor, 1)
        picker.write_text(text, encoding='utf-8', newline='\n')
    # With Jan's engine filtered out, its "first llamacpp model" fallback for a new chat never
    # fires and the picker opens on "select a model". Fall back to the first provider that has any.
    replace_once(picker, """          const llamacppProvider = providers.find(
            (p) => p.provider === 'llamacpp' && p.active && p.models.length > 0
          )""", """          const llamacppProvider = providers.find(
            (p) => p.active && p.models.length > 0 // strixllama: the local provider, not Jan's engine
          )""")
    replace_once(picker, """            selectModelProvider('llamacpp', firstModel.id)
            setLastUsedModel('llamacpp', firstModel.id)""",
                 """            selectModelProvider(llamacppProvider.provider, firstModel.id)
            setLastUsedModel(llamacppProvider.provider, firstModel.id)""")
    # A thread keeps the id of the model that answered it, and Jan clears the choice when that model is
    # gone - but the local server runs one model at a time, so after a switch every older thread opened
    # on "select a model". A thread of ours goes on with whichever model is loaded now.
    replace_once(picker, """        if (!checkModelExists(model.provider, model.id)) {
          selectModelProvider('', '')
        }""", """        if (!checkModelExists(model.provider, model.id)) {
          // strixllama: the local server's current model, for a thread it answered with another
          const loaded = model.provider === 'strixllama' ? getProviderByName('strixllama')?.models[0] : undefined
          selectModelProvider(loaded ? 'strixllama' : '', loaded?.id ?? '')
        }""")
    # The gear beside the provider opens Jan's provider page: base URL, API keys, a Delete button
    # that would take the only provider with it. For ours it opens the Configuration page instead.
    replace_once(picker, """                            navigate({
                              to: route.settings.providers,
                              params: { providerName: providerInfo.provider },
                            })""", """                            if (providerInfo.provider === 'strixllama') {
                              navigate({ to: '/strixllama/configuration' as '/strixllama/models' })
                            } else {
                              navigate({
                                to: route.settings.providers,
                                params: { providerName: providerInfo.provider },
                              })
                            }""")

    # The provider page is still reachable by URL: keep it from deleting the one provider.
    replace_once(JAN / 'web-app/src/routes/settings/providers/$providerName.tsx',
                 "                <DeleteProvider provider={provider} />\n",
                 "                {provider?.provider !== 'strixllama' && <DeleteProvider provider={provider} />}\n")

    menu = JAN / 'web-app/src/containers/SettingsMenu.tsx'
    text = menu.read_text(encoding='utf-8')
    for entry in ('local_api_server',   # we serve on 8080 from tools/manager.py, not from Jan
                  'https_proxy',        # only mattered for the remote providers dropped below
                  'hardware'):          # GPU detection for Jan's engine
        block = f"""    {{
      title: 'common:{entry}',
      route: route.settings.{entry},"""
        if block not in text:
            continue
        start = text.index(block)
        end = text.index('    },\n', start) + len('    },\n')
        text = text[:start] + text[end:]
    # only the strixllama provider is real here: Jan's llama.cpp never loads a model in this build and
    # the remote providers are not what this fork is for
    old_filter = """  const activeProviders = providers.filter((provider) => {
    if (!provider.active) return false
    if (!IS_MACOS && provider.provider === 'mlx') return false
    return true
  })"""
    new_filter = """  const activeProviders = providers.filter((provider) => {
    if (!provider.active) return false
    // strixllama: this build serves every model from tools/manager.py, so Jan's own engines and the
    // remote APIs have nothing to configure. Their routes still resolve if visited directly.
    return provider.provider.toLowerCase().includes('strixllama')
  })"""
    if old_filter in text:
        text = text.replace(old_filter, new_filter, 1)
        text = text.replace("""  const hiddenProviders = providers.filter((provider) => {
    if (provider.active) return false
    if (!IS_MACOS && provider.provider === 'mlx') return false
    return true
  })""", """  const hiddenProviders: typeof providers = []""", 1)

    # "Model providers" is a concept this build does not have: one local server, started by
    # tools/manager.py, and nothing to choose between. The whole section goes.
    #
    # It is gated on a constant rather than deleted because web-app/tsconfig.app.json sets
    # noUnusedLocals: deleting the only use of createProvider, AddProviderDialog and IconPlus turns
    # three unused declarations into build errors, and chasing those down removes things that are
    # genuinely upstream Jan's. The bundler drops the dead branch anyway.
    gate = """  const SHOW_PROVIDERS = false   // strixllama: one local backend, nothing to choose between
  const activeProviders"""
    if 'const SHOW_PROVIDERS' not in text:
        text = text.replace("  const activeProviders", gate, 1)
    section_open = """          {/* Model Providers section */}
          <div className="mt-4">"""
    section_close = """            </div>
            <div className="m-3" />
          </div>"""
    if section_open in text and text.count(section_close) == 1:
        text = text.replace(section_open, """          {/* Model Providers section - see converge_settings() in integrations/jan/apply.py */}
          {SHOW_PROVIDERS && (
          <div className="mt-4">""", 1)
        text = text.replace(section_close, section_close + """
          )}""", 1)
    elif 'SHOW_PROVIDERS && (' not in text:
        raise SystemExit('apply.py: the Model Providers section in SettingsMenu.tsx has moved')
    menu.write_text(text, encoding='utf-8', newline='\n')
    drop_declarations(menu, ('IconCircles', 'IconCpu', 'IconWorld'))


def drop_nav_entries(nav):
    """Hide the Jan features this build has no path through.

    The sidebar should describe what the app can actually do. Hub downloads models for Jan's own
    engine, which this build never loads - every model comes from the strixllama manager instead - and
    agent chats and projects are Jan surfaces none of the strixllama work touches. The routes stay
    reachable by URL; only the entry points go, leaving chat, search, the three strixllama pages and
    settings.
    """
    text = nav.read_text(encoding='utf-8')
    for title in ("common:newAgentChat", "common:projects.new", "common:hub", "common:settings"):
        marker = f"    title: '{title}',"
        if marker not in text:
            continue                       # already dropped
        start = text.rindex("  {\n", 0, text.index(marker))
        depth, i = 0, start
        while i < len(text):               # walk to the entry's matching brace
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                depth -= 1
                if depth == 0:
                    break
            i += 1
        end = text.index('\n', text.index(',', i)) + 1
        text = text[:start] + text[end:]

    # the entries took their icons and callbacks with them, and the web app builds with
    # noUnusedLocals. The *Handle types are still referenced by the NavMainIcon union, so drop only
    # the icon values from each import.
    for old, new in (
            ("import {\n  FolderPlusIcon,\n  type FolderPlusIconHandle,\n} from '@/components/animated-icon/folder-plus'",
             "import { type FolderPlusIconHandle } from '@/components/animated-icon/folder-plus'"),
            ("import { BlocksIcon, type BlocksIconHandle } from '../animated-icon/blocks'",
             "import { type BlocksIconHandle } from '../animated-icon/blocks'"),
            ("import {\n  BotIcon,\n  type BotIconHandle,\n} from '@/components/animated-icon/bot'",
             "import { type BotIconHandle } from '@/components/animated-icon/bot'"),
            ("import {\n  SettingsIcon,\n  type SettingsIconHandle,\n} from '@/components/animated-icon/settings'",
             "import { type SettingsIconHandle } from '@/components/animated-icon/settings'")):
        text = text.replace(old, new, 1)
    for param in ("onNewProject", "onJanClaw"):
        text = text.replace(f"  {param}: () => void,\n", f"  _{param}: () => void,\n", 1)
        text = text.replace(f"  {param}: () => void\n", f"  _{param}: () => void\n", 1)
    nav.write_text(text, encoding='utf-8', newline='\n')


def cut_span(path, start_marker, end_marker, keep_end):
    """Delete from start_marker up to end_marker (kept when keep_end), idempotent."""
    text = path.read_text(encoding='utf-8')
    if start_marker not in text:
        return False                       # already cut
    start = text.index(start_marker)
    end = text.index(end_marker, start)
    if not keep_end:
        end += len(end_marker)
    path.write_text(text[:start] + text[end:], encoding='utf-8', newline='\n')
    return True


def drop_integrations():
    """Remove the Integrations section (MCP servers, Claude Code) from the settings menu.

    This build only ever talks to the local strixllama server; the agent integrations are Jan
    surfaces none of the strixllama work touches. The routes stay reachable by URL.
    """
    menu = JAN / 'web-app/src/containers/SettingsMenu.tsx'
    cut_span(menu, "  const integrationSettings = [\n", "  ]\n", keep_end=False)
    # prefix only: converge_settings() rewrites the rest of that comment line, and runs before this
    cut_span(menu, "          {/* Integrations section */}\n", "          {/* Model Providers section", keep_end=True)
    drop_declarations(menu, ('IconTopologyStar3',))


def documents():
    """Documents in the chat (issue #4): attached with "Add documents or files" or dropped on the chat box.

    Jan reads a document either into the message or into a vector store through an embedding model its own llama.cpp
    engine serves, and this build leaves that engine out - so a document goes into the message whole, from wherever it
    came (a project's conversations too). So it needs nothing of the model: Jan offers the menu item only to a model
    with the 'tools' capability, and 0.3.6 relied on StrixLlamaSync giving it - which a model listed by 0.3.5 got only
    once a model had loaded, so after the update the item stayed grey. It is offered always now, and drops the same.
    components/strixllama/attachments.ts reads the text and refuses, with the reason, a
    file that gives none or that the model's context cannot hold. Jan's chat box takes only images, audio and video
    when dropped: an HTML5 drop carries a file's bytes but no path, so a dropped document goes to
    strixllama_parse_dropped (strixllama.rs), which reads it with the parser the file picker reaches - made public here
    for that.
    """
    replace_once(JAN / 'src-tauri/plugins/tauri-plugin-rag/src/lib.rs', 'mod parser;\n', 'pub mod parser;\n')

    chat = JAN / 'web-app/src/containers/ChatInput.tsx'
    replace_once(chat, "import { toast } from 'sonner'\n",
                 "import { toast } from 'sonner'\n"
                 "import { fileExtension, parseDroppedDocument, readDocument } from '@/components/strixllama/attachments'\n")
    replace_once(chat, """            size,
            parseMode: parsePreference,
          })""", """            size,
            // strixllama: into the message; there is no embedding engine to index it
            parseMode: 'inline',
          })""")
    replace_once(chat, """                    <DropdownMenuItem
                      onClick={handleAttachDocsIngest}
                      disabled={!selectedModel?.capabilities?.includes('tools')}
                    >""", """                    <DropdownMenuItem
                      onClick={handleAttachDocsIngest}
                    >""")
    replace_once(chat, "  const dropAcceptsAnything = hasMmproj || audioSupported || videoSupported\n", """\
  // strixllama: a document dropped on the chat box is read as it lands and goes into the message, like one the file
  // picker attached (Jan's chat box takes only images, audio and video). Text in the message needs nothing of the
  // model, so both are always offered
  const docsSupported = true
  const attachDroppedDocuments = async (files: File[]) => {
    if (!attachmentsEnabled) {
      toast.info(t('strixllama:attach.disabled'))
      return
    }
    const limit = typeof maxFileSizeMB === 'number' && maxFileSizeMB > 0 ? maxFileSizeMB : undefined
    for (const file of files) {
      if (limit !== undefined && file.size > limit * 1024 * 1024) {
        toast.error(t('strixllama:attach.tooLarge', { name: file.name, limit }))
        continue
      }
      // a dropped file has no path: this finds its chip again, and tells a second drop of the same file apart
      const key = `drop:${file.name}:${file.size}:${file.lastModified}`
      let duplicate = false
      setAttachmentsForThread(attachmentsKey, (prev) => {
        duplicate = prev.some((a) => a.contentHash === key)
        return duplicate
          ? prev
          : [...prev, { type: 'document' as const, name: file.name, fileType: fileExtension(file.name), size: file.size,
              contentHash: key, processing: true }]
      })
      if (duplicate) continue
      try {
        const text = await readDocument(file.name, () => parseDroppedDocument(file))
        setAttachmentsForThread(attachmentsKey, (prev) =>
          prev.map((a) => a.contentHash === key
            ? { ...a, processing: false, processed: true, injectionMode: 'inline' as const, inlineContent: text }
            : a))
      } catch (err) {
        setAttachmentsForThread(attachmentsKey, (prev) => prev.filter((a) => a.contentHash !== key))
        toast.error(err instanceof Error ? err.message : String(err))
      }
    }
  }

  const dropAcceptsAnything = hasMmproj || audioSupported || videoSupported || docsSupported
""")
    replace_once(chat, """    if (otherOnes.length > 0 && hasMmproj) {
      const dt = new DataTransfer()
      otherOnes.forEach((f) => dt.items.add(f))""", """    // strixllama: pictures go to the image path, every other file is a document (attachDroppedDocuments)
    const imageOnes = otherOnes.filter((f) => f.type.startsWith('image/'))
    const docOnes = otherOnes.filter((f) => !f.type.startsWith('image/'))
    if (imageOnes.length > 0 && !hasMmproj) {
      toast.info(t('strixllama:attach.imagesOff'))
    }
    if (docOnes.length > 0 && docsSupported) {
      void attachDroppedDocuments(docOnes)
    }
    if (imageOnes.length > 0 && hasMmproj) {
      const dt = new DataTransfer()
      imageOnes.forEach((f) => dt.items.add(f))""")
    processing = JAN / 'web-app/src/lib/attachmentProcessing.ts'
    replace_once(processing, "import { toast } from 'sonner'\n",
                 "import { toast } from 'sonner'\n"
                 "import { readDocument } from '@/components/strixllama/attachments'\n")
    replace_once(processing, """      // Project files always use embeddings, never inline
      if (projectId) {
        targetMode = 'embeddings'
      }

      const canInline = !projectId && targetPreference !== 'embeddings' && !!doc.path

      if (canInline) {
        try {
          parsedContent = await serviceHub
            .rag()
            .parseDocument?.(doc.path!, doc.fileType)
        } catch (err) {
          console.warn(`Failed to parse ${doc.name} for inline use`, err)
        }
      }""", """      // strixllama: into the message, in a project's conversations too - there is no embedding engine to index it
      // with. A file that gives no text, or that the context cannot hold, is refused with the reason.
      const canInline = targetPreference !== 'embeddings' && !!doc.path

      if (canInline) {
        parsedContent = await readDocument(doc.name, () =>
          serviceHub.rag().parseDocument?.(doc.path!, doc.fileType) ?? Promise.resolve(undefined))
      }""")

    transport = JAN / 'web-app/src/lib/custom-chat-transport.ts'
    # Messages without a new date note still belong to the UI. Expanding in place would append the
    # same documents again on replay and change the cached prefix.
    replace_once(transport, "            message.parts = parts\n", "            return { ...message, parts }\n")
    # with attachments, Jan's system prompt points the model at retrieval tools for them; here their text is in the message
    replace_once(transport, """      'attached to that turn (file_id, name, type, size, chunk count, mode).',
      'Use the available retrieval tools with those file_ids when their',
      'contents are relevant to the request.',""", """      'attached to that turn (file_id, name, type, size, chunk count, mode).',
      // strixllama: every document is in the message (mode: inline); there are no retrieval tools in this build
      'The text of each file follows in the same message, after a line',
      '"File: <name>".',""")
    # the rest of the attachment settings are the embedding engine's: chunking, retrieval, search
    replace_once(JAN / 'web-app/src/routes/settings/attachments.tsx', "              {defs.map((d) => {\n",
                 "              {/* strixllama: the others (chunks, retrieval, search) are the embedding engine's, not in this build */}\n"
                 "              {defs.filter((d) => d.key === 'enabled' || d.key === 'max_file_size_mb').map((d) => {\n")



def chat_width():
    """The chat's column as wide as the model pages' (StrixLlamaPage.tsx: max-w-[1280px], px-6). Jan sizes it as a
    share of the window instead - 4/5, then 4/6 from the xl breakpoint - so on a wide window the conversation ran wider
    than Configuration and Logs beside it, and on a narrower one it was the narrower of the two. The conversation, the
    chat box under it, the new-chat page and a project's page take the same column now.
    """
    col = 'mx-auto w-full max-w-[1280px] px-6'
    thread = JAN / 'web-app/src/routes/threads/$threadId.tsx'
    replace_once(thread, "              className={cn('mx-auto w-full md:w-4/5 xl:w-4/6')}\n",
                 "              className={cn('" + col + "')}\n")
    replace_once(thread, '        <div className="py-4 mx-auto w-full md:w-4/5 xl:w-4/6">\n',
                 '        <div className="py-4 ' + col + '">\n')
    replace_once(JAN / 'web-app/src/routes/index.tsx', "            'mx-auto w-full md:w-4/5 xl:w-4/6 -mt-20',\n",
                 "            '" + col + " -mt-20',\n")
    replace_once(JAN / 'web-app/src/routes/project/$projectId.tsx', '        <div className="mx-auto w-full md:w-4/5 xl:w-4/6">\n',
                 '        <div className="' + col + '">\n')


def date_notes():
    """Today's date for the model (components/strixllama/dates.ts). brand_text takes the "Current date" line out of the
    default system prompt, where a new date at midnight broke every cached conversation; without it the model guessed the
    date from its training data (a user, 10-24: "it says it is 26th October 2024"). The transport now puts the date
    before the text of a conversation's first user message and of the first one of each later day, from the message's
    own time, so the history reads the same on every request and stays cached.
    """
    t = JAN / 'web-app/src/lib/custom-chat-transport.ts'
    # after compaction()'s import: two patches inserting after the same line would each miss the other's text on a
    # second run of apply.py and insert again
    replace_once(t, "import { compactConversation, INSTRUCTION } from '@/components/strixllama/compact'\n",
                 "import { compactConversation, INSTRUCTION } from '@/components/strixllama/compact'\n"
                 "import { withDateNotes } from '@/components/strixllama/dates'\n")
    replace_once(t, "    const messagesToConvert = splitAssistantToolWaves(options.messages)\n",
                 "    // strixllama: today's date in the user message that starts a day (components/strixllama/dates.ts)\n"
                 "    const messagesToConvert = withDateNotes(splitAssistantToolWaves(options.messages))\n")


def compaction():
    """A conversation that outgrows the model's context is folded into a summary instead of failing
    (components/strixllama/compact.ts says how and why Jan's own trimmer is not used). The transport calls it for the
    local provider once the system prompt is built: it gets the window to send - the messages after the last fold,
    with the summary in the system prompt - and, when a fold is due, asks the model for the summary with the request as
    it went last time (same system prompt, same conversion, same tool definitions without their execute, so the server
    finds it cached) plus the instruction, with the lowest reasoning effort the model supports.
    """
    t = JAN / 'web-app/src/lib/custom-chat-transport.ts'
    replace_once(t, "  convertToModelMessages,\n  streamText,\n", "  convertToModelMessages,\n  generateText,\n  streamText,\n")
    replace_once(t, "import { ModelFactory } from './model-factory'\n",
                 "import { ModelFactory } from './model-factory'\n"
                 "import { compactConversation, INSTRUCTION } from '@/components/strixllama/compact'\n")
    factory_import = "import { ModelFactory } from './model-factory'\n"
    replace_once(t, factory_import, "import { useStrixLlamaStatus } from '@/components/strixllama/status'\n" + factory_import)
    previous = 'chat_template_kwargs: { enable_thinking: false },'
    effort = "chat_template_kwargs: ['nemochonk', 'muse-glimmer'].includes(useStrixLlamaStatus.getState().status?.architecture ?? '')\n" \
             "                ? { reasoning_effort: 'low' } : { enable_thinking: false },"
    legacy_effort = "chat_template_kwargs: useStrixLlamaStatus.getState().status?.architecture === 'nemochonk'\n"
    if legacy_effort in t.read_text(encoding='utf-8'):
        replace_once(t, legacy_effort, effort.splitlines(keepends=True)[0])
    if previous in t.read_text(encoding='utf-8'):
        replace_once(t, previous, effort)
    replace_once(t, "    const effectiveSystem =\n      typeof rawSystem === 'string' && rawSystem.trim().length > 0\n",
                 "    let effectiveSystem =\n      typeof rawSystem === 'string' && rawSystem.trim().length > 0\n")
    replace_once(t, """    // Auto-trim or auto-compact conversation history when max_context_tokens is configured
    let effectiveMessages = messagesToConvert
""", """    // strixllama: a conversation past the context is folded into a summary first (components/strixllama/compact.ts)
    let strixWindow = messagesToConvert
    if (providerId === 'strixllama' && this.threadId) {
      const summaryTools =
        Object.keys(this.tools).length > 0 &&
        (selectedModel?.capabilities?.includes('tools') ?? this.modelSupportsTools)
          ? Object.fromEntries(Object.entries(this.tools).map(([k, tool]) => [k, { ...tool, execute: undefined }]))
          : undefined
      const compacted = await compactConversation({
        threadId: this.threadId,
        messages: messagesToConvert,
        system: effectiveSystem,
        summarize: async (msgs, system) => {
          const vision = selectedModel?.capabilities?.includes('vision') ?? false
          const summaryModel = await ModelFactory.createModel(
            modelId,
            useModelProvider.getState().getProviderByName(providerId) ?? provider,
            {
              ...extractModelSamplingDefaults(selectedModel),
              ...inferenceParams,
              chat_template_kwargs: { enable_thinking: false },
            }
          )
          const asked: UIMessage[] = [
            ...msgs,
            { id: 'strix-compact', role: 'user', parts: [{ type: 'text', text: INSTRUCTION }] },
          ]
          const summaryMessages = await convertToModelMessages(
            coalesceMessagesForAlternation(
              resolveOrphanToolCalls(
                this.encodeVideoAttachments(
                  this.encodeAudioAttachments(
                    stripUnsupportedImageParts(this.mapUserInlineAttachments(asked), vision)
                  )
                )
              )
            )
          )
          const r = await generateText({
            model: summaryModel,
            system,
            messages: summaryMessages,
            tools: summaryTools,
            toolChoice: summaryTools ? 'auto' : undefined,
            maxOutputTokens: 2500,
            abortSignal: options.abortSignal,
          })
          return r.text
        },
      })
      strixWindow = compacted.messages
      effectiveSystem = compacted.system
    }

    // Auto-trim or auto-compact conversation history when max_context_tokens is configured
    let effectiveMessages = strixWindow
""".replace(previous, effort))
    replace_once(t, "        const compactResult = await compactMessages(\n          messagesToConvert,\n",
                 "        const compactResult = await compactMessages(\n          strixWindow,\n")
    replace_once(t, "        const trimResult = trimMessages(\n          messagesToConvert,\n",
                 "        const trimResult = trimMessages(\n          strixWindow,\n")


def concurrent_tools():
    """Tool calls in several conversations at once. The thread route is one component reused across threads, and each
    thread's Chat keeps the callbacks it was created with, so the tool loop's AbortController - one useRef - was shared by
    every conversation: two answers that called tools at the same time overwrote and cleared each other's, and the one
    whose results came back last was never sent back to the model (it showed its sources and stopped; seen with two web
    searches 0.7 s apart). Leaving a thread also aborted its loop, so a search stopped when you switched chats. Now each
    thread has its own controller (toolLoops), a thread left while its tools run keeps going, and only a loop waiting for
    the user's approval is stopped on leaving, as before.
    """
    r = JAN / 'web-app/src/routes/threads/$threadId.tsx'
    replace_once(r, "import { useAutoScroll } from '@/hooks/useAutoScroll'\n",
                 "import { useAutoScroll } from '@/hooks/useAutoScroll'\n\n"
                 "// strixllama: the running tool loop of each thread (see concurrent_tools() in apply.py)\n"
                 "const toolLoops = new Map<string, AbortController>()\n")
    replace_once(r, """  // AbortController for cancelling tool calls
  const toolCallAbortController = useRef<AbortController | null>(null)
""", """  // strixllama: the tool loop's AbortController is per thread, in toolLoops above
""")
    replace_once(r, """      if (
        !toolCallAbortController.current ||
        toolCallAbortController.current?.signal.aborted
      ) {
        return false
      }
      return lastAssistantMessageIsCompleteWithToolCalls({ messages })
    },
    []
  )""", """      const toolLoop = toolLoops.get(threadId)
      if (!toolLoop || toolLoop.signal.aborted) {
        return false
      }
      return lastAssistantMessageIsCompleteWithToolCalls({ messages })
    },
    [threadId]
  )""")
    replace_once(r, """      toolCallAbortController.current = new AbortController()
      const signal = toolCallAbortController.current.signal
""", """      const toolLoop = new AbortController()
      toolLoops.set(threadId, toolLoop)
      const signal = toolLoop.signal
""")
    replace_once(r, """        sessionData.tools = []
        toolApprovalPromises.current.clear()
        toolCallAbortController.current = null
        useAppState.getState().setThreadBusy(threadId, false)
      })().catch((error) => {
        if (error.name !== 'AbortError') {
          console.error('Tool call error:', error)
        }
        sessionData.tools = []
        toolApprovalPromises.current.clear()
        toolCallAbortController.current = null
        useAppState.getState().setThreadBusy(threadId, false)
      })""", """        for (const t of sessionData.tools) toolApprovalPromises.current.delete(t.toolCallId)
        sessionData.tools = []
        if (toolLoops.get(threadId) === toolLoop) toolLoops.delete(threadId)
        useAppState.getState().setThreadBusy(threadId, false)
      })().catch((error) => {
        if (error.name !== 'AbortError') {
          console.error('Tool call error:', error)
        }
        for (const t of sessionData.tools) toolApprovalPromises.current.delete(t.toolCallId)
        sessionData.tools = []
        if (toolLoops.get(threadId) === toolLoop) toolLoops.delete(threadId)
        useAppState.getState().setThreadBusy(threadId, false)
      })""")
    replace_once(r, """  useEffect(() => {
    // Stable ref object (never reassigned) — capture for the cleanup closure.
    const approvalPromises = toolApprovalPromises.current
    return () => {
      toolCallAbortController.current?.abort()
      toolCallAbortController.current = null
      approvalPromises.clear()
      useToolApprovalRequests.getState().clearPendingForThread(threadId)
    }
  }, [threadId])""", """  useEffect(() => {
    return () => {
      // strixllama: a thread left while its tools run (a web search) goes on and answers in the background; one
      // waiting for the user's approval stops, as before - no one is there to give it
      const pending = useToolApprovalRequests.getState().pending ?? {}
      if (Object.values(pending).some((q) => q.threadId === threadId)) {
        toolLoops.get(threadId)?.abort()
        toolLoops.delete(threadId)
      }
      useToolApprovalRequests.getState().clearPendingForThread(threadId)
    }
  }, [threadId])""")


def web_tools():
    """Jan's web search, which this build's model never had: Jan offers web_search and web_fetch (tauri-plugin-websearch:
    Exa's keyless endpoint by default, Tavily or SearXNG in Settings > Web Search) only to a model with the 'tools'
    capability, and StrixLlamaSync now gives it. Jan has web search on unless it is turned off, so every chat would send
    the two tools and every search would go to a third party: here it starts off, and the globe in the chat box turns it
    on. It was already on (Jan's default) in every system prompt, as an instruction about tools the model was never
    given; while off, that instruction is not sent either.
    """
    config = JAN / 'web-app/src/hooks/useWebSearchConfig.ts'
    replace_once(config, "      webSearchEnabled: true,\n",
                 "      webSearchEnabled: false, // strixllama: off until the globe in the chat box turns it on\n")
    # a stored setting from before says true because Jan's default did: off once, too
    replace_once(config, """      name: localStorageKey.settingWebSearch,
      storage: createJSONStorage(() => backendStorage),""", """      name: localStorageKey.settingWebSearch,
      // strixllama: version 1 - web search starts off in this build (see its default above), stored settings included
      version: 1,
      migrate: (stored) => ({ ...(stored as WebSearchConfigState), webSearchEnabled: false }),
      storage: createJSONStorage(() => backendStorage),""")
    # 'tools' with 'vision' also brings the button of Jan's browser extension, which runs through MCP servers this build
    # does not set up (drop_integrations)
    replace_once(JAN / 'web-app/src/containers/ChatInput.tsx',
                 "                {!effectiveAgentMode && hasJanBrowserMCPConfig && modelSupportsBrowser && (\n",
                 "                {/* strixllama: Jan's browser extension runs through MCP, which this build does not set up */}\n"
                 "                {false && !effectiveAgentMode && hasJanBrowserMCPConfig && modelSupportsBrowser && (\n")


def security_hardening():
    """Backport Jan v0.8.8 security fixes onto the v0.8.4 base.

    Covers:
      - External link sanitization and WebView navigation guard
      - Windows untrusted search path fix (CVE-2026-150785)
      - Thread ID and assistant ID path-traversal validation
      - Filesystem command scoping within Jan's data folder and dangling-symlink rejection
    """
    # --- A. External links & WebView navigation hardening ---
    for cap_name in ('default.json', 'desktop.json'):
        cap_path = JAN / 'src-tauri/capabilities' / cap_name
        cap = json.loads(cap_path.read_text(encoding='utf-8'))
        changed = False
        for perm in cap.get('permissions', []):
            if isinstance(perm, dict) and perm.get('identifier') == 'opener:allow-open-url':
                allow = perm.setdefault('allow', [])
                for url in ('http://*', 'mailto:*'):
                    if not any(isinstance(e, dict) and e.get('url') == url for e in allow):
                        allow.append({'url': url})
                        changed = True
        if changed:
            cap_path.write_text(json.dumps(cap, indent=2, ensure_ascii=False) + '\n',
                                encoding='utf-8', newline='\n')

    lib = JAN / 'src-tauri/src/lib.rs'
    if '.on_navigation(' not in lib.read_text(encoding='utf-8'):
        replace_once(
            lib,
            """                tauri::WebviewWindowBuilder::from_config(app, config)?
                    .visible(visible).focused(visible).build()?;""",
            """                let nav_app = app.handle().clone();
                tauri::WebviewWindowBuilder::from_config(app, config)?
                    .visible(visible)
                    .focused(visible)
                    .on_navigation(move |url| {
                        let scheme = url.scheme();
                        let is_internal = scheme == "tauri"
                            || scheme == "about"
                            || scheme == "blob"
                            || (matches!(scheme, "http" | "https")
                                && matches!(url.host_str(), Some("tauri.localhost" | "localhost" | "127.0.0.1")));
                        if is_internal {
                            return true;
                        }
                        if matches!(scheme, "http" | "https" | "mailto") {
                            let _ = tauri_plugin_opener::OpenerExt::opener(&nav_app)
                                .open_url(url.as_str(), None::<&str>);
                        }
                        false
                    })
                    .build()?;""",
        )

    md = JAN / 'web-app/src/containers/RenderMarkdown.tsx'
    replace_once(
        md,
        "import { MarkdownTable } from '@/components/MarkdownTable'\n",
        "import { MarkdownTable } from '@/components/MarkdownTable'\n"
        "import { isFragmentHref, openSafeExternalUrl, safeExternalHref } from '@/components/strixllama/externalLinks'\n",
    )
    replace_once(
        md,
        "      return <a {...props}>{children}</a>\n",
        """      if (isFragmentHref(href)) {
        return <a {...props}>{children}</a>
      }
      const safeHref = safeExternalHref(href)
      if (!safeHref) {
        return <span className={aClass}>{children}</span>
      }
      return (
        <a
          {...props}
          href={safeHref}
          target="_blank"
          rel="noopener noreferrer"
          onClick={(e) => {
            props.onClick?.(e)
            if (!e.defaultPrevented) {
              e.preventDefault()
              openSafeExternalUrl(safeHref)
            }
          }}
        >
          {children}
        </a>
      )\n""",
    )

    updater_dialog = JAN / 'web-app/src/containers/dialogs/AppUpdater.tsx'
    replace_once(
        updater_dialog,
        """                    components={{
                      a: ({ ...props }) => (
                        <a
                          {...props}
                          target="_blank"
                          rel="noopener noreferrer"
                        />
                      ),
                      h2: ({ ...props }) => (""",
        """                    components={{
                      h2: ({ ...props }) => (""",
    )

    web_chip = JAN / 'web-app/src/components/WebCitationChip.tsx'
    replace_once(
        web_chip,
        "import { cn } from '@/lib/utils'\n",
        "import { cn } from '@/lib/utils'\n"
        "import { openSafeExternalUrl, safeHttpHref } from '@/components/strixllama/externalLinks'\n",
    )
    replace_once(
        web_chip,
        """    const host = hostOf(url)
    const favicon = citation?.favicon || faviconOf(host)
    return (
      <HoverCard openDelay={80} closeDelay={120}>
        <HoverCardTrigger asChild>
          <a
            href={url}
            target="_blank"
            rel="noreferrer noopener"
            className="mx-0.5 inline-flex translate-y-[-0.15em] align-baseline no-underline"
            title={citation?.title || url}
          >
            <img
              src={favicon}
              alt=""
              className="inline-block size-3.5 rounded-full border border-border/60 bg-white object-contain hover:ring-2 hover:ring-primary/40"
            />
          </a>
        </HoverCardTrigger>""",
        """    const safeUrl = safeHttpHref(url)
    const host = hostOf(url)
    const favicon = citation?.favicon || faviconOf(host)
    return (
      <HoverCard openDelay={80} closeDelay={120}>
        <HoverCardTrigger asChild>
          {safeUrl ? (
            <a
              href={safeUrl}
              target="_blank"
              rel="noreferrer noopener"
              onClick={(e) => {
                e.preventDefault()
                openSafeExternalUrl(safeUrl)
              }}
              className="mx-0.5 inline-flex translate-y-[-0.15em] align-baseline no-underline"
              title={citation?.title || safeUrl}
            >
              <img
                src={favicon}
                alt=""
                className="inline-block size-3.5 rounded-full border border-border/60 bg-white object-contain hover:ring-2 hover:ring-primary/40"
              />
            </a>
          ) : (
            <span
              className="mx-0.5 inline-flex translate-y-[-0.15em] align-baseline"
              title={citation?.title || url}
            >
              <img
                src={favicon}
                alt=""
                className="inline-block size-3.5 rounded-full border border-border/60 bg-white object-contain"
              />
            </span>
          )}
        </HoverCardTrigger>""",
    )
    replace_once(
        web_chip,
        """          <a
            href={url}
            target="_blank"
            rel="noreferrer noopener"
            className={cn('block truncate font-medium hover:underline')}
          >
            {citation?.title || host}
          </a>""",
        """          {safeUrl ? (
            <a
              href={safeUrl}
              target="_blank"
              rel="noreferrer noopener"
              onClick={(e) => {
                e.preventDefault()
                openSafeExternalUrl(safeUrl)
              }}
              className={cn('block truncate font-medium hover:underline')}
            >
              {citation?.title || host}
            </a>
          ) : (
            <span className={cn('block truncate font-medium')}>
              {citation?.title || host}
            </span>
          )}""",
    )

    citations = JAN / 'web-app/src/components/Citations.tsx'
    replace_once(
        citations,
        "import { cn } from '@/lib/utils'\n",
        "import { cn } from '@/lib/utils'\n"
        "import { openSafeExternalUrl, safeHttpHref } from '@/components/strixllama/externalLinks'\n",
    )
    replace_once(
        citations,
        """const WebCitationItem = memo(({ c }: { c: WebCitation }) => {
  const [expanded, setExpanded] = useState(false)
  let host = ''""",
        """const WebCitationItem = memo(({ c }: { c: WebCitation }) => {
  const [expanded, setExpanded] = useState(false)
  const safeUrl = safeHttpHref(c.url)
  let host = ''""",
    )
    replace_once(
        citations,
        """        <a
          href={c.url}
          target="_blank"
          rel="noreferrer noopener"
          className="truncate font-medium hover:underline"
          title={c.url}
        >
          {c.title || host}
        </a>""",
        """        {safeUrl ? (
          <a
            href={safeUrl}
            target="_blank"
            rel="noreferrer noopener"
            onClick={(e) => {
              e.preventDefault()
              openSafeExternalUrl(safeUrl)
            }}
            className="truncate font-medium hover:underline"
            title={safeUrl}
          >
            {c.title || host}
          </a>
        ) : (
          <span className="truncate font-medium" title={c.url}>
            {c.title || host}
          </span>
        )}""",
    )

    # --- B. Windows untrusted search path fix (CVE-2026-150785) ---
    util_sys = JAN / 'src-tauri/utils/src/system.rs'
    replace_once(
        util_sys,
        "    #[test]\n    fn is_flatpak_returns_bool() {",
        """    #[cfg(windows)]
    #[test]
    fn windows_system_binary_resolves_absolute_system32_path() {
        let p = windows_system_binary(r"System32\\taskkill.exe");
        assert!(p.is_absolute(), "expected absolute path, got {p:?}");
        assert!(p.ends_with(r"System32\\taskkill.exe"), "unexpected suffix: {p:?}");
    }

    #[test]
    fn is_flatpak_returns_bool() {""",
    )
    if 'pub fn windows_system_binary' not in util_sys.read_text(encoding='utf-8'):
        helper = '''/// Resolve a Windows system executable relative to SystemRoot/WINDIR so bare names
/// cannot be hijacked via PATH or the application directory (CVE-2026-150785).
#[cfg(windows)]
pub fn windows_system_binary(relative: &str) -> std::path::PathBuf {
    let root = std::env::var_os("SystemRoot")
        .or_else(|| std::env::var_os("WINDIR"))
        .map(std::path::PathBuf::from)
        .filter(|p| p.is_absolute())
        .unwrap_or_else(|| std::path::PathBuf::from(r"C:\\Windows"));
    root.join(relative)
}

'''
        replace_once(util_sys, '#[cfg(test)]\nmod tests {', helper + '#[cfg(test)]\nmod tests {')

    sys_cmds = JAN / 'src-tauri/src/core/system/commands.rs'
    replace_once(
        sys_cmds,
        """    let program = if cfg!(target_os = "windows") {
        "explorer"
    } else if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };""",
        """    #[cfg(windows)]
    let program = jan_utils::windows_system_binary("explorer.exe");
    #[cfg(not(windows))]
    let program = if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };""",
    )
    replace_once(
        sys_cmds,
        """    let (program, arg): (&str, std::ffi::OsString) = if cfg!(target_os = "windows") {
        // Normalize extended-length paths (\\\\?\\...) for explorer compatibility.
        let mut path_str = path.to_string_lossy().into_owned();
        if let Some(stripped) = path_str.strip_prefix(r"\\\\?\\UNC\\") {
            path_str = format!(r"\\\\{}", stripped);
        } else if let Some(stripped) = path_str.strip_prefix(r"\\\\?\\") {
            path_str = stripped.to_string();
        }
        ("explorer", path_str.into())
    } else if cfg!(target_os = "macos") {
        ("open", path.into())
    } else {
        ("xdg-open", path.into())
    };""",
        """    #[cfg(windows)]
    let (program, arg): (PathBuf, std::ffi::OsString) = {
        // Normalize extended-length paths (\\\\?\\...) for explorer compatibility.
        let mut path_str = path.to_string_lossy().into_owned();
        if let Some(stripped) = path_str.strip_prefix(r"\\\\?\\UNC\\") {
            path_str = format!(r"\\\\{}", stripped);
        } else if let Some(stripped) = path_str.strip_prefix(r"\\\\?\\") {
            path_str = stripped.to_string();
        }
        (jan_utils::windows_system_binary("explorer.exe"), path_str.into())
    };
    #[cfg(not(windows))]
    let (program, arg): (&str, std::ffi::OsString) = if cfg!(target_os = "macos") {
        ("open", path.into())
    } else {
        ("xdg-open", path.into())
    };""",
    )
    replace_once(
        sys_cmds,
        """            let output = std::process::Command::new("setx")
                .arg(key)
                .arg(value)
                .output()
                .map_err(|e| e.to_string())?;""",
        """            #[cfg(windows)]
            let output = std::process::Command::new(jan_utils::windows_system_binary(r"System32\\setx.exe"))
                .arg(key)
                .arg(value)
                .output()
                .map_err(|e| e.to_string())?;
            #[cfg(not(windows))]
            let output = std::process::Command::new("setx")
                .arg(key)
                .arg(value)
                .output()
                .map_err(|e| e.to_string())?;""",
    )
    replace_once(
        sys_cmds,
        """    let which_cmd = if cfg!(windows) { "where" } else { "which" };
    let mut cmd = std::process::Command::new(which_cmd);""",
        """    #[cfg(windows)]
    let mut cmd = std::process::Command::new(jan_utils::windows_system_binary(r"System32\\where.exe"));
    #[cfg(not(windows))]
    let mut cmd = std::process::Command::new("which");""",
    )
    replace_once(
        sys_cmds,
        """            let _ = std::process::Command::new("reg")
                .args(["delete", "HKCU\\\\Environment", "/v", key, "/f"])
                .output();""",
        """            #[cfg(windows)]
            let _ = std::process::Command::new(jan_utils::windows_system_binary(r"System32\\reg.exe"))
                .args(["delete", "HKCU\\\\Environment", "/v", key, "/f"])
                .output();
            #[cfg(not(windows))]
            let _ = std::process::Command::new("reg")
                .args(["delete", "HKCU\\\\Environment", "/v", key, "/f"])
                .output();""",
    )
    for old_ps, new_ps in (
        ('let mut cmd = Command::new("powershell");',
         'let mut cmd = Command::new(jan_utils::windows_system_binary(r"System32\\WindowsPowerShell\\v1.0\\powershell.exe"));'),
        ('let mut cmd_write = Command::new("powershell");',
         'let mut cmd_write = Command::new(jan_utils::windows_system_binary(r"System32\\WindowsPowerShell\\v1.0\\powershell.exe"));'),
    ):
        text = sys_cmds.read_text(encoding='utf-8')
        if old_ps in text:
            sys_cmds.write_text(text.replace(old_ps, new_ps), encoding='utf-8', newline='\n')

    setup_rs = JAN / 'src-tauri/src/core/setup.rs'
    replace_once(
        setup_rs,
        """            let which_cmd = if cfg!(windows) { "where" } else { "which" };
            let mut cmd = std::process::Command::new(which_cmd);""",
        """            #[cfg(windows)]
            let mut cmd = std::process::Command::new(jan_utils::windows_system_binary(r"System32\\where.exe"));
            #[cfg(not(windows))]
            let mut cmd = std::process::Command::new("which");""",
    )

    mcp_helpers = JAN / 'src-tauri/src/core/mcp/helpers.rs'
    replace_once(
        mcp_helpers,
        '    let mut cmd = Command::new("taskkill");',
        '    let mut cmd = Command::new(jan_utils::windows_system_binary(r"System32\\taskkill.exe"));',
    )

    net_rs = JAN / 'src-tauri/utils/src/network.rs'
    replace_once(
        net_rs,
        '    let mut cmd = Command::new("netstat");',
        '    let mut cmd = Command::new(crate::system::windows_system_binary(r"System32\\netstat.exe"));',
    )
    replace_once(
        net_rs,
        '                    let mut tasklist_cmd = Command::new("tasklist");',
        '                    let mut tasklist_cmd = Command::new(crate::system::windows_system_binary(r"System32\\tasklist.exe"));',
    )
    text = net_rs.read_text(encoding='utf-8')
    old_wmic = '    let mut cmd = Command::new("wmic");'
    new_wmic = '    let mut cmd = Command::new(crate::system::windows_system_binary(r"System32\\wbem\\WMIC.exe"));'
    if old_wmic in text:
        net_rs.write_text(text.replace(old_wmic, new_wmic), encoding='utf-8', newline='\n')

    # --- C. Thread ID & Assistant ID path-traversal validation ---
    threads_utils = JAN / 'src-tauri/src/core/threads/utils.rs'
    replace_once(
        threads_utils,
        "use std::path::{Path, PathBuf};\n",
        "use std::path::{Component, Path, PathBuf};\n",
    )
    if 'pub fn validate_thread_id' not in threads_utils.read_text(encoding='utf-8'):
        replace_once(
            threads_utils,
            "pub fn get_data_dir(data_folder: &Path) -> PathBuf {",
            """pub fn validate_thread_id(thread_id: &str) -> Result<(), String> {
    if thread_id.is_empty()
        || thread_id == "."
        || thread_id == ".."
        || thread_id.contains('/')
        || thread_id.contains('\\\\')
        || thread_id.contains('\\0')
        || thread_id.contains(':')
        || thread_id.ends_with('.')
        || thread_id.ends_with(' ')
    {
        return Err("Invalid thread id".to_string());
    }
    let mut components = Path::new(thread_id).components();
    match (components.next(), components.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err("Invalid thread id".to_string()),
    }
}

pub fn get_data_dir(data_folder: &Path) -> PathBuf {""",
        )
    replace_once(
        threads_utils,
        """pub fn ensure_thread_dir_exists(data_folder: &Path, thread_id: &str) -> Result<(), String> {
    ensure_data_dirs(data_folder)?;""",
        """pub fn ensure_thread_dir_exists(data_folder: &Path, thread_id: &str) -> Result<(), String> {
    validate_thread_id(thread_id)?;
    ensure_data_dirs(data_folder)?;""",
    )

    threads_helpers = JAN / 'src-tauri/src/core/threads/helpers.rs'
    replace_once(
        threads_helpers,
        """    thread_id: &str,
) -> Result<Vec<serde_json::Value>, String> {
    let path = get_messages_path(data_folder, thread_id);""",
        """    thread_id: &str,
) -> Result<Vec<serde_json::Value>, String> {
    super::utils::validate_thread_id(thread_id)?;
    let path = get_messages_path(data_folder, thread_id);""",
    )
    replace_once(
        threads_helpers,
        """    thread: &serde_json::Value,
) -> Result<(), String> {
    let path = get_thread_metadata_path(data_folder, thread_id);""",
        """    thread: &serde_json::Value,
) -> Result<(), String> {
    super::utils::validate_thread_id(thread_id)?;
    let path = get_thread_metadata_path(data_folder, thread_id);""",
    )

    threads_cmds = JAN / 'src-tauri/src/core/threads/commands.rs'
    replace_once(
        threads_cmds,
        "        get_thread_dir, get_thread_metadata_path,\n",
        "        get_thread_dir, get_thread_metadata_path, validate_thread_id,\n",
    )
    for old_snip, new_snip in (
        ('    let thread_id = thread\n        .get("id")\n        .and_then(|id| id.as_str())\n        .ok_or("Missing thread id")?;\n    let thread_dir = get_thread_dir(&data_folder, thread_id);',
         '    let thread_id = thread\n        .get("id")\n        .and_then(|id| id.as_str())\n        .ok_or("Missing thread id")?;\n    validate_thread_id(thread_id)?;\n    let thread_dir = get_thread_dir(&data_folder, thread_id);'),
        ('    // Use file-based storage on desktop\n    let data_folder = get_jan_data_folder_path(app_handle);\n    let thread_dir = get_thread_dir(&data_folder, &thread_id);',
         '    // Use file-based storage on desktop\n    validate_thread_id(&thread_id)?;\n    let data_folder = get_jan_data_folder_path(app_handle);\n    let thread_dir = get_thread_dir(&data_folder, &thread_id);'),
        ('    // Use file-based storage on desktop\n    let data_folder = get_jan_data_folder_path(app_handle);\n    read_messages_from_file(&data_folder, &thread_id)',
         '    // Use file-based storage on desktop\n    validate_thread_id(&thread_id)?;\n    let data_folder = get_jan_data_folder_path(app_handle);\n    read_messages_from_file(&data_folder, &thread_id)'),
        ('    let thread_id = {\n        let id = message\n            .get("thread_id")\n            .and_then(|v| v.as_str())\n            .ok_or("Missing thread_id")?;\n        id.to_string()\n    };\n    let path = get_messages_path(&data_folder, &thread_id);',
         '    let thread_id = {\n        let id = message\n            .get("thread_id")\n            .and_then(|v| v.as_str())\n            .ok_or("Missing thread_id")?;\n        id.to_string()\n    };\n    validate_thread_id(&thread_id)?;\n    let path = get_messages_path(&data_folder, &thread_id);'),
        ('    let thread_id = message\n        .get("thread_id")\n        .and_then(|v| v.as_str())\n        .ok_or("Missing thread_id")?;\n    let message_id = message',
         '    let thread_id = message\n        .get("thread_id")\n        .and_then(|v| v.as_str())\n        .ok_or("Missing thread_id")?;\n    validate_thread_id(thread_id)?;\n    let message_id = message'),
        ('    // Use file-based storage on desktop\n    let data_folder = get_jan_data_folder_path(app_handle);\n    // Acquire per-thread lock before modifying',
         '    // Use file-based storage on desktop\n    validate_thread_id(&thread_id)?;\n    let data_folder = get_jan_data_folder_path(app_handle);\n    // Acquire per-thread lock before modifying'),
    ):
        replace_once(threads_cmds, old_snip, new_snip)
    old_meta = '    // Use file-based storage on desktop\n    let data_folder = get_jan_data_folder_path(app_handle);\n    let path = get_thread_metadata_path(&data_folder, &thread_id);'
    new_meta = '    // Use file-based storage on desktop\n    validate_thread_id(&thread_id)?;\n    let data_folder = get_jan_data_folder_path(app_handle);\n    let path = get_thread_metadata_path(&data_folder, &thread_id);'
    text = threads_cmds.read_text(encoding='utf-8')
    if old_meta in text:
        threads_cmds.write_text(text.replace(old_meta, new_meta), encoding='utf-8', newline='\n')

    threads_tests = JAN / 'src-tauri/src/core/threads/tests.rs'
    thread_sec_test = """
#[tokio::test]
async fn test_rejects_thread_id_path_traversal() {
    let (app, data_dir) = mock_app_with_temp_data_dir();
    let app_handle = app.handle().clone();
    let sentinel = data_dir.join("outside-thread.txt");
    fs::create_dir_all(&*data_dir).unwrap();
    fs::write(&sentinel, "keep").unwrap();

    for bad in ["../escape", "a/b", r"a\\b", "..", ".", "", "C:evil", "bad.", "bad "] {
        assert!(super::utils::validate_thread_id(bad).is_err(), "expected {bad:?} rejected");
        assert!(delete_thread(app_handle.clone(), bad.to_string()).await.is_err());
        assert!(list_messages(app_handle.clone(), bad.to_string()).await.is_err());
        assert!(get_thread_assistant(app_handle.clone(), bad.to_string()).await.is_err());
        assert!(modify_thread(app_handle.clone(), json!({"id": bad})).await.is_err());
        assert!(create_message(app_handle.clone(), json!({"thread_id": bad, "role": "user"})).await.is_err());
    }
    assert!(sentinel.exists());
}
"""
    ttext = threads_tests.read_text(encoding='utf-8')
    if 'fn test_rejects_thread_id_path_traversal' not in ttext:
        threads_tests.write_text(ttext.rstrip() + '\n' + thread_sec_test, encoding='utf-8', newline='\n')

    assistant_ext = JAN / 'extensions/assistant-extension/src/index.ts'
    replace_once(
        assistant_ext,
        """  async createAssistant(assistant: Assistant): Promise<void> {
    const assistantPath = await joinPath([""",
        """  private validateAssistantId(id: string): void {
    if (
      !id ||
      id === '.' ||
      id === '..' ||
      /[\\/\\\\\\0:]/.test(id) ||
      id.endsWith('.') ||
      id.endsWith(' ')
    ) {
      throw new Error('Invalid assistant id')
    }
  }

  async createAssistant(assistant: Assistant): Promise<void> {
    this.validateAssistantId(assistant.id)
    const assistantPath = await joinPath([""",
    )
    replace_once(
        assistant_ext,
        """  async deleteAssistant(assistant: Assistant): Promise<void> {
    const assistantPath = await joinPath([""",
        """  async deleteAssistant(assistant: Assistant): Promise<void> {
    this.validateAssistantId(assistant.id)
    const assistantPath = await joinPath([""",
    )

    # --- D. Filesystem command scoping & dangling-symlink guard ---
    fs_helpers = JAN / 'src-tauri/src/core/filesystem/helpers.rs'
    replace_once(
        fs_helpers,
        """    if !canonical_path.starts_with(&canonical_data) {
        return Err(format!(
            "Path {} is outside of Jan data folder {}",
            canonical_path.display(),
            canonical_data.display()
        ));
    }

    Ok((canonical_data, canonical_path))""",
        """    // Reject dangling or escaping symlinks along the path within the data folder.
    if let Ok(rel) = resolved_path.strip_prefix(&canonical_data) {
        let mut cur = canonical_data.clone();
        for comp in rel.components() {
            cur.push(comp);
            if let Ok(meta) = std::fs::symlink_metadata(&cur) {
                if meta.file_type().is_symlink() {
                    let target = std::fs::read_link(&cur).map_err(|e| {
                        format!("Failed to read symlink {}: {}", cur.display(), e)
                    })?;
                    let absolute_target = if target.is_absolute() {
                        target
                    } else {
                        cur.parent().unwrap_or(&canonical_data).join(target)
                    };
                    let resolved_target =
                        normalize_scope_path(canonicalize_for_scope(&absolute_target));
                    if !resolved_target.starts_with(&canonical_data) {
                        return Err(format!(
                            "Symlink {} points outside of Jan data folder {}",
                            cur.display(),
                            canonical_data.display()
                        ));
                    }
                }
            }
        }
    }

    if !canonical_path.starts_with(&canonical_data) {
        return Err(format!(
            "Path {} is outside of Jan data folder {}",
            canonical_path.display(),
            canonical_data.display()
        ));
    }

    Ok((canonical_data, canonical_path))""",
    )

    fs_cmds = JAN / 'src-tauri/src/core/filesystem/commands.rs'
    for old_snip, new_snip in (
        ("""    let path = resolve_path(app_handle, &args[0]);
    fs::create_dir_all(&path).map_err(|e| e.to_string())""",
         """    let (_root, path) = resolve_app_path_within_jan_data_folder(app_handle, &args[0])?;
    fs::create_dir_all(&path).map_err(|e| e.to_string())"""),
        ("""    let source = resolve_path(app_handle.clone(), &args[0]);
    let destination = resolve_path(app_handle, &args[1]);""",
         """    let (_root, source) = resolve_app_path_within_jan_data_folder(app_handle.clone(), &args[0])?;
    let (_root, destination) = resolve_app_path_within_jan_data_folder(app_handle, &args[1])?;"""),
        ("""    let path = resolve_path(app_handle, &args[0]);
    Ok(path.exists())""",
         """    let (_root, path) = resolve_app_path_within_jan_data_folder(app_handle, &args[0])?;
    Ok(path.exists())"""),
        ("""    let path = resolve_path(app_handle, &args[0]);
    fs::read_to_string(&path).map_err(|e| e.to_string())""",
         """    let (_root, path) = resolve_app_path_within_jan_data_folder(app_handle, &args[0])?;
    fs::read_to_string(&path).map_err(|e| e.to_string())"""),
        ("""    let path = resolve_path(app_handle, &args[0]);
    let content = &args[1];
    fs::write(&path, content).map_err(|e| e.to_string())""",
         """    let (_root, path) = resolve_app_path_within_jan_data_folder(app_handle, &args[0])?;
    let content = &args[1];
    fs::write(&path, content).map_err(|e| e.to_string())"""),
        ("""    let path_buf = std::path::PathBuf::from(path);
    let (_jan_data_folder, output_dir_buf) =
        resolve_app_path_within_jan_data_folder(app, output_dir)?;""",
         """    let (_jan_data_folder, path_buf) =
        resolve_app_path_within_jan_data_folder(app.clone(), path)?;
    let (_jan_data_folder, output_dir_buf) =
        resolve_app_path_within_jan_data_folder(app, output_dir)?;"""),
    ):
        replace_once(fs_cmds, old_snip, new_snip)

    fs_tests = JAN / 'src-tauri/src/core/filesystem/tests.rs'
    fs_sec_test = """
#[test]
fn test_fs_commands_reject_paths_outside_data_folder() {
    let app = mock_app();
    let outside = unique_test_dir("cmd-outside");
    fs::create_dir_all(&outside).unwrap();
    let outside_file = outside.join("secret.txt");
    fs::write(&outside_file, "secret").unwrap();
    let outside_str = outside_file.to_string_lossy().to_string();

    for target in ["../outside/secret.txt", outside_str.as_str()] {
        assert!(mkdir(app.handle().clone(), vec![target.to_string()]).is_err());
        assert!(exists_sync(app.handle().clone(), vec![target.to_string()]).is_err());
        assert!(read_file_sync(app.handle().clone(), vec![target.to_string()]).is_err());
        assert!(write_file_sync(app.handle().clone(), vec![target.to_string(), "x".to_string()]).is_err());
        assert!(mv(app.handle().clone(), vec![target.to_string(), "file://dst".to_string()]).is_err());
        assert!(mv(app.handle().clone(), vec!["file://src".to_string(), target.to_string()]).is_err());
    }

    let _ = fs::remove_dir_all(&outside);
}
"""
    ftext = fs_tests.read_text(encoding='utf-8')
    if 'fn test_fs_commands_reject_paths_outside_data_folder' not in ftext:
        fs_tests.write_text(ftext.rstrip() + '\n' + fs_sec_test, encoding='utf-8', newline='\n')


def main_screen_features():
    """Per-conversation T/S + CTX HUD, subdued context-ring Send/Stop button, Verbose Thinking
    live stream (+ live token/time badge and Ctrl+Enter Stop & Steer), and the offline-only
    Side HTML/SVG Preview Pane with WebView2 Inspect & Fix loop guarded by the 3 anti-exfil walls.
    """
    # --- 1. Rust commands, custom strixpreview:// scheme, and Anti-Exfiltration Walls 1 & 2 ---
    lib = JAN / 'src-tauri/src/lib.rs'
    replace_once(
        lib,
        '            strixllama::strixllama_save_download,\n',
        '            strixllama::strixllama_save_download,\n'
        '            strixllama::strixllama_preview_register,\n'
        '            strixllama::strixllama_preview_clear,\n'
        '            strixllama::strixllama_capture_preview,\n',
    )
    replace_once(
        lib,
        '    let app = app_builder\n',
        '    let app_builder = app_builder\n'
        '        .register_uri_scheme_protocol("strixpreview", strixllama::handle_preview_protocol);\n'
        '    let app = app_builder\n',
    )
    replace_once(
        lib,
        '                    .on_navigation(move |url| {\n'
        '                        let scheme = url.scheme();\n'
        '                        let is_internal = scheme == "tauri"\n',
        '                    .on_navigation(move |url| {\n'
        '                        let scheme = url.scheme();\n'
        '                        if scheme == "strixpreview" || url.host_str() == Some("strixpreview.localhost") {\n'
        '                            return false;\n'
        '                        }\n'
        '                        let is_internal = scheme == "tauri"\n',
    )

    tauri_conf = JAN / 'src-tauri/tauri.conf.json'
    conf = json.loads(tauri_conf.read_text(encoding='utf-8'))
    csp = conf.setdefault('app', {}).setdefault('security', {}).setdefault('csp', {})
    want_frame = "'self' http://strixpreview.localhost strixpreview:"
    if isinstance(csp, dict) and csp.get('frame-src') != want_frame:
        csp['frame-src'] = want_frame
        tauri_conf.write_text(json.dumps(conf, indent=2, ensure_ascii=False) + '\n',
                              encoding='utf-8', newline='\n')

    # Anti-Exfiltration Wall 1: tighten remote.urls so http://strixpreview.localhost gets zero Tauri IPC.
    want_remote = ['http://tauri.localhost/*', 'http://localhost:1420/*']
    for cap_name in ('default.json', 'desktop.json'):
        cap_path = JAN / 'src-tauri/capabilities' / cap_name
        cap = json.loads(cap_path.read_text(encoding='utf-8'))
        remote = cap.get('remote')
        if isinstance(remote, dict) and remote.get('urls') != want_remote:
            remote['urls'] = want_remote
            cap_path.write_text(json.dumps(cap, indent=2, ensure_ascii=False) + '\n',
                                encoding='utf-8', newline='\n')

    # --- 2. Per-conversation telemetry pipeline (model-factory, transport, useTokensCount) ---
    factory = JAN / 'web-app/src/lib/model-factory.ts'
    replace_once(
        factory,
        "import { picturesFirst } from '@/components/strixllama/pictures'\n",
        "import { picturesFirst } from '@/components/strixllama/pictures'\n"
        "import { createStrixMetadataExtractor } from '@/components/strixllama/telemetry'\n",
    )
    replace_once(
        factory,
        "  'auto_compact',\n])",
        "  'auto_compact',\n  '__strixThreadId',\n])",
    )
    replace_once(
        factory,
        "      transformRequestBody: provider.provider === 'strixllama' ? picturesFirst : undefined,\n",
        "      transformRequestBody: provider.provider === 'strixllama' ? picturesFirst : undefined,\n"
        "      metadataExtractor:\n"
        "        provider.provider === 'strixllama'\n"
        "          ? createStrixMetadataExtractor(parameters.__strixThreadId as string | undefined)\n"
        "          : undefined,\n",
    )

    transport = JAN / 'web-app/src/lib/custom-chat-transport.ts'
    replace_once(
        transport,
        "import { withDateNotes } from '@/components/strixllama/dates'\n",
        "import { withDateNotes } from '@/components/strixllama/dates'\n"
        "import { clearThreadTelemetry, consumeInspectTurn } from '@/components/strixllama/telemetry'\n"
        "import { isVisualLoopEnabled } from '@/components/strixllama/previewStore'\n"
        "import {\n"
        "  PREVIEW_LOOP_SYSTEM_INSTRUCTION,\n"
        "  PREVIEW_WRITE_DESCRIPTION,\n"
        "  PREVIEW_WRITE_INPUT_SCHEMA,\n"
        "  PREVIEW_EDIT_DESCRIPTION,\n"
        "  PREVIEW_EDIT_INPUT_SCHEMA,\n"
        "  PREVIEW_READ_DESCRIPTION,\n"
        "  PREVIEW_READ_INPUT_SCHEMA,\n"
        "  PREVIEW_SCREENSHOT_DESCRIPTION,\n"
        "  PREVIEW_SCREENSHOT_INPUT_SCHEMA,\n"
        "} from '@/components/strixllama/previewTools'\n",
    )
    replace_once(
        transport,
        "      const mergedParams: Record<string, unknown> = {\n"
        "        ...modelSamplingDefaults,\n"
        "        ...(inferenceParams ?? {}),\n"
        "        ...reasoningParams,\n"
        "      }\n",
        "      const mergedParams: Record<string, unknown> = {\n"
        "        ...modelSamplingDefaults,\n"
        "        ...(inferenceParams ?? {}),\n"
        "        ...reasoningParams,\n"
        "        ...(providerId === 'strixllama' && threadId ? { __strixThreadId: threadId } : {}),\n"
        "      }\n",
    )
    replace_once(
        transport,
        "    await this.refreshTools(options.abortSignal)\n",
        "    await this.refreshTools(options.abortSignal)\n"
        "    // Anti-Exfiltration Wall 3: suppress outbound web tools during Visual Preview Loop / Inspect turns\n"
        "    const visualLoopOn = isVisualLoopEnabled(threadId)\n"
        "    const suppressWebTools = consumeInspectTurn(threadId) || visualLoopOn\n"
        "    if (suppressWebTools || visualLoopOn) {\n"
        "      const nextTools = { ...this.tools }\n"
        "      if (suppressWebTools) {\n"
        "        delete nextTools['web_search']\n"
        "        delete nextTools['web_fetch']\n"
        "      }\n"
        "      if (visualLoopOn && (useModelProvider.getState().selectedModel?.capabilities?.includes('tools') ?? this.modelSupportsTools)) {\n"
        "        nextTools['preview_write'] = {\n"
        "          description: PREVIEW_WRITE_DESCRIPTION,\n"
        "          inputSchema: jsonSchema(PREVIEW_WRITE_INPUT_SCHEMA as Record<string, unknown>),\n"
        "        } as Tool\n"
        "        nextTools['preview_edit'] = {\n"
        "          description: PREVIEW_EDIT_DESCRIPTION,\n"
        "          inputSchema: jsonSchema(PREVIEW_EDIT_INPUT_SCHEMA as Record<string, unknown>),\n"
        "        } as Tool\n"
        "        nextTools['preview_read'] = {\n"
        "          description: PREVIEW_READ_DESCRIPTION,\n"
        "          inputSchema: jsonSchema(PREVIEW_READ_INPUT_SCHEMA as Record<string, unknown>),\n"
        "        } as Tool\n"
        "        nextTools['preview_screenshot'] = {\n"
        "          description: PREVIEW_SCREENSHOT_DESCRIPTION,\n"
        "          inputSchema: jsonSchema(PREVIEW_SCREENSHOT_INPUT_SCHEMA as Record<string, unknown>),\n"
        "        } as Tool\n"
        "      }\n"
        "      this.tools = nextTools\n"
        "    }\n",
    )
    replace_once(
        transport,
        "    const webSearchInstruction = this.buildWebSearchSystemInstruction()\n",
        "    const webSearchInstruction = suppressWebTools ? '' : this.buildWebSearchSystemInstruction()\n"
        "    const previewLoopInstruction = visualLoopOn ? PREVIEW_LOOP_SYSTEM_INSTRUCTION : ''\n",
    )
    replace_once(
        transport,
        "      [this.systemMessage, filesInstruction, webSearchInstruction]\n",
        "      [this.systemMessage, filesInstruction, webSearchInstruction, previewLoopInstruction]\n",
    )
    replace_once(
        transport,
        "          useAppState.getState().updateThreadLiveTokenStats(threadId, undefined)\n"
        "          if (useAppState.getState().currentStreamThreadId === threadId) {\n"
        "            useAppState.getState().setCurrentStreamThreadId(undefined)\n"
        "          }\n"
        "        }\n"
        "        const unwrapped = unwrapRetryError(error)\n",
        "          useAppState.getState().updateThreadLiveTokenStats(threadId, undefined)\n"
        "          clearThreadTelemetry(threadId)\n"
        "          if (useAppState.getState().currentStreamThreadId === threadId) {\n"
        "            useAppState.getState().setCurrentStreamThreadId(undefined)\n"
        "          }\n"
        "        }\n"
        "        const unwrapped = unwrapRetryError(error)\n",
    )
    replace_once(
        transport,
        "          useAppState.getState().updateThreadLiveTokenStats(threadId, undefined)\n"
        "          if (useAppState.getState().currentStreamThreadId === threadId) {\n"
        "            useAppState.getState().setCurrentStreamThreadId(undefined)\n"
        "          }\n"
        "        }\n"
        "        if (responseMessage) {\n",
        "          useAppState.getState().updateThreadLiveTokenStats(threadId, undefined)\n"
        "          clearThreadTelemetry(threadId)\n"
        "          if (useAppState.getState().currentStreamThreadId === threadId) {\n"
        "            useAppState.getState().setCurrentStreamThreadId(undefined)\n"
        "          }\n"
        "        }\n"
        "        if (responseMessage) {\n",
    )

    tokens_hook = JAN / 'web-app/src/hooks/useTokensCount.ts'
    replace_once(
        tokens_hook,
        "import { useAppState } from './useAppState'\n",
        "import { useAppState } from './useAppState'\n"
        "import { useStrixLlamaStatus } from '@/components/strixllama/status'\n",
    )
    replace_once(
        tokens_hook,
        "  const isLocalProvider =\n"
        "    selectedProvider === 'llamacpp' || selectedProvider === 'mlx'\n"
        "  const modelId = isLocalProvider ? selectedModel?.id : undefined\n",
        "  const isStrix = selectedProvider === 'strixllama'\n"
        "  const strixContext = useStrixLlamaStatus((s) => s.status?.profile?.context)\n"
        "  const isLocalProvider =\n"
        "    selectedProvider === 'llamacpp' || selectedProvider === 'mlx' || isStrix\n"
        "  const modelId = isLocalProvider ? selectedModel?.id : undefined\n",
    )
    replace_once(
        tokens_hook,
        "    if (!modelId) {\n"
        "      setModelProps(undefined)\n"
        "      setLoading(false)\n"
        "      return\n"
        "    }\n"
        "    const ext = getLocalPropsExtension(selectedProvider)\n",
        "    if (!modelId || isStrix) {\n"
        "      setModelProps(undefined)\n"
        "      setLoading(false)\n"
        "      return\n"
        "    }\n"
        "    const ext = getLocalPropsExtension(selectedProvider)\n",
    )
    replace_once(
        tokens_hook,
        "    const maxTokens = overflow?.contextTokens ?? modelProps?.nCtx\n",
        "    const maxTokens = overflow?.contextTokens ?? (isStrix ? strixContext : modelProps?.nCtx)\n",
    )
    replace_once(
        tokens_hook,
        "    getProviderByName,\n"
        "    selectedModel,\n"
        "  ])",
        "    getProviderByName,\n"
        "    selectedModel,\n"
        "    isStrix,\n"
        "    strixContext,\n"
        "  ])",
    )

    # --- 3. Verbose Thinking setting & interface toggle ---
    iface_store = JAN / 'web-app/src/hooks/useInterfaceSettings.ts'
    replace_once(
        iface_store,
        "  showTokenSpeed: boolean\n",
        "  showTokenSpeed: boolean\n"
        "  verboseThinking: boolean\n",
    )
    replace_once(
        iface_store,
        "  setShowTokenSpeed: (show: boolean) => void\n",
        "  setShowTokenSpeed: (show: boolean) => void\n"
        "  setVerboseThinking: (verbose: boolean) => void\n",
    )
    replace_once(
        iface_store,
        "  | 'setShowTokenSpeed'\n",
        "  | 'setShowTokenSpeed'\n"
        "  | 'setVerboseThinking'\n",
    )
    replace_once(
        iface_store,
        "    notificationPosition: getDefaultNotificationPosition(),\n"
        "    showTokenSpeed: true,\n",
        "    notificationPosition: getDefaultNotificationPosition(),\n"
        "    showTokenSpeed: true,\n"
        "    verboseThinking: false,\n",
    )
    replace_once(
        iface_store,
        "            notificationPosition: getDefaultNotificationPosition(),\n"
        "            showTokenSpeed: true,\n",
        "            notificationPosition: getDefaultNotificationPosition(),\n"
        "            showTokenSpeed: true,\n"
        "            verboseThinking: false,\n",
    )
    replace_once(
        iface_store,
        "        setShowTokenSpeed: (show) => {\n"
        "          set({ showTokenSpeed: show })\n"
        "        },\n",
        "        setShowTokenSpeed: (show) => {\n"
        "          set({ showTokenSpeed: show })\n"
        "        },\n"
        "        setVerboseThinking: (verbose) => {\n"
        "          set({ verboseThinking: verbose })\n"
        "        },\n",
    )
    replace_once(
        iface_store,
        "        showTokenSpeed: state.showTokenSpeed,\n",
        "        showTokenSpeed: state.showTokenSpeed,\n"
        "        verboseThinking: state.verboseThinking,\n",
    )
    replace_once(
        iface_store,
        "          if (typeof state.showTokenSpeed !== 'boolean') {\n"
        "            state.showTokenSpeed = true\n"
        "          }\n",
        "          if (typeof state.showTokenSpeed !== 'boolean') {\n"
        "            state.showTokenSpeed = true\n"
        "          }\n"
        "          if (typeof state.verboseThinking !== 'boolean') {\n"
        "            state.verboseThinking = false\n"
        "          }\n",
    )

    iface_page = JAN / 'web-app/src/routes/settings/interface.tsx'
    replace_once(
        iface_page,
        "    showTokenSpeed,\n"
        "    setShowTokenSpeed,\n",
        "    showTokenSpeed,\n"
        "    setShowTokenSpeed,\n"
        "    verboseThinking,\n"
        "    setVerboseThinking,\n",
    )
    replace_once(
        iface_page,
        "              <CardItem\n"
        "                title={t('settings:interface.showTokenSpeed')}\n"
        "                description={t('settings:interface.showTokenSpeedDesc')}\n"
        "                actions={\n"
        "                  <Switch\n"
        "                    checked={showTokenSpeed}\n"
        "                    onCheckedChange={setShowTokenSpeed}\n"
        "                  />\n"
        "                }\n"
        "              />\n",
        "              <CardItem\n"
        "                title={t('settings:interface.showTokenSpeed')}\n"
        "                description={t('settings:interface.showTokenSpeedDesc')}\n"
        "                actions={\n"
        "                  <Switch\n"
        "                    checked={showTokenSpeed}\n"
        "                    onCheckedChange={setShowTokenSpeed}\n"
        "                  />\n"
        "                }\n"
        "              />\n"
        "              <CardItem\n"
        "                title={t('strixllama:thinking.verboseTitle')}\n"
        "                description={t('strixllama:thinking.verboseDesc')}\n"
        "                actions={\n"
        "                  <Switch\n"
        "                    checked={verboseThinking}\n"
        "                    onCheckedChange={setVerboseThinking}\n"
        "                  />\n"
        "                }\n"
        "              />\n",
    )

    # --- 3b. Clarify experimental inline HTML/SVG toggle label ---
    en_settings = JAN / 'web-app/src/locales/en/settings.json'
    replace_once(
        en_settings,
        '"renderHtmlArtifacts": "Render HTML & SVG artifacts",',
        '"renderHtmlArtifacts": "Experimental Inline Rendering of HTML and SVG artifacts",',
    )

    # --- 3c. Move Download into Settings menu ---
    routes_file = JAN / 'web-app/src/constants/routes.ts'
    replace_once(
        routes_file,
        "    general: '/settings/general',\n",
        "    general: '/settings/general',\n"
        "    downloads: '/settings/downloads',\n",
    )
    settings_menu = JAN / 'web-app/src/containers/SettingsMenu.tsx'
    replace_once(
        settings_menu,
        "  IconPaperclip,\n",
        "  IconDownload,\n"
        "  IconPaperclip,\n",
    )
    replace_once(
        settings_menu,
        "    {\n"
        "      title: 'common:attachments',\n"
        "      route: route.settings.attachments,\n"
        "      icon: IconPaperclip,\n"
        "    },\n",
        "    {\n"
        "      title: 'common:attachments',\n"
        "      route: route.settings.attachments,\n"
        "      icon: IconPaperclip,\n"
        "    },\n"
        "    {\n"
        "      title: 'strixllama:tabs.downloads',\n"
        "      route: route.settings.downloads,\n"
        "      icon: IconDownload,\n"
        "    },\n",
    )
    settings_dl = JAN / 'web-app/src/routes/settings/downloads.tsx'
    settings_dl_content = (
        "import { useEffect } from 'react'\n"
        "import { createFileRoute } from '@tanstack/react-router'\n"
        "import SettingsMenu from '@/containers/SettingsMenu'\n"
        "import HeaderPage from '@/containers/HeaderPage'\n"
        "import { useTranslation } from '@/i18n/react-i18next-compat'\n"
        "import DownloadsView from '@/components/strixllama/DownloadsView'\n"
        "import { useModelStore } from '@/components/strixllama/store'\n"
        "import '@/components/strixllama/strixllama.css'\n"
        "\n"
        "export const Route = createFileRoute('/settings/downloads')({\n"
        "  component: SettingsDownloads,\n"
        "})\n"
        "\n"
        "function SettingsDownloads() {\n"
        "  const { t } = useTranslation()\n"
        "  const catalog = useModelStore((s) => s.catalog)\n"
        "  const loadCatalog = useModelStore((s) => s.loadCatalog)\n"
        "  useEffect(() => { if (!catalog) void loadCatalog() }, [catalog, loadCatalog])\n"
        "  return (\n"
        "    <div className=\"flex flex-col h-svh w-full\">\n"
        "      <HeaderPage>\n"
        "        <div className=\"flex items-center gap-2 w-full\">\n"
        "          <span className=\"font-medium text-base font-studio\">{t('common:settings')}</span>\n"
        "        </div>\n"
        "      </HeaderPage>\n"
        "      <div className=\"flex h-[calc(100%-60px)]\">\n"
        "        <SettingsMenu />\n"
        "        <div className=\"p-4 pt-0 w-full overflow-y-auto\">\n"
        "          <div className=\"mx-auto flex w-full max-w-[1280px] flex-col gap-5 py-2\">\n"
        "            <DownloadsView />\n"
        "          </div>\n"
        "        </div>\n"
        "      </div>\n"
        "    </div>\n"
        "  )\n"
        "}\n"
    )
    if not settings_dl.exists() or settings_dl.read_text(encoding='utf-8') != settings_dl_content:
        settings_dl.write_text(settings_dl_content, encoding='utf-8', newline='\n')

    # --- 3d. Compact single-line TokenSpeedIndicator (no icon, drops count then t/s on compress) ---
    tsi = JAN / 'web-app/src/containers/TokenSpeedIndicator.tsx'
    replace_once(
        tsi,
        "    if (showTokenSpeed) {\n"
        "      return (\n"
        "        <div className=\"flex items-center gap-2 text-muted-foreground text-xs\">\n"
        "          {displaySpeed > 0 && (\n"
        "            <div className=\"flex items-center gap-1\">\n"
        "              <Gauge size={16} />\n"
        "              <span>{displaySpeed} tokens/sec</span>\n"
        "            </div>\n"
        "          )}\n"
        "          {displayTokenCount > 0 && (\n"
        "            <span className=\"text-muted-foreground\">\n"
        "              ({displayTokenCount} tokens)\n"
        "            </span>\n"
        "          )}\n"
        "        </div>\n"
        "      )\n"
        "    }\n",
        "    if (showTokenSpeed) {\n"
        "      const detail = [\n"
        "        rawSpeed > 0 ? `Decode: ${rawSpeed.toFixed(1)} t/s` : '',\n"
        "        promptSpeed && promptSpeed > 0 ? `Prefill: ${promptSpeed.toFixed(1)} t/s` : '',\n"
        "        displayTokenCount > 0 ? `Tokens: ${displayTokenCount.toLocaleString()}` : '',\n"
        "      ].filter(Boolean).join(' · ')\n"
        "      return (\n"
        "        <div\n"
        "          className=\"inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap font-mono tabular-nums text-muted-foreground text-xs\"\n"
        "          title={detail || undefined}\n"
        "        >\n"
        "          {displaySpeed > 0 && (\n"
        "            <span className=\"hidden @[330px]:inline\">{displaySpeed} t/s</span>\n"
        "          )}\n"
        "          {displayTokenCount > 0 && (\n"
        "            <span className=\"hidden @[410px]:inline opacity-80\">{displayTokenCount}</span>\n"
        "          )}\n"
        "        </div>\n"
        "      )\n"
        "    }\n",
    )

    # --- 3e. PromptProgress: show "Waiting" when queued behind another slot's prefill ---
    pp = JAN / 'web-app/src/components/PromptProgress.tsx'
    replace_once(
        pp,
        "import { Progress } from '@/components/ui/progress'\n",
        "import { Progress } from '@/components/ui/progress'\n"
        "import { useEffect, useState } from 'react'\n"
        "import { request, type SlotInfo } from '@/components/strixllama/status'\n",
    )
    replace_once(
        pp,
        "  const label = loadingModel\n"
        "    ? loadPercentage !== undefined\n"
        "      ? `Loading ${stageLabel ?? 'model'}: ${loadPercentage}%`\n"
        "      : 'Loading model…'\n"
        "    : showReading\n"
        "      ? `Reading: ${percentage}%`\n"
        "      : 'Working…'\n",
        "  const isFallback = !loadingModel && !showReading && !hideIdle\n"
        "  const [isWaitingSlot, setIsWaitingSlot] = useState(false)\n"
        "  useEffect(() => {\n"
        "    if (!isFallback) {\n"
        "      setIsWaitingSlot(false)\n"
        "      return\n"
        "    }\n"
        "    let disposed = false\n"
        "    const check = async () => {\n"
        "      try {\n"
        "        const r = await request<{ slots: SlotInfo[] | null; waiting?: number }>('slots')\n"
        "        if (disposed) return\n"
        "        const queued = (r.waiting ?? 0) > 0\n"
        "        const otherPrefilling = Boolean(r.slots?.some((s) => s.active && s.generated === 0))\n"
        "        setIsWaitingSlot(queued || otherPrefilling)\n"
        "      } catch {\n"
        "        if (!disposed) setIsWaitingSlot(false)\n"
        "      }\n"
        "    }\n"
        "    void check()\n"
        "    const timer = setInterval(() => void check(), 1000)\n"
        "    return () => {\n"
        "      disposed = true\n"
        "      clearInterval(timer)\n"
        "    }\n"
        "  }, [isFallback])\n\n"
        "  const label = loadingModel\n"
        "    ? loadPercentage !== undefined\n"
        "      ? `Loading ${stageLabel ?? 'model'}: ${loadPercentage}%`\n"
        "      : 'Loading model…'\n"
        "    : showReading\n"
        "      ? `Reading: ${percentage}%`\n"
        "      : isWaitingSlot\n"
        "        ? 'Waiting'\n"
        "        : 'Working…'\n",
    )

    # --- 4. Live thinking badge & verbose streaming in ChainOfThought + MessageItem ---
    cot = JAN / 'web-app/src/components/ai-elements/chain-of-thought.tsx'
    replace_once(
        cot,
        "  /** Past-tense verb for the completed state, e.g. \"Worked\". Defaults to \"Thought\". */\n"
        "  completedVerb?: string\n",
        "  /** Past-tense verb for the completed state, e.g. \"Worked\". Defaults to \"Thought\". */\n"
        "  completedVerb?: string\n"
        "  /** Optional live token/time badge shown beside the streaming label. */\n"
        "  streamingMeta?: string\n",
    )
    replace_once(
        cot,
        "    completedVerb = 'Thought',\n"
        "    children,\n",
        "    completedVerb = 'Thought',\n"
        "    streamingMeta,\n"
        "    children,\n",
    )
    replace_once(
        cot,
        "            {isStreaming || duration === 0 ? (\n"
        "              <Shimmer duration={1}>{streamingLabel}</Shimmer>\n"
        "            ) : title ? (\n",
        "            {isStreaming || duration === 0 ? (\n"
        "              <>\n"
        "                <Shimmer duration={1}>{streamingLabel}</Shimmer>\n"
        "                {streamingMeta && (\n"
        "                  <span className=\"font-mono text-xs tabular-nums text-muted-foreground/80\">\n"
        "                    · {streamingMeta}\n"
        "                  </span>\n"
        "                )}\n"
        "              </>\n"
        "            ) : title ? (\n",
    )

    msg = JAN / 'web-app/src/containers/MessageItem.tsx'
    replace_once(
        msg,
        "import { splitReasoningParagraphs } from '@/lib/reasoning'\n",
        "import { splitReasoningParagraphs } from '@/lib/reasoning'\n"
        "import { estimateTokens } from '@/components/strixllama/compact'\n"
        "import { MessageArtifactButtons } from '@/components/strixllama/ArtifactPreviewPane'\n",
    )
    replace_once(
        msg,
        "  hideActions?: boolean\n",
        "  hideActions?: boolean\n"
        "  threadId?: string\n",
    )
    replace_once(
        msg,
        "    hideActions,\n"
        "    reasoningContainerRef,\n",
        "    hideActions,\n"
        "    threadId,\n"
        "    reasoningContainerRef,\n",
    )
    replace_once(
        msg,
        "    const coloredUserBubble = useInterfaceSettings((s) => s.coloredUserBubble)\n",
        "    const coloredUserBubble = useInterfaceSettings((s) => s.coloredUserBubble)\n"
        "    const verboseThinking = useInterfaceSettings((s) => s.verboseThinking)\n",
    )
    replace_once(
        msg,
        "    const persistedDuration = !isStreaming\n"
        "      ? (metadata?.duration as number | undefined)\n"
        "      : undefined\n",
        "    const persistedDuration = !isStreaming\n"
        "      ? (metadata?.duration as number | undefined)\n"
        "      : undefined\n\n"
        "    // Lightweight elapsed timer while reasoning streams for the live header badge.\n"
        "    const [thinkingElapsedSec, setThinkingElapsedSec] = useState(0)\n"
        "    const thinkingStartRef = useMemo(() => ({ current: 0 }), [])\n"
        "    useEffect(() => {\n"
        "      if (!isStreaming || message.role !== 'assistant') {\n"
        "        thinkingStartRef.current = 0\n"
        "        setThinkingElapsedSec(0)\n"
        "        return\n"
        "      }\n"
        "      const hasReasoning = message.parts.some(\n"
        "        (p) => p.type === CONTENT_TYPE.REASONING && Boolean((p as { text?: string }).text)\n"
        "      )\n"
        "      if (!hasReasoning) return\n"
        "      if (thinkingStartRef.current === 0) thinkingStartRef.current = Date.now()\n"
        "      const tick = () => {\n"
        "        setThinkingElapsedSec(Math.max(0, Math.floor((Date.now() - thinkingStartRef.current) / 1000)))\n"
        "      }\n"
        "      tick()\n"
        "      const timer = setInterval(tick, 1000)\n"
        "      return () => clearInterval(timer)\n"
        "    }, [isStreaming, message.role, message.parts, thinkingStartRef])\n",
    )
    replace_once(
        msg,
        "      const visibleEntries =\n"
        "        groupIsStreaming && meaningful.length > 0\n"
        "          ? meaningful.filter((e) => {\n"
        "              if (e === lastMeaningful) return true\n"
        "              const toolCallId = (e.part as { toolCallId?: string }).toolCallId\n"
        "              return Boolean(toolCallId && pendingApprovals[toolCallId])\n"
        "            })\n"
        "          : entries\n",
        "      const visibleEntries =\n"
        "        groupIsStreaming && meaningful.length > 0 && !verboseThinking\n"
        "          ? meaningful.filter((e) => {\n"
        "              if (e === lastMeaningful) return true\n"
        "              const toolCallId = (e.part as { toolCallId?: string }).toolCallId\n"
        "              return Boolean(toolCallId && pendingApprovals[toolCallId])\n"
        "            })\n"
        "          : entries\n",
    )
    replace_once(
        msg,
        "      const hasDisplayableContent = groupIsStreaming\n"
        "        ? lastMeaningful?.part.type === CONTENT_TYPE.REASONING &&\n"
        "          splitReasoningParagraphs(lastMeaningful.part.text ?? '').length >= 2\n"
        "        : entries.some(\n",
        "      const hasDisplayableContent = groupIsStreaming\n"
        "        ? verboseThinking\n"
        "          ? entries.some(\n"
        "              (e) =>\n"
        "                e.part.type === CONTENT_TYPE.REASONING &&\n"
        "                Boolean(e.part.text && e.part.text.trim())\n"
        "            )\n"
        "          : lastMeaningful?.part.type === CONTENT_TYPE.REASONING &&\n"
        "            splitReasoningParagraphs(lastMeaningful.part.text ?? '').length >= 2\n"
        "        : entries.some(\n",
    )
    replace_once(
        msg,
        "      return (\n"
        "        <ChainOfThought\n"
        "          key={groupKey}\n"
        "          className=\"w-full text-muted-foreground\"\n"
        "          isStreaming={groupIsStreaming}\n"
        "          duration={persistedDuration}\n"
        "          shouldCollapse={shouldCollapse}\n"
        "          forceOpen={forceOpen}\n"
        "          defaultOpen={hasDisplayableContent && !hasFollowingContent}\n"
        "        >\n"
        "          <ChainOfThoughtHeader\n"
        "            streamingLabel={\n"
        "              currentStepIsTool ? `${currentToolLabel}...` : 'Thinking'\n"
        "            }\n"
        "            completedVerb={hasTools ? 'Worked' : 'Thought'}\n"
        "          />\n",
        "      const groupReasoningText = entries\n"
        "        .filter((e) => e.part.type === CONTENT_TYPE.REASONING && e.part.text)\n"
        "        .map((e) => String(e.part.text))\n"
        "        .join('\\n')\n"
        "      const groupReasoningTokens = groupIsStreaming && groupReasoningText\n"
        "        ? estimateTokens(groupReasoningText)\n"
        "        : 0\n"
        "      const liveThinkingMeta = groupIsStreaming && groupReasoningTokens > 0\n"
        "        ? `${groupReasoningTokens} tok · ${thinkingElapsedSec}s`\n"
        "        : undefined\n\n"
        "      return (\n"
        "        <ChainOfThought\n"
        "          key={groupKey}\n"
        "          className=\"w-full text-muted-foreground\"\n"
        "          isStreaming={groupIsStreaming}\n"
        "          duration={persistedDuration}\n"
        "          shouldCollapse={shouldCollapse}\n"
        "          forceOpen={forceOpen}\n"
        "          defaultOpen={hasDisplayableContent && !hasFollowingContent}\n"
        "        >\n"
        "          <ChainOfThoughtHeader\n"
        "            streamingLabel={\n"
        "              currentStepIsTool ? `${currentToolLabel}...` : 'Thinking'\n"
        "            }\n"
        "            completedVerb={hasTools ? 'Worked' : 'Thought'}\n"
        "            streamingMeta={liveThinkingMeta}\n"
        "          />\n",
    )
    replace_once(
        msg,
        "                    // Streaming: show only the current paragraph as a single\n"
        "                    // active step (bounded height, swaps as each paragraph\n"
        "                    // completes).\n"
        "                    if (partIsStreaming) {\n"
        "                      return (\n"
        "                        <div\n"
        "                          key={`${message.id}-r-${partIndex}`}\n"
        "                          className=\"relative\"\n"
        "                        >\n"
        "                          <div\n"
        "                            ref={reasoningContainerRef}\n"
        "                            onScroll={onReasoningScroll}\n"
        "                            className={twMerge(\n"
        "                              'w-full overflow-auto relative max-h-40',\n"
        "                              '[scrollbar-width:none] [-ms-overflow-style:none] [&::-webkit-scrollbar]:hidden'\n"
        "                            )}\n"
        "                          >\n"
        "                            <ReasoningActiveStep text={part.text} />\n"
        "                          </div>\n",
        "                    // Streaming: in Verbose Thinking mode, stream the full live\n"
        "                    // reasoning text token-by-token as escaped plain text so the\n"
        "                    // user can steer early; otherwise show the last completed step.\n"
        "                    if (partIsStreaming || verboseThinking) {\n"
        "                      return (\n"
        "                        <div\n"
        "                          key={`${message.id}-r-${partIndex}`}\n"
        "                          className=\"relative\"\n"
        "                        >\n"
        "                          <div\n"
        "                            ref={partIsStreaming ? reasoningContainerRef : undefined}\n"
        "                            onScroll={partIsStreaming ? onReasoningScroll : undefined}\n"
        "                            className={twMerge(\n"
        "                              verboseThinking\n"
        "                                ? 'w-full overflow-auto relative max-h-72'\n"
        "                                : 'w-full overflow-auto relative max-h-40',\n"
        "                              '[scrollbar-width:none] [-ms-overflow-style:none] [&::-webkit-scrollbar]:hidden'\n"
        "                            )}\n"
        "                          >\n"
        "                            {verboseThinking ? (\n"
        "                              <div\n"
        "                                dir=\"auto\"\n"
        "                                className=\"select-text whitespace-pre-wrap wrap-break-word text-sm text-main-view-fg/75\"\n"
        "                              >\n"
        "                                {part.text}\n"
        "                              </div>\n"
        "                            ) : (\n"
        "                              <ReasoningActiveStep text={part.text} />\n"
        "                            )}\n"
        "                          </div>\n",
    )
    replace_once(
        msg,
        "    }, [message.parts, isStreaming, isReasoningAtBottom, grounding])\n",
        "    }, [message.parts, isStreaming, isReasoningAtBottom, grounding, verboseThinking, thinkingElapsedSec])\n",
    )
    replace_once(
        msg,
        "        {message.role === 'assistant' && !isStreaming && webCitations.length > 0 && (\n"
        "          <WebSourcesRow citations={webCitations} />\n"
        "        )}\n",
        "        {message.role === 'assistant' && !isStreaming && assistantText && (\n"
        "          <MessageArtifactButtons\n"
        "            threadId={threadId}\n"
        "            messageId={message.id}\n"
        "            text={assistantText}\n"
        "          />\n"
        "        )}\n\n"
        "        {message.role === 'assistant' && !isStreaming && webCitations.length > 0 && (\n"
        "          <WebSourcesRow citations={webCitations} />\n"
        "        )}\n",
    )
    replace_once(
        msg,
        "      const forceOpen = awaitingApproval\n"
        "      const shouldCollapse = hasFollowingContent || !hasDisplayableContent\n",
        "      const forceOpen = awaitingApproval\n"
        "      const shouldCollapse = groupIsStreaming\n"
        "        ? !hasDisplayableContent\n"
        "        : verboseThinking\n"
        "          ? !hasDisplayableContent\n"
        "          : hasFollowingContent || !hasDisplayableContent\n",
    )
    replace_once(
        msg,
        "        {/* Message actions for assistant messages (non-tool) */}\n"
        "        {message.role === 'assistant' && (\n"
        "            <div className=\"flex items-center gap-2 text-muted-foreground text-xs\">\n"
        "              {!isStreaming && (\n"
        "                <span className=\"text-muted-foreground\">\n"
        "                  {formatDate(createdAt)}\n"
        "                </span>\n"
        "              )}\n"
        "              <div\n"
        "                className={cn(\n"
        "                  'flex items-center gap-1',\n"
        "                  (isStreaming || hideActions) && 'hidden'\n"
        "                )}\n"
        "              >\n",
        "        {/* Message actions for assistant messages (non-tool) */}\n"
        "        {message.role === 'assistant' && (\n"
        "            <div className=\"@container flex items-center gap-2 min-w-0 overflow-hidden whitespace-nowrap text-muted-foreground text-xs\">\n"
        "              {!isStreaming && (\n"
        "                <span className=\"shrink-0 whitespace-nowrap text-muted-foreground\">\n"
        "                  {formatDate(createdAt)}\n"
        "                </span>\n"
        "              )}\n"
        "              <div\n"
        "                className={cn(\n"
        "                  'flex shrink-0 items-center gap-1',\n"
        "                  (isStreaming || hideActions) && 'hidden'\n"
        "                )}\n"
        "              >\n",
    )

    # --- 5. ChatInput: T/S + CTX HUD, subdued context-ring button, Verbose toggle (speech bubble), Loop toggle, Ctrl+Enter Steer ---
    chat = JAN / 'web-app/src/containers/ChatInput.tsx'
    replace_once(
        chat,
        "  IconBrain,\n",
        "  IconBrain,\n"
        "  IconMessage,\n"
        "  IconRepeat,\n",
    )
    replace_once(
        chat,
        "import { useGeneralSetting } from '@/hooks/useGeneralSetting'\n",
        "import { useGeneralSetting } from '@/hooks/useGeneralSetting'\n"
        "import { useInterfaceSettings } from '@/hooks/useInterfaceSettings'\n"
        "import { ChatTelemetryHud, ContextRingActionButton } from '@/components/strixllama/ChatTelemetry'\n"
        "import { usePreviewStore } from '@/components/strixllama/previewStore'\n",
    )
    replace_once(
        chat,
        "  const webSearchEnabled = useWebSearchConfig((s) => s.webSearchEnabled)\n"
        "  const setWebSearchEnabled = useWebSearchConfig((s) => s.setWebSearchEnabled)\n",
        "  const webSearchEnabled = useWebSearchConfig((s) => s.webSearchEnabled)\n"
        "  const setWebSearchEnabled = useWebSearchConfig((s) => s.setWebSearchEnabled)\n"
        "  const verboseThinking = useInterfaceSettings((s) => s.verboseThinking)\n"
        "  const setVerboseThinking = useInterfaceSettings((s) => s.setVerboseThinking)\n"
        "  const visualLoopEnabled = usePreviewStore((s) => (currentThreadId ? Boolean(s.visualLoopByThread[currentThreadId]) : false))\n"
        "  const setVisualLoop = usePreviewStore((s) => s.setVisualLoop)\n"
        "  const toolbarRef = useRef<HTMLDivElement | null>(null)\n"
        "  const leftToolsRef = useRef<HTMLDivElement | null>(null)\n"
        "  const [hudAvailPx, setHudAvailPx] = useState<number | undefined>(undefined)\n"
        "  useEffect(() => {\n"
        "    if (typeof ResizeObserver === 'undefined') return\n"
        "    const measure = () => {\n"
        "      const barW = toolbarRef.current?.clientWidth ?? 0\n"
        "      const leftW = leftToolsRef.current?.clientWidth ?? 0\n"
        "      if (barW > 0) {\n"
        "        setHudAvailPx(Math.max(0, barW - leftW - 56))\n"
        "      }\n"
        "    }\n"
        "    measure()\n"
        "    const ro = new ResizeObserver(measure)\n"
        "    if (toolbarRef.current) ro.observe(toolbarRef.current)\n"
        "    if (leftToolsRef.current) ro.observe(leftToolsRef.current)\n"
        "    return () => ro.disconnect()\n"
        "  }, [])\n",
    )
    replace_once(
        chat,
        "  const isModelActive = selectedModel?.id ? activeModels.includes(selectedModel.id) : false\n",
        "  const isModelActive = selectedModel?.id ? activeModels.includes(selectedModel.id) : false\n"
        "  const isStrixProvider = selectedProvider === 'strixllama'\n",
    )
    replace_once(
        chat,
        "        <div className=\"absolute z-20 bg-transparent bottom-0 w-full p-2 \">\n"
        "          <div className=\"flex justify-between items-center w-full\">\n"
        "            <div className=\"px-1 flex items-center gap-1 flex-1 min-w-0\">\n"
        "              <div\n"
        "                className={cn(\n"
        "                  'px-1 flex items-center w-full gap-1',\n"
        "                  isStreaming && 'opacity-50 pointer-events-none'\n"
        "                )}\n"
        "              >\n",
        "        <div className=\"absolute z-20 bg-transparent bottom-0 w-full px-2.5 pb-1 pt-0\">\n"
        "          <div ref={toolbarRef} className=\"flex justify-between items-end w-full gap-2\">\n"
        "            <div ref={leftToolsRef} className=\"px-0.5 flex items-center gap-1 shrink-0 pb-1\">\n"
        "              <div\n"
        "                className={cn(\n"
        "                  'flex items-center gap-1 shrink-0',\n"
        "                  isStreaming && 'opacity-50 pointer-events-none'\n"
        "                )}\n"
        "              >\n",
    )
    replace_once(
        chat,
        "                    <Button variant=\"secondary\" size=\"icon-sm\" className='rounded-full mr-2 mb-1'>\n"
        "                      <PlusIcon size={18} className=\"text-muted-foreground\" />\n"
        "                    </Button>\n",
        "                    <Button variant=\"ghost\" size=\"icon-xs\" className=\"text-muted-foreground hover:text-foreground\">\n"
        "                      <PlusIcon size={18} className=\"text-muted-foreground\" />\n"
        "                    </Button>\n",
    )
    replace_once(
        chat,
        "                if (e.key === 'Enter' && !e.shiftKey && !isComposing) {\n"
        "                  e.preventDefault()\n"
        "                  // Submit prompt when Enter is pressed without Shift and prompt is not empty.\n"
        "                  // If streaming, handleSendMessage will queue the message automatically.\n"
        "                  if ((prompt.trim() || hasSendableMedia) && !ingestingAny) {\n"
        "                    handleSendMessage(prompt)\n"
        "                  }\n"
        "                  // When Shift+Enter is pressed, a new line is added (default behavior)\n"
        "                }\n",
        "                if (\n"
        "                  (e.ctrlKey || e.metaKey) &&\n"
        "                  e.key === 'Enter' &&\n"
        "                  !isComposing &&\n"
        "                  isStreaming &&\n"
        "                  currentThreadId &&\n"
        "                  (prompt.trim() || hasSendableMedia) &&\n"
        "                  !ingestingAny &&\n"
        "                  onSubmit\n"
        "                ) {\n"
        "                  e.preventDefault()\n"
        "                  const steerText = prompt\n"
        "                  const steerFiles = attachments\n"
        "                    .filter((att) => (att.type === 'image' || att.type === 'audio' || att.type === 'video') && att.dataUrl)\n"
        "                    .map((att) => ({\n"
        "                      type: 'file',\n"
        "                      mediaType: att.mimeType ?? (att.type === 'audio' ? (att.audioFormat === 'mp3' ? 'audio/mpeg' : 'audio/wav') : att.type === 'video' ? 'video/mp4' : 'image/jpeg'),\n"
        "                      url: att.dataUrl!,\n"
        "                    }))\n"
        "                  setPrompt('')\n"
        "                  clearAttachmentsForThread(attachmentsKey)\n"
        "                  useMessageQueue.getState().clearQueue(currentThreadId)\n"
        "                  stopStreaming(currentThreadId)\n"
        "                  setTimeout(() => {\n"
        "                    onSubmit(steerText, steerFiles.length > 0 ? steerFiles : undefined)\n"
        "                  }, 40)\n"
        "                  return\n"
        "                }\n"
        "                if (e.key === 'Enter' && !e.shiftKey && !isComposing) {\n"
        "                  e.preventDefault()\n"
        "                  // Submit prompt when Enter is pressed without Shift and prompt is not empty.\n"
        "                  // If streaming, handleSendMessage will queue the message automatically.\n"
        "                  if ((prompt.trim() || hasSendableMedia) && !ingestingAny) {\n"
        "                    handleSendMessage(prompt)\n"
        "                  }\n"
        "                  // When Shift+Enter is pressed, a new line is added (default behavior)\n"
        "                }\n",
    )
    replace_once(
        chat,
        "                {!effectiveAgentMode &&\n"
        "                  (selectedProvider === 'llamacpp' ||\n",
        "                </div>\n\n"
        "                {!effectiveAgentMode && isStrixProvider && (\n"
        "                  <Tooltip>\n"
        "                    <TooltipTrigger asChild>\n"
        "                      <Button\n"
        "                        variant=\"ghost\"\n"
        "                        size=\"icon-xs\"\n"
        "                        aria-label={t(verboseThinking ? 'strixllama:thinking.verboseOn' : 'strixllama:thinking.verboseOff')}\n"
        "                        className={cn(verboseThinking && 'text-[var(--rl-green)]')}\n"
        "                        onClick={() => setVerboseThinking(!verboseThinking)}\n"
        "                      >\n"
        "                        <IconMessage\n"
        "                          size={18}\n"
        "                          className={cn(\n"
        "                            'text-muted-foreground',\n"
        "                            verboseThinking && 'text-[var(--rl-green)]'\n"
        "                          )}\n"
        "                        />\n"
        "                      </Button>\n"
        "                    </TooltipTrigger>\n"
        "                    <TooltipContent>\n"
        "                      <p>{t(verboseThinking ? 'strixllama:thinking.verboseOn' : 'strixllama:thinking.verboseOff')}</p>\n"
        "                    </TooltipContent>\n"
        "                  </Tooltip>\n"
        "                )}\n\n"
        "                {!effectiveAgentMode && isStrixProvider && currentThreadId && selectedModel?.capabilities?.includes('tools') && (\n"
        "                  <Tooltip>\n"
        "                    <TooltipTrigger asChild>\n"
        "                      <Button\n"
        "                        variant=\"ghost\"\n"
        "                        size=\"icon-xs\"\n"
        "                        disabled={isStreaming}\n"
        "                        aria-pressed={visualLoopEnabled}\n"
        "                        aria-label={t(visualLoopEnabled ? 'strixllama:preview.loopOn' : 'strixllama:preview.loopOff')}\n"
        "                        className={cn(visualLoopEnabled && 'text-[var(--rl-green)]', isStreaming && 'opacity-50 pointer-events-none')}\n"
        "                        onClick={() => setVisualLoop(currentThreadId, !visualLoopEnabled)}\n"
        "                      >\n"
        "                        <IconRepeat\n"
        "                          size={18}\n"
        "                          className={cn(\n"
        "                            'text-muted-foreground',\n"
        "                            visualLoopEnabled && 'text-[var(--rl-green)]'\n"
        "                          )}\n"
        "                        />\n"
        "                      </Button>\n"
        "                    </TooltipTrigger>\n"
        "                    <TooltipContent>\n"
        "                      <p>{t(visualLoopEnabled ? 'strixllama:preview.loopOn' : 'strixllama:preview.loopOff')}</p>\n"
        "                      <p className=\"text-xs text-muted-foreground\">{t('strixllama:preview.loopHint')}</p>\n"
        "                    </TooltipContent>\n"
        "                  </Tooltip>\n"
        "                )}\n\n"
        "                <div className={cn('flex items-center gap-1 shrink-0', isStreaming && 'opacity-50 pointer-events-none')}>\n"
        "                {!effectiveAgentMode &&\n"
        "                  (selectedProvider === 'llamacpp' ||\n",
    )
    replace_once(
        chat,
        "            <div className=\"flex items-center gap-2\">\n"
        "              {tokenCounterVisible && tokenCounterCompact && (\n"
        "                <div className=\"flex-1 flex justify-center\">\n"
        "                  <TokenCounter messages={threadMessages || []} compact={true} />\n"
        "                </div>\n"
        "              )}\n"
        "\n"
        "              {isStreaming ? (\n",
        "            <div className=\"flex items-end gap-2 shrink-0 min-w-0\">\n"
        "              {isStrixProvider && isStreaming && prompt.trim().length > 0 && (\n"
        "                <span className=\"hidden sm:inline pb-1 text-[10px] text-muted-foreground/70 whitespace-nowrap\">\n"
        "                  {t('strixllama:telemetry.steerHint')}\n"
        "                </span>\n"
        "              )}\n"
        "              {!isStrixProvider && tokenCounterVisible && tokenCounterCompact && (\n"
        "                <div className=\"flex-1 flex justify-center\">\n"
        "                  <TokenCounter messages={threadMessages || []} compact={true} />\n"
        "                </div>\n"
        "              )}\n"
        "\n"
        "              {isStrixProvider ? (\n"
        "                <>\n"
        "                  <ChatTelemetryHud\n"
        "                    threadId={currentThreadId}\n"
        "                    messages={threadMessages || []}\n"
        "                    availableWidth={hudAvailPx}\n"
        "                  />\n"
        "                  <ContextRingActionButton\n"
        "                    threadId={currentThreadId}\n"
        "                    messages={threadMessages || []}\n"
        "                    isStreaming={isStreaming}\n"
        "                    disabled={(!prompt.trim() && !hasSendableMedia) || ingestingAny}\n"
        "                    queueLength={queueLength}\n"
        "                    onSend={() => handleSendMessage(prompt)}\n"
        "                    onStop={() => {\n"
        "                      if (!currentThreadId) return\n"
        "                      const queue = useMessageQueue.getState().getQueue(currentThreadId)\n"
        "                      if (queue.length > 0) {\n"
        "                        useMessageQueue.getState().clearQueue(currentThreadId)\n"
        "                      } else {\n"
        "                        stopStreaming(currentThreadId)\n"
        "                      }\n"
        "                    }}\n"
        "                  />\n"
        "                </>\n"
        "              ) : isStreaming ? (\n",
    )
    replace_once(
        chat,
        "      {tokenCounterVisible && !tokenCounterCompact && (\n"
        "        <div className=\"flex-1 w-full flex justify-start px-2\">\n"
        "          <TokenCounter messages={threadMessages || []} />\n"
        "        </div>\n"
        "      )}\n",
        "      {!isStrixProvider && tokenCounterVisible && !tokenCounterCompact && (\n"
        "        <div className=\"flex-1 w-full flex justify-start px-2\">\n"
        "          <TokenCounter messages={threadMessages || []} />\n"
        "        </div>\n"
        "      )}\n",
    )

    # --- 6. ThreadDetail: lazy resizable Side Preview Pane + agentic preview tools ---
    thread = JAN / 'web-app/src/routes/threads/$threadId.tsx'
    replace_once(
        thread,
        "import { ModelBanner } from '@/components/strixllama/ModelState'\n",
        "import { ModelBanner } from '@/components/strixllama/ModelState'\n"
        "import { Panel, PanelGroup, PanelResizeHandle } from 'react-resizable-panels'\n"
        "import { ArtifactPreviewPane } from '@/components/strixllama/ArtifactPreviewPane'\n"
        "import { extractThreadArtifacts, usePreviewStore, type ThreadArtifact } from '@/components/strixllama/previewStore'\n"
        "import { PREVIEW_TOOL_NAMES, executePreviewTool } from '@/components/strixllama/previewTools'\n",
    )
    replace_once(
        thread,
        "  const toolApprovalPromises = useRef<Map<string, Promise<boolean>>>(new Map())\n",
        "  const toolApprovalPromises = useRef<Map<string, Promise<boolean>>>(new Map())\n"
        "  const threadArtifactsRef = useRef<ThreadArtifact[]>([])\n",
    )
    replace_once(
        thread,
        "            const approved = ragToolNames.has(toolName) ||\n"
        "              WEB_TOOL_NAMES.has(toolName)\n"
        "              ? true\n",
        "            const approved = ragToolNames.has(toolName) ||\n"
        "              WEB_TOOL_NAMES.has(toolName) ||\n"
        "              PREVIEW_TOOL_NAMES.has(toolName)\n"
        "              ? true\n",
    )
    replace_once(
        thread,
        "            if (WEB_TOOL_NAMES.has(toolName)) {\n"
        "              result = await executeWebTool(toolName, toolCall.input)\n"
        "            } else if (ragToolNames.has(toolName)) {\n",
        "            if (PREVIEW_TOOL_NAMES.has(toolName)) {\n"
        "              result = await executePreviewTool(threadId, toolName, toolCall.input as Record<string, unknown>, threadArtifactsRef.current)\n"
        "            } else if (WEB_TOOL_NAMES.has(toolName)) {\n"
        "              result = await executeWebTool(toolName, toolCall.input)\n"
        "            } else if (ragToolNames.has(toolName)) {\n",
    )
    replace_once(
        thread,
        "        !WEB_TOOL_NAMES.has(toolCall.toolName) &&\n",
        "        !WEB_TOOL_NAMES.has(toolCall.toolName) &&\n"
        "        !PREVIEW_TOOL_NAMES.has(toolCall.toolName) &&\n",
    )
    replace_once(
        thread,
        "  const versionInfoById = useMemo(() => {\n",
        "  const previewOpenThreadId = usePreviewStore((s) => s.openThreadId)\n"
        "  const resetPreviewForThread = usePreviewStore((s) => s.resetForThread)\n"
        "  const isPreviewOpen = previewOpenThreadId === threadId\n"
        "  useEffect(() => {\n"
        "    resetPreviewForThread(threadId)\n"
        "  }, [threadId, resetPreviewForThread])\n"
        "  const threadArtifacts = useMemo(\n"
        "    () => extractThreadArtifacts(chatMessages),\n"
        "    [chatMessages]\n"
        "  )\n"
        "  threadArtifactsRef.current = threadArtifacts\n\n"
        "  const versionInfoById = useMemo(() => {\n",
    )
    replace_once(
        thread,
        "                    isAnimating={!pendingContinueMessage}\n"
        "                    hideActions={!!pendingContinueMessage}\n"
        "                  />\n",
        "                    isAnimating={!pendingContinueMessage}\n"
        "                    hideActions={!!pendingContinueMessage}\n"
        "                    threadId={threadId}\n"
        "                  />\n",
    )
    replace_once(
        thread,
        "      <div className=\"flex flex-1 flex-col h-full overflow-hidden\">\n"
        "        {/* Messages Area */}\n",
        "      {(() => {\n"
        "        const chatPane = (\n"
        "      <div className=\"flex flex-1 flex-col h-full min-w-0 overflow-hidden\">\n"
        "        {/* Messages Area */}\n",
    )
    replace_once(
        thread,
        "        {/* Chat Input - Fixed at bottom */}\n"
        "        <div className=\"py-4 mx-auto w-full max-w-[1280px] px-6\">\n"
        "          <ChatInput\n"
        "            model={threadModel}\n"
        "            onSubmit={handleSubmit}\n"
        "            onStop={stop}\n"
        "            chatStatus={effectiveStatus}\n"
        "          />\n"
        "        </div>\n"
        "      </div>\n"
        "    </div>\n",
        "        {/* Chat Input - Fixed at bottom */}\n"
        "        <div className=\"py-4 mx-auto w-full max-w-[1280px] px-6\">\n"
        "          <ChatInput\n"
        "            model={threadModel}\n"
        "            onSubmit={handleSubmit}\n"
        "            onStop={stop}\n"
        "            chatStatus={effectiveStatus}\n"
        "          />\n"
        "        </div>\n"
        "      </div>\n"
        "        )\n"
        "        if (!isPreviewOpen) return chatPane\n"
        "        return (\n"
        "          <PanelGroup direction=\"horizontal\" className=\"flex-1 min-h-0 overflow-hidden\">\n"
        "            <Panel defaultSize={55} minSize={30} className=\"flex flex-col min-w-0\">\n"
        "              {chatPane}\n"
        "            </Panel>\n"
        "            <PanelResizeHandle className=\"w-1 bg-border/60 transition-colors hover:bg-[var(--rl-green)]/50\" />\n"
        "            <Panel defaultSize={45} minSize={25} className=\"flex flex-col min-w-0\">\n"
        "              <ArtifactPreviewPane\n"
        "                threadId={threadId}\n"
        "                artifacts={threadArtifacts}\n"
        "                isStreaming={effectiveStatus === CHAT_STATUS.STREAMING || effectiveStatus === CHAT_STATUS.SUBMITTED}\n"
        "              />\n"
        "            </Panel>\n"
        "          </PanelGroup>\n"
        "        )\n"
        "      })()}\n"
        "    </div>\n",
    )


if __name__ == '__main__':
    main()
