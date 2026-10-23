//! Tests de integración de los flujos del Sprint 1 (AUD-009, AUD-008, AUD-015, AUD-005).
//!
//! Estos tests ejercitan los comandos reales (`run_commit`, `confirm_commit`,
//! `cancel_pending`) y el tick real del timer (`timer_tick`) contra repositorios
//! Git temporales. La configuración se persiste en un directorio temporal
//! (override de `get_config_path`), por lo que **nunca** se toca el
//! `config.json` real del usuario.

use std::fs;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::process::Output;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use tauri::Manager;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::commands::{
    cancel_pending, confirm_commit, export_history_csv, get_config, run_commit, save_settings,
    validate_repo_path,
};
use crate::config::{
    clear_config_path_override, set_config_path_override, set_pending_approval, AppState,
    CommitHistoryEntry, LlmProvider, RepoEntry, SmartMode,
};
use crate::git::{git_command, run_commit_internal};
use crate::timer::{should_process_repo, tick_params_from_config, timer_tick, TickParams};

// ---------- Utilidades ----------

/// Serializa los tests que usan el override global de ruta de configuración.
/// Mutex async: los guards se mantienen a través de awaits sin bloquear el
/// runtime (y sin disparar el lint `await_holding_lock` de clippy).
static TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

async fn test_lock() -> tokio::sync::MutexGuard<'static, ()> {
    TEST_LOCK.lock().await
}

/// Directorio temporal con limpieza automática.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "autocommit-flowtests-{}-{}-{}",
            std::process::id(),
            tag,
            nanos
        ));
        fs::create_dir_all(&path).expect("crear directorio temporal");
        TempDir(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn git(dir: &Path, args: &[&str]) -> Output {
    git_command(&dir.to_string_lossy())
        .args(args)
        .output()
        .expect("ejecutar git")
}

fn git_ok(dir: &Path, args: &[&str]) -> String {
    let out = git(dir, args);
    assert!(
        out.status.success(),
        "git {:?} falló: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).to_string()
}

/// Repositorio git inicializado con un commit inicial en la rama `main`.
fn init_repo(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    git_ok(dir, &["init", "-q"]);
    git_ok(dir, &["config", "user.email", "flow-tests@example.com"]);
    git_ok(dir, &["config", "user.name", "AutoCommit Flow Tests"]);
    git_ok(dir, &["config", "commit.gpgsign", "false"]);
    // Determinismo de finales de línea en Windows (afecta al recuento de líneas)
    git_ok(dir, &["config", "core.autocrlf", "false"]);
    fs::write(dir.join("README.md"), "initial\n").unwrap();
    git_ok(dir, &["add", "-A"]);
    git_ok(dir, &["commit", "-q", "-m", "initial"]);
    git_ok(dir, &["branch", "-M", "main"]);
}

fn commit_count(dir: &Path) -> usize {
    git_ok(dir, &["rev-list", "--count", "HEAD"])
        .trim()
        .parse()
        .expect("contar commits")
}

fn staged_files(dir: &Path) -> Vec<String> {
    git_ok(dir, &["diff", "--cached", "--name-only"])
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect()
}

fn head_subject(dir: &Path) -> String {
    git_ok(dir, &["log", "-1", "--pretty=%s"])
        .trim()
        .to_string()
}

// ---------- Fixture ----------

struct Fixture {
    tmp: TempDir,
    repo: PathBuf,
    app: tauri::App<tauri::test::MockRuntime>,
}

impl Fixture {
    fn repo_path(&self) -> String {
        self.repo.to_string_lossy().to_string()
    }

    fn state(&self) -> tauri::State<'_, AppState> {
        self.app.state::<AppState>()
    }
}

fn repo_entry(path: &str, interval: u64, cooldown: u64) -> RepoEntry {
    RepoEntry {
        id: "repo-1".into(),
        path: path.to_string(),
        trigger_mode: "interval".into(),
        last_checked_diff_hash: 0,
        interval_minutes: interval,
        timer_enabled: true,
        pinned: false,
        enabled: true,
        push_enabled: false,
        push_remote: "origin".into(),
        push_branch: "main".into(),
        commit_prefix: String::new(),
        last_commit_time: 0,
        cooldown_minutes: cooldown,
        pending_approval: false,
    }
}

/// Fixture con una app simulada (sin ventana), un repositorio temporal y la
/// configuración persistida en un directorio temporal.
fn fixture(tag: &str, hitl: bool, cooldown: u64, interval: u64) -> Fixture {
    let tmp = TempDir::new(tag);
    let repo = tmp.path().join("repo");
    init_repo(&repo);

    let config_path = tmp.path().join("config").join("config.json");
    set_config_path_override(config_path).expect("override de ruta de config");

    let app = tauri::test::mock_app();
    app.manage(AppState::default());
    {
        let state = app.state::<AppState>();
        let mut c = state.config.lock().unwrap();
        c.human_in_the_loop = hitl;
        c.smart_mode = SmartMode::Never; // sin LLM: mensaje de fallback determinista
        c.provider = LlmProvider::LmStudio;
        c.push_enabled = false;
        c.cooldown_minutes = cooldown;
        c.git_token = "test-token".to_string();
        c.repos
            .push(repo_entry(&repo.to_string_lossy(), interval, cooldown));
    }

    Fixture { tmp, repo, app }
}

/// Ejecuta un tick del timer con el estado actual de la configuración.
async fn run_tick(fx: &Fixture) -> Vec<crate::config::CommitResult> {
    let state = fx.state();
    let config_arc = state.config.clone();
    let in_flight_arc = state.in_flight.clone();
    let params: TickParams = tick_params_from_config(&config_arc).expect("params del tick");
    timer_tick(
        &fx.app.handle().clone(),
        &config_arc,
        &in_flight_arc,
        params,
    )
    .await
}

// ---------- 1. Ciclo HITL: una sola aprobación, descarte y confirmación ----------

#[tokio::test]
async fn hitl_el_timer_emite_una_unica_aprobacion_y_bloquea_hasta_resolverla() {
    let _lock = test_lock().await;
    let fx = fixture("hitl", true, 0, 30);
    let repo = fx.repo.clone();
    let repo_path = fx.repo_path();

    fs::write(repo.join("archivo.txt"), "linea1\nlinea2\n").unwrap();

    // --- Tick 1: se emite UNA PendingCommit y NO se commitea ---
    let resultados = run_tick(&fx).await;
    assert_eq!(resultados.len(), 1, "el tick debe procesar el repo");
    let pendiente = resultados[0]
        .pending_approval
        .clone()
        .expect("el tick debe emitir PendingCommit (HITL)");
    assert_eq!(pendiente.repo_path, repo_path);
    assert_eq!(
        commit_count(&repo),
        1,
        "no debe crearse commit antes de confirmar"
    );
    assert!(
        !staged_files(&repo).is_empty(),
        "el diff queda staged para poder confirmar"
    );

    // El timer marca la aprobación como pendiente
    {
        let state = fx.state();
        let c = state.config.lock().unwrap();
        assert!(
            c.repos[0].pending_approval,
            "el timer debe marcar el pendiente"
        );
    }

    // --- Tick 2: el gate impide una SEGUNDA aprobación (ni otra llamada al LLM) ---
    let resultados2 = run_tick(&fx).await;
    assert!(
        resultados2.is_empty(),
        "con una aprobación pendiente no debe emitirse otra (ni volver a llamar al LLM)"
    );
    assert_eq!(commit_count(&repo), 1, "tampoco debe haber commits");

    // --- Descarte (modo ai): limpia el flag y deshace el staging de la app ---
    {
        let state = fx.state();
        let mut c = state.config.lock().unwrap();
        c.repos[0].trigger_mode = "ai".into();
    }
    cancel_pending(repo_path.clone(), fx.state())
        .await
        .expect("cancel_pending");

    {
        let state = fx.state();
        let c = state.config.lock().unwrap();
        assert!(
            !c.repos[0].pending_approval,
            "el descarte debe limpiar el flag"
        );
        assert!(
            staged_files(&repo).is_empty(),
            "en modo ai no debe quedar nada staged tras descartar"
        );
        assert!(
            !git_ok(&repo, &["status", "--porcelain"]).trim().is_empty(),
            "los cambios del working tree deben conservarse"
        );
        assert!(
            should_process_repo(&c.repos[0], 999),
            "tras descartar el repo vuelve a estar disponible"
        );
    }

    // --- Tick 3: tras el descarte se puede emitir una nueva aprobación ---
    // (el modo ai requiere LLM para decidir; el timer vuelve a modo intervalo)
    {
        let state = fx.state();
        let mut c = state.config.lock().unwrap();
        c.repos[0].trigger_mode = "interval".into();
    }
    let resultados3 = run_tick(&fx).await;
    assert_eq!(
        resultados3.len(),
        1,
        "tras descartar debe poder emitirse otra"
    );
    assert!(resultados3[0].pending_approval.is_some());

    // --- Confirmación: limpia el flag, crea el commit y registra el historial ---
    let confirmado = confirm_commit(
        repo_path.clone(),
        "chore: test de flujo".into(),
        false,
        true,
        None,
        fx.state(),
    )
    .await
    .expect("confirm_commit");
    assert!(confirmado.used_llm, "debe devolver el used_llm real");
    assert_eq!(commit_count(&repo), 2, "el commit debe existir");
    assert!(
        staged_files(&repo).is_empty(),
        "no deben quedar cambios staged"
    );

    {
        let state = fx.state();
        let c = state.config.lock().unwrap();
        assert_eq!(c.commit_history.len(), 1, "debe registrarse el historial");
        assert!(c.commit_history[0].message.contains("chore: test de flujo"));
        assert!(
            !c.repos[0].pending_approval,
            "confirmar debe limpiar el flag"
        );
        assert!(
            c.repos[0].last_commit_time > 0,
            "debe actualizar last_commit_time"
        );
        assert!(
            !should_process_repo(&c.repos[0], 0),
            "no debe emitirse otra aprobación dentro del intervalo"
        );
    }

    clear_config_path_override();
}

#[tokio::test]
async fn hitl_el_descarte_deja_el_repo_listo_para_la_siguiente_operacion() {
    let _lock = test_lock().await;
    let fx = fixture("hitl-descarte", true, 0, 30);
    let repo = fx.repo.clone();
    let repo_path = fx.repo_path();

    fs::write(repo.join("archivo.txt"), "linea1\n").unwrap();

    // Aprobación manual (equivalente a la del timer)
    let resultado = run_commit(repo_path.clone(), fx.state())
        .await
        .expect("run_commit");
    assert!(resultado.pending_approval.is_some());
    {
        let state = fx.state();
        let mut c = state.config.lock().unwrap();
        assert!(set_pending_approval(&mut c, &repo_path, true));
    }

    // Descartar y comprobar que el repo puede volver a operarse
    cancel_pending(repo_path.clone(), fx.state())
        .await
        .expect("cancel_pending");
    {
        let state = fx.state();
        let c = state.config.lock().unwrap();
        assert!(!c.repos[0].pending_approval);
        assert!(should_process_repo(&c.repos[0], 999));
    }

    // Nueva operación: vuelve a generar la aprobación
    let resultado2 = run_commit(repo_path.clone(), fx.state())
        .await
        .expect("run_commit");
    assert!(
        resultado2.pending_approval.is_some(),
        "tras descartar debe poder emitirse otra aprobación"
    );

    clear_config_path_override();
}

// ---------- 2. Concurrencia timer vs ejecución manual ----------

#[tokio::test]
async fn el_timer_y_la_ejecucion_manual_no_producen_commits_duplicados() {
    let _lock = test_lock().await;
    let fx = fixture("concurrencia", false, 0, 30);
    let repo = fx.repo.clone();
    let repo_path = fx.repo_path();

    fs::write(repo.join("cambio.txt"), "hola\n").unwrap();
    let state = fx.state();

    // Flujo manual (comando) y flujo del timer (slot + run_commit_internal) a la vez
    let manual = run_commit(repo_path.clone(), state.clone());
    let del_timer = async {
        let _slot = crate::config::acquire_repo_slot_from_map(&state.in_flight, &repo_path)
            .await
            .expect("slot del repo");
        run_commit_internal(
            &repo_path,
            &LlmProvider::LmStudio,
            "",
            "",
            "",
            512,
            &SmartMode::Never,
            10,
            false,
            "origin",
            "main",
            "",
            0,
            0,
            false,
            false,
            "",
        )
        .await
    };

    let (r_manual, r_timer) = tokio::join!(manual, del_timer);
    assert!(
        r_manual.is_ok() || r_timer.is_ok(),
        "al menos uno de los dos flujos debe completar"
    );
    assert_eq!(
        commit_count(&repo),
        2,
        "exactamente UN commit nuevo (1 inicial + 1), sin duplicados"
    );

    // Sin bloqueo permanente: la siguiente operación termina con normalidad
    fs::write(repo.join("otro.txt"), "x\n").unwrap();
    let r = tokio::time::timeout(
        Duration::from_secs(30),
        run_commit(repo_path.clone(), state.clone()),
    )
    .await
    .expect("sin bloqueo permanente");
    assert!(r.is_ok());
    assert_eq!(commit_count(&repo), 3);

    clear_config_path_override();
}

#[tokio::test]
async fn el_commit_manual_espera_al_slot_del_repo_y_no_produce_efectos() {
    let _lock = test_lock().await;
    let fx = fixture("slot", false, 0, 30);
    let repo = fx.repo.clone();
    let repo_path = fx.repo_path();

    fs::write(repo.join("cambio.txt"), "hola\n").unwrap();
    let state = fx.state();

    // El timer toma el slot del repo
    let guard = crate::config::acquire_repo_slot_from_map(&state.in_flight, &repo_path)
        .await
        .expect("tomar el slot del repo");

    // El comando manual debe quedar bloqueado: se pollama una vez (waker no-op)
    let mut fut = Box::pin(run_commit(repo_path.clone(), state.clone()));
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    let polled = fut.as_mut().poll(&mut cx);
    assert!(
        polled.is_pending(),
        "run_commit debe esperar al slot del repo (exclusión mutua)"
    );
    assert_eq!(
        commit_count(&repo),
        1,
        "sin efectos mientras está bloqueado"
    );
    assert!(
        staged_files(&repo).is_empty(),
        "ni siquiera debe stagear nada mientras está bloqueado"
    );
    drop(fut);
    drop(guard);

    // Al liberar el slot, la operación se completa (no hay bloqueo permanente)
    let r = tokio::time::timeout(
        Duration::from_secs(30),
        run_commit(repo_path.clone(), state.clone()),
    )
    .await
    .expect("sin bloqueo permanente");
    assert!(r.is_ok());
    assert_eq!(
        commit_count(&repo),
        2,
        "tras liberar el slot, el commit se crea"
    );

    clear_config_path_override();
}

#[tokio::test]
async fn los_slots_de_exclusion_son_independientes_por_repositorio() {
    let _lock = test_lock().await;
    let fx = fixture("independencia", false, 0, 30);
    let repo_a = fx.repo.clone();
    let repo_b = fx.tmp.path().join("repo-b");
    init_repo(&repo_b);

    let path_a = repo_a.to_string_lossy().to_string();
    let path_b = repo_b.to_string_lossy().to_string();
    {
        let state = fx.state();
        let mut c = state.config.lock().unwrap();
        let mut entrada = repo_entry(&path_b, 30, 0);
        entrada.id = "repo-2".into();
        c.repos.push(entrada);
    }
    fs::write(repo_b.join("cambio.txt"), "hola\n").unwrap();

    let state = fx.state();
    // Slot de A tomado
    let _guard_a = crate::config::acquire_repo_slot_from_map(&state.in_flight, &path_a)
        .await
        .expect("slot de A");

    // El commit de B no debe bloquearse por el slot de A
    let r = tokio::time::timeout(
        Duration::from_secs(30),
        run_commit(path_b.clone(), state.clone()),
    )
    .await
    .expect("el repo B no debe bloquearse por el repo A");
    assert!(r.is_ok());
    assert_eq!(commit_count(&repo_b), 2, "B debe haber commiteado");

    clear_config_path_override();
}

#[tokio::test]
async fn el_cooldown_bloquea_dentro_de_la_ventana_y_permite_el_commit_al_vencer() {
    let _lock = test_lock().await;
    let fx = fixture("cooldown", false, 1, 30);
    let repo = fx.repo.clone();
    let repo_path = fx.repo_path();

    fs::write(repo.join("cambio.txt"), "hola\n").unwrap();
    let state = fx.state();

    // Dentro de la ventana de cooldown (último commit hace 30 s, cooldown 1 min):
    // el pipeline devuelve un resultado "Cooldown active" y NO commitea
    {
        let mut c = state.config.lock().unwrap();
        c.repos[0].last_commit_time = crate::config::now_unix() - 30;
    }
    let resultado = run_commit(repo_path.clone(), state.clone()).await;
    let resultado = resultado.expect("el comando debe responder");
    assert!(
        resultado.message.starts_with("Cooldown active"),
        "mensaje de cooldown esperado, obtenido: {}",
        resultado.message
    );
    assert_eq!(
        commit_count(&repo),
        1,
        "no debe commitear dentro del cooldown"
    );

    // Fuera de la ventana (hace 61 s > 60 s): el commit debe realizarse
    {
        let mut c = state.config.lock().unwrap();
        c.repos[0].last_commit_time = crate::config::now_unix() - 61;
    }
    let r = run_commit(repo_path.clone(), state.clone()).await;
    assert!(
        r.is_ok(),
        "fuera del cooldown debe commitear: {:?}",
        r.err()
    );
    assert_eq!(commit_count(&repo), 2);

    clear_config_path_override();
}

#[tokio::test]
async fn un_timestamp_futuro_no_bloquea_los_commits_manuales_con_cooldown() {
    // Regresión AUD-016: un last_commit_time futuro (reloj adelantado o
    // edición manual del config) provocaba saturating_sub()=0 y un
    // "Cooldown active" permanente en el commit manual, sin pista de causa.
    let _lock = test_lock().await;
    let fx = fixture("cooldown-futuro", false, 5, 30);
    let repo = fx.repo.clone();
    let repo_path = fx.repo_path();

    fs::write(repo.join("cambio.txt"), "hola\n").unwrap();
    {
        let state = fx.state();
        let mut c = state.config.lock().unwrap();
        c.repos[0].last_commit_time = crate::config::now_unix() + 3_600; // 1 h en el futuro
    }

    // El comando manual NO puede quedar bloqueado por el timestamp corrupto
    let r = run_commit(repo_path.clone(), fx.state()).await;
    let resultado = r.expect("run_commit no debe fallar");
    assert!(
        !resultado.message.starts_with("Cooldown"),
        "el timestamp futuro no debe bloquear el commit manual: {}",
        resultado.message
    );
    assert_eq!(
        commit_count(&repo),
        2,
        "el commit manual debe haberse creado pese al timestamp futuro"
    );

    clear_config_path_override();
}

#[tokio::test]
async fn el_timer_relee_el_cooldown_fresco_tras_adquirir_el_slot() {
    // Regresión: el snapshot de repos del inicio del tick puede quedar
    // obsoleto si otro flujo (p. ej. un commit manual) actualiza el repo
    // mientras el tick espera al slot. El timer debe releer el repo del config
    // DESPUÉS de adquirir el slot para que el cooldown siga siendo efectivo.
    let _lock = test_lock().await;
    // intervalo 0 (el gate de intervalo siempre pasa) y cooldown 5 min: así el
    // bloqueo observable es el del COOLDOWN, no el del intervalo
    let fx = fixture("cooldown-timer", false, 5, 0);
    let repo = fx.repo.clone();
    let repo_path = fx.repo_path();

    fs::write(repo.join("cambio.txt"), "hola\n").unwrap();

    let state = fx.state();
    let config_arc = state.config.clone();
    let in_flight_arc = state.in_flight.clone();

    // Snapshot del inicio del tick: el repo todavía sin commits
    let mut params = tick_params_from_config(&config_arc).expect("params del tick");
    params.repos[0].last_commit_time = 0;

    // Otra operación (commit manual) ocupa el slot del repo: el tick queda esperando
    let guard = crate::config::acquire_repo_slot_from_map(&in_flight_arc, &repo_path)
        .await
        .expect("slot del repo");

    let (resultados, ()) = tokio::join!(
        async {
            timer_tick(
                &fx.app.handle().clone(),
                &config_arc,
                &in_flight_arc,
                params,
            )
            .await
        },
        async {
            // Simula el commit manual concurrente: actualiza last_commit_time
            {
                let mut c = config_arc.lock().unwrap();
                c.repos[0].last_commit_time = crate::config::now_unix();
            }
            // Libera el slot: el tick continúa (con su snapshot obsoleto)
            drop(guard);
        }
    );

    assert_eq!(resultados.len(), 1, "el tick debe procesar el repo");
    assert!(
        resultados[0].message.starts_with("Cooldown"),
        "el timer debe releer el cooldown fresco y bloquear: {}",
        resultados[0].message
    );
    assert_eq!(
        commit_count(&repo),
        1,
        "no debe commitear dentro de la ventana de cooldown"
    );

    clear_config_path_override();
}

// ---------- 3. Estadísticas reales en el historial ----------

#[tokio::test]
async fn confirm_commit_registra_las_estadisticas_reales_del_diff() {
    let _lock = test_lock().await;
    let fx = fixture("stats", true, 0, 30);
    let repo = fx.repo.clone();
    let repo_path = fx.repo_path();

    // Diff conocido: fichero nuevo (+3), modificado (+1/-1), binario y renombrado
    fs::write(repo.join("nuevo.txt"), "a\nb\nc\n").unwrap();
    fs::write(repo.join("README.md"), "otra linea\n").unwrap();
    fs::write(repo.join("binario.bin"), [0u8, 1, 2, 3, 255]).unwrap();
    fs::write(repo.join("mover.txt"), "contenido\n").unwrap();
    git_ok(&repo, &["add", "-A"]);

    // Estadísticas reales que git reporta para el diff staged
    let numstat = git_ok(&repo, &["diff", "--cached", "--numstat"]);
    let esperado = crate::commands::parse_numstat(&numstat);
    assert!(
        esperado.0 >= 3,
        "el numstat real debe listar varios ficheros: {:?}",
        esperado
    );
    assert!(
        esperado.1 >= 4 && esperado.2 >= 1,
        "el numstat real debe tener inserciones y eliminaciones: {:?}",
        esperado
    );

    // Aprobación + confirmación
    let _ = run_commit(repo_path.clone(), fx.state())
        .await
        .expect("run_commit");
    let confirmado = confirm_commit(
        repo_path.clone(),
        "feat: stats".into(),
        false,
        true,
        None,
        fx.state(),
    )
    .await
    .expect("confirm_commit");
    assert!(confirmado.used_llm, "used_llm real en la respuesta");

    {
        let state = fx.state();
        let c = state.config.lock().unwrap();
        assert_eq!(c.commit_history.len(), 1);
        let entrada = &c.commit_history[0];
        assert_eq!(
            entrada.files_changed, esperado.0,
            "files_changed debe ser el real"
        );
        assert_eq!(
            entrada.insertions, esperado.1,
            "insertions deben ser las reales"
        );
        assert_eq!(
            entrada.deletions, esperado.2,
            "deletions deben ser las reales"
        );
        assert!(
            entrada.estimated_tokens > 0,
            "los tokens estimados no deben ser 0"
        );
        assert!(entrada.used_llm, "used_llm real en el historial");
    }

    // Sin cambios contabilizables: no se commitea ni se registra historial
    let antes = {
        let state = fx.state();
        let n = state.config.lock().unwrap().commit_history.len();
        n
    };
    let error = confirm_commit(
        repo_path.clone(),
        "chore: nada que confirmar".into(),
        false,
        true,
        None,
        fx.state(),
    )
    .await
    .expect_err("sin cambios staged debe fallar");
    assert!(
        error.contains("No staged changes"),
        "mensaje esperado, obtenido: {}",
        error
    );
    let despues = {
        let state = fx.state();
        let n = state.config.lock().unwrap().commit_history.len();
        n
    };
    assert_eq!(despues, antes, "sin commit no debe registrarse historial");

    clear_config_path_override();
}

// ---------- 4. Tag duplicado: best-effort sin abortar el flujo ----------

#[tokio::test]
async fn un_tag_duplicado_no_aborta_el_commit_el_push_ni_el_historial() {
    let _lock = test_lock().await;
    let tmp = TempDir::new("tag");
    let remoto = tmp.path().join("remoto.git");
    fs::create_dir_all(&remoto).unwrap();
    git_ok(&remoto, &["init", "--bare", "-q"]);

    let repo = tmp.path().join("repo");
    init_repo(&repo);
    git_ok(
        &repo,
        &["remote", "add", "origin", &remoto.to_string_lossy()],
    );

    let config_path = tmp.path().join("config").join("config.json");
    set_config_path_override(config_path).expect("override de config");

    let app = tauri::test::mock_app();
    app.manage(AppState::default());
    {
        let state = app.state::<AppState>();
        let mut c = state.config.lock().unwrap();
        c.human_in_the_loop = true;
        c.smart_mode = SmartMode::Never;
        c.push_enabled = true;
        // Token no vacío (lo exige el comando) pero el remoto es local: no se usa
        c.git_token = "test-token".to_string();
        let mut entrada = repo_entry(&repo.to_string_lossy(), 30, 0);
        entrada.push_enabled = true;
        entrada.push_remote = "origin".into();
        entrada.push_branch = "main".into();
        c.repos.push(entrada);
    }
    let repo_path = repo.to_string_lossy().to_string();

    // --- Primer commit con tag: el tag se crea y se empuja ---
    fs::write(repo.join("a.txt"), "uno\n").unwrap();
    let _ = run_commit(repo_path.clone(), app.state::<AppState>())
        .await
        .expect("run_commit");
    let r1 = confirm_commit(
        repo_path.clone(),
        "chore: primero".into(),
        true,
        false,
        Some("v1.0.0".into()),
        app.state::<AppState>(),
    )
    .await
    .expect("confirm_commit");
    assert!(
        !r1.message.contains("Tag not created"),
        "el primer tag debe crearse: {}",
        r1.message
    );
    assert_eq!(head_subject(&repo), "chore: primero");
    assert!(
        git_ok(&repo, &["tag"]).contains("v1.0.0"),
        "el tag debe existir en local"
    );
    assert!(
        git_ok(&remoto, &["tag"]).contains("v1.0.0"),
        "el tag debe haber llegado al remoto local"
    );

    // --- Segundo commit con el MISMO tag: falla el tag, el flujo continúa ---
    fs::write(repo.join("b.txt"), "dos\n").unwrap();
    let _ = run_commit(repo_path.clone(), app.state::<AppState>())
        .await
        .expect("run_commit");
    let r2 = confirm_commit(
        repo_path.clone(),
        "chore: segundo".into(),
        true,
        false,
        Some("v1.0.0".into()),
        app.state::<AppState>(),
    )
    .await
    .expect("el tag duplicado no debe abortar el commit");
    assert!(
        r2.message.contains("Tag not created"),
        "debe avisar del tag duplicado: {}",
        r2.message
    );
    assert_eq!(
        head_subject(&repo),
        "chore: segundo",
        "el commit debe existir"
    );
    assert_eq!(commit_count(&repo), 3, "1 inicial + 2 commits");

    // El push de la rama se verificó contra el remoto local real
    let remoto_subject = git_ok(&remoto, &["log", "-1", "--pretty=%s", "main"])
        .trim()
        .to_string();
    assert_eq!(
        remoto_subject, "chore: segundo",
        "la rama debe haberse empujado al remoto local pese al fallo del tag"
    );

    // El historial conserva el commit aunque el etiquetado haya fallado
    {
        let state = app.state::<AppState>();
        let c = state.config.lock().unwrap();
        assert_eq!(c.commit_history.len(), 2, "ambos commits en el historial");
        assert!(
            c.commit_history[1].message.contains("Tag not created"),
            "el historial debe conservar el aviso: {}",
            c.commit_history[1].message
        );
    }

    clear_config_path_override();
}

// ---------- 5. AUD-010: guardar ajustes no pisa el estado del timer ----------

#[tokio::test]
async fn save_settings_no_sobrescribe_el_estado_del_timer() {
    let _lock = test_lock().await;
    let fx = fixture("aud010", false, 0, 30);
    let repo_path = fx.repo_path();
    let config_path = fx.tmp.path().join("config").join("config.json");

    let state = fx.state();

    // Estado que deja el timer gestionando este repo (y un historial previo)
    {
        let mut c = state.config.lock().unwrap();
        c.repos[0].last_commit_time = crate::config::now_unix() - 120;
        c.repos[0].pending_approval = true;
        c.repos[0].last_checked_diff_hash = 0x00A5_A5A5_A5A5_A5A5;
        c.llm_api_key = "clave-existente".to_string();
        c.commit_history.push(CommitHistoryEntry {
            timestamp: crate::config::now_unix() - 60,
            repo_path: repo_path.clone(),
            message: "commit previo".into(),
            used_llm: false,
            files_changed: 2,
            insertions: 10,
            deletions: 3,
            estimated_tokens: 104,
        });
    }
    let (last_commit_time, hash) = {
        let c = state.config.lock().unwrap();
        (
            c.repos[0].last_commit_time,
            c.repos[0].last_checked_diff_hash,
        )
    };

    // Guardar ajustes desde la ventana de Settings (parche, no snapshot)
    save_settings(
        Some(LlmProvider::Ollama),
        Some("http://localhost:11434/v1".into()),
        Some("llama3.2".into()),
        None, // llm_api_key: None = conservar la clave guardada
        Some(1024),
        Some(SmartMode::Always),
        Some(15),
        Some(true),
        Some("token-nuevo".into()),
        Some("light".into()),
        state.clone(),
    )
    .await
    .expect("save_settings");

    {
        let c = state.config.lock().unwrap();
        // Los ajustes sí se aplican
        assert_eq!(c.provider, LlmProvider::Ollama);
        assert_eq!(c.llm_base_url, "http://localhost:11434/v1");
        assert_eq!(c.llm_model_name, "llama3.2");
        assert_eq!(c.max_tokens, 1024, "max_tokens se guarda");
        assert_eq!(c.smart_mode, SmartMode::Always);
        assert_eq!(c.smart_threshold_lines, 15);
        assert!(c.human_in_the_loop);
        // AUD-024: git_token se guarda en llavero; en memoria se limpia al recibir Some
        assert_eq!(c.git_token, "", "git_token se guarda en llavero, no en JSON");
        // AUD-024: api_key con None se conserva EN MEMORIA para uso inmediato,
        // pero NO se persiste en JSON (va al llavero si se pasó Some)
        assert_eq!(c.llm_api_key, "clave-existente", "api_key con None se conserva en memoria");
        assert_eq!(c.theme, "light");

        // El estado del timer NO se toca (regresión de AUD-010)
        assert_eq!(c.repos.len(), 1, "repos no debe desaparecer");
        assert_eq!(
            c.repos[0].last_commit_time, last_commit_time,
            "last_commit_time inmediatamente tras salvar; el anterior se reseteaba"
        );
        assert!(c.repos[0].pending_approval, "pending_approval se conserva");
        assert_eq!(
            c.repos[0].last_checked_diff_hash, hash,
            "last_checked_diff_hash se conserva"
        );

        // El historial tampoco
        assert_eq!(c.commit_history.len(), 1, "historial intacto");
        assert_eq!(c.commit_history[0].message, "commit previo");
    }

    // En el config persistido también queda el estado del timer (no el viejo)
    let json = fs::read_to_string(&config_path).expect("config persistido");
    assert!(
        json.contains(&format!("\"last_commit_time\": {}", last_commit_time)),
        "el config persistido debe conservar el last_commit_time del timer"
    );
    assert!(
        json.contains("\"pending_approval\": true"),
        "el config persistido debe conservar pending_approval"
    );
    assert!(
        json.contains("\"message\": \"commit previo\""),
        "el config persistido debe conservar el historial"
    );
    assert!(
        !json.contains("\"provider\": \"lm_studio\""),
        "el provider debe haberse actualizado en el persistido"
    );

    // AUD-021: el backend rechaza max_tokens fuera de 64..=4096.
    let invalido = save_settings(
        None,
        None,
        None,
        None,
        Some(10),
        None,
        None,
        None,
        None,
        None,
        state.clone(),
    )
    .await;
    assert!(invalido.is_err(), "max_tokens=10 debe rechazarse");

    clear_config_path_override();
}

// ---------- 6. Modo `ai` (AUD-004 / AUD-034): LLM falso sobre HTTP ----------

// Elección de herramienta: en lugar de `httpmock`/`wiremock` el stub es un
// `TcpListener` de Tokio. Motivos: (a) cero dependencias nuevas — Tokio ya
// es dependencia ordinaria del binario, así que nada de esto puede filtrarse
// al build de release; (b) es lo bastante real para `reqwest`
// (Content-Length, Connection: close, códigos 200/500) y a la vez permite
// responder basura cruda o cortar la conexión sin responder, justo lo que
// exigen los casos de AUD-034 (respuestas malformadas) y de fallo de red;
// (c) sin fricción con la toolchain `x86_64-pc-windows-gnu` del proyecto.

/// Respuesta programada del stub para una petición entrante.
#[derive(Clone)]
enum Reply {
    /// HTTP `status` con el cuerpo indicado.
    Http(u16, String),
    /// Acepta la conexión y la cierra sin responder: reqwest ve una
    /// conexión rota (mismo camino de error que un timeout del cliente HTTP).
    Reset,
}

struct Replies {
    list: Vec<Reply>,
    next: usize,
}

impl Replies {
    /// Devuelve la siguiente respuesta programada; agotada la lista, repite
    /// la última (útil para verificar reintentos con el mismo fallo).
    fn take_next(&mut self) -> Reply {
        let reply = self
            .list
            .get(self.next)
            .cloned()
            .or_else(|| self.list.last().cloned())
            .expect("el stub necesita al menos una respuesta programada");
        if self.next + 1 < self.list.len() {
            self.next += 1;
        }
        reply
    }
}

/// Servidor HTTP/1.1 mínimo que sustituye al LLM en los tests de modo `ai`.
/// Cada test arranca el suyo en un puerto efímero (127.0.0.1:0).
struct StubLlm {
    base_url: String,
    hits: Arc<AtomicUsize>,
    bodies: Arc<tokio::sync::Mutex<Vec<String>>>,
    task: tokio::task::JoinHandle<()>,
}

impl StubLlm {
    async fn start(replies: Vec<Reply>) -> StubLlm {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind del stub LLM");
        let addr = listener.local_addr().expect("addr del stub");
        let hits = Arc::new(AtomicUsize::new(0));
        let bodies = Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let replies = Arc::new(tokio::sync::Mutex::new(Replies {
            list: replies,
            next: 0,
        }));
        let task = tokio::spawn(serve_stub(listener, replies, hits.clone(), bodies.clone()));
        StubLlm {
            base_url: format!("http://{}", addr),
            hits,
            bodies,
            task,
        }
    }

    fn hits(&self) -> usize {
        self.hits.load(Ordering::SeqCst)
    }

    /// Cuerpo de la petición recibida número `i` (0-indexado).
    async fn body(&self, i: usize) -> String {
        self.bodies.lock().await[i].clone()
    }
}

impl Drop for StubLlm {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn serve_stub(
    listener: tokio::net::TcpListener,
    replies: Arc<tokio::sync::Mutex<Replies>>,
    hits: Arc<AtomicUsize>,
    bodies: Arc<tokio::sync::Mutex<Vec<String>>>,
) {
    loop {
        let Ok((socket, _)) = listener.accept().await else {
            break;
        };
        let replies = replies.clone();
        let hits = hits.clone();
        let bodies = bodies.clone();
        tokio::spawn(handle_stub_conn(socket, replies, hits, bodies));
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

async fn handle_stub_conn(
    mut socket: tokio::net::TcpStream,
    replies: Arc<tokio::sync::Mutex<Replies>>,
    hits: Arc<AtomicUsize>,
    bodies: Arc<tokio::sync::Mutex<Vec<String>>>,
) {
    hits.fetch_add(1, Ordering::SeqCst);

    // Cabeceras hasta \r\n\r\n
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 4096];
    let head_end = loop {
        if let Some(i) = find_subslice(&buf, b"\r\n\r\n") {
            break i;
        }
        let n = socket.read(&mut chunk).await.unwrap_or(0);
        if n == 0 {
            return; // el cliente se fue antes de completar la petición
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.len() > 1 << 20 {
            return; // petición absurda: no servir
        }
    };

    // Consumir el cuerpo según Content-Length (reqwest envía JSON con length)
    let headers = String::from_utf8_lossy(&buf[..head_end]).to_ascii_lowercase();
    let content_length: usize = headers
        .lines()
        .find_map(|l| l.strip_prefix("content-length:"))
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0);
    let mut body = buf[(head_end + 4).min(buf.len())..].to_vec();
    while body.len() < content_length {
        let n = socket.read(&mut chunk).await.unwrap_or(0);
        if n == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..n]);
    }
    bodies
        .lock()
        .await
        .push(String::from_utf8_lossy(&body).into_owned());

    match replies.lock().await.take_next() {
        Reply::Reset => {
            // Sin respuesta: al soltar el socket reqwest ve la conexión rota
        }
        Reply::Http(status, payload) => {
            let reason = match status {
                200 => "OK",
                500 => "Internal Server Error",
                _ => "OK",
            };
            let response = format!(
                "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                status,
                reason,
                payload.len(),
                payload
            );
            let _ = socket.write_all(response.as_bytes()).await;
            let _ = socket.flush().await;
        }
    }
    // Al soltar el socket la conexión se cierra (Connection: close)
}

/// Cuerpo JSON de `chat/completions` con el contenido indicado en la primera
/// elección (formato mínimo suficiente para `ChatCompletionResponse`).
fn stub_choice_json(content: &str) -> String {
    serde_json::json!({
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": content
                }
            }
        ]
    })
    .to_string()
}

/// Número de índices temporales del timer (`auto-commit-index-*.tmp`) que
/// quedan en el directorio temporal del sistema.
fn auto_commit_index_files_left() -> usize {
    let mut n = 0;
    if let Ok(entradas) = fs::read_dir(std::env::temp_dir()) {
        for entrada in entradas.flatten() {
            let nombre = entrada.file_name().to_string_lossy().into_owned();
            if nombre.starts_with("auto-commit-index-") && nombre.ends_with(".tmp") {
                n += 1;
            }
        }
    }
    n
}

/// Reproduce (con un índice temporal privado, no en el temp root) el diff
/// `add .` + `diff --cached` que el timer envía al LLM en modo `ai`.
fn diff_con_indice_temporal(repo: &Path, index: &Path) -> String {
    let staged = crate::git::git_command(&repo.to_string_lossy())
        .env("GIT_INDEX_FILE", index)
        .args(["add", "."])
        .status()
        .expect("add al índice temporal de prueba");
    assert!(staged.success(), "add al índice temporal de prueba");
    let out = crate::git::git_command(&repo.to_string_lossy())
        .env("GIT_INDEX_FILE", index)
        .args(["diff", "--cached"])
        .output()
        .expect("diff del índice temporal de prueba");
    assert!(out.status.success(), "diff del índice temporal de prueba");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// Como `fixture`, pero con el provider apuntando al stub HTTP (vía la config
/// existente de base_url del proveedor Custom, sin variables de entorno ni
/// features) y el repo en trigger_mode "ai".
fn fixture_ai(tag: &str, stub: &StubLlm, hitl: bool, cooldown: u64, interval: u64) -> Fixture {
    let fx = fixture(tag, hitl, cooldown, interval);
    {
        let state = fx.state();
        let mut c = state.config.lock().unwrap();
        c.provider = LlmProvider::Custom;
        c.llm_base_url = stub.base_url.clone();
        c.llm_model_name = "stub-model".to_string();
        c.llm_api_key = "stub-key".to_string();
        // Sin smart mode: el mensaje del commit es el fallback determinista y
        // la ÚNICA llamada al LLM del tick es la evaluación YES/NO.
        c.smart_mode = SmartMode::Never;
        c.repos[0].trigger_mode = "ai".to_string();
    }
    fx
}

fn hash_de_repo(fx: &Fixture) -> u64 {
    fx.state().config.lock().unwrap().repos[0].last_checked_diff_hash
}

/// --- Caso 1 (consigna): NO explícito ---
#[tokio::test]
async fn ai_no_explicito_no_commitea_anota_el_hash_y_no_rellama_al_llm() {
    let _lock = test_lock().await;
    let stub = StubLlm::start(vec![Reply::Http(200, stub_choice_json("NO"))]).await;
    let fx = fixture_ai("ai-no", &stub, false, 0, 0);
    let repo = fx.repo.clone();

    fs::write(repo.join("archivo.txt"), "linea nueva\n").unwrap();
    let porcelain_antes = git_ok(&repo, &["status", "--porcelain"]);

    // --- Tick 1: el LLM responde NO ---
    let resultados = run_tick(&fx).await;
    assert!(
        resultados.is_empty(),
        "un NO explícito no produce resultados de commit: {:?}",
        resultados
    );
    assert_eq!(commit_count(&repo), 1, "no debe crearse commit");
    assert_eq!(
        git_ok(&repo, &["status", "--porcelain"]),
        porcelain_antes,
        "el estado del repo debe quedar idéntico al de antes del tick"
    );
    assert!(
        staged_files(&repo).is_empty(),
        "el índice real no debe quedar contaminado (evaluación sobre índice temporal, AUD-004)"
    );
    assert_ne!(
        hash_de_repo(&fx),
        0,
        "un NO explícito debe anotar el hash del diff evaluado"
    );
    assert_eq!(stub.hits(), 1);

    // --- Tick 2 con el MISMO diff: no se vuelve a llamar al LLM ---
    run_tick(&fx).await;
    assert_eq!(
        stub.hits(),
        1,
        "con el hash del NO anotado, el mismo diff no debe re-evaluarse por el LLM"
    );
    assert_eq!(commit_count(&repo), 1);

    // El índice temporal se limpia en todos los veredictos
    assert_eq!(
        auto_commit_index_files_left(),
        0,
        "ningún índice temporal del timer debe quedar"
    );

    clear_config_path_override();
}

/// --- Caso 2 (consigna): YES explícito, sin HITL ---
#[tokio::test]
async fn ai_yes_commit_directo_y_el_hash_no_queda_descartado() {
    let _lock = test_lock().await;
    let stub = StubLlm::start(vec![Reply::Http(200, stub_choice_json("YES"))]).await;
    let fx = fixture_ai("ai-yes", &stub, false, 0, 0);
    let repo = fx.repo.clone();

    fs::write(repo.join("archivo.txt"), "linea nueva\n").unwrap();

    let resultados = run_tick(&fx).await;
    assert_eq!(resultados.len(), 1, "un YES continúa el pipeline");
    assert!(
        resultados[0].pending_approval.is_none(),
        "sin HITL debe ser commit directo, no PendingCommit"
    );
    assert_eq!(commit_count(&repo), 2, "1 inicial + 1 commit del pipeline");
    assert_eq!(stub.hits(), 1, "solo la evaluación YES/NO (smart Never)");
    assert_eq!(
        hash_de_repo(&fx),
        0,
        "un YES no debe marcar el diff como descartado"
    );

    // El diff evaluado llegó de verdad al stub
    let cuerpo = stub.body(0).await;
    assert!(
        cuerpo.contains("linea nueva"),
        "el prompt del stub debe contener el diff evaluado"
    );

    // Con el repo limpio, un segundo tick evalúa diff vacío sin llamar al LLM
    run_tick(&fx).await;
    assert_eq!(stub.hits(), 1, "diff vacío no debe llamar al LLM");

    clear_config_path_override();
}

/// --- Caso 2b (consigna): YES explícito con HITL ---
#[tokio::test]
async fn ai_yes_con_hitl_emite_una_aprobacion_y_no_marca_el_hash() {
    let _lock = test_lock().await;
    let stub = StubLlm::start(vec![Reply::Http(200, stub_choice_json("YES"))]).await;
    let fx = fixture_ai("ai-yes-hitl", &stub, true, 0, 0);
    let repo = fx.repo.clone();

    fs::write(repo.join("archivo.txt"), "linea nueva\n").unwrap();

    let resultados = run_tick(&fx).await;
    assert_eq!(resultados.len(), 1);
    assert!(
        resultados[0].pending_approval.is_some(),
        "con HITL un YES debe emitir PendingCommit"
    );
    assert_eq!(commit_count(&repo), 1, "sin commit hasta confirmar");
    assert!(
        !staged_files(&repo).is_empty(),
        "el diff queda staged para poder confirmar"
    );
    assert_eq!(
        hash_de_repo(&fx),
        0,
        "un YES con HITL tampoco debe marcar el hash como descartado"
    );
    assert_eq!(stub.hits(), 1);

    // Tick 2: el gate de aprobación pendiente evita otra llamada al LLM
    let resultados2 = run_tick(&fx).await;
    assert!(resultados2.is_empty());
    assert_eq!(
        stub.hits(),
        1,
        "con una aprobación pendiente no debe re-evaluarse el diff"
    );

    clear_config_path_override();
}

/// --- Caso 3a (consigna): el LLM contesta HTTP 500 ---
#[tokio::test]
async fn ai_http_500_no_anota_hash_y_el_siguiente_tick_reintenta() {
    let _lock = test_lock().await;
    // Todas las llamadas responden 500 (se repite la última programada)
    let stub = StubLlm::start(vec![Reply::Http(500, "{\"error\": \"boom\"}".into())]).await;
    let fx = fixture_ai("ai-500", &stub, false, 0, 0);
    let repo = fx.repo.clone();

    fs::write(repo.join("archivo.txt"), "linea nueva\n").unwrap();
    let porcelain_antes = git_ok(&repo, &["status", "--porcelain"]);

    let resultados = run_tick(&fx).await;
    assert!(resultados.is_empty(), "fallo del LLM: sin commits");
    assert_eq!(commit_count(&repo), 1);
    assert_eq!(
        git_ok(&repo, &["status", "--porcelain"]),
        porcelain_antes,
        "el índice real no debe tocarse al fallar el LLM"
    );
    assert_eq!(
        hash_de_repo(&fx),
        0,
        "al fallar el LLM NO debe anotarse el hash"
    );

    // El siguiente tick con el mismo diff reintenta la llamada
    run_tick(&fx).await;
    assert_eq!(
        stub.hits(),
        2,
        "sin hash anotado, el siguiente tick debe reintentar la evaluación"
    );
    assert_eq!(commit_count(&repo), 1, "sigue sin commits");
    assert_eq!(hash_de_repo(&fx), 0);
    assert_eq!(
        auto_commit_index_files_left(),
        0,
        "el índice temporal se limpia incluso al fallar"
    );

    clear_config_path_override();
}

/// --- Caso 3b (consigna): fallo de red — la conexión se corta sin responder.
/// Es el mismo camino de error de reqwest que un timeout real: el
/// `HTTP_CLIENT` global tiene un timeout fijo de 45 s y no es viable esperar
/// esos 45 s por test; ante tanto un timeout como una conexión rota, reqwest
/// produce un `Err` que la evaluación `ai` trata igual (sin hash, reintento).
/// No se cambia el timeout de producción para hacer esto testeable.
#[tokio::test]
async fn ai_conexion_cortada_no_anota_hash_y_el_siguiente_tick_reintenta() {
    let _lock = test_lock().await;
    let stub = StubLlm::start(vec![Reply::Reset]).await;
    let fx = fixture_ai("ai-reset", &stub, false, 0, 0);
    let repo = fx.repo.clone();

    fs::write(repo.join("archivo.txt"), "linea nueva\n").unwrap();

    let resultados = run_tick(&fx).await;
    assert!(resultados.is_empty());
    assert_eq!(commit_count(&repo), 1);
    assert_eq!(hash_de_repo(&fx), 0, "fallo de conexión: sin hash anotado");

    run_tick(&fx).await;
    assert_eq!(stub.hits(), 2, "el siguiente tick debe reintentar");
    assert_eq!(commit_count(&repo), 1);

    clear_config_path_override();
}

/// --- Caso 5 (consigna): multibyte en el límite del truncado ---
#[tokio::test]
async fn ai_diff_con_multibyte_en_el_limite_del_truncado_no_paniquea() {
    let _lock = test_lock().await;
    let stub = StubLlm::start(vec![Reply::Http(200, stub_choice_json("YES"))]).await;
    let fx = fixture_ai("ai-truncado", &stub, false, 0, 0);
    let repo = fx.repo.clone();

    // El timer trunca a 4000 bytes. Preparamos el contenido para que el corte
    // caiga EN MEDIO de un carácter multibyte ('→' son 3 bytes, 'x' 1 byte):
    // desplazando 0..3 posiciones siempre existe alguna que cruza un carácter.
    let probe_index = fx.tmp.path().join("probe-index");
    let mut contenido = "→".repeat(1400); // 4200 bytes
    let mut encontrado = false;
    for extra in 0..3 {
        let iteracion = format!("{}{}", "x".repeat(extra), contenido);
        let ruta = repo.join("grande.txt");
        fs::write(&ruta, &iteracion).unwrap();
        let diff = diff_con_indice_temporal(&repo, &probe_index);
        contenido = iteracion;
        assert!(
            diff.len() > 4000,
            "el diff de la prueba debe superar el truncado: {} bytes",
            diff.len()
        );
        if !diff.is_char_boundary(4000) {
            encontrado = true;
            break;
        }
    }
    assert!(
        encontrado,
        "debe existir un ajuste que ponga el corte dentro de un carácter multibyte"
    );

    // YES → el pipeline continúa; si hubiese un panic el test fallaría
    let resultados = run_tick(&fx).await;
    assert_eq!(resultados.len(), 1);
    assert_eq!(commit_count(&repo), 2, "con YES se crea el commit");

    // El diff llegó truncado de forma segura al stub
    let cuerpo = stub.body(0).await;
    assert!(
        cuerpo.contains("(Diff truncated)..."),
        "el stub debe recibir el diff con el aviso de truncado"
    );

    clear_config_path_override();
}

// ---------- 7. AUD-034 integrado: respuestas malformadas nunca son YES ----------

/// --- Caso 4a (consigna): basura cruda en el cuerpo HTTP ---
/// REGISTRO DE VALIDACIÓN: este conjunto de tests FALLA contra el parseo
/// antiguo `starts_with("YES")` (respuestas vacías/markdown caían en NO
/// fingido y "Yes, but…" contaba como YES). La validación se hizo simulando
/// el parseo antiguo: revert temporal de `parse_yes_no` en `ask_llm_if_ready`
/// -> 4 fallos -> restaurado -> 4 verdes.
#[tokio::test]
async fn ai_respuesta_basura_se_trata_como_fallo_nunca_como_yes() {
    let _lock = test_lock().await;
    let stub = StubLlm::start(vec![Reply::Http(200, "this is not json".into())]).await;
    let fx = fixture_ai("ai-basura", &stub, false, 0, 0);
    let repo = fx.repo.clone();

    fs::write(repo.join("archivo.txt"), "linea nueva\n").unwrap();

    let resultados = run_tick(&fx).await;
    assert!(resultados.is_empty(), "respuesta inválida: sin commits");
    assert_eq!(commit_count(&repo), 1);
    assert_eq!(hash_de_repo(&fx), 0, "basura: hash sin anotar");

    // El siguiente tick con el mismo diff reintenta (no se memorizó el NO)
    run_tick(&fx).await;
    assert_eq!(stub.hits(), 2, "la respuesta inválida debe reintentarse");

    clear_config_path_override();
}

/// --- Caso 4b (consigna): respuesta vacía ---
#[tokio::test]
async fn ai_respuesta_vacia_se_trata_como_fallo_nunca_como_no() {
    let _lock = test_lock().await;
    let stub = StubLlm::start(vec![Reply::Http(200, stub_choice_json(""))]).await;
    let fx = fixture_ai("ai-vacia", &stub, false, 0, 0);
    let repo = fx.repo.clone();

    fs::write(repo.join("archivo.txt"), "linea nueva\n").unwrap();

    let resultados = run_tick(&fx).await;
    assert!(resultados.is_empty(), "respuesta vacía: sin commits");
    assert_eq!(commit_count(&repo), 1);
    assert_eq!(
        hash_de_repo(&fx),
        0,
        "respuesta vacía NO debe anotar el hash (no era un NO explícito)"
    );

    run_tick(&fx).await;
    assert_eq!(stub.hits(), 2, "la respuesta vacía debe reintentarse");
    assert_eq!(commit_count(&repo), 1);

    clear_config_path_override();
}

/// --- Caso 4c (consigna): markdown con texto largo ---
#[tokio::test]
async fn ai_respuesta_markdown_con_texto_largo_se_trata_como_fallo_nunca_como_yes() {
    let _lock = test_lock().await;
    let basura_markdown = "```python\nthis diff looks ready to commit, let me explain \
                           at great length why this feature is such a good idea ...```";
    let stub = StubLlm::start(vec![Reply::Http(200, stub_choice_json(basura_markdown))]).await;
    let fx = fixture_ai("ai-markdown", &stub, false, 0, 0);
    let repo = fx.repo.clone();

    fs::write(repo.join("archivo.txt"), "linea nueva\n").unwrap();

    let resultados = run_tick(&fx).await;
    assert!(resultados.is_empty(), "markdown dilatado: sin commits");
    assert_eq!(commit_count(&repo), 1);
    assert_eq!(hash_de_repo(&fx), 0);

    run_tick(&fx).await;
    assert_eq!(stub.hits(), 2);

    clear_config_path_override();
}

/// --- Caso 4d: el falso positivo histórico de AUD-034: "YES, but ...".
/// Contra el parseo antiguo este test FALLABA (contaba como YES y commiteaba).
#[tokio::test]
async fn ai_yes_con_matices_no_commit_y_reintenta() {
    let _lock = test_lock().await;
    let stub = StubLlm::start(vec![Reply::Http(
        200,
        stub_choice_json("Yes, but the tests fail"),
    )])
    .await;
    let fx = fixture_ai("ai-matices", &stub, false, 0, 0);
    let repo = fx.repo.clone();

    fs::write(repo.join("archivo.txt"), "linea nueva\n").unwrap();

    let resultados = run_tick(&fx).await;
    assert!(resultados.is_empty(), "un YES con matices no es un YES");
    assert_eq!(commit_count(&repo), 1, "no debe commitearse");
    assert_eq!(hash_de_repo(&fx), 0);

    run_tick(&fx).await;
    assert_eq!(stub.hits(), 2, "debe reintentarse en el siguiente tick");
    assert_eq!(commit_count(&repo), 1);

    clear_config_path_override();
}

// ---------- 8. AUD-006: push con token consistente y sin filtrarse ----------

#[tokio::test]
async fn push_con_credenciales_previas_no_filtran_el_token_en_los_mensajes() {
    let _lock = test_lock().await;
    let fx = fixture("aud006", false, 0, 30);
    let repo = fx.repo.clone();
    let repo_path = fx.repo_path();

    tok_fake_token(&fx, "st-test-token-31337");

    // (a) Remoto https con credenciales PREVIAS (usuario@) apuntando a un
    // puerto cerrado: el push falla, pero ninguna parte del resultado ni del
    // historial debe contener el token ni una URL CON credenciales (el token
    // viaja por GIT_CONFIG_* y el push usa el nombre del remoto, nunca la URL
    // en argv). La causa de git puede citar la URL ya saneada.
    // BUG AUD-006: con credenciales previas, confirm_commit producía
    // "https://token@usuario@host/..." malformada.
    let remoto_mal = "https://usuario@127.0.0.1:9/no/acceso.git";
    let _ = git_ok(&repo, &["remote", "add", "origin", remoto_mal]);

    fs::write(repo.join("archivo.txt"), "cambio uno\n").unwrap();
    let resultado = confirm_commit(
        repo_path.clone(),
        "feat: cambio uno".into(),
        true, // push_enabled
        false,
        None,
        fx.state(),
    )
    .await
    .expect("confirm_commit aunque el push falle");
    assert_eq!(
        commit_count(&repo),
        2,
        "el commit existe pese al push fallido"
    );
    assert!(
        resultado.message.contains("Push failed"),
        "el push al puerto cerrado debe reportar fallo: {}",
        resultado.message
    );
    for texto in [
        resultado.message.as_str(),
        mensaje_de_historial(&fx, &repo_path).as_str(),
    ] {
        assert!(
            !texto.contains("st-test-token-31337"),
            "ningún mensaje debe contener el token: {}",
            texto
        );
        assert!(
            !texto.contains("usuario@") && !texto.contains("usuario:"),
            "ningún mensaje debe contener la URL con credenciales: {}",
            texto
        );
    }

    // (b) Con un remoto local (no https) el helper devuelve las previas sin
    // cambios; el push va por NOMBRE del remoto y sale bien.
    let remoto_bare = fx.tmp.path().join("remoto.git");
    fs::create_dir_all(&remoto_bare).unwrap();
    git_ok(&remoto_bare, &["init", "--bare", "-q"]);
    git_ok(
        &repo,
        &[
            "remote",
            "set-url",
            "origin",
            &remoto_bare.to_string_lossy(),
        ],
    );

    fs::write(repo.join("archivo.txt"), "cambio dos\n").unwrap();
    let r2 = confirm_commit(
        repo_path.clone(),
        "feat: cambio dos".into(),
        true,
        false,
        None,
        fx.state(),
    )
    .await
    .expect("confirm_commit con remoto local debe funcionar");
    assert!(
        !r2.message.contains("Push failed"),
        "el push al remoto local debe salir sin fallo: {}",
        r2.message
    );
    assert_eq!(
        git_ok(&remoto_bare, &["log", "-1", "--pretty=%s", "main"]).trim(),
        "feat: cambio dos",
        "la rama debe haberse empujado al remoto local"
    );

    clear_config_path_override();
}

// ---------- 8b. AUD-018: push de confirm_commit con causa y redacción ----------

#[tokio::test]
async fn el_stderr_del_push_de_confirm_commit_incluye_causa_y_redacta() {
    let _lock = test_lock().await;
    let fx = fixture("aud018-confirm-push", false, 0, 30);
    let repo = fx.repo.clone();
    let repo_path = fx.repo_path();
    let token = "st-test-token-31337";

    tok_fake_token(&fx, token);

    // Remoto local (bare) con un pre-receive que rechaza y escribe una causa
    // reconocible. El mensaje del token y la URL con credenciales son
    // sintéticos: el test exige que el mensaje los redacte.
    let remoto_bare = fx.tmp.path().join("remoto-rechazo.git");
    fs::create_dir_all(&remoto_bare).unwrap();
    git_ok(&remoto_bare, &["init", "--bare", "-q"]);
    let hooks = remoto_bare.join("hooks");
    fs::create_dir_all(&hooks).unwrap();
    fs::write(
        hooks.join("pre-receive"),
        "#!/bin/sh\n\
         echo \"rechazo AUD-018: token=st-test-token-31337 https://usuario:st-test-token-31337@example.test/r.git\" >&2\n\
         exit 1\n",
    )
    .unwrap();
    git_ok(
        &repo,
        &["remote", "add", "origin", &remoto_bare.to_string_lossy()],
    );

    fs::write(repo.join("archivo.txt"), "cambio push rechazado\n").unwrap();
    let resultado = confirm_commit(
        repo_path.clone(),
        "feat: push rechazado".into(),
        true,
        false,
        None,
        fx.state(),
    )
    .await
    .expect("confirm_commit no debe fallar por el rechazo del push");

    assert_eq!(commit_count(&repo), 2, "el commit local existe");
    assert!(
        resultado.message.contains("Push failed"),
        "debe reportar el fallo del push: {}",
        resultado.message
    );
    assert!(
        resultado.message.contains("rechazo AUD-018"),
        "debe incluir la causa real del hook: {}",
        resultado.message
    );
    assert!(
        !resultado.message.contains(token),
        "nunca debe incluir el token: {}",
        resultado.message
    );
    assert!(
        !resultado.message.contains("usuario:") && !resultado.message.contains("usuario@"),
        "nunca debe incluir la URL con credenciales: {}",
        resultado.message
    );

    clear_config_path_override();
}

// ---------- 8c. AUD-035: no empujar una rama distinta ----------

#[tokio::test]
async fn aud035_no_empuja_si_la_rama_actual_no_es_la_configurada() {
    let _lock = test_lock().await;
    let fx = fixture("aud035", false, 0, 30);
    let repo = fx.repo.clone();
    let repo_path = fx.repo_path();

    tok_fake_token(&fx, "st-test-token-aud035");

    let remoto = fx.tmp.path().join("remoto.git");
    fs::create_dir_all(&remoto).unwrap();
    git_ok(&remoto, &["init", "--bare", "-q"]);
    git_ok(
        &repo,
        &["remote", "add", "origin", &remoto.to_string_lossy()],
    );

    // El repo está en `otra`, pero la configuración pide empujar `main`.
    git_ok(&repo, &["switch", "-c", "otra"]);
    fs::write(repo.join("rama.txt"), "trabajo en otra rama\n").unwrap();

    let resultado = confirm_commit(
        repo_path.clone(),
        "feat: trabajo en otra rama".into(),
        true,
        false,
        Some("v-aud035-local".into()),
        fx.state(),
    )
    .await
    .expect("confirm_commit no debe fallar por el desajuste de rama");

    assert_eq!(commit_count(&repo), 2, "el commit local sí se crea");
    assert!(
        resultado.message.contains("Push skipped"),
        "debe avisar que no se empujó: {}",
        resultado.message
    );
    assert!(
        resultado.message.contains("tag"),
        "debe avisar que el push del tag también se omite: {}",
        resultado.message
    );
    assert!(
        resultado.message.contains("otra") && resultado.message.contains("main"),
        "debe indicar rama actual y configurada: {}",
        resultado.message
    );
    assert!(
        mensaje_de_historial(&fx, &repo_path).contains("Push skipped"),
        "el aviso debe quedar en el historial"
    );
    assert!(
        git_ok(&repo, &["tag", "--list"]).contains("v-aud035-local"),
        "el tag local debe existir aunque no se empuje"
    );
    assert_eq!(
        git_ok(&remoto, &["branch", "--format=%(refname:short)"]).trim(),
        "",
        "el remoto no debe recibir ninguna rama"
    );
    assert_eq!(
        git_ok(&remoto, &["tag", "--list"]).trim(),
        "",
        "el remoto no debe recibir el tag"
    );

    clear_config_path_override();
}

#[tokio::test]
async fn aud035_tag_local_y_push_omitido_con_head_desacoplado() {
    let _lock = test_lock().await;
    let fx = fixture("aud035-detached", false, 0, 30);
    let repo = fx.repo.clone();
    let repo_path = fx.repo_path();

    tok_fake_token(&fx, "st-test-token-aud035-detached");

    let remoto = fx.tmp.path().join("remoto.git");
    fs::create_dir_all(&remoto).unwrap();
    git_ok(&remoto, &["init", "--bare", "-q"]);
    git_ok(
        &repo,
        &["remote", "add", "origin", &remoto.to_string_lossy()],
    );
    git_ok(&repo, &["switch", "--detach", "HEAD"]);
    fs::write(repo.join("detached.txt"), "trabajo detached\n").unwrap();

    let resultado = confirm_commit(
        repo_path.clone(),
        "feat: trabajo detached".into(),
        true,
        false,
        Some("v-aud035-detached".into()),
        fx.state(),
    )
    .await
    .expect("confirm_commit no debe fallar en detached");

    assert_eq!(commit_count(&repo), 2, "el commit local sí se crea");
    assert!(
        resultado.message.contains("Push skipped"),
        "debe avisar que no se empujó: {}",
        resultado.message
    );
    assert!(
        resultado.message.contains("HEAD") && resultado.message.contains("main"),
        "debe indicar HEAD desacoplado y la rama configurada: {}",
        resultado.message
    );
    assert!(
        git_ok(&repo, &["tag", "--list"]).contains("v-aud035-detached"),
        "el tag local debe existir en detached"
    );
    assert_eq!(
        git_ok(&remoto, &["branch", "--format=%(refname:short)"]).trim(),
        "",
        "el remoto no debe recibir ninguna rama"
    );

    clear_config_path_override();
}

#[tokio::test]
async fn aud035_tag_local_en_repositorio_sin_commits_previos() {
    let _lock = test_lock().await;
    let tmp = TempDir::new("aud035-empty");
    let repo = tmp.path().join("repo");
    fs::create_dir_all(&repo).unwrap();
    git_ok(&repo, &["init", "-q"]);
    git_ok(&repo, &["config", "user.email", "flow-tests@example.com"]);
    git_ok(&repo, &["config", "user.name", "AutoCommit Flow Tests"]);
    git_ok(&repo, &["config", "commit.gpgsign", "false"]);

    let config_path = tmp.path().join("config").join("config.json");
    set_config_path_override(config_path).expect("override de ruta de config");
    let app = tauri::test::mock_app();
    app.manage(AppState::default());
    {
        let state = app.state::<AppState>();
        let mut c = state.config.lock().unwrap();
        c.smart_mode = SmartMode::Never;
        c.provider = LlmProvider::LmStudio;
        c.push_enabled = false;
        c.repos.push(repo_entry(&repo.to_string_lossy(), 30, 0));
    }
    fs::write(repo.join("first.txt"), "primer commit\n").unwrap();

    let resultado = confirm_commit(
        repo.to_string_lossy().to_string(),
        "feat: primer commit".into(),
        false,
        false,
        Some("v-aud035-first".into()),
        app.state::<AppState>(),
    )
    .await
    .expect("confirm_commit debe crear el primer commit");

    assert_eq!(commit_count(&repo), 1, "debe existir el primer commit");
    assert!(
        git_ok(&repo, &["tag", "--list"]).contains("v-aud035-first"),
        "el tag local debe crearse en el primer commit"
    );
    assert!(
        !resultado.message.contains("No staged changes"),
        "no debe confundir un repo sin commits con un diff vacío: {}",
        resultado.message
    );

    clear_config_path_override();
}

// ---------- 8e. AUD-030: worktrees y repos bare ----------

#[tokio::test]
async fn aud030_validate_acepta_worktree_y_bare() {
    let _lock = test_lock().await;
    let tmp = TempDir::new("aud030");
    let repo = tmp.path().join("repo");
    init_repo(&repo);
    assert!(
        validate_repo_path(repo.to_string_lossy().to_string())
            .await
            .expect("validate repo normal"),
        "un repo con .git directorio debe ser válido"
    );

    let worktree = tmp.path().join("worktree");
    git_ok(
        &repo,
        &[
            "worktree",
            "add",
            &worktree.to_string_lossy(),
            "-b",
            "wt-aud030",
        ],
    );
    assert!(worktree.join(".git").is_file(), "worktree usa .git archivo");
    assert!(
        validate_repo_path(worktree.to_string_lossy().to_string())
            .await
            .expect("validate worktree"),
        "un worktree con .git archivo debe ser válido"
    );

    let bare = tmp.path().join("bare.git");
    fs::create_dir_all(&bare).unwrap();
    git_ok(&bare, &["init", "--bare", "-q"]);
    assert!(
        validate_repo_path(bare.to_string_lossy().to_string())
            .await
            .expect("validate bare"),
        "un repo bare debe ser válido"
    );

    let no_repo = tmp.path().join("no-repo");
    fs::create_dir_all(&no_repo).unwrap();
    assert!(
        !validate_repo_path(no_repo.to_string_lossy().to_string())
            .await
            .expect("validate no-repo"),
        "un directorio normal no debe ser válido"
    );
}

// ---------- 8d. AUD-017: dry run sin HEAD incluye untracked ----------

#[tokio::test]
async fn aud017_dry_run_sin_head_incluye_untracked() {
    let _lock = test_lock().await;
    let tmp = TempDir::new("aud017");
    let repo = tmp.path().join("repo");
    fs::create_dir_all(&repo).unwrap();
    git_ok(&repo, &["init", "-q"]);
    fs::write(repo.join("nuevo.txt"), "contenido sin trackear\n").unwrap();
    let repo_path = repo.to_string_lossy().to_string();

    let resultado = run_commit_internal(
        &repo_path,
        &LlmProvider::LmStudio,
        "",
        "",
        "",
        512,
        &SmartMode::Never,
        10,
        false,
        "origin",
        "main",
        "",
        0,
        0,
        true, // dry_run
        false,
        "",
    )
    .await
    .expect("dry run sin HEAD");

    assert!(
        resultado.message.starts_with("[DRY RUN]"),
        "el untracked debe generar un diff: {}",
        resultado.message
    );
    assert_eq!(
        resultado.diff_stats.expect("stats").files_changed,
        1,
        "debe contar el fichero untracked"
    );
    assert_eq!(
        git_ok(&repo, &["ls-files"]).trim(),
        "",
        "el índice real no debe modificarse"
    );
}

/// Fija el token de git (valor de prueba no real) en la configuración.
fn tok_fake_token(fx: &Fixture, token: &str) {
    let state = fx.state();
    let mut c = state.config.lock().unwrap();
    c.git_token = token.to_string();
}

/// Último mensaje de historial del repo dado.
fn mensaje_de_historial(fx: &Fixture, repo_path: &str) -> String {
    let state = fx.state();
    let c = state.config.lock().unwrap();
    c.commit_history
        .iter()
        .find(|e| e.repo_path == repo_path)
        .map(|e| e.message.clone())
        .unwrap_or_default()
}

// ---------- 9b. AUD-018: stderr de git llega al mensaje con causas reales ----------

#[tokio::test]
async fn el_stderr_de_git_llega_al_mensaje_con_la_causa_real() {
    let _lock = test_lock().await;
    let fx = fixture("aud018-stderr", false, 0, 30);
    let repo = fx.repo.clone();
    let repo_path = fx.repo_path();

    // Hook pre-commit que rechaza los commits escribiendo la causa por
    // stderr: antes AUD-018 el usuario solo veía "Git commit failed with
    // exit code" (el stderr de .status() se descartaba).
    let hooks = repo.join(".git").join("hooks");
    fs::create_dir_all(&hooks).unwrap();
    fs::write(
        hooks.join("pre-commit"),
        "#!/bin/sh\necho \"hook rechaza el commit (AUD-018)\" >&2\nexit 1\n",
    )
    .unwrap();

    fs::write(repo.join("archivo.txt"), "cambios aud018\n").unwrap();

    let error = run_commit(repo_path.clone(), fx.state()).await.unwrap_err();
    assert!(
        error.contains("Git commit failed with exit code"),
        "formato del error conservado: {}",
        error
    );
    assert!(
        error.contains("hook rechaza el commit (AUD-018)"),
        "el stderr del hook debe llegar al usuario: {}",
        error
    );
    assert_eq!(
        commit_count(&repo),
        1,
        "el hook rechazó: no debe haber commit nuevo"
    );

    clear_config_path_override();
}

// ---------- 9c. AUD-018 en el push del timer: causa y nada de secretos ----------

#[tokio::test]
async fn el_stderr_del_push_del_timer_no_filtra_token_ni_url() {
    let _lock = test_lock().await;
    let fx = fixture("aud018-push", false, 0, 30);
    let repo = fx.repo.clone();
    let repo_path = fx.repo_path();

    tok_fake_token(&fx, "st-test-token-31337");

    // Remoto https con credenciales previas y puerto cerrado: el push del
    // timer falla; el mensaje ahora incluye la CAUSA (stderr) sin token ni
    // URL con credenciales (el host/port queda dentro de la URL enmascarada).
    let _ = git_ok(
        &repo,
        &[
            "remote",
            "add",
            "origin",
            "https://usuario@127.0.0.1:9/no/acceso.git",
        ],
    );

    // El fixture arranca sin push; lo activamos (global y repo) para llegar
    // al push de run_commit_internal.
    {
        let state = fx.state();
        let mut c = state.config.lock().unwrap();
        c.push_enabled = true;
        c.repos[0].push_enabled = true;
    }

    fs::write(repo.join("archivo.txt"), "cambios aud018 push\n").unwrap();
    let resultado = run_commit(repo_path.clone(), fx.state())
        .await
        .expect("run_commit aunque el push falle");
    assert_eq!(commit_count(&repo), 2, "el commit se creó igual");
    assert!(
        resultado.message.contains("Push failed"),
        "fallo de push reportado: {}",
        resultado.message
    );
    assert!(
        !resultado.message.contains("st-test-token-31337"),
        "sin token: {}",
        resultado.message
    );
    // git moderno sanitiza credenciales en su stderr; aún así la política es:
    // no puede colarse una URL con credenciales (usuario@ o token@)
    assert!(
        !resultado.message.contains("usuario@") && !resultado.message.contains("token@"),
        "sin URL con credenciales: {}",
        resultado.message
    );
    // La causa conectable del stderr debe aparecer (Failed to connect...)
    assert!(
        resultado.message.contains("unable to access")
            || resultado.message.contains("Failed to connect"),
        "la causa real del push debe llegar al usuario: {}",
        resultado.message
    );

    clear_config_path_override();
}

// ---------- 9. AUD-012: nombres de tag/rama/remoto no llegan crudos a git ----------

#[tokio::test]
async fn los_nombres_de_ref_invalidos_no_llegan_a_git() {
    let _lock = test_lock().await;
    let fx = fixture("aud012", false, 0, 30);
    let repo = fx.repo.clone();
    let repo_path = fx.repo_path();

    tok_fake_token(&fx, "st-test-token-31337");

    // (a) Tag hostile: "-f" (antes, sin `--`, se interpretaria como flag).
    // El commit se crea igual (tag es best-effort, AUD-005) con el aviso.
    fs::write(repo.join("archivo.txt"), "cambio tag\n").unwrap();
    let r1 = confirm_commit(
        repo_path.clone(),
        "feat: cambio tag".into(),
        false, // sin push: solo tag
        false,
        Some("-f".into()),
        fx.state(),
    )
    .await
    .expect("confirm_commit con tag invalido");
    assert_eq!(commit_count(&repo), 2, "el commit existe");
    assert!(
        r1.message.contains("Tag not created: invalid tag name"),
        "el tag invalido no debe crearse ni llamarse a git: {}",
        r1.message
    );
    assert!(
        git_ok(&repo, &["tag"]).trim().is_empty(),
        "no debe existir ningun tag, mucho menos el nombre '-f'"
    );

    // (b) Rama del repo inválida (config.json editable a mano) con push
    // activo: el push se salta con aviso y el remoto queda intacto.
    let remoto = fx.tmp.path().join("remoto.git");
    fs::create_dir_all(&remoto).unwrap();
    git_ok(&remoto, &["init", "--bare", "-q"]);
    git_ok(
        &repo,
        &["remote", "add", "origin", &remoto.to_string_lossy()],
    );
    {
        let state = fx.state();
        let mut c = state.config.lock().unwrap();
        // Remoto válido, rama con prefijo de flag
        c.repos[0].push_branch = "--upload-pack=C:/bin/sh".into();
    }

    fs::write(repo.join("otro.txt"), "cambio dos\n").unwrap();
    let r2 = confirm_commit(
        repo_path.clone(),
        "feat: cambio dos".into(),
        true,
        false,
        None,
        fx.state(),
    )
    .await
    .expect("confirm_commit con rama invalida");
    assert!(
        r2.message
            .contains("Push skipped: invalid remote or branch name"),
        "un nombre de rama inyectable no debe llegar a git push: {}",
        r2.message
    );
    assert_eq!(
        git_ok(&remoto, &["branch", "-a", "--format=%(refname:short)"]).trim(),
        "",
        "el remoto local no debe recibir nada con la rama hostil"
    );

    // (c) Valor corriente sigue funcionando: rama válida -> push correcto
    {
        let state = fx.state();
        let mut c = state.config.lock().unwrap();
        c.repos[0].push_branch = "main".into();
    }
    fs::write(repo.join("tres.txt"), "cambio tres\n").unwrap();
    let r3 = confirm_commit(
        repo_path.clone(),
        "feat: cambio tres".into(),
        true,
        false,
        None,
        fx.state(),
    )
    .await
    .expect("confirm_commit con rama valida");
    assert!(
        !r3.message.contains("Push skipped") && !r3.message.contains("Push failed"),
        "con nombres validos el push llega: {}",
        r3.message
    );
    assert_eq!(
        git_ok(&remoto, &["log", "-1", "--pretty=%s", "main"]).trim(),
        "feat: cambio tres",
        "la rama main se empuja al remoto local"
    );

    clear_config_path_override();
}

// ---------- 10. AUD-019: export CSV seguro ----------

#[tokio::test]
async fn la_exportacion_csv_cita_todo_y_neutraliza_formulas() {
    let _lock = test_lock().await;
    let fx = fixture("aud019", false, 0, 30);
    let state = fx.state();

    // Entradas de historial sintéticas: path con coma, mensaje con fórmula,
    // comillas y salto de línea.
    {
        let mut c = state.config.lock().unwrap();
        c.commit_history.push(CommitHistoryEntry {
            timestamp: 1_700_000_000,
            repo_path: "C:/mi,repo".into(),
            message: "=cmd|'/c calc'!A0".into(),
            used_llm: false,
            files_changed: 2,
            insertions: 10,
            deletions: 3,
            estimated_tokens: 104,
        });
        c.commit_history.push(CommitHistoryEntry {
            timestamp: 1_700_000_001,
            repo_path: "C:/otro".into(),
            message: "hola \"mundo\"\nlinea dos -ok".into(),
            used_llm: true,
            files_changed: 1,
            insertions: 5,
            deletions: 1,
            estimated_tokens: 48,
        });
    }

    let csv = export_history_csv(state.clone())
        .await
        .expect("export_history_csv");

    assert!(
        csv.starts_with(
            "timestamp,repo,message,used_llm,files_changed,insertions,deletions,est_tokens\n"
        ),
        "cabecera intacta: {:?}",
        csv
    );

    // AUD-031: mismo orden que la UI (timestamp descendente), aunque el
    // historial persistido se haya insertado en orden ascendente.
    let pos_reciente = csv.find("1700000001,").expect("fila más reciente");
    let pos_antigua = csv.find("1700000000,").expect("fila antigua");
    assert!(
        pos_reciente < pos_antigua,
        "el CSV debe ir de más reciente a más antiguo: {csv:?}"
    );

    // (a) Path con coma intacto (antes se cambiaba por ';') y fórmula neutralizada
    assert!(
        csv.contains("1700000000,\"C:/mi,repo\",\"'=cmd|'/c calc'!A0\",false,2,10,3,104\n"),
        "fila con coma y fórmula esperada en: {:?}",
        csv
    );

    // (b) Comillas dobladas y salto de línea preservado DENTRO de las comillas
    // (antes el salto se sustituía por espacio y las comillas rompían la fila)
    assert!(
        csv.contains(
            "1700000001,\"C:/otro\",\"hola \"\"mundo\"\"\nlinea dos -ok\",true,1,5,1,48\n",
        ),
        "fila con comillas y salto de línea esperada en: {:?}",
        csv
    );

    clear_config_path_override();
}

// ---------- 10b. AUD-007: un push lento no bloquea otros comandos Tauri ----------

#[tokio::test]
async fn un_push_lento_no_bloquea_otros_comandos() {
    let _lock = test_lock().await;
    let fx = fixture("aud007-noblock", false, 0, 30);
    let repo = fx.repo.clone();
    let repo_path = fx.repo_path();

    // Hook pre-push LENTO en el emisor (es un hook del lado emisor, no del
    // remoto bare): dormir 6 s simula un remoto que tarda (red, MB). El hook
    // sale 0: el push termina bien tras los 6 s.
    let hooks = repo.join(".git").join("hooks");
    fs::create_dir_all(&hooks).unwrap();
    fs::write(hooks.join("pre-push"), "#!/bin/sh\nsleep 6\n").unwrap();

    // Remoto bare local + push activado para llegar al push de run_commit
    // (viaja por run_git async, no por confirm_commit que sigue sync).
    let remoto = fx.tmp.path().join("remoto-bare");
    fs::create_dir_all(&remoto).unwrap();
    let _ = git_ok(&remoto, &["init", "--bare", "-q"]);
    let _ = git_ok(
        &repo,
        &["remote", "add", "origin", &remoto.to_string_lossy()],
    );
    {
        let state = fx.state();
        let mut c = state.config.lock().unwrap();
        c.push_enabled = true;
        c.repos[0].push_enabled = true;
    }

    fs::write(repo.join("archivo.txt"), "push lento\n").unwrap();

    // Mientras el push de 6 s corre, get_config debe responder en < 3 s:
    // con el pipeline sincrónico de antes, el push bloqueaba el runtime
    // (std::process en current-thread) y get_config no se polleaba.
    let t0 = std::time::Instant::now();
    let (push, cfg) = tokio::join!(
        run_commit(repo_path.clone(), fx.state()),
        tokio::time::timeout(Duration::from_secs(3), get_config(fx.state()))
    );
    let push_dur = t0.elapsed();

    let cfg_res = cfg
        .expect("get_config debe responder en <3s pese al push lento (AUD-007)")
        .expect("get_config Ok");
    assert!(
        cfg_res.repos.len() == 1,
        "get_config respondió con config válida"
    );

    // El push también termina (tras ≥ ~6 s de hook)
    let _push_res = push.expect("run_commit a remoto lento");
    assert!(
        push_dur.as_secs() >= 5,
        "el push debe haber durado al menos ~6 s (hook): {:?}",
        push_dur
    );
    assert_eq!(commit_count(&repo), 2, "el commit existe");

    clear_config_path_override();
}
