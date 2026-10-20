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
use std::time::Duration;

use tauri::Manager;

use crate::commands::{cancel_pending, confirm_commit, run_commit, save_settings};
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
        assert_eq!(c.smart_mode, SmartMode::Always);
        assert_eq!(c.smart_threshold_lines, 15);
        assert!(c.human_in_the_loop);
        assert_eq!(c.git_token, "token-nuevo");
        assert_eq!(c.theme, "light");
        assert_eq!(
            c.llm_api_key, "clave-existente",
            "api_key con None se conserva"
        );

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

    clear_config_path_override();
}
