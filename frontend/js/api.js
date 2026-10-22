// AUD-029: sin el bridge de Tauri, fallar de forma visible en vez de devolver
// null (que ocultaba errores). El aviso permite seguir usando `npm run dev`
// como vista previa del frontend.
let bridgeWarningScheduled = false;

function showBridgeWarning() {
    if (bridgeWarningScheduled) return;
    bridgeWarningScheduled = true;
    const reveal = () => {
        const warning = document.getElementById('tauri-bridge-warning');
        if (warning) warning.style.display = 'block';
    };
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', reveal, { once: true });
    } else {
        reveal();
    }
}

export const hasTauriBridge = () => typeof window.__TAURI__?.core?.invoke === 'function';

export const invoke = (cmd, args) => {
    const core = window.__TAURI__?.core;
    if (typeof core?.invoke !== 'function') {
        showBridgeWarning();
        return Promise.reject(new Error('Tauri bridge unavailable — start the desktop app.'));
    }
    return core.invoke(cmd, args);
};

export const listen = (ev, cb) => {
    const event = window.__TAURI__?.event;
    if (typeof event?.listen !== 'function') {
        showBridgeWarning();
        return () => {};
    }
    return event.listen(ev, cb);
};

export const loadConfig = () => invoke('load_config_from_file');
// @deprecated usar saveSettings(): save_config sobrescribe el AppConfig íntegro,
// incluido el estado de repos gestionado por el timer (FIX AUD-010)
export const saveConfig = (config) => invoke('save_config', { config });
// FIX AUD-010: parche de ajustes generales; un campo null conserva el valor actual
export const saveSettings = (args) => invoke('save_settings', args);
export const getConfig = () => invoke('get_config');
export const getProviderDefaults = (provider) => invoke('get_provider_defaults', { provider });
export const getMaskedApiKey = () => invoke('get_masked_api_key');
export const testConnection = (args) => invoke('test_connection', args);

export const getRepos = () => invoke('get_repos');
export const updateRepo = (repo) => invoke('update_repo', { repo });
export const addRepo = (repo) => invoke('add_repo', { repo });
export const removeRepo = (id) => invoke('remove_repo', { id });
export const reorderRepos = (repoIds) => invoke('reorder_repos', { repoIds });
export const selectDirectory = () => invoke('select_directory');
export const validateRepoPath = (path) => invoke('validate_repo_path', { path });
export const listRemoteBranches = (path) => invoke('list_remote_branches', { path });
export const getCurrentBranch = (path) => invoke('get_current_branch', { path });

export const getDiffPreview = (path) => invoke('get_diff_preview', { path });
export const dryRunCommit = (path) => invoke('dry_run_commit', { path });
export const runCommit = (path) => invoke('run_commit', { path });
export const confirmCommit = (args) => invoke('confirm_commit', args);
export const cancelPending = (path) => invoke('cancel_pending', { path });

export const getCommitHistory = () => invoke('get_commit_history');
export const clearCommitHistory = () => invoke('clear_commit_history');
export const exportHistoryCsv = () => invoke('export_history_csv');
export const startAutoCommit = () => invoke('start_auto_commit');