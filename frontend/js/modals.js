import * as api from './api.js';
import * as dom from './dom.js';
import { reposList, loadRepos, commitNow } from './repos.js';
import { loadHistory } from './history.js';

let editingRepoId = null;
let dryRunPath = '';
let approvalPath = '';
let approvalUsedLlm = false;

// FIX AUD-012: mismas reglas que `is_valid_ref_name` del backend (git.rs).
// Un nombre de remoto/rama/tag no puede: estar vacío, empezar por '-' (se
// interpretaría como flag de git), contener espacios o caracteres de control,
// "..", "@{", acabar en ".lock", "/" o ".", ni contener ~ ^ ? * [ \ :
export function validRefName(name) {
    return Boolean(name)
        && !name.startsWith('-')
        && !/\s/.test(name)
        && !name.includes('..')
        && !name.includes('@{')
        && !name.endsWith('.lock')
        && !name.endsWith('/')
        && !name.endsWith('.')
        && !/[~^?*[\]\\:]/.test(name);
}

// FIX AUD-009: cerrar el modal de aprobación supone descartar la petición:
// resetea el flag del repositorio en el backend (y limpia el stage en modo ai)
async function discardApproval() {
    document.getElementById('modal-approval').classList.remove('open');
    if (approvalPath) {
        const p = approvalPath;
        approvalPath = '';
        try {
            await api.cancelPending(p);
        } catch (e) { /* backend no disponible: el flag se re-extraerá por el timer */ }
        loadRepos();
    }
}

export function initModals() {
    // Add/Edit Repo
    document.getElementById('btn-add-repo').addEventListener('click', () => openEditRepoModal(null));
    document.getElementById('btn-save-repo').addEventListener('click', saveRepo);
    document.getElementById('btn-browse-repo').addEventListener('click', pickDirectory);
    document.getElementById('repo-path').addEventListener('click', pickDirectory);
    document.getElementById('repo-push-enabled').addEventListener('change', togglePushBranch);

    // NUEVO: Listener para el cambio de modo
    document.getElementById('repo-trigger-mode').addEventListener('change', updateIntervalLabels);

    // Approval
    document.getElementById('btn-confirm-approval').addEventListener('click', confirmApproval);
    // FIX AUD-009: Discard y la X también descartan (adelantados a los
    // handlers genéricos para que no queden como cierre sin estado)
    document.getElementById('btn-cancel-approval').addEventListener('click', discardApproval);
    document.getElementById('btn-close-approval-modal').addEventListener('click', discardApproval);

    // FIX AUD-009: ESC sobre el modal de aprobación también es descarte.
    // Registrado ANTES del handler genérico: aún le da tiempo a ver la clase `open`.
    document.addEventListener('keydown', e => {
        if (e.key === 'Escape' && document.getElementById('modal-approval').classList.contains('open')) {
            discardApproval();
        }
    });

    // FIX AUD-009: click en el fondo del modal de aprobación también descarta
    document.getElementById('modal-approval').addEventListener('click', e => {
        if (e.target === e.currentTarget) discardApproval();
    });

    // Global close handlers for all modals
    document.querySelectorAll('.btn-icon, .btn-secondary').forEach(btn => {
        if (btn.id.includes('cancel') || btn.id.includes('close')) {
            btn.addEventListener('click', e => {
                const modal = e.target.closest('.modal-backdrop');
                if (modal) modal.classList.remove('open');
            });
        }
    });

    document.querySelectorAll('.modal-backdrop').forEach(modal => {
        modal.addEventListener('click', e => {
            if (e.target === e.currentTarget) modal.classList.remove('open');
        });
    });

    document.addEventListener('keydown', e => {
        if (e.key === 'Escape') {
            document.querySelectorAll('.modal-backdrop.open').forEach(m => m.classList.remove('open'));
        }
    });
}

// --- NUEVO: Función para actualizar los labels visualmente ---
function updateIntervalLabels() {
    const mode = document.getElementById('repo-trigger-mode').value;
    const label = document.getElementById('repo-interval-label');
    const hint = document.getElementById('repo-interval-hint');

    if (mode === 'ai') {
        label.textContent = 'Polling Rate (min)';
        hint.textContent = 'How often AI checks for readiness';
    } else {
        label.textContent = 'Interval (min)';
        hint.textContent = 'How often to auto-commit';
    }
}

// --- ADD / EDIT REPO ---
export function openEditRepoModal(id) {
    editingRepoId = id;
    const isEdit = !!id;
    const repo = isEdit ? reposList.find(r => r.id === id) : null;
    if (isEdit && !repo) return;

    document.getElementById('modal-repo-title').textContent = isEdit ? 'Edit repository' : 'Add repository';
    document.getElementById('repo-edit-id').value = id || '';
    document.getElementById('repo-path').value = repo ? repo.path : '';
    document.getElementById('repo-path-hint').textContent = '';

    // NUEVO: Cargar el trigger mode y actualizar labels
    const triggerMode = repo ? (repo.trigger_mode || 'interval') : 'interval';
    document.getElementById('repo-trigger-mode').value = triggerMode;
    updateIntervalLabels();

    document.getElementById('repo-interval').value = repo ? repo.interval_minutes : 30;
    document.getElementById('repo-cooldown').value = repo ? repo.cooldown_minutes : 5;
    document.getElementById('repo-prefix').value = repo ? repo.commit_prefix : '';

    const pushEnabled = repo ? repo.push_enabled : true;
    document.getElementById('repo-push-enabled').checked = pushEnabled;
    document.getElementById('repo-push-remote').value = repo?.push_remote || 'origin';
    document.getElementById('repo-push-branch').value = repo?.push_branch || 'main';

    document.getElementById('push-branch-group').style.display = pushEnabled ? '' : 'none';
    document.getElementById('repo-preview').style.display = 'none';

    if (isEdit) loadBranchOptions(repo.path);

    document.getElementById('modal-repo').classList.add('open');
}

async function pickDirectory() {
    try {
        const path = await api.selectDirectory();
        if (!path) return;
        document.getElementById('repo-path').value = path;
        validateRepoPath(path);
        previewRepoDiff(path);
    } catch (e) { dom.toast('Failed to pick directory: ' + e, 'error'); }
}

async function validateRepoPath(path) {
    const hint = document.getElementById('repo-path-hint');
    try {
        const valid = await api.validateRepoPath(path);
        hint.textContent = valid ? 'Valid Git repository' : 'No .git folder found';
        hint.className = 'form-hint ' + (valid ? 'success' : 'error');
    } catch (e) { hint.textContent = ''; hint.className = 'form-hint'; }
}

async function loadBranchOptions(path) {
    const hint = document.getElementById('push-branch-hint');
    try {
        const branches = await api.listRemoteBranches(path);
        if (branches && branches.length)
            hint.textContent = 'Remote branches: ' + branches.slice(0, 5).join(', ') + (branches.length > 5 ? '…' : '');
        else hint.textContent = '';
    } catch (e) { hint.textContent = ''; }
}

async function previewRepoDiff(path) {
    const preview = document.getElementById('repo-preview');
    const box = document.getElementById('repo-diff-preview');
    preview.style.display = '';
    box.textContent = 'Checking diff…';
    try {
        const stats = await api.getDiffPreview(path);
        if (!stats || stats.files_changed === 0) {
            box.textContent = 'No uncommitted changes';
        } else {
            box.innerHTML = `${stats.files_changed} file(s) changed &nbsp;`
                + `<span class="diff-add">+${stats.insertions}</span> `
                + `<span class="diff-del">-${stats.deletions}</span> &nbsp;${stats.estimated_tokens} tokens`;
        }
    } catch (e) { box.textContent = 'Could not read diff'; }
}

function togglePushBranch() {
    const enabled = document.getElementById('repo-push-enabled').checked;
    document.getElementById('push-branch-group').style.display = enabled ? '' : 'none';
}

async function saveRepo() {
    const path = document.getElementById('repo-path').value.trim();
    if (!path) { dom.toast('Please select a repository path', 'error'); return; }

    if (!editingRepoId) {
        const alreadyExists = reposList.some(r => r.path === path);
        if (alreadyExists) {
            dom.toast('This repository is already added', 'error');
            return;
        }
    }

    const pushRemote = document.getElementById('repo-push-remote').value.trim() || 'origin';
    const pushBranch = document.getElementById('repo-push-branch').value.trim() || 'main';
    // FIX AUD-012: validación de ref antes de guardar (los nombres viajan a
    // `git push`; el backend revalida, pero se detecta aquí con feedback claro)
    if (!validRefName(pushRemote) || !validRefName(pushBranch)) {
        dom.toast('Invalid remote or branch name', 'error');
        return;
    }

    const repoObj = {
        id: editingRepoId || crypto.randomUUID(),
        path,
        trigger_mode: document.getElementById('repo-trigger-mode').value, // NUEVO
        interval_minutes: parseInt(document.getElementById('repo-interval').value) || 30,
        timer_enabled: false,
        enabled: true,
        push_enabled: document.getElementById('repo-push-enabled').checked,
        push_remote: pushRemote,
        push_branch: pushBranch,
        commit_prefix: document.getElementById('repo-prefix').value.trim(),
        last_commit_time: 0,
        cooldown_minutes: parseInt(document.getElementById('repo-cooldown').value) || 0,
    };

    try {
        if (editingRepoId) {
            const current = reposList.find(r => r.id === editingRepoId);
            repoObj.enabled = current?.enabled ?? true;
            repoObj.last_commit_time = current?.last_commit_time ?? 0;
            // FIX AUD-003: preservar el estado de runtime (timer y pin) al editar
            repoObj.timer_enabled = current?.timer_enabled ?? false;
            repoObj.pinned = current?.pinned ?? false;
            await api.updateRepo(repoObj);
            dom.toast('Repository updated', 'success');
        } else {
            await api.addRepo(repoObj);
            dom.toast('Repository added', 'success');
        }
        document.getElementById('modal-repo').classList.remove('open');
        loadRepos();
    } catch (e) { dom.toast('Failed to save: ' + e, 'error'); }
}

// --- DRY RUN ---
export async function openDryRun(path) {
    dryRunPath = path;
    document.getElementById('dryrun-result').innerHTML = '<span class="spin"></span>';
    document.getElementById('dryrun-diff').style.display = 'none';
    document.getElementById('modal-dryrun').classList.add('open');

    try {
        const result = await api.dryRunCommit(path);
        document.getElementById('dryrun-result').textContent = result.message;
        if (result.diff_stats) {
            const s = result.diff_stats;
            document.getElementById('dryrun-diff').style.display = '';
            document.getElementById('dryrun-diff-info').innerHTML =
                `<span class="diff-files">${s.files_changed} file(s)</span>
                 <span class="diff-add">+${s.insertions}</span>
                 <span class="diff-del">-${s.deletions}</span>
                 <span class="diff-files" style="color:var(--color-text-faint)">${s.estimated_tokens} est. tokens</span>`;
        }
        const commitBtn = document.getElementById('btn-commit-from-dry');
        commitBtn.onclick = () => {
            document.getElementById('modal-dryrun').classList.remove('open');
            commitNow(null, path);
        };
    } catch (e) { document.getElementById('dryrun-result').textContent = 'Error: ' + e; }
}

// --- HUMAN IN THE LOOP (APPROVAL) ---
export function openApprovalModal(path, pending) {
    approvalPath = path;
    approvalUsedLlm = pending.used_llm;

    // FIX AUD-002: mostrar a qué repositorio pertenece la petición
    document.getElementById('approval-repo-path').textContent = path || 'Unknown repository';
    document.getElementById('approval-message').value = pending.message || '';
    document.getElementById('approval-push-enabled').checked = true;
    document.getElementById('approval-tag').value = '';

    const s = pending.diff_stats;
    if (s) {
        document.getElementById('approval-diff-info').innerHTML =
            `<span class="diff-files">${s.files_changed} file(s)</span>
             <span class="diff-add">+${s.insertions}</span>
             <span class="diff-del">-${s.deletions}</span>
             <span class="diff-files" style="color:var(--color-text-faint)">${s.estimated_tokens} est. tokens</span>`;
    } else {
        document.getElementById('approval-diff-info').textContent = '—';
    }

    const fileList = document.getElementById('approval-files-list');
    if (pending.files_changed_list?.length) {
        fileList.innerHTML = pending.files_changed_list.map(f => `<div class="approval-file-item">${dom.escHtml(f)}</div>`).join('');
        document.getElementById('approval-files-section').style.display = '';
    } else {
        document.getElementById('approval-files-section').style.display = 'none';
    }

    if (pending.diff_preview) {
        document.getElementById('approval-diff-preview').textContent = pending.diff_preview;
        document.getElementById('approval-diff-section').style.display = '';
    } else {
        document.getElementById('approval-diff-section').style.display = 'none';
    }

    document.getElementById('modal-approval').classList.add('open');
}

async function confirmApproval() {
    const message = document.getElementById('approval-message').value.trim();
    if (!message) { dom.toast('Commit message cannot be empty', 'error'); return; }

    // FIX AUD-012: el tag viajará a `git tag` y `git push`; validarlo aquí
    // (el backend revalida; con feedback inmediato se evita la llamada)
    const tag = document.getElementById('approval-tag').value.trim() || null;
    if (tag && !validRefName(tag)) {
        dom.toast('Invalid tag name', 'error');
        return;
    }

    const btn = document.getElementById('btn-confirm-approval');
    btn.disabled = true;
    btn.innerHTML = `<span class="spin"></span> Committing`;

    try {
        const result = await api.confirmCommit({
            path: approvalPath,
            message,
            pushEnabled: document.getElementById('approval-push-enabled').checked,
            usedLlm: approvalUsedLlm,
            tag
        });

        document.getElementById('modal-approval').classList.remove('open');
        const shortMessage = result.message.split('\n')[0];
        dom.toast(`Committed: ${shortMessage}`, 'success', 5000);
        loadRepos();

        if (document.getElementById('panel-history').classList.contains('active')) {
            loadHistory();
        }
    } catch (e) { dom.toast(`Commit failed: ${e}`, 'error'); }
    finally {
        btn.disabled = false;
        btn.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="20 6 9 17 4 12"/></svg> Confirm &amp; Commit`;
    }
}