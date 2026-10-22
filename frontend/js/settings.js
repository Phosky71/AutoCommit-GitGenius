import * as api from './api.js';
import * as dom from './dom.js';

let smartMode = 'smart';
export let humanInTheLoop = true;

// AUD-022: mismos valores que las variantes cloud de LlmProvider.
const CLOUD_PROVIDERS = new Set([
    'open_ai', 'groq', 'gemini', 'anthropic', 'mistral', 'together', 'open_router',
]);

// AUD-039: misma decisión que el backend. No basta el enum: Custom puede
// apuntar a un host remoto y cualquier proveedor puede llevar API key.
function hostFromBaseUrl(baseUrl) {
    if (typeof baseUrl !== 'string') return null;
    const schemeEnd = baseUrl.indexOf('://');
    if (schemeEnd <= 0) return null;
    const scheme = baseUrl.slice(0, schemeEnd).toLowerCase();
    if (scheme !== 'http' && scheme !== 'https') return null;

    const rest = baseUrl.slice(schemeEnd + 3);
    let authorityEnd = rest.length;
    for (const marker of ['/', '?', '#']) {
        const pos = rest.indexOf(marker);
        if (pos >= 0 && pos < authorityEnd) authorityEnd = pos;
    }
    let authority = rest.slice(0, authorityEnd);
    if (!authority || /[\s\\]/.test(authority)) return null;

    const at = authority.lastIndexOf('@');
    if (at >= 0) authority = authority.slice(at + 1);
    if (!authority) return null;

    if (authority.startsWith('[')) {
        const close = authority.indexOf(']');
        if (close < 0) return null;
        const after = authority.slice(close + 1);
        if (after) {
            if (!after.startsWith(':')) return null;
            const port = after.slice(1);
            if (!port || ![...port].every(c => c >= '0' && c <= '9')) return null;
        }
        return authority.slice(1, close).toLowerCase();
    }

    const colon = authority.lastIndexOf(':');
    if (colon >= 0 && authority.indexOf(':') === colon) {
        const port = authority.slice(colon + 1);
        if (port && [...port].every(c => c >= '0' && c <= '9')) {
            authority = authority.slice(0, colon);
        }
    }
    return authority.toLowerCase();
}

function isLoopbackHost(host) {
    if (!host) return false;
    if (host === 'localhost' || host === '::1' || host === '0:0:0:0:0:0:0:1') return true;
    const parts = host.split('.');
    return parts.length === 4
        && parts.every(p => p.length > 0 && p.length <= 3
            && [...p].every(c => c >= '0' && c <= '9') && Number(p) <= 255)
        && parts[0] === '127';
}

export function sendsDiffOffDevice(provider, baseUrl, apiKey) {
    return CLOUD_PROVIDERS.has(provider)
        || (typeof apiKey === 'string' && apiKey.trim() !== '')
        || !isLoopbackHost(hostFromBaseUrl(baseUrl));
}

function updateCloudWarning() {
    const warning = document.getElementById('cloud-privacy-warning');
    if (!warning) return;
    const provider = document.getElementById('cfg-provider').value;
    const baseUrl = document.getElementById('cfg-base-url')?.value || '';
    const apiKey = document.getElementById('cfg-api-key')?.value || '';
    warning.style.display = sendsDiffOffDevice(provider, baseUrl, apiKey) ? '' : 'none';
}

export async function initSettings() {
    document.getElementById('btn-save-settings').addEventListener('click', saveSettings);
    document.getElementById('cfg-provider').addEventListener('change', onProviderChange);
    ['cfg-base-url', 'cfg-api-key'].forEach(id =>
        document.getElementById(id).addEventListener('input', updateCloudWarning));
    document.getElementById('btn-toggle-apikey').addEventListener('click', toggleApiKeyVisibility);
    document.getElementById('btn-test').addEventListener('click', testConnection);

    // FIX 1: Evento para mostrar/ocultar el Token de Git
    document.getElementById('btn-toggle-gittoken').addEventListener('click', () => {
        const input = document.getElementById('cfg-git-token');
        input.type = input.type === 'password' ? 'text' : 'password';
    });

    const openLink = (url) => {
        if (window.__TAURI__ && window.__TAURI__.core) {
            window.__TAURI__.core.invoke('open_url', { url }).catch(() => window.open(url, '_blank'));
        } else {
            window.open(url, '_blank');
        }
    };

    document.getElementById('link-github-token').addEventListener('click', (e) => {
        e.preventDefault();
        openLink("https://github.com/settings/tokens/new?scopes=repo&description=AutoCommit+App");
    });

    document.getElementById('link-gitlab-token').addEventListener('click', (e) => {
        e.preventDefault();
        openLink("https://gitlab.com/-/profile/personal_access_tokens");
    });

    document.getElementById('link-bitbucket-token').addEventListener('click', (e) => {
        e.preventDefault();
        openLink("https://bitbucket.org/account/settings/app-passwords/new");
    });

    document.querySelectorAll('.smart-mode-ctrl .segment-btn').forEach(btn =>
        btn.addEventListener('click', () => setSmartMode(btn.dataset.val))
    );

    await loadSettings();
}

async function loadSettings() {
    try {
        const cfg = await api.loadConfig();
        if (!cfg) return;

        // FIX AUD-014: fallback con el identificador serializado del enum
        document.getElementById('cfg-provider').value = cfg.provider || 'lm_studio';
        document.getElementById('cfg-base-url').value = cfg.llm_base_url || '';
        document.getElementById('cfg-model').value = cfg.llm_model_name || '';
        document.getElementById('cfg-threshold').value = cfg.smart_threshold_lines || 10;
        document.getElementById('cfg-max-tokens').value = cfg.max_tokens || 512;

        // FIX 1: Cargar Git Token
        document.getElementById('cfg-git-token').value = cfg.git_token || '';

        humanInTheLoop = cfg.human_in_the_loop !== undefined ? cfg.human_in_the_loop : true;
        const hitlEl = document.getElementById('cfg-human-in-the-loop');
        if (hitlEl) hitlEl.checked = humanInTheLoop;

        document.getElementById('cfg-api-key').value = cfg.llm_api_key || '';
        updateCloudWarning();

        setSmartMode(cfg.smart_mode || 'smart');
    } catch (e) { console.error('loadSettings', e); }
}

async function saveSettings() {
    const btn = document.getElementById('btn-save-settings');
    btn.disabled = true;

    try {
        const apiKey = document.getElementById('cfg-api-key').value.trim();
        const parsedMaxTokens = parseInt(document.getElementById('cfg-max-tokens').value, 10);
        const maxTokens = Math.min(4096, Math.max(64, parsedMaxTokens || 512));
        humanInTheLoop = document.getElementById('cfg-human-in-the-loop').checked;

        // FIX AUD-010: enviar solo los campos de ajustes generales; el backend
        // no toca repos ni commit_history (estado gestionado por el timer)
        await api.saveSettings({
            provider: document.getElementById('cfg-provider').value,
            llm_base_url: document.getElementById('cfg-base-url').value.trim(),
            llm_model_name: document.getElementById('cfg-model').value.trim(),
            max_tokens: maxTokens,

            // api_key vacía → null: el backend conserva la clave guardada
            llm_api_key: apiKey || null,

            git_token: document.getElementById('cfg-git-token').value.trim(),

            smart_mode: smartMode,
            smart_threshold_lines: parseInt(document.getElementById('cfg-threshold').value) || 10,
            human_in_the_loop: humanInTheLoop,

            theme: document.documentElement.getAttribute('data-theme') || 'dark',
        });
        dom.toast('Settings saved', 'success');

        // if (apiKey) {
        //     document.getElementById('cfg-api-key').value = '';
        //     document.getElementById('cfg-api-key').placeholder = 'sk-…';
        // }
    } catch (e) { dom.toast('Failed to save settings: ' + e, 'error'); }
    finally { btn.disabled = false; }
}

async function onProviderChange() {
    const provider = document.getElementById('cfg-provider').value;
    updateCloudWarning();
    try {
        const [baseUrl, model] = await api.getProviderDefaults(provider);
        document.getElementById('cfg-base-url').value = baseUrl;
        document.getElementById('cfg-model').value = model;
        updateCloudWarning();
    } catch (e) { }
}

function toggleApiKeyVisibility() {
    const input = document.getElementById('cfg-api-key');
    input.type = input.type === 'password' ? 'text' : 'password';
}

function setSmartMode(val) {
    smartMode = val;
    document.querySelectorAll('.smart-mode-ctrl .segment-btn').forEach(btn =>
        btn.classList.toggle('active', btn.dataset.val === val));

    const hints = {
        always: 'LLM is always used to generate commit messages',
        smart: 'LLM only when diff is significant (recommended)',
        never: 'Always use heuristic messages — no LLM calls',
    };
    document.getElementById('smart-mode-hint').textContent = hints[val] || '';
    document.getElementById('threshold-group').style.display = val === 'smart' ? '' : 'none';
}

async function testConnection() {
    const provider = document.getElementById('cfg-provider').value;
    const baseUrl = document.getElementById('cfg-base-url').value.trim();
    const model = document.getElementById('cfg-model').value.trim();
    const apiKey = document.getElementById('cfg-api-key').value.trim();
    const result = document.getElementById('test-result');
    const btn = document.getElementById('btn-test');

    btn.disabled = true;
    btn.innerHTML = '<span class="spin"></span>';
    result.style.display = 'none';

    try {
        await api.testConnection({ provider, baseUrl, model, apiKey });
        result.style.display = '';
        result.innerHTML = '<span class="test-status ok">Connection successful</span>';
    } catch (e) {
        result.style.display = '';
        result.innerHTML = `<span class="test-status fail">${dom.escHtml(e)}</span>`;
    } finally {
        btn.disabled = false;
        btn.textContent = 'Test connection';
    }
}