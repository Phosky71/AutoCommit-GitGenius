#!/usr/bin/env node
/**
 * mirror-release-to-gitea.mjs
 *
 * Replica los assets de un release de GitHub en el release equivalente de Gitea,
 * de forma idempotente y verificando la integridad por SHA-256.
 *
 * Uso:
 *   node scripts/mirror-release-to-gitea.mjs --tag v1.2.0
 *
 * Variables de entorno:
 *   GITEA_TOKEN   Obligatoria. Token con scopes `write:repository` y `read:user`.
 *   GITEA_URL     Opcional. Por defecto http://operiasystems.tail8276b5.ts.net:3000
 *   GITEA_USER    Opcional. Usuario del token; si falta se resuelve vía API.
 *   GITHUB_TOKEN  Opcional. Si falta se usa `gh api` (gh autenticado).
 *
 * El script NUNCA imprime tokens ni cabeceras de autorización.
 */

import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import { createReadStream, createWriteStream, openAsBlob } from 'node:fs';
import { mkdir, readFile, rename, rm, stat } from 'node:fs/promises';
import path from 'node:path';

const DEFAULTS = {
  repo: 'Phosky71/AutoCommit-GitGenius',
  giteaRepo: 'OPERIASYSTEMS/AutoCommit-GitGenius',
  giteaUrl: process.env.GITEA_URL?.trim() || 'http://operiasystems.tail8276b5.ts.net:3000',
  dist: 'dist-mirror',
};

const GITEA_TOKEN = process.env.GITEA_TOKEN?.trim() || '';
const GITHUB_TOKEN = process.env.GITHUB_TOKEN?.trim() || '';

class MirrorError extends Error {}

function log(message) {
  console.log(`[mirror] ${message}`);
}

function warn(message) {
  console.warn(`[mirror] AVISO: ${message}`);
}

function usage() {
  console.log(`Uso: node scripts/mirror-release-to-gitea.mjs --tag <tag> [opciones]

Opciones:
  --tag <tag>          Release a replicar (obligatorio, ej. v1.2.0)
  --repo <owner/repo>  Repositorio GitHub (por defecto ${DEFAULTS.repo})
  --gitea-repo <o/r>   Repositorio Gitea (por defecto ${DEFAULTS.giteaRepo})
  --gitea-url <url>    Base de Gitea (por defecto ${DEFAULTS.giteaUrl})
  --dist-dir <ruta>    Directorio de descargas (por defecto ${DEFAULTS.dist})
  --force              Reemplaza assets de Gitea cuyo tamaño no coincide
  --dry-run            Muestra el plan sin crear ni subir nada
  --help               Muestra esta ayuda

Variables de entorno:
  GITEA_TOKEN   Obligatoria. Token con scopes write:repository y read:user.
  GITEA_USER    Opcional. Usuario del token (si falta se resuelve por API).
  GITEA_URL     Opcional. Igual que --gitea-url.
  GITHUB_TOKEN  Opcional. Si falta se usa gh api.

Requisitos previos: el repositorio y el tag deben existir ya en Gitea.`);
}

function parseArgs(argv) {
  const opts = { ...DEFAULTS, tag: '', force: false, dryRun: false, help: false };
  const readValue = (index, name) => {
    const value = argv[index];
    if (!value || value.startsWith('--')) throw new MirrorError(`Falta valor para ${name}`);
    return value;
  };

  for (let i = 2; i < argv.length; i += 1) {
    const arg = argv[i];
    switch (arg) {
      case '--tag':
        opts.tag = readValue(++i, arg);
        break;
      case '--repo':
        opts.repo = readValue(++i, arg);
        break;
      case '--gitea-repo':
        opts.giteaRepo = readValue(++i, arg);
        break;
      case '--gitea-url':
        opts.giteaUrl = readValue(++i, arg);
        break;
      case '--dist-dir':
        opts.dist = readValue(++i, arg);
        break;
      case '--force':
        opts.force = true;
        break;
      case '--dry-run':
        opts.dryRun = true;
        break;
      case '--help':
      case '-h':
        opts.help = true;
        break;
      default:
        throw new MirrorError(`Argumento desconocido: ${arg}`);
    }
  }

  if (!opts.help && !opts.tag) throw new MirrorError('Falta --tag (ej. --tag v1.2.0)');
  return opts;
}

function humanSize(bytes) {
  if (!Number.isFinite(bytes)) return '?';
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

async function sha256File(file) {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(file)) hash.update(chunk);
  return hash.digest('hex');
}

async function sha256Response(response) {
  const hash = createHash('sha256');
  let size = 0;
  for await (const chunk of response.body) {
    hash.update(chunk);
    size += chunk.length;
  }
  return { sha256: hash.digest('hex'), size };
}

function expectedHash(asset, checksums) {
  if (typeof asset.digest === 'string' && asset.digest.startsWith('sha256:')) {
    return asset.digest.slice('sha256:'.length).toLowerCase();
  }
  return checksums.get(asset.name) ?? null;
}

/**
 * SHA256SUMS de referencia: primero el general y después el específico del tag.
 * El específico gana si hay colisión de nombres.
 */
async function loadChecksums(tag) {
  const files = [
    path.join('dist-local', 'SHA256SUMS.txt'),
    path.join('dist-local', tag, 'SHA256SUMS.txt'),
  ];
  const checksums = new Map();

  for (const file of files) {
    try {
      const text = await readFile(file, 'utf8');
      let count = 0;
      for (const line of text.split(/\r?\n/)) {
        const match = line.match(/^([a-fA-F0-9]{64})\s+\*?(.+?)\s*$/);
        if (match) {
          checksums.set(match[2], match[1].toLowerCase());
          count += 1;
        }
      }
      log(`referencia local: ${file} (${count} entradas)`);
    } catch (error) {
      if (error.code !== 'ENOENT') throw error;
      log(`referencia local ausente: ${file}`);
    }
  }

  return checksums;
}

function ghApi(endpoint) {
  const result = spawnSync('gh', ['api', endpoint], {
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024,
  });
  if (result.status !== 0) {
    const detail = (result.stderr || '').trim().split(/\r?\n/)[0] || 'error desconocido';
    throw new MirrorError(`gh api falló: ${detail}`);
  }
  return JSON.parse(result.stdout);
}

async function fetchGitHubRelease(opts) {
  if (GITHUB_TOKEN) {
    const response = await fetch(
      `https://api.github.com/repos/${opts.repo}/releases/tags/${encodeURIComponent(opts.tag)}`,
      {
        headers: {
          Accept: 'application/vnd.github+json',
          Authorization: `Bearer ${GITHUB_TOKEN}`,
          'X-GitHub-Api-Version': '2022-11-28',
        },
      },
    );
    if (!response.ok) {
      throw new MirrorError(`GitHub API → HTTP ${response.status} al leer ${opts.tag}`);
    }
    return response.json();
  }

  log('GITHUB_TOKEN ausente: usando gh api');
  return ghApi(`repos/${opts.repo}/releases/tags/${encodeURIComponent(opts.tag)}`);
}

function githubAssetRequest(repo, asset) {
  if (GITHUB_TOKEN) {
    return {
      url: `https://api.github.com/repos/${repo}/releases/assets/${asset.id}`,
      headers: { Accept: 'application/octet-stream', Authorization: `Bearer ${GITHUB_TOKEN}` },
    };
  }
  return { url: asset.browser_download_url, headers: {} };
}

async function downloadToFile(url, file, headers) {
  const response = await fetch(url, { headers, redirect: 'follow' });
  if (!response.ok) {
    throw new MirrorError(`descarga GitHub → HTTP ${response.status}`);
  }

  const hash = createHash('sha256');
  const temporary = `${file}.part`;
  const output = createWriteStream(temporary);

  try {
    for await (const chunk of response.body) {
      hash.update(chunk);
      if (!output.write(chunk)) await once(output, 'drain');
    }
    output.end();
    await once(output, 'finish');
    await rename(temporary, file);
  } catch (error) {
    output.destroy();
    await rm(temporary, { force: true });
    throw error;
  }

  return { sha256: hash.digest('hex'), size: (await stat(file)).size };
}

async function prepareGitHubAssets(opts, release, checksums) {
  const directory = path.join(opts.dist, opts.tag);
  await mkdir(directory, { recursive: true });

  const assets = [];
  for (const asset of release.assets ?? []) {
    const file = path.join(directory, asset.name);
    const expected = expectedHash(asset, checksums);
    let hash = null;
    let size = null;
    let reused = false;

    try {
      const info = await stat(file);
      size = info.size;
      hash = await sha256File(file);
      const matches = expected ? hash === expected : size === asset.size;
      if (matches && size === asset.size) {
        reused = true;
      } else {
        await rm(file, { force: true });
        hash = null;
        size = null;
      }
    } catch (error) {
      if (error.code !== 'ENOENT') throw error;
    }

    if (!reused) {
      log(`descargando ${asset.name} (${humanSize(asset.size)})`);
      const request = githubAssetRequest(opts.repo, asset);
      const downloaded = await downloadToFile(request.url, file, request.headers);
      hash = downloaded.sha256;
      size = downloaded.size;
    } else {
      log(`reutilizado ${asset.name} (${humanSize(size)}, SHA-256 ya verificado)`);
    }

    if (expected && hash !== expected) {
      throw new MirrorError(`SHA-256 no coincide para ${asset.name}: esperado ${expected}, obtenido ${hash}`);
    }
    if (!expected) {
      warn(`${asset.name} sin digest de GitHub ni referencia local; hash calculado ${hash}`);
    }

    assets.push({ name: asset.name, size, sha256: hash, expected, reused });
  }

  if (assets.length === 0) throw new MirrorError(`El release ${opts.tag} no tiene assets en GitHub`);
  return { assets, directory };
}

function giteaEndpoint(opts, apiPath) {
  const base = opts.giteaUrl.endsWith('/') ? opts.giteaUrl : `${opts.giteaUrl}/`;
  return new URL(apiPath.replace(/^\/+/, ''), base).toString();
}

async function giteaRequest(opts, apiPath, init = {}) {
  return fetch(giteaEndpoint(opts, apiPath), {
    ...init,
    headers: {
      Accept: 'application/json',
      Authorization: `token ${GITEA_TOKEN}`,
      ...(init.headers ?? {}),
    },
  });
}

async function giteaJson(opts, apiPath, { allow404 = false, ...init } = {}) {
  const response = await giteaRequest(opts, apiPath, init);
  if (response.status === 404 && allow404) return null;
  if (!response.ok) {
    const detail = (await response.text()).slice(0, 300).replace(/\s+/g, ' ');
    throw new MirrorError(`Gitea ${init.method ?? 'GET'} ${apiPath} → HTTP ${response.status}: ${detail}`);
  }
  return response.json();
}

async function ensureGiteaTag(opts) {
  const tag = await giteaJson(
    opts,
    `api/v1/repos/${opts.giteaRepo}/tags/${encodeURIComponent(opts.tag)}`,
    { allow404: true },
  );
  if (!tag) {
    throw new MirrorError(
      `El tag ${opts.tag} no existe en Gitea. Sincroniza antes: ` +
        `git push ${opts.giteaUrl} master && git push ${opts.giteaUrl} ${opts.tag}`,
    );
  }
}

async function ensureGiteaRelease(opts, githubRelease) {
  const existing = await giteaJson(
    opts,
    `api/v1/repos/${opts.giteaRepo}/releases/tags/${encodeURIComponent(opts.tag)}`,
    { allow404: true },
  );
  if (existing) {
    log(`release de Gitea ya existe (#${existing.id}); se reutiliza`);
    return existing;
  }

  if (opts.dryRun) {
    log(`[dry-run] crearía el release ${opts.tag} en Gitea`);
    return { id: -1, assets: [] };
  }

  const created = await giteaJson(opts, `api/v1/repos/${opts.giteaRepo}/releases`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      tag_name: opts.tag,
      target_commitish: githubRelease.target_commitish || 'master',
      name: githubRelease.name || opts.tag,
      body: githubRelease.body || '',
      draft: false,
      prerelease: Boolean(githubRelease.prerelease),
    }),
  });
  log(`release de Gitea creado (#${created.id})`);
  return created;
}

async function listGiteaAssets(opts, releaseId) {
  const assets = await giteaJson(opts, `api/v1/repos/${opts.giteaRepo}/releases/${releaseId}/assets`);
  return new Map(assets.map((asset) => [asset.name, asset]));
}

async function deleteGiteaAsset(opts, releaseId, name) {
  const response = await giteaRequest(
    opts,
    `api/v1/repos/${opts.giteaRepo}/releases/${releaseId}/assets?name=${encodeURIComponent(name)}`,
    { method: 'DELETE' },
  );
  if (!response.ok) {
    throw new MirrorError(`no se pudo borrar ${name} en Gitea → HTTP ${response.status}`);
  }
}

async function uploadGiteaAsset(opts, releaseId, file, name) {
  const blob = await openAsBlob(file);
  const form = new FormData();
  form.append('attachment', blob, name);

  const response = await fetch(
    giteaEndpoint(
      opts,
      `api/v1/repos/${opts.giteaRepo}/releases/${releaseId}/assets?name=${encodeURIComponent(name)}`,
    ),
    {
      method: 'POST',
      headers: { Accept: 'application/json', Authorization: `token ${GITEA_TOKEN}` },
      body: form,
    },
  );
  if (!response.ok) {
    const detail = (await response.text()).slice(0, 300).replace(/\s+/g, ' ');
    throw new MirrorError(`subida de ${name} a Gitea → HTTP ${response.status}: ${detail}`);
  }
  return response.json();
}

async function syncAssets(opts, release, assets, directory) {
  const existing = await listGiteaAssets(opts, release.id);
  const uploaded = [];
  const skipped = [];

  for (const asset of assets) {
    const remote = existing.get(asset.name);
    if (remote && remote.size === asset.size) {
      skipped.push(asset.name);
      continue;
    }

    if (remote && !opts.force) {
      throw new MirrorError(
        `${asset.name} ya existe en Gitea con tamaño ${remote.size} (local ${asset.size}). ` +
          'Usa --force solo si el asset remoto es incorrecto.',
      );
    }

    if (opts.dryRun) {
      log(`[dry-run] subiría ${asset.name} (${humanSize(asset.size)})`);
      uploaded.push(asset.name);
      continue;
    }

    if (remote) {
      warn(`${asset.name} existe con tamaño distinto (${remote.size} → ${asset.size}); se reemplaza (--force)`);
      await deleteGiteaAsset(opts, release.id, asset.name);
    }

    log(`subiendo ${asset.name} (${humanSize(asset.size)})`);
    await uploadGiteaAsset(opts, release.id, path.join(directory, asset.name), asset.name);
    uploaded.push(asset.name);
  }

  return { uploaded, skipped };
}

async function resolveGiteaUser(opts) {
  if (process.env.GITEA_USER?.trim()) return process.env.GITEA_USER.trim();
  try {
    const user = await giteaJson(opts, 'api/v1/user');
    return user.login;
  } catch (error) {
    warn(`no se pudo resolver el usuario de Gitea (${error.message}); usa GITEA_USER para verificar por Basic auth`);
    return null;
  }
}

async function fetchGiteaAsset(opts, tag, name, preferredUrl, user) {
  const base = opts.giteaUrl.endsWith('/') ? opts.giteaUrl : `${opts.giteaUrl}/`;
  const canonical = `${base}${opts.giteaRepo}/releases/download/${encodeURIComponent(tag)}/${encodeURIComponent(name)}`;
  const urls = [...new Set([canonical, preferredUrl].filter(Boolean))];

  const attempts = [];
  if (user) {
    attempts.push({
      label: 'Basic',
      headers: { Authorization: `Basic ${Buffer.from(`${user}:${GITEA_TOKEN}`).toString('base64')}` },
    });
  }
  attempts.push({ label: 'token', headers: { Authorization: `token ${GITEA_TOKEN}` } });
  attempts.push({ label: 'sin auth', headers: {} });

  for (const url of urls) {
    for (const attempt of attempts) {
      const response = await fetch(url, { headers: attempt.headers, redirect: 'follow' });
      const contentType = response.headers.get('content-type') ?? '';
      if (response.ok && !contentType.includes('text/html')) {
        return { ...(await sha256Response(response)), strategy: attempt.label };
      }
      if (response.body) await response.body.cancel();
    }
  }

  throw new MirrorError(`no se pudo descargar ${name} de Gitea para verificar (auth/URL)`);
}

async function verifyAssets(opts, release, assets) {
  const remote = await listGiteaAssets(opts, release.id);
  const user = await resolveGiteaUser(opts);
  const failures = [];

  for (const asset of assets) {
    const entry = remote.get(asset.name);
    if (!entry) {
      failures.push(`${asset.name}: ausente en Gitea`);
      continue;
    }
    if (entry.size !== asset.size) {
      failures.push(`${asset.name}: tamaño ${entry.size} ≠ ${asset.size}`);
      continue;
    }

    try {
      const downloaded = await fetchGiteaAsset(opts, opts.tag, asset.name, entry.browser_download_url, user);
      const expected = asset.sha256;
      if (downloaded.sha256 !== expected) {
        failures.push(`${asset.name}: SHA-256 ${downloaded.sha256} ≠ ${expected}`);
      } else {
        log(`verificado ${asset.name} · SHA-256 OK · auth ${downloaded.strategy}`);
      }
    } catch (error) {
      failures.push(`${asset.name}: ${error.message}`);
    }
  }

  return failures;
}

async function main() {
  let opts;
  try {
    opts = parseArgs(process.argv);
  } catch (error) {
    console.error(`[mirror] ${error.message}`);
    usage();
    process.exit(2);
  }

  if (opts.help) {
    usage();
    return;
  }
  if (!GITEA_TOKEN) {
    console.error('[mirror] falta GITEA_TOKEN en el entorno. No se ha modificado nada.');
    process.exit(2);
  }

  log(`release ${opts.tag} · GitHub ${opts.repo} → Gitea ${opts.giteaRepo}`);
  if (opts.dryRun) log('modo --dry-run: sin cambios remotos');

  const checksums = await loadChecksums(opts.tag);
  const githubRelease = await fetchGitHubRelease(opts);
  log(`GitHub: ${githubRelease.assets?.length ?? 0} assets`);

  await ensureGiteaTag(opts);
  const { assets, directory } = await prepareGitHubAssets(opts, githubRelease, checksums);
  const giteaRelease = await ensureGiteaRelease(opts, githubRelease);
  const { uploaded, skipped } = await syncAssets(opts, giteaRelease, assets, directory);

  if (opts.dryRun) {
    log(`[dry-run] plan: ${uploaded.length} por subir · ${skipped.length} ya presentes`);
    return;
  }

  log('verificando SHA-256 de todos los assets en Gitea...');
  const failures = await verifyAssets(opts, giteaRelease, assets);

  log('--- resumen ---');
  log(`assets: ${assets.length} · descargados/reutilizados: ${assets.length} · subidos: ${uploaded.length} · ya presentes: ${skipped.length}`);
  if (uploaded.length > 0) log(`subidos: ${uploaded.join(', ')}`);
  if (failures.length > 0) {
    for (const failure of failures) console.error(`[mirror] FALLO: ${failure}`);
    process.exit(1);
  }

  log(`verificación: ${assets.length}/${assets.length} OK (SHA-256)`);
}

main().catch((error) => {
  console.error(`[mirror] ERROR: ${error.message}`);
  process.exit(1);
});
