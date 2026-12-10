# CI/CD — material aparcado

## Borrador de release para Gitea

`gitea-release-wip.patch` es un **borrador NO activo y no revisado de forma independiente**. No está en `.gitea/workflows/` ni tiene extensión `.yml`, así que ningún runner lo ejecuta.

- **Runner asumido:** Linux (`ubuntu-latest`). Genera un ejecutable Linux, un `.tar.gz` y, si el runner puede, un `.deb`. No genera instaladores de Windows (NSIS/MSI).
- **Requisitos antes de activarlo:** runner de Gitea configurado, secreto `RELEASE_TOKEN` con permiso de escritura sobre releases, etiquetas de runner verificadas y **acciones fijadas por SHA** (pendiente de verificar con red; actualmente se usan tags).
- **Release 1.2.0 publicada:** en GitHub (9 assets) y **replicada en Gitea el 2026-12-10**
  con `scripts/mirror-release-to-gitea.mjs` (release #14, 9/9 SHA-256 verificado). El flujo
  activo es el workflow de GitHub + espejo; este parche sigue siendo un borrador inactivo.
- **GitHub CI:** añadido `.github/workflows/ci.yml` para PRs (cargo check/clippy/fmt + validate-versions). El workflow `release.yml` usa `npm ci` y se ha probado en real (Linux/macOS 2026-12-05, macOS Intel 2026-12-10).

### Cómo recuperarlo

```bash
git apply --unidiff-zero docs/ci/gitea-release-wip.patch
```

El parche contiene los cambios del stash `wip-gitea-release` (`git stash show -p --include-untracked --unified=0`), sin contexto. Aplícalo sobre el commit base del stash; incluye también cambios históricos en `docs/development.md` y `scripts/validate-versions.cjs`, que puedes aplicar por partes si el árbol actual ya no coincide. No contiene secretos reales.
