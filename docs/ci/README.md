# CI/CD — material aparcado

## Borrador de release para Gitea

`gitea-release-wip.patch` es un **borrador NO activo y no revisado de forma independiente**. No está en `.gitea/workflows/` ni tiene extensión `.yml`, así que ningún runner lo ejecuta.

- **Runner asumido:** Linux (`ubuntu-latest`). Genera un ejecutable Linux, un `.tar.gz` y, si el runner puede, un `.deb`. No genera instaladores de Windows (NSIS/MSI).
- **Requisitos antes de activarlo:** runner de Gitea configurado, secreto `RELEASE_TOKEN` con permiso de escritura sobre releases, etiquetas de runner verificadas y **acciones fijadas por SHA** (pendiente de verificar con red; actualmente se usan tags).
- **Build local 1.2.0:** existen instaladores Windows (NSIS + MSI) compilados en local en `dist-local/v1.2.0/` (no versionados). La release 1.2.0 **no** está publicada ni en Gitea ni en GitHub; pendiente de publicación manual.
- **GitHub CI:** añadido `.github/workflows/ci.yml` para PRs (cargo check/clippy/fmt + validate-versions). El workflow `release.yml` usa `npm ci`. Los workflows no se pueden probar localmente.

### Cómo recuperarlo

```bash
git apply --unidiff-zero docs/ci/gitea-release-wip.patch
```

El parche contiene los cambios del stash `wip-gitea-release` (`git stash show -p --include-untracked --unified=0`), sin contexto. Aplícalo sobre el commit base del stash; incluye también cambios históricos en `docs/development.md` y `scripts/validate-versions.cjs`, que puedes aplicar por partes si el árbol actual ya no coincide. No contiene secretos reales.
