# TODO List

Proyecto cerrado en **v1.2.0 a nivel de código** (master `fa41618`). La release **no** está publicada. Pendientes únicamente externos al repo.

## Prioridad alta

- [ ] **Publicar los binarios de 1.1.3 y 1.2.0** — instaladores generados en local (`dist-local/`, no versionado) para 1.2.0 (NSIS + MSI + `SHA256SUMS.txt`); publicación manual en Gitea o GitHub Releases cuando el entorno esté configurado.
- [ ] **Configurar el entorno de Gitea/GitHub** — runner, secreto `RELEASE_TOKEN`, etiquetas de runner verificadas y acciones fijadas por SHA. El borrador de workflow está en `docs/ci/gitea-release-wip.patch` y no está activo.

## Prioridad media

- [x] **AUD-024 / v1.2.0** — almacenar API keys y `git_token` en el keyring del sistema; implementado con fallback a archivo.
- [x] **AUD-007 fase 2 / v1.2.0** — `open_url` migrado a `tokio::process` (async, no bloquea runtime).

## Prioridad baja (opcionales)

- [ ] Release automática en Gitea.
- [ ] Firmar los binarios.
- [ ] Añadir capturas de pantalla.
- [ ] Test directo de la persistencia atómica de `persist_config`.
- [ ] Ejecutar `cargo audit` y `npm audit` en local.
- [ ] Acciones de GitHub fijadas por SHA (pendiente verificación con red).
