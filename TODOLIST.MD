# TODO List

Pendientes reales tras el cierre documental de la versión 1.1.3. El código y el tag `v1.1.3` existen; la release **no** está publicada. La rama `release/1.2.0` contiene los fixes para v1.2.0.

## Prioridad alta

- [ ] **Publicar los binarios de 1.1.3** — los instaladores se generan en local con `npm run build` y no se versionan. Publicación manual en Gitea (instaladores + `SHA256SUMS.txt`) cuando el entorno esté configurado, o en GitHub Releases tras probar macOS/Linux y la primera pasada de `ci.yml`.
- [ ] **Configurar el entorno de Gitea** — runner, secreto `RELEASE_TOKEN`, etiquetas de runner verificadas y acciones fijadas por SHA. El borrador de workflow está en `docs/ci/gitea-release-wip.patch` y no está activo.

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
