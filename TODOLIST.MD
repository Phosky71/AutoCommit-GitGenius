# TODO List


- [x] **Migrar comandos a Tokio (Async):** Completado (fase 1+2, AUD-007). git.rs y commands.rs usan run_git (tokio::process, timeouts, kill_on_drop); config persistence en spawn_blocking. Operaciones largas (git push) ya no bloquean la UI. (Quedan justificados: dialog en spawn_blocking, open_url fire-and-forget, fs de índice temporal en timer.rs.)

- [x] **Actualizar README.MD** — hecho (2026-10-19): release v1.1.2, modos de disparo, estructura actual del frontend y issues conocidos.
