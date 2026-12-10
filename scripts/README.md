# Scripts

## `mirror-release-to-gitea.mjs`

Replica en Gitea los assets de un release de GitHub (por defecto
`Phosky71/AutoCommit-GitGenius` → `OPERIASYSTEMS/AutoCommit-GitGenius`), de forma
**idempotente** y con **verificación SHA-256**.

### Requisitos previos

1. El repositorio y el tag deben existir ya en Gitea. El script **no** hace `git push`:

   ```bash
   git push <remoto-gitea> master
   git push <remoto-gitea> v1.2.0
   ```

2. Un token de Gitea con scopes **`write:repository`** (crear release y subir assets) y
   **`read:user`** (resolver el usuario para la verificación por Basic auth).

3. `gh` autenticado, o `GITHUB_TOKEN` en el entorno.

### Crear el token

En Gitea: **Settings → Applications → Access Tokens → Generate**. Marca exactamente:

| Scope | Para qué |
|---|---|
| `read:repository` | Leer el repo, el tag y los assets |
| `write:repository` | Crear el release y subir assets |
| `read:user` | Resolver el usuario para la verificación por Basic auth |

> **Un token sin scopes marcados no tiene permisos.** Es válido (40 hex) pero devuelve
> **403** en `/api/v1/user` y **404** en el repo, como si no existiera. No es un problema
> del script: hay que regenerarlo con los tres scopes.

Validación previa (sin imprimir el token):

```powershell
$env:GITEA_TOKEN = [Environment]::GetEnvironmentVariable('GITEA_TOKEN','User')
# Ambos deben devolver 200:
#   GET /api/v1/user
#   GET /api/v1/repos/OPERIASYSTEMS/AutoCommit-GitGenius
```

> **Nota histórica (2026-12-10):** durante la primera réplica se usó de forma transitoria
> la credencial almacenada en Windows Credential Manager porque el token de usuario aún no
> tenía scopes. Fue solo un *fallback* puntual, no el procedimiento soportado. La
> re-ejecución idempotente posterior validó el flujo completo usando únicamente
> `GITEA_TOKEN` (0 assets subidos, 9/9 SHA-256 OK).

### Variables de entorno

| Variable | Obligatoria | Descripción |
|---|---|---|
| `GITEA_TOKEN` | **Sí** | Token de Gitea. Nunca se imprime. |
| `GITEA_URL` | No | Base de Gitea. Por defecto `http://operiasystems.tail8276b5.ts.net:3000`. |
| `GITEA_USER` | No | Usuario del token. Si falta se resuelve con `GET /api/v1/user`. |
| `GITHUB_TOKEN` | No | Si falta se usa `gh api`. |

### Uso

```bash
# Windows PowerShell: cargar el token desde la variable de usuario, sin imprimirlo
$env:GITEA_TOKEN = [Environment]::GetEnvironmentVariable('GITEA_TOKEN','User')

# Plan sin cambios remotos
node scripts/mirror-release-to-gitea.mjs --tag v1.2.0 --dry-run

# Réplica real + verificación
node scripts/mirror-release-to-gitea.mjs --tag v1.2.0
```

Opciones completas: `node scripts/mirror-release-to-gitea.mjs --help`.

### Qué hace

1. Lee el release de GitHub (`gh api` o `GITHUB_TOKEN`).
2. Descarga los assets a `dist-mirror/<tag>/` (ignorado por Git). Si un asset ya existe
   con tamaño y SHA-256 correctos, lo reutiliza.
3. Compara cada SHA-256 con:
   - el `digest` que publica la API de GitHub (preferente), y
   - `dist-local/<tag>/SHA256SUMS.txt` o `dist-local/SHA256SUMS.txt` si el asset figura ahí.
4. Crea el release en Gitea si no existe (si existe, lo reutiliza).
5. Sube solo los assets que faltan. Si un asset existe con **tamaño distinto**, aborta:
   para reemplazarlo hay que usar `--force` de forma explícita.
6. Descarga cada asset desde Gitea y compara su **SHA-256** con el de GitHub. Si la
   verificación falla, el script termina con código 1.

### Salida y códigos de retorno

| Código | Significado |
|---|---|
| `0` | Réplica completa y verificada |
| `1` | Error de red, API, integridad o verificación |
| `2` | Uso incorrecto o falta `GITEA_TOKEN` |

### Notas

- **Nunca imprime el token** ni cabeceras de autorización.
- La URL de descarga se normaliza contra `--gitea-url`: si el `ROOT_URL` de Gitea apunta
  a un hostname distinto (p. ej. `operiasystems.local`), la verificación usa la misma base
  con la que se accede a la API.
- `dist-mirror/` está en `.gitignore`: son descargas temporales, no artefactos del repo.
- Para releases nuevos, el flujo completo es: tag → workflow de GitHub → `--dry-run` →
  réplica real → comprobar el resumen `N/N OK (SHA-256)`.
