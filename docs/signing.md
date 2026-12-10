# Firma de código (macOS / Windows)

> **Estado a 2026-12-10:** los builds se publican **sin firmar**. No hay secretos de firma
> configurados, el updater está desactivado y `tauri.conf.json` no contiene ninguna identidad
> fija. Este documento describe el cableado condicional ya preparado y el procurement necesario
> para activarlo.

---

## Estado actual y decisión

### Estado

- La firma está **cableada en CI** de forma condicional a secretos (`release.yml` +
  `scripts/ci/prepare-signing.sh`).
- Está **validada build-only** (`publish=false`, run `48647416608`, 2026-12-10): los artefactos
  se generan sin firmar y la release no se toca.
- Está **inactiva**: no hay secretos de firma configurados.

### Decisión (2026-12-10)

**No comprar certificados de firma por ahora.** AutoCommit se distribuye como herramienta para
desarrolladores técnicos, que saben abrir aplicaciones sin firma:

- **macOS:** clic derecho sobre la app → **Abrir** (Gatekeeper).
- **Windows:** SmartScreen → **Más información** → **Ejecutar de todos modos**.

**Coste evitado:** ~**220 USD/año** (Apple Developer Program 99 USD + Azure Artifact Signing
~120 USD).

**Condición de revisión:** reconsiderar la firma si AutoCommit pasa a ser un producto
público/venta o si la tasa de abandono por las advertencias de Gatekeeper/SmartScreen es alta.

**Nota:** la infraestructura ya está lista. Solo falta que el operador añada los secretos
descritos en este documento para activar la firma; no hay que cambiar código ni CI.

---

## 1. Cómo funciona el cableado condicional

`release.yml` ejecuta `scripts/ci/prepare-signing.sh` antes del build. El script aplica una
regla **todo-o-nada**:

- Si el juego completo de secretos de una plataforma está presente, exporta el entorno de firma
  o genera un `--config` temporal.
- Si falta **cualquier** pieza, no exporta nada y el build sigue sin firmar, exactamente como
  antes.
- Nunca imprime valores de secretos.

| Plataforma | Juego completo requerido | Qué hace el script |
|---|---|---|
| macOS | `APPLE_CERTIFICATE` + `APPLE_CERTIFICATE_PASSWORD` + triplete Apple ID **o** triplete API key | Exporta el certificado y las credenciales de notarización a `$GITHUB_ENV` |
| Windows (Azure) | `AZURE_CLIENT_ID` + `AZURE_CLIENT_SECRET` + `AZURE_TENANT_ID` + endpoint/cuenta/perfil | Genera un `signCommand` temporal y `TAURI_BUILD_ARGS` |
| Windows (PFX legacy) | `WINDOWS_CERTIFICATE` + `WINDOWS_CERTIFICATE_PASSWORD` | Marca `WINDOWS_SIGNING_MODE=pfx`; un step PowerShell importa el PFX y genera el `--config` |
| Linux | — | No-op |

Precedencia en Windows: si Azure está completo, gana sobre PFX. Si ninguno está completo, no se
pasa `--config` y el build queda sin firmar.

**Importante:** `tauri.conf.json` **no** contiene `signingIdentity`, `certificateThumbprint` ni
`signCommand` fijos. Si se pusieran ahí, Tauri intentaría firmar siempre y el build fallaría en
cuanto no hubiera certificado. La configuración de firma se genera en
`src-tauri/tauri.signing.conf.json` (ignorado por Git) solo cuando hay secretos completos.

---

## 2. macOS

### Certificate

- **Apple Developer Program**: **99 USD/año**. La cuenta gratuita no permite notarizar.
- Certificado necesario: **Developer ID Application** (para distribuir fuera del App Store).
  `Apple Distribution` es para App Store.
- Solo el **Account Holder** puede crear certificados Developer ID. Se genera una CSR desde un
  Mac, se sube a Certificates, IDs & Profiles y se descarga el `.cer`.
- Exportar el certificado y su clave privada como `.p12` desde Keychain Access.
- Convertir a base64 de una línea:

  ```bash
  openssl base64 -A -in certificate.p12 -out certificate-base64.txt
  ```

- Alta de cuenta: 24-48 h típicas; una organización puede tardar más por el número **D-U-N-S**.

### Notarización

Es **obligatoria** con Developer ID Application. Tauri la ejecuta automáticamente después de
firmar cuando detecta credenciales. Sin notarización, Gatekeeper sigue bloqueando la app.

Dos métodos, excluyentes entre sí:

| Método | Secretos | Notas |
|---|---|---|
| Apple ID | `APPLE_ID`, `APPLE_PASSWORD`, `APPLE_TEAM_ID` | `APPLE_PASSWORD` debe ser un **app-specific password** |
| App Store Connect API key | `APPLE_API_ISSUER`, `APPLE_API_KEY`, `APPLE_API_KEY_P8` | `APPLE_API_KEY` es el Key ID; `APPLE_API_KEY_P8` es el **contenido** del `.p8`; el script lo escribe en `RUNNER_TEMP` y exporta `APPLE_API_KEY_PATH` |

Secretos opcionales:

- `APPLE_SIGNING_IDENTITY`: si se omite, Tauri la infiere del certificado importado.
- `APPLE_PROVIDER_SHORT_NAME`: solo si la cuenta Apple ID está asociada a varios equipos.

### Configuración ya aplicada

`tauri.conf.json` declara explícitamente:

```json
"macOS": {
  "hardenedRuntime": true,
  "minimumSystemVersion": "10.13"
}
```

`hardenedRuntime` ya era el valor por defecto de la CLI 2.12.3; explicitarlo documenta la
intención. **No hay entitlements**: esta app no está sandboxed y no se ha identificado una
capacidad que los requiera. Añadir un entitlements solo si una función concreta lo exige.

---

## 3. Windows

### Por qué no se recomienda un PFX nuevo

Desde el **1 de junio de 2023**, la CA/B Forum exige que la clave privada de certificados
**OV y EV** resida en un módulo hardware FIPS 140-2 Level 2 / CC EAL4+ (token USB, HSM o cloud
HSM). **Un PFX exportable nuevo ya no es válido**; el flujo PFX solo sirve para certificados
emitidos antes de esa fecha.

Además, desde 2024 **EV ya no otorga reputación instantánea en SmartScreen**: OV y EV construyen
reputación igual. EV solo es necesario para drivers / Microsoft Hardware Program.

### Opción recomendada: Azure Artifact Signing

Antes llamado Azure Trusted Signing. Firma con clave en HSM de Microsoft, sin token físico y
apto para CI.

| Concepto | Valor |
|---|---|
| Coste | **9,99 USD/mes** Basic (5.000 firmas/mes) ≈ **120 USD/año** + suscripción Azure; Premium 99,99 USD/mes |
| Requisitos | Cuenta Azure, registro del proveedor, validación de identidad, cuenta y certificate profile |
| Elegibilidad | Organizaciones en UE/UK/EE.UU. y otros países; individuos solo EE.UU./Canadá (según el quickstart de Microsoft; confirmar) |
| Plazo | Validación de identidad: 1-5 días laborables (estimado) |
| CLI | `artifact-signing-cli` **0.12.0** (`cargo install artifact-signing-cli --version 0.12.0`; versión fijada, actualizar de forma deliberada) |

Secretos y variables:

| Nombre | Tipo | Contenido |
|---|---|---|
| `AZURE_CLIENT_ID` | secreto | App Registration client ID |
| `AZURE_CLIENT_SECRET` | secreto | Client secret |
| `AZURE_TENANT_ID` | secreto | Tenant ID |
| `AZURE_ARTIFACT_SIGNING_ENDPOINT` | variable | Endpoint, p. ej. `https://wus2.codesigning.azure.net` |
| `AZURE_ARTIFACT_SIGNING_ACCOUNT` | variable | Nombre de la cuenta de Artifact Signing |
| `AZURE_ARTIFACT_SIGNING_PROFILE` | variable | Certificate profile |

El script genera un `signCommand` equivalente a:

```text
artifact-signing-cli -e <endpoint> -a <account> -c <profile> -d AutoCommit %1
```

### Alternativa legacy: PFX (solo certificados pre-2023-06-01)

| Nombre | Tipo | Contenido |
|---|---|---|
| `WINDOWS_CERTIFICATE` | secreto | PFX en base64 (`certutil -encode certificate.pfx base64cert.txt`) |
| `WINDOWS_CERTIFICATE_PASSWORD` | secreto | Password de exportación del PFX |
| `WINDOWS_TIMESTAMP_URL` | variable | Opcional; por defecto `http://timestamp.digicert.com` |

**`WINDOWS_CERTIFICATE` no es una variable de Tauri.** Es una convención del workflow: el step
PowerShell decodifica el PFX, lo importa en `Cert:\CurrentUser\My`, obtiene el thumbprint y
genera un `--config` con `certificateThumbprint`, `digestAlgorithm: sha256` y `timestampUrl`.
Tauri firma después con `signtool /sha1 <thumbprint>`.

### Alternativa cloud HSM (DigiCert KeyLocker, SSL.com eSigner, Sectigo)

- Certificado OV ≈ 200-500 USD/año; EV ≈ 400-700 USD/año; el servicio cloud HSM se cobra aparte.
- SSL.com eSigner: EV desde ≈ 249 USD/año + tarifa eSigner (tier según volumen).
- Se integran con `bundle.windows.signCommand` y su CLI/action; los secretos dependen del
  proveedor (usuario/password/TOTP, API key, etc.).
- Un token USB físico **no** es usable en runners hosted de GitHub; haría falta un runner
  self-hosted con el token conectado.

### Timestamp y digest

- `digestAlgorithm`: `sha256`.
- `timestampUrl`: obligatorio en la práctica; sin timestamp, la firma caduca cuando caduca el
  certificado. El valor por defecto del script es `http://timestamp.digicert.com`; se puede
  sobrescribir con la variable `WINDOWS_TIMESTAMP_URL`.
- Azure Artifact Signing gestiona el timestamp del servicio; no se configura `timestampUrl` en
  ese camino.

---

## 4. Updater (fuera de alcance)

El updater de Tauri es **independiente** de la firma OS y **no está activado**:

- No hay `bundle.createUpdaterArtifacts` (default `false`).
- No hay `plugins.updater` ni `tauri-plugin-updater`.
- No hay `latest.json` en los releases.
- No existe `TAURI_SIGNING_PRIVATE_KEY` / `TAURI_SIGNING_PRIVATE_KEY_PASSWORD`.

Para activarlo en el futuro hará falta: generar un par de claves (`tauri signer generate`),
guardar la privada y su password como secretos, publicar la pública en `plugins.updater.pubkey`,
añadir el plugin y `createUpdaterArtifacts: true`. Si se activa sin la clave privada, el build
falla. **No se toca en este cambio.**

---

## 5. Activación y verificación

1. El operador añade los secretos/variables en GitHub (nunca en el repo).
2. No hace falta cambiar workflow ni configuración: las guardas detectan el juego completo.
3. Lanzar el release (tag o `workflow_dispatch`, fuera de esta tarea local).
4. Verificar macOS:

   ```bash
   codesign -dv --verbose=4 AutoCommit.app
   spctl -a -vv AutoCommit.app
   xcrun stapler validate AutoCommit.app
   ```

5. Verificar Windows:

   ```powershell
   Get-AuthenticodeSignature .\AutoCommit_1.2.0_x64-setup.exe | Format-List
   ```

   Debe mostrar `Status: Valid` y `SignerCertificate` de Operia.

### Validación sin publicar

`workflow_dispatch` acepta el input `publish` (default `true`). Las validaciones deben usar
**`publish=false`**: ejecuta `tauri build` + `actions/upload-artifact`, **no** ejecuta
`tauri-action` y **no** toca ninguna release. `publish=true` queda reservado para releases
reales.

> **Incidente 2026-12-10:** un dispatch de prueba con `publish=true` (run `48641640538`)
> reemplazó los assets Windows de `v1.2.0` porque `tauri-action` borra los assets con el
> mismo nombre. Se restauraron los originales desde `dist-local/v1.2.0/`:
> `be2fef7f…` (`.exe`) y `d610252f…` (`.msi`); el release conservó ID y fechas.
> Regla permanente: **validaciones siempre `publish=false`**.

La validación build-only sin secretos se ejecutó el 2026-12-10 con `publish=false` (run
`48647416608`): artifact `autocommit-windows-v1.2.0` con los dos instaladores Windows
`NotSigned`, release `v1.2.0` intacta (9 assets, mismos digests). La prueba con certificados
reales sigue pendiente hasta que el operador los aporte y autorice el release.

---

## 6. Rollback y rotación

| Situación | Acción |
|---|---|
| Se quiere volver a builds sin firmar | Eliminar los secretos de firma; la guarda no exporta nada y el build sigue |
| Certificado comprometido | Revocar en Apple/CA/Azure, eliminar secretos, rotar y volver a firmar |
| Certificado caduca | Renovar; el PFX cambia de thumbprint (el config se genera dinámicamente) |
| Notarización rechazada | Revisar credenciales/team; Tauri falla o avisa según el caso |
| Firma rompe un release | Quitar secretos, re-ejecutar para obtener artefactos sin firmar y investigar |

El overlay `src-tauri/tauri.signing.conf.json` se genera solo cuando hay secretos completos,
está en `.gitignore` y se pasa como `--config` relativo; no se commitea. El `.p8` de macOS se
escribe en `RUNNER_TEMP` y desaparece con el runner.

---

## 7. Seguridad

- Los secretos solo los introduce el operador; nunca se imprimen ni se commitean.
- `GITHUB_TOKEN` es el único secreto que usa el workflow hoy; no hay secretos de firma.
- Usar principios de mínimo privilegio en la App Registration de Azure y rotar credenciales.
- No reutilizar el PFX/certificado fuera de CI.
- Cualquier cambio de secretos debe ir acompañado de re-verificación de identidad y remotos.

---

## 8. Costes orientativos (2026-12)

| Plataforma | Opción | Coste/año |
|---|---|---|
| macOS | Apple Developer Program + Developer ID Application | **99 USD** |
| Windows | Azure Artifact Signing Basic | **≈120 USD** + Azure |
| Windows | OV + cloud HSM | ≈200-500 USD + servicio |
| Windows | EV + cloud HSM | ≈400-700 USD + servicio |
| Windows | SSL.com eSigner (EV) | ≈249 USD + tarifa eSigner |
| Linux | No aplica | 0 |
| Updater | Clave Tauri | 0 |

> Precios de referencia; confirmar con Apple/Microsoft/proveedor antes de comprar. Los
> certificados públicos se renuevan periódicamente y el coste anual efectivo puede variar.

---

## 9. Referencias

- Tauri v2 — macOS code signing: <https://v2.tauri.app/distribute/sign/macos/>
- Tauri v2 — Windows code signing: <https://v2.tauri.app/distribute/sign/windows/>
- CLI 2.12.3 — `crates/tauri-cli/ENVIRONMENT_VARIABLES.md`
- Apple Developer Program: <https://developer.apple.com/programs/>
- Azure Artifact Signing: <https://azure.microsoft.com/en-us/pricing/details/trusted-signing/>
- CA/B Forum — requisitos de clave hardware para code signing (junio 2023)
