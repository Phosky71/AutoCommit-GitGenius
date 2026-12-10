#requires -Version 7.0
<#
.SYNOPSIS
    Imports a legacy Windows code-signing PFX and writes a Tauri config overlay.

.DESCRIPTION
    Only runs when the workflow guard (prepare-signing.sh) has set
    WINDOWS_SIGNING_MODE=pfx. The PFX must have been issued before 2023-06-01;
    certificates issued after that date are hardware-bound and cannot be
    exported as a PFX.

    The generated config lives in RUNNER_TEMP and is passed to tauri-action via
    TAURI_BUILD_ARGS. Nothing is written into the repository.
#>

$ErrorActionPreference = 'Stop'

if ([string]::IsNullOrWhiteSpace($env:WINDOWS_CERTIFICATE) -or
    [string]::IsNullOrWhiteSpace($env:WINDOWS_CERTIFICATE_PASSWORD)) {
    Write-Host '[signing] Windows PFX secrets missing; skipping.'
    exit 0
}

$tempDirectory = Join-Path $env:RUNNER_TEMP 'autocommit-signing'
New-Item -ItemType Directory -Force -Path $tempDirectory | Out-Null
$pfxPath = Join-Path $tempDirectory 'certificate.pfx'

try {
    $base64 = $env:WINDOWS_CERTIFICATE -replace '\s', ''
    [IO.File]::WriteAllBytes($pfxPath, [Convert]::FromBase64String($base64))

    $securePassword = ConvertTo-SecureString -String $env:WINDOWS_CERTIFICATE_PASSWORD -Force -AsPlainText
    $imported = Import-PfxCertificate -FilePath $pfxPath -CertStoreLocation Cert:\CurrentUser\My -Password $securePassword
    $certificate = $imported | Where-Object { $_.HasPrivateKey } | Select-Object -First 1

    if (-not $certificate) {
        throw 'The PFX did not contain a certificate with a private key.'
    }
}
finally {
    Remove-Item $pfxPath -Force -ErrorAction SilentlyContinue
}

$timestampUrl = if ([string]::IsNullOrWhiteSpace($env:WINDOWS_TIMESTAMP_URL)) {
    'http://timestamp.digicert.com'
}
else {
    $env:WINDOWS_TIMESTAMP_URL
}

$configPath = Join-Path $env:GITHUB_WORKSPACE 'src-tauri\tauri.signing.conf.json'
$config = @{
    bundle = @{
        windows = @{
            certificateThumbprint = $certificate.Thumbprint
            digestAlgorithm       = 'sha256'
            timestampUrl          = $timestampUrl
        }
    }
}

$json = $config | ConvertTo-Json -Depth 6
[IO.File]::WriteAllText($configPath, "$json`n", [Text.UTF8Encoding]::new($false))

$envLine = "TAURI_BUILD_ARGS=--config src-tauri/tauri.signing.conf.json`n"
[IO.File]::AppendAllText($env:GITHUB_ENV, $envLine, [Text.UTF8Encoding]::new($false))

$shortThumbprint = $certificate.Thumbprint.Substring(0, 8)
Write-Host "[signing] PFX imported; thumbprint $shortThumbprint...; config written."
