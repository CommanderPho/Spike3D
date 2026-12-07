#Requires -Version 5.1
<#
.SYNOPSIS
  Launch VectorCraft with a loopback --control server and shared auth token file.

.DESCRIPTION
  Starts VectorCraft 0.25.1+ with --control / --control-token-file so
  vectorcraft_scripting discover_instances / connect_first can authenticate.

  Sets process-scoped VECTORCRAFT_CONTROL_PORT and VECTORCRAFT_CONTROL_TOKEN_FILE
  (visible to this process and children). Dot-source to keep them in your shell:

    . ".\Launch VectorCraft with Control.ps1"

.PARAMETER Port
  Control port (default 7979).

.PARAMETER TokenFile
  Path for the 64-hex control token file. Created by VectorCraft if missing.

.PARAMETER ExePath
  Path to vectorcraft.exe (default: Program Files install).

.PARAMETER NewInstance
  Pass --new-instance even if VectorCraft is already running.

.PARAMETER PersistEnv
  Also write VECTORCRAFT_CONTROL_PORT / VECTORCRAFT_CONTROL_TOKEN_FILE to the User environment.

.PARAMETER PassThru
  Return the Start-Process process object.

.PARAMETER File
  Optional document path(s) to open.

.EXAMPLE
  .\Launch VectorCraft with Control.ps1

.EXAMPLE
  . ".\Launch VectorCraft with Control.ps1" -PersistEnv
  # then in Python: connect_first()
#>
[CmdletBinding()]
param(
    [int] $Port = 7979,
    [string] $TokenFile = (Join-Path $env:USERPROFILE '.vectorcraft-control-token'),
    [string] $ExePath = 'C:\Program Files\VectorCraft\vectorcraft.exe',
    [switch] $NewInstance,
    [switch] $PersistEnv,
    [switch] $PassThru,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $File
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if (-not (Test-Path -LiteralPath $ExePath)) {
    throw "vectorcraft.exe not found at '$ExePath'. Pass -ExePath to the installed binary."
}

$tokenDir = Split-Path -Parent $TokenFile
if ($tokenDir -and -not (Test-Path -LiteralPath $tokenDir)) {
    New-Item -ItemType Directory -Path $tokenDir -Force | Out-Null
}

$env:VECTORCRAFT_CONTROL_PORT = [string]$Port
$env:VECTORCRAFT_CONTROL_TOKEN_FILE = $TokenFile
Remove-Item Env:VECTORCRAFT_CONTROL_TOKEN -ErrorAction SilentlyContinue

if ($PersistEnv) {
    [Environment]::SetEnvironmentVariable('VECTORCRAFT_CONTROL_PORT', [string]$Port, 'User')
    [Environment]::SetEnvironmentVariable('VECTORCRAFT_CONTROL_TOKEN_FILE', $TokenFile, 'User')
    [Environment]::SetEnvironmentVariable('VECTORCRAFT_CONTROL_TOKEN', $null, 'User')
}

$argList = [System.Collections.Generic.List[string]]::new()
$argList.Add('--control')
$argList.Add([string]$Port)
$argList.Add('--control-token-file')
$argList.Add($TokenFile)
if ($NewInstance) {
    $argList.Add('--new-instance')
}
foreach ($path in @($File)) {
    if ([string]::IsNullOrWhiteSpace($path)) { continue }
    $argList.Add((Resolve-Path -LiteralPath $path).Path)
}

Write-Host "Launching VectorCraft control on 127.0.0.1:$Port"
Write-Host "  exe:        $ExePath"
Write-Host "  token file: $TokenFile"
Write-Host "  env:        VECTORCRAFT_CONTROL_PORT=$Port"
Write-Host "              VECTORCRAFT_CONTROL_TOKEN_FILE=$TokenFile"
if ($PersistEnv) {
    Write-Host "  persisted User env vars for new terminals/kernels."
} else {
    Write-Host "  Tip: dot-source this script, or use -PersistEnv, so notebooks see the token file env."
}

$proc = Start-Process -FilePath $ExePath -ArgumentList $argList -PassThru
if ($PassThru) {
    return $proc
}
