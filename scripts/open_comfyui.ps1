param(
    [string]$Url = "",
    [switch]$Watch,
    [switch]$Sync,
    [switch]$Status
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = Join-Path $ProjectRoot "src"

if ($Sync) {
    & python -m colab_comfyui.cli sync
    exit $LASTEXITCODE
}

if ($Status) {
    & python -m colab_comfyui.cli status
    exit $LASTEXITCODE
}

$cliArgs = @("-m", "colab_comfyui.cli", "open")
if ($Url) {
    $cliArgs += @("--url", $Url)
}
if ($Watch) {
    $cliArgs += "--watch"
}

& python @cliArgs
exit $LASTEXITCODE
