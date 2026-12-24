param([switch]$Cpu)

$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$server = Join-Path $projectRoot '.local/llama-cpp/windows-cuda/llama-server.exe'
$model = Join-Path $projectRoot '.local/models/Qwen3-Embedding-8B-Q8_0.gguf'

if (!(Test-Path -LiteralPath $server -PathType Leaf)) {
    throw "Extract the llama.cpp Windows CUDA release to $(Split-Path -Parent $server)."
}
if (!(Test-Path -LiteralPath $model -PathType Leaf)) {
    throw "Download the Qwen GGUF model to $model."
}

$deviceOptions = if ($Cpu) {
    @('--n-gpu-layers', '0', '--threads', '6')
} else {
    @('--device', 'CUDA0', '--n-gpu-layers', 'all')
}

& $server --model $model --alias qwen3-embedding-8b-q8_0 `
    --host 127.0.0.1 --port 8001 --embedding --pooling last `
    @deviceOptions --ctx-size 1024 `
    --batch-size 1024 --ubatch-size 1024 --parallel 1
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
