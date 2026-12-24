#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

case "${1:-}" in
  embeddings)
    llama_server=${LLAMA_SERVER:-$(command -v llama-server || true)}
    if [[ -z "$llama_server" && -d "$project_dir/.local/llama-cpp" ]]; then
      llama_server=$(find "$project_dir/.local/llama-cpp" -type f -name llama-server -print -quit)
    fi
    model=${EMBEDDING_GGUF:-$HOME/qwen-embedding/models/Qwen3-Embedding-8B-Q8_0.gguf}
    if [[ ! -x "$llama_server" || ! -r "$model" ]]; then
      echo 'Укажите LLAMA_SERVER и EMBEDDING_GGUF с путями к серверу и GGUF-файлу.' >&2
      exit 1
    fi
    exec "$llama_server" --model "$model" --alias qwen3-embedding-8b-q8_0 \
      --host 127.0.0.1 --port 8001 --embedding --pooling last --n-gpu-layers 0 \
      --ctx-size 1024 --batch-size 1024 --ubatch-size 1024 --parallel 1 \
      --threads "${EMBEDDING_CPU_THREADS:-6}"
    ;;
  generation|generation-epoch-1)
    vllm=${VLLM_BIN:-$HOME/qwen-embedding/.venv/bin/vllm}
    weights=Qwen3-4B-Instruct-2507-FP8
    gpu_fraction=0.65
    extra=()
    if [[ "$1" == generation-epoch-1 ]]; then
      weights=Qwen3-4B-Instruct-2507
      gpu_fraction=0.81
      adapter=${QWEN_LORA_DIR:-$project_dir/.local/lora/server/run/epoch-1}
      if [[ ! -s "$adapter/adapter_config.json" || ! -s "$adapter/adapter_model.safetensors" ]]; then
        echo 'Укажите QWEN_LORA_DIR с адаптером первой эпохи.' >&2
        exit 1
      fi
      extra=(--enable-lora --max-loras=1 --max-lora-rank=8
             --lora-modules "Qwen3-4B-LoRA-epoch-1=$adapter" --enforce-eager --disable-uvicorn-access-log)
    fi
    model=${GENERATION_MODEL_PATH:-$project_dir/.local/models/$weights}
    if [[ ! -x "$vllm" ]]; then
      echo 'Укажите VLLM_BIN с путём к установленному vLLM для CUDA.' >&2
      exit 1
    fi
    if [[ ! -r "$model/config.json" ]]; then
      echo 'Скачайте генератор или укажите GENERATION_MODEL_PATH с путём к локальным весам.' >&2
      exit 1
    fi
    if [[ -n "${WSL_DISTRO_NAME:-}" ]]; then
      # В vLLM 0.27.1 новый обработчик требует недоступную в WSL2 память UVA.
      export VLLM_USE_V2_MODEL_RUNNER="${VLLM_USE_V2_MODEL_RUNNER:-0}"
    fi
    # Сэмплер PyTorch работает без компилятора CUDA Toolkit.
    export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
    exec "$vllm" serve "$model" --served-model-name Qwen/Qwen3-4B-Instruct-2507 \
      --host 127.0.0.1 --port 8002 --max-model-len 5120 --max-num-seqs 2 \
      --gpu-memory-utilization "${GENERATION_GPU_UTILIZATION:-$gpu_fraction}" "${extra[@]}"
    ;;
  *)
    echo "Использование: bash $0 {embeddings|generation|generation-epoch-1}" >&2
    exit 2
    ;;
esac
