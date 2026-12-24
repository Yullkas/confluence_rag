#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
base="$HOME/confluence-lora-2507"
service=confluence-rag-models-qwen-8b-1
launch() {
    docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/tmp/hf \
        -e HF_HUB_OFFLINE=1 -e PYTHONPATH=/work/packages:/work -w /work \
        -e PYTORCH_ALLOC_CONF=expandable_segments:True -e HF_HUB_DISABLE_PROGRESS_BARS=1 \
        --entrypoint python3 --network none --gpus all \
        -v "$base/packages:/work/packages:ro" -v "$base/models:/work/models:ro" \
        -v "$PWD/experiments:/work/experiments:ro" -v "$PWD/data:/work/data:ro" \
        -v "$PWD/run:/work/run" vllm/vllm-openai:v0.27.1 -u -m experiments.lora.pilot "$@"
}
restore() {
    echo "Restoring 8B"
    docker start "$service"
    for _ in {1..120}; do
        if curl -fs --max-time 3 http://127.0.0.1:8003/health && curl -fs --max-time 3 http://127.0.0.1:8002/health; then
            echo "Both services ready"
            return 0
        fi
        sleep 4
    done
    echo "Service health check failed" >&2
    return 1
}
mkdir -p run
test -z "$(ls -A run)"
if [[ "$1" == "--check" ]]; then
    launch --check
    exit
fi
test "$1" = "--one-epoch"
test "$(docker inspect --format '{{.State.Health.Status}}' "$service")" = healthy
curl -fsS --max-time 5 http://127.0.0.1:8002/health
trap restore EXIT
docker stop -t 45 "$service"
nvidia-smi --query-gpu=name,memory.free --format=csv
launch --epochs 1 --rank 8 --lr 0.00005
echo "Experiment finished"
