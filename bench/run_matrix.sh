#!/usr/bin/env bash
# Start one server, run every workload against it, stop it. Results go to bench/results/.
# Usage (from the repo folder):  bash bench/run_matrix.sh mini|vllm MODEL
set -euo pipefail
engine=${1:?mini or vllm}
model=${2:?model name}
tag="$engine-$(basename "$model")"
port=8000
mkdir -p bench/results

if [ "$engine" = mini ]; then
  python -m mini_vllm --model "$model" --port $port > "$tag.log" 2>&1 &
else
  python -m vllm.entrypoints.openai.api_server --model "$model" --dtype half \
    --max-num-seqs 8 --max-model-len 2048 --port $port > "$tag.log" 2>&1 &
fi
server=$!
trap 'kill $server 2>/dev/null; wait $server 2>/dev/null || true' EXIT

for _ in $(seq 180); do   # wait up to 15 minutes
  curl -sf "http://127.0.0.1:$port/health" > /dev/null && break
  kill -0 $server 2>/dev/null || { echo "server stopped:"; tail -30 "$tag.log"; exit 1; }
  sleep 5
done

run() {  # workload, concurrency list
  python bench/bench_client.py --url "http://127.0.0.1:$port" --model "$model" --name "$tag" \
    --ignore-eos --workload "$1" --concurrency $2 --json "bench/results/$tag-$1.json"
}
run short  "1 8 32 64 128"
run long   "8 32"
run shared "8 32"
