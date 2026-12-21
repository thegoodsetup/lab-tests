#!/bin/bash
# run.sh <up|bel> <label> <runs> [server args...]: server on 127.0.0.1:8091, bench2, stop.
set -u
ENG=$1 LABEL=$2 RUNS=$3; shift 3
Q=/data/bench; M=/mnt/storage/LLM/qwen4
if [ "$ENG" = bel ]; then BIN=$HOME/.local/opt/betelgeuse/bin/bel-server; export LD_LIBRARY_PATH=$HOME/.local/opt/betelgeuse/lib:$HOME/.local/opt/betelgeuse/bin; else BIN=/data/llama.cpp/build/bin/llama-server; export LD_LIBRARY_PATH=/data/llama.cpp/build/bin; fi
LOG=$Q/logs/$LABEL.server.log
$BIN -m ${MAIN:-$M/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf} --ple $M/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --host 127.0.0.1 --port 8091 --jinja "$@" > $LOG 2>&1 &
PID=$!
for i in $(seq 900); do curl -sf http://127.0.0.1:8091/health >/dev/null && break; kill -0 $PID 2>/dev/null || { echo "SERVER DIED"; grep -i -E "error|alloc|memory" $LOG | tail -4; exit 1; }; sleep 1; done
echo "ready after ${i}s"
nvidia-smi --query-gpu=memory.used,power.draw --format=csv,noheader,nounits -l 1 > $Q/logs/$LABEL.gpu.csv & SMI=$!
python3 $Q/bench2.py http://127.0.0.1:8091 $LABEL $RUNS "$ENG $*"
kill $SMI; kill $PID; wait $PID 2>/dev/null
echo "VRAM max MiB: $(cut -d, -f1 $Q/logs/$LABEL.gpu.csv | sort -n | tail -1)"
