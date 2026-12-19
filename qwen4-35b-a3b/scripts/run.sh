#!/bin/bash
# run.sh <engine:up|bel> <label> <runs> [server args...]  -> starts the server on 127.0.0.1:8091, runs bench2, stops it.
set -u
ENG=$1 LABEL=$2 RUNS=$3; shift 3
Q=${Q:-/data/qwen4-bench}; M=$Q/models  # Q: folder with models/, src/ (llama.cpp and Betelgeuse builds) and these scripts
if [ "$ENG" = bel ]; then BIN=$Q/src/Betelgeuse/build/bin/bel-server; else BIN=$Q/src/llama.cpp/build/bin/llama-server; fi
export LD_LIBRARY_PATH=$(dirname $BIN):$Q/opt/lib
LOG=$Q/logs/$LABEL.server.log
$BIN -m $M/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple $M/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --host 127.0.0.1 --port 8091 --jinja "$@" > $LOG 2>&1 &
PID=$!
for i in $(seq 600); do curl -sf http://127.0.0.1:8091/health >/dev/null && break; kill -0 $PID 2>/dev/null || { echo "SERVER DIED"; tail -15 $LOG; exit 1; }; sleep 1; done
echo "ready after ${i}s"
nvidia-smi --query-gpu=memory.used,power.draw --format=csv,noheader,nounits -l 1 > $Q/logs/$LABEL.gpu.csv &
SMI=$!
python3 $Q/bench2.py http://127.0.0.1:8091 $LABEL $RUNS "$ENG $*" 2>&1 | tail -n +1
kill $SMI; kill $PID; wait $PID 2>/dev/null
echo "VRAM max MiB: $(cut -d, -f1 $Q/logs/$LABEL.gpu.csv | sort -n | tail -1)"
