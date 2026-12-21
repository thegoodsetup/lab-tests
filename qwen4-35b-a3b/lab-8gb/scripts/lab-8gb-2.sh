#!/bin/bash
# lab-8gb-2.sh: second batch, after lab-8gb.sh. MTP with bigger prefill batches, then accuracy of the candidates.
set -u
cd /data/bench; M=/mnt/storage/LLM/qwen4
Q2=$M/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf; Q4=$M/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
UP="-c 16384 -np 1 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -t 6 --load-mode mmap --lazy-mode on -ot per_layer_token_embd.weight=CPU --n-cpu-moe 40"
MTP="--spec-type draft-mtp -md $M/mtp-Qwen4-35B-A3B-Q4_K.gguf -ngld 99 --spec-draft-n-max 2"
while pgrep -f lab-8gb.sh >/dev/null; do sleep 20; done
gpu-lease acquire lab-8gb || exit 1
trap 'pkill -x llama-server; pkill -x bel-server; gpu-lease release lab-8gb' EXIT
fit() { local L=$1 E=$2 MODEL=$3 CS=$4; shift 4
  for c in $CS; do echo "== $L cache $c"
    if MAIN=$MODEL ./run.sh $E $L-c$c 3 "$@" --moe-cache-mib $c 2>&1 | tail -3 | tee logs/lab-last.txt | grep -q "VRAM max"; then cat logs/lab-last.txt; return 0; fi
    cat logs/lab-last.txt; sleep 3; done; echo "== $L: nothing fit"; }
fit L09-up-q2-mtp-ub2048 up $Q2 "3500 3000 2500 2000" $UP $MTP -b 2048 -ub 2048
fit L10-up-q2-mtp-n3 up $Q2 "3500 3000" $UP --spec-type draft-mtp -md $M/mtp-Qwen4-35B-A3B-Q4_K.gguf -ngld 99 --spec-draft-n-max 3
fit L11-up-q4-mtp up $Q4 "3500 3000 2500 2000" $UP $MTP
echo LAB2_DONE
