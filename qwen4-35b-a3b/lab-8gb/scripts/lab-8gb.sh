#!/bin/bash
# lab-8gb.sh: 8 GB lab, 2026-12-21. Each config tries expert caches from large to small and keeps the first that starts.
# Holds gpu-lease lab-8gb for the whole batch.
set -u
cd /data/bench; M=/mnt/storage/LLM/qwen4
Q2=$M/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf; Q4=$M/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
UP="-c 16384 -np 1 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -t 6 --load-mode mmap --lazy-mode on -ot per_layer_token_embd.weight=CPU --n-cpu-moe 40"
MTP="--spec-type draft-mtp -md $M/mtp-Qwen4-35B-A3B-Q4_K.gguf -ngld 99 --spec-draft-n-max 2"
BEL="-c 16384 -b 512 -ub 512 -ngl 99 -np 1 -t 6 -fa on -ctk q4_0 -ctv q4_0 -kvu --load-mode mmap --lazy-mode on --cache-ram 0 --no-warmup --fit off --moe-cache-cpu-share 0 --prefill-ubatch 2048 --n-cpu-moe 40 -ot per_layer_token_embd.weight=CPU"
D2="--spec-type draft-dflash2 -md $M/Qwen4-35B-A3B-DFlash2-MXFP4.gguf -ngld 99 -ctkd bf16 -ctvd bf16 --spec-draft-n-ubatch 64 --spec-draft-n-max 7 --spec-draft-n-min 1 --spec-draft-p-min 0 --spec-draft-adaptive --spec-verify batched --cuda-graph-min-free-mib 96"
gpu-lease acquire lab-8gb || exit 1
trap 'pkill -x llama-server; pkill -x bel-server; gpu-lease release lab-8gb' EXIT
fit() { # fit <label> <eng> <model> "<caches>" <args...>
  local L=$1 E=$2 MODEL=$3 CS=$4; shift 4
  for c in $CS; do
    echo "== $L cache $c"
    if MAIN=$MODEL ./run.sh $E $L-c$c 3 "$@" --moe-cache-mib $c 2>&1 | tail -3 | tee /data/bench/logs/lab-last.txt | grep -q "VRAM max"; then cat /data/bench/logs/lab-last.txt; return 0; fi
    cat /data/bench/logs/lab-last.txt; sleep 3
  done
  echo "== $L: nothing fit"
}
fit L01-up-q2-ub2048 up $Q2 "4500 4000 3500 3000" $UP -b 2048 -ub 2048
fit L02-up-q2-ub4096 up $Q2 "4000 3500 3000 2500" $UP -b 4096 -ub 4096
fit L03-up-q2-mtp up $Q2 "4000 3500 3000 2500 2000" $UP $MTP
fit L04-up-q4-ub2048 up $Q4 "4500 4000 3500 3000" $UP -b 2048 -ub 2048
fit L05-bel-q2 bel $Q2 "5500 5000 4500 4000 3500" $BEL
fit L06-bel-q2-d2 bel $Q2 "5000 4500 4000 3500 3000 2500" $BEL $D2
fit L07-bel-q4 bel $Q4 "5000 4500 4000 3500" $BEL
fit L08-bel-q4-d2 bel $Q4 "4500 4000 3500 3000 2500" $BEL $D2
echo LAB_DONE
