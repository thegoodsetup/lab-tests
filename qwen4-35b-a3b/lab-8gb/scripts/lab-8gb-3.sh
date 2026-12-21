#!/bin/bash
# lab-8gb-3.sh: third batch, after lab-8gb-2.sh. Betelgeuse 2-bit + DFlash2 with a bigger cache, then the 30-task suite.
set -u
cd /data/bench; M=/mnt/storage/LLM/qwen4
Q2=$M/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
UP="-c 16384 -np 1 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -t 6 --load-mode mmap --lazy-mode on -ot per_layer_token_embd.weight=CPU --n-cpu-moe 40"
MTP="--spec-type draft-mtp -md $M/mtp-Qwen4-35B-A3B-Q4_K.gguf -ngld 99 --spec-draft-n-max 2"
BEL="-c 16384 -b 512 -ub 512 -ngl 99 -np 1 -t 6 -fa on -ctk q4_0 -ctv q4_0 -kvu --load-mode mmap --lazy-mode on --cache-ram 0 --no-warmup --fit off --moe-cache-cpu-share 0 --prefill-ubatch 2048 --n-cpu-moe 40 -ot per_layer_token_embd.weight=CPU"
D2="--spec-type draft-dflash2 -md $M/Qwen4-35B-A3B-DFlash2-MXFP4.gguf -ngld 99 -ctkd bf16 -ctvd bf16 --spec-draft-n-ubatch 64 --spec-draft-n-max 7 --spec-draft-n-min 1 --spec-draft-p-min 0 --spec-draft-adaptive --spec-verify batched --cuda-graph-min-free-mib 96"
while pgrep -f "lab-8gb-2.sh" | grep -qv $$; do sleep 20; done
gpu-lease acquire lab-8gb || exit 1
trap 'pkill -x llama-server; pkill -x bel-server; gpu-lease release lab-8gb' EXIT
fit() { local L=$1 E=$2 MODEL=$3 CS=$4; shift 4
  for c in $CS; do echo "== $L cache $c"
    if MAIN=$MODEL ./run.sh $E $L-c$c 3 "$@" --moe-cache-mib $c 2>&1 | tail -3 | tee logs/lab-last.txt | grep -q "VRAM max"; then cat logs/lab-last.txt; return 0; fi
    cat logs/lab-last.txt; sleep 3; done; echo "== $L: nothing fit"; }
fit L12-bel-q2-d2 bel $Q2 "6000 5500" $BEL $D2
echo "== ACC L03"; MAIN=$Q2 ./runacc.sh up A-L03-up-q2-mtp 0 $UP $MTP --moe-cache-mib 3500 2>&1 | tail -3
echo "== ACC L06"; MAIN=$Q2 ./runacc.sh bel A-L06-bel-q2-d2 0 $BEL $D2 --moe-cache-mib 5000 2>&1 | tail -3
echo LAB3_DONE
