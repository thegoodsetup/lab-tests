#!/bin/bash
# Expert cache on the 16 GB card: llama.cpp, same base flags as F1/F2.
Q=${Q:-/data/qwen4-bench}; cd $Q
B="-c 16384 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -t 8 -np 1 -ot per_layer_token_embd.weight=CPU --load-mode mmap --lazy-mode on"
MTP="--spec-type draft-mtp -md $Q/models/mtp-Qwen4-35B-A3B-Q4_K.gguf -ngld 99 --spec-draft-n-max 2"
./run.sh up G1-up-n40-c9000 1 $B --n-cpu-moe 40 --moe-cache-mib 9000
./run.sh up G2-up-n20-c5000 1 $B --n-cpu-moe 20 --moe-cache-mib 5000
./run.sh up G3-up-n10-c2500 1 $B --n-cpu-moe 10 --moe-cache-mib 2500
./run.sh up G4-up-n40-c8000-mtp 1 $B --n-cpu-moe 40 --moe-cache-mib 8000 $MTP
echo SWEEP DONE
