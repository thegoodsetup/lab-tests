#!/bin/bash
Q=${Q:-/data/qwen4-bench}; cd $Q; M=$Q/models
C="-c 16384 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -t 8 -np 1 -ot per_layer_token_embd.weight=CPU"
BASE="-c 16384 -b 512 -ub 512 -ngl 99 -np 1 -t 6 -fa on -ctk q4_0 -ctv q4_0 -kvu --load-mode none --lazy-mode on --cache-ram 0 --no-warmup --fit off --moe-cache-cpu-share 0 --prefill-ubatch 2048 --n-cpu-moe 25"
OT='blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU'
D2="--spec-type draft-dflash2 -md $M/Qwen4-35B-A3B-DFlash2-MXFP4.gguf -ngld 99 -ctkd bf16 -ctvd bf16 --spec-draft-n-ubatch 64 --spec-draft-n-max 7 --spec-draft-n-min 1 --spec-draft-p-min 0"
./runacc.sh up A1-up-n10 0 $C --n-cpu-moe 10
./runacc.sh up A2-up-mtp 0 $C --n-cpu-moe 14 --spec-type draft-mtp -md $M/mtp-Qwen4-35B-A3B-Q4_K.gguf -ngld 99 --spec-draft-n-max 2
./runacc.sh bel A3-bel-plain 0 $BASE -ot "$OT" --moe-cache-mib 6000
./runacc.sh bel A5-bel-batched 0 $BASE -ot "$OT" --moe-cache-mib 6000 $D2 --spec-draft-adaptive --spec-verify batched --cuda-graph-min-free-mib 96
./runacc.sh bel A6-bel-seq 0 $BASE -ot "$OT" --moe-cache-mib 6000 $D2 --spec-verify sequential --cuda-graph-min-free-mib 96
echo ALL-DONE
