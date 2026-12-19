# Qwen4 35B-A3B on a home PC: Ollama, llama.cpp, Betelgeuse and Magnitude

How fast Qwen4 35B-A3B (a mixture-of-experts model with about 3B active parameters) runs on consumer hardware,
and whether the faster setups still answer correctly. Tested in December 2026.
Article: [Qwen4 Q4 vs Q8, Ubuntu vs Windows](https://thegoodsetup.com/guides/qwen4-q4-vs-q8-ubuntu-vs-windows/).

## Hardware
| Machine | GPU | CPU | RAM | OS |
|---|---|---|---|---|
| 16 GB PC (main) | RTX 4070 Ti SUPER, 16 GB | Ryzen 7 5700X3D | 128 GB DDR4-3600 | Ubuntu |
| 8 GB PC | RTX 3060 Ti, 8 GB | Ryzen 5 5600X | 32 GB | Ubuntu (model on an NTFS NVMe) |
| Mac mini | M4, 16 GB unified memory | M4 | 16 GB | macOS 27.2.1 (model on a USB SSD) |

## Model and engines
- Model: Unsloth `Qwen4-35B-A3B-UD-IQ4_XS` (20.5 GB, plus an 11.5 GB per-layer-embedding shard kept in RAM), SHA-256 checked.
- MTP drafter: Unsloth `mtp-Qwen4-35B-A3B-Q4_K`. DFlash2 drafter: `Qwen4-35B-A3B-DFlash2-MXFP4`.
- llama.cpp built from source for SM89 (b8cf501 on the 16 GB PC, e06355a on the 8 GB PC, e922afc with Metal on the Mac).
- Betelgeuse v0.10.1 (14e996a), built from source. Magnitude 0.3.40.
- Baseline: Ollama 0.40.23 with the official Q4 model, from our first test.

## Method
- **Speed** (`scripts/bench2.py`): 8 tasks (short and long prose in English and Spanish, code, maths, and reading a
  4,162-token document), over the OpenAI-compatible API, temperature 0, seed 7, 16,384-token window.
  Speed = completion tokens ÷ time from first to last token, measured the same way for every engine (it agrees with
  the server's own timings within 1 %). 3 rounds; we report the median of rounds 2–3.
- **Accuracy** (`scripts/accuracy.py`): 30 tasks with one right answer: 15 Python functions run against test cases
  (expected values checked against reference implementations) and 15 maths and logic problems. Thinking off.
- At temperature 0 a setup gives the same answer every round, so 3 rounds of the speed test are one sample per task.
  That's why the 30-task suite is the accuracy verdict.
- VRAM and power were logged once a second with `nvidia-smi` (`results/*.gpu.csv`).

## Results: 16 GB PC
Tokens per second while writing (median), and reading speed.

| Run | Setup | Median | Prose | Code + maths | Reading | VRAM |
|---|---|---|---|---|---|---|
| — | Ollama, defaults (baseline) | 74 | — | — | 329 | 15.5 GB |
| F1 | llama.cpp, `--n-cpu-moe 10` | 98 | 97 | 98 | 1,473 | 15.7 GB |
| F2 | llama.cpp + MTP, `--n-cpu-moe 14` | 125 | 96 | 125 | 1,155 | 15.7 GB |
| G5 | **llama.cpp + expert cache 11,000 MiB + MTP** | **154** | 106–139 | 163 | 1,349 | 15.9 GB |
| F3 | Betelgeuse, expert cache 6,000 MiB, no drafter | 110 | 110 | 110 | 1,837 | 15.1 GB |
| F4 | Betelgeuse + DFlash2, batched verification, cache 2,800 MiB | 158 | 115 | 184 | 2,087 | 12.3 GB |
| F5 | **F4 with cache 6,000 MiB** | **208** | 132 | 255 | 2,038 | 15.5 GB |
| F6 | F5 with sequential (exact) verification | 103 | 99 | 105 | — | 15.5 GB |
| M2 | Magnitude, no drafter | 107 | 103 | 111 | — | 15.5 GB |
| M1 | Magnitude, built-in MTP | 106 | 95 | 107 | — | 15.5 GB |
| M3 | Magnitude + its DFlash2 | 157 | 98 | 223 | — | 15.5 GB |

Drafter acceptance: F2 66 %, F4 52 %, F5 61 %.

Expert cache sweep (llama.cpp, `--n-cpu-moe 40`): cache 9,000 MiB without MTP 96 t/s (12.2 GB);
cache 8,000 MiB + MTP 127 t/s (12.9 GB); cache 11,000 MiB + MTP 154 t/s (15.9 GB).
With `--n-cpu-moe 20` or `10` the cache didn't fit (out of memory).

### Accuracy (30 tasks)
| Run | Setup | Right | Time for the 30 |
|---|---|---|---|
| A1 | llama.cpp `--n-cpu-moe 10` | 30/30 | 51 s |
| A2 | llama.cpp + MTP | 30/30 | 40 s |
| A9 | llama.cpp + expert cache 11,000 MiB + MTP | 30/30 | 30 s |
| A3 | Betelgeuse, no drafter | 30/30 | 43 s |
| A5 | Betelgeuse + DFlash2, batched | 30/30 | 22 s |
| A6 | Betelgeuse + DFlash2, sequential | 30/30 | 44 s |
| A7 | Magnitude, no drafter | 29/30 | 88 s |
| A8 | Magnitude + DFlash2 | 28/30 | 21 s |

The one task that failed across setups (an ISBN check-digit function) also flipped with and without a drafter,
so we found no measurable accuracy cost from drafting. In the 8-task speed test, F4 and F5 got that same function
wrong in 2 and 3 of 3 rounds, and Magnitude's drafters in 2 of 3.

## Results: 8 GB PC (llama.cpp e06355a, one round)
| Setup | Writing | VRAM |
|---|---|---|
| `--n-cpu-moe 40` | 46–48 t/s | 2.8 GB |
| `--n-cpu-moe 34` | 51–52 t/s | 5.3 GB |
| `--n-cpu-moe 40` + cache 3,000 MiB | 47–64 t/s | 5.8 GB |
| **`--n-cpu-moe 40` + cache 4,500 MiB** | **61–77 t/s** | 7.3 GB |
| cache 2,000 MiB + MTP | 48–55 t/s | 6.5 GB |
| cache 3,500 MiB + MTP | out of memory | — |

Accuracy: 29/30 with all experts in RAM (103 s), 30/30 with the 4,500 MiB cache (70 s).
Flags: `-c 16384 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -t 6 --load-mode mmap --lazy-mode on -ot per_layer_token_embd.weight=CPU`.

## Results: Mac mini M4, 16 GB (one round)
| Setup | Writing | Reading 4,162 tokens | Right |
|---|---|---|---|
| llama.cpp, all on GPU (default) | never ready in 15 min (model larger than the Metal working set) | — | — |
| llama.cpp IQ4_XS, `--n-cpu-moe 40` | 4–6 t/s | 292 s | 8/8 |
| llama.cpp IQ3_XXS (17.2 GB), `--n-cpu-moe 40` | 6–11 t/s | 266 s | 8/8 |
| Magnitude, no drafter (streams experts from the SSD) | 7–15 t/s | 19 s | 8/8; 30/30 in the suite |
| Magnitude, built-in MTP | 6–12 t/s | — | code task wrong |

## Commands (16 GB PC)
Shared: `-m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --jinja`

- **F1**: `llama-server … -c 16384 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -t 8 -np 1 -ot per_layer_token_embd.weight=CPU --n-cpu-moe 10`
- **F2**: F1 with `--n-cpu-moe 14 --spec-type draft-mtp -md mtp-Qwen4-35B-A3B-Q4_K.gguf -ngld 99 --spec-draft-n-max 2`
- **G5**: F1 with `--n-cpu-moe 40 --moe-cache-mib 11000 --load-mode mmap --lazy-mode on` plus the MTP flags of F2
- **F3**: `bel-server … -c 16384 -b 512 -ub 512 -ngl 99 -np 1 -t 6 -fa on -ctk q4_0 -ctv q4_0 -kvu --load-mode none --lazy-mode on --cache-ram 0 --no-warmup --fit off --moe-cache-cpu-share 0 --prefill-ubatch 2048 --n-cpu-moe 25 -ot 'blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU' --moe-cache-mib 6000`
- **F4/F5**: F3 with `--spec-type draft-dflash2 -md Qwen4-35B-A3B-DFlash2-MXFP4.gguf -ngld 99 -ctkd bf16 -ctvd bf16 --spec-draft-n-ubatch 64 --spec-draft-n-max 7 --spec-draft-n-min 1 --spec-draft-p-min 0 --spec-draft-adaptive --spec-verify batched --cuda-graph-min-free-mib 96` (F4: `--moe-cache-mib 2800`)
- **F6**: F5 with `--spec-verify sequential`

## What didn't work
- DFlash2 on stock llama.cpp (no adaptive width): prose got slower (55 t/s).
- Betelgeuse + MTP aborted with `GGML_ASSERT … h_nextn device buffer`.
- Magnitude rejected the Betelgeuse and Unsloth DFlash drafters (unknown `dflash.logit_scale`).

## Files
- `scripts/bench2.py`: speed test. `scripts/accuracy.py`: 30-task suite. `scripts/context.txt`: the document for the reading task.
- `scripts/run.sh` and `scripts/runacc.sh`: start a server, run a test, log VRAM, stop it. `acc-all.sh` and `cache-sweep.sh`: the batches we ran.
- `results/gpu1/`: the 16 GB PC. `results/gpu2/`: the 8 GB PC (`g2-*` speed runs, `acc-G1`/`acc-G2` accuracy).
  `results/mac/`: the Mac mini. File names start with the run label (F1, G5, A9…).
  On the 8 GB PC the same scripts ran with llama.cpp built in `/data/llama.cpp`.
