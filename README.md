# lab-tests

Raw data, scripts and methods behind the hands-on tests published on [The Good Setup](https://thegoodsetup.com).
Every number in an article should be traceable to a file here.

| Test | Article | Folder |
|---|---|---|
| Qwen4 35B-A3B on a 16 GB and an 8 GB card, and a 16 GB Mac mini (Ollama, llama.cpp, Betelgeuse, Magnitude) | [Qwen4 Q4 vs Q8, Ubuntu vs Windows](https://thegoodsetup.com/guides/qwen4-q4-vs-q8-ubuntu-vs-windows/) | [qwen4-35b-a3b](qwen4-35b-a3b/) |

## Layout of a test folder
- `README.md`: setup, method, results table and the exact commands.
- `scripts/`: the benchmark and accuracy scripts as they ran (`bench2.py` speed, `accuracy.py` 30-task suite, `run.sh` wrappers).
- `results/`: one JSON per run (every answer and timing) and one `.gpu.csv` per run (VRAM MiB, power W, once a second).

Models and engine builds are not included; the README of each test names the exact versions and commits.

## License
Scripts: [MIT](LICENSE). Data and documentation: [CC BY 4.0](LICENSE-DATA.md); credit "The Good Setup (thegoodsetup.com)".
