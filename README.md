<div align="center">

<img src="docs/static/images/hero.png" alt="SkillLens — From Raw Experience to Skill Consumption" width="900"/>

[![Project Page](https://img.shields.io/badge/🌐_Project_Page-SkillLens-2563eb?style=for-the-badge)](https://microsoft.github.io/SkillLens/)
[![arXiv](https://img.shields.io/badge/📄_arXiv-2605.23899-b31b1b?style=for-the-badge)](https://arxiv.org/abs/2605.23899)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10+-3776ab?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)

</div>

## ✨ Overview

<p align="center">
  <img src="docs/static/images/overview.png" alt="SkillLens overview" width="820"/>
</p>

**Skill***Lens* is a framework for systematically studying *model-generated agent skills* across their full lifecycle: **experience generation → skill extraction → skill consumption**. It is built to answer the core question:

> *What makes model-generated skills actually useful to a target model, and what drives skill utility across the experience → extraction → consumption lifecycle?*

The framework provides:

- 🧪 **Unified trajectory loading** across five agent benchmarks (SWE-bench, ALFWorld, SpreadsheetBench, BFCL v4, SEAL-0)
- ⚙️ **Two extraction methods** — `sequential` (single-pass baseline) and `parallel` (per-trajectory mode extraction + hierarchical merge, the primary method in the paper)
- 🚀 **Unified inference CLI** (`skilllens infer`) that runs any benchmark with or without skill injection
- 📊 **Reproducible evaluation pipeline** for *Extraction Efficacy* and *Target Evolvability* metrics


## 🚀 Quick Start

```bash
# 1. Clone & install
git clone https://github.com/microsoft/SkillLens.git && cd SkillLens
conda create -n skilllens python=3.10 -y && conda activate skilllens
pip install -e ".[all]"

# 2. Configure your LLM provider
cp .env.example .env
# Edit .env — set OPENAI_API_KEY, or AZURE_OPENAI_ENDPOINT + (AZURE_OPENAI_API_KEY | AZURE_CLIENT_ID)

# 3. Pick a benchmark and run the 4-stage pipeline (ALFWorld as example)
bash scripts/setup_alfworld.sh                                  # one-time data setup

# (a) Raw experience generation
python -m skilllens infer --benchmark alfworld --model gpt-5.4 \
    --num-rounds 1 --workers 16

# (b) Schema normalization (raw → unified Trajectory)
python -m skilllens convert \
    --trajectory-dir inference_output/alfworld/<run-dir> \
    --benchmark alfworld --model-name gpt-5.4 \
    -o data/experience_pool/alfworld/my_pool.json

# (c) Skill extraction
python -m skilllens extract \
    -c configs/examples/alfworld_parallel.yaml \
    -i data/experience_pool/alfworld/my_pool.json \
    -o extraction_output/alfworld_parallel/

# (d) Skill consumption
SKILL=$(find extraction_output/alfworld_parallel -name skill_set.json | head -1)
python -m skilllens infer --benchmark alfworld --model gpt-5.4 \
    --num-rounds 1 --workers 16 --skill-set "$SKILL"
```

Per-benchmark prerequisites (data downloads, sandboxes, tool servers) live in each benchmark's README — see the [table below](#-benchmarks).


## 🧩 Pipeline

SkillLens organizes every experiment as **four stages**. Each stage has a corresponding CLI subcommand.

| Stage | Subcommand | What it does |
|------|-----------|--------------|
| **1. Raw experience generation** | `skilllens infer` | Runs the agent on the benchmark and writes raw trajectories. |
| **2. Schema normalization** | `skilllens convert` | Converts raw runner outputs into the unified `Trajectory` JSON schema. |
| **3. Skill extraction** | `skilllens extract` | Distills the experience pool into a `skill_set.json` (sequential or parallel method). |
| **4. Skill consumption** | `skilllens infer --skill-set` | Re-runs the target model on the same benchmark with the extracted skills injected. |


## 📚 Benchmarks

SkillLens ships integrations for five benchmarks. Each one has its own README with the exact prerequisites and step-by-step commands.

| Benchmark | Domain | Details |
|-----------|--------|---------|
| **ALFWorld** | Text-based household navigation | [`skilllens/benchmarks/alfworld/README.md`](skilllens/benchmarks/alfworld/README.md) |
| **BFCL v4** | Multi-turn function calling | [`skilllens/benchmarks/bfcl/README.md`](skilllens/benchmarks/bfcl/README.md) |
| **SEAL-0** | Web-research agent (LiteResearcher) | [`skilllens/benchmarks/seal0/README.md`](skilllens/benchmarks/seal0/README.md) |
| **SpreadsheetBench** | Excel manipulation in a sandboxed Jupyter kernel | [`skilllens/benchmarks/spreadsheetbench/README.md`](skilllens/benchmarks/spreadsheetbench/README.md) |
| **SWE-bench Verified** | GitHub bug fixing inside per-task containers | [`skilllens/benchmarks/swebench/README.md`](skilllens/benchmarks/swebench/README.md) |

For all benchmarks, the held-out test split is committed under `data/test_pool/<benchmark>/`.

### Fixed SearchQA workflow

Run `python -m skilllens.searchqa --check` from this checkout to verify the 400 train, 200 validation and 1,400 test IDs offline. The default data directory is `../SkillOpt/data/searchqa_split`. Use `--split-dir` or `SEARCHQA_SPLIT_DIR` to point to the same three JSON files elsewhere. The runner and scorer use only SkillLens code.

After installing the normal SkillLens dependencies and configuring the model, the full workflow is:

```bash
python -m skilllens.searchqa --output runs/searchqa-original
```

SkillLens answers the train questions without a skill, converts all scored responses to trajectories, and uses the SEAL-0 parallel **extraction configuration** (all trajectories, groups of 10, one skill of up to 3,000 characters). The frozen skill is evaluated once on validation and once on test. Each split writes `results.jsonl` and `eval_summary.json` with EM and token F1 over all items. The default is GPT-5.4 on Azure. To use a chat-completions endpoint configure `OPENAI_BASE_URL` and `OPENAI_API_KEY`, then add `--provider openai --api-style chat --target-model MODEL --extract-model MODEL`.

For the fixed SearchQA comparison, export `OPENAI_COMPATIBLE_BASE_URL`, `OPENAI_COMPATIBLE_API_KEY`, and `OPENAI_COMPATIBLE_MODEL` to use the same Chat Completions deployment for answering and skill extraction. Set `TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072` and `OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072` for the two output budgets. Set `SKILLOPT_WORKERS=24` for train/dev/test answering. The parallel extraction settings still come from the original SEAL-0 YAML.

The fixed benchmark runner applies `REASONING_EFFORT` to both answering and skill extraction.
Leave it unset to use the YAML value (`medium` in `seal0_parallel.yaml`).
For `z-ai/glm-5.3-flash` on gateways that reject `medium`, run `export REASONING_EFFORT=""`
before launching to omit the Chat Completions field and use the gateway default.
This does not disable thinking. A nonempty value such as `high` is sent as supplied.
Run `unset REASONING_EFFORT` to restore the YAML setting for future launches.

#### CPU tmux run (2026-11-24, original baseline)

Run this block in Bash on `ssh cpu` with `OPENAI_COMPATIBLE_API_KEY` supplied in the environment. The private tmux server inherits the key. The command reserves a fresh result directory and records the checked-out commit and process exit status. For a repeat, choose a fresh run label in both occurrences of `20261124-r1`.

```bash
# CPU tmux launch (20261124-r1)
(
  set -eu
  : "${OPENAI_COMPATIBLE_API_KEY:?Supply the TokenHub API key in the CPU shell}"
  export OPENAI_COMPATIBLE_API_KEY
  repo=/mnt/sdd3/xuancheng/code/github/SkillLens
  session=sq-original-skilllens
  root="$HOME/searchqa-original-runs/20261124-r1/skilllens"
  if tmux -L "$session" list-sessions >/dev/null 2>&1; then
    echo "The dedicated tmux server $session is already running" >&2
    exit 1
  fi
  mkdir -p "$(dirname "$root")"
  mkdir "$root"
  tmux -L "$session" new-session -d -s "$session" -c "$repo" bash -c '
    set -u
    root="$HOME/searchqa-original-runs/20261124-r1/skilllens"
    exec >"$root/console.log" 2>&1
    export OPENAI_COMPATIBLE_BASE_URL=https://tokenhub.sensetime.com/v1
    export OPENAI_COMPATIBLE_MODEL=deepseek-v4.1-flash-1017/huoshan_L/sfc
    export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
    export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
    export SKILLOPT_WORKERS=24
    printf "Started %s | SkillLens %s | model %s | answer workers %s\n" "$(date -Is)" "$(git rev-parse HEAD)" "$OPENAI_COMPATIBLE_MODEL" "$SKILLOPT_WORKERS"
    "$HOME/miniconda3/envs/rdagent/bin/python" -B -u -m skilllens.searchqa \
      --split-dir /mnt/sdd3/xuancheng/code/github/SkillOpt/data/searchqa_split \
      --extract-config configs/examples/seal0_parallel.yaml \
      --provider openai --api-style chat --workers "$SKILLOPT_WORKERS" \
      --target-model "$OPENAI_COMPATIBLE_MODEL" --extract-model "$OPENAI_COMPATIBLE_MODEL" \
      --output "$root/results"
    rc=$?
    printf "%s\n" "$rc" > "$root/exit_code"
    exit "$rc"
  '
)
```

Inspect the session with `tmux -L sq-original-skilllens ls` and follow `$HOME/searchqa-original-runs/20261124-r1/skilllens/console.log`. The extractor uses the native SEAL-0 YAML (`temperature=1`, medium reasoning effort, all 400 trajectories in one batch, map concurrency 32, merge groups of 10, up to three modes per trajectory, one skill of up to 3,000 characters). The frozen skill's validation and test metrics are in `results/val/eval_summary.json` and `results/test/eval_summary.json`.


### Fixed TriviaQA, HotpotQA and BIRD

The fixed runner also takes `--benchmark triviaqa`, `hotpotqa` or `bird`.
The default remains `searchqa`. On the CPU server the runner reads
`../SkillOpt/data/<benchmark>_split/{train,val,test}/items.json` relative to this
checkout. Each split is checked against its ordered ID fingerprint. Override
the data location with `--split-dir` or the benchmark's own environment
variable, e.g. `TRIVIAQA_SPLIT_DIR`. The same model, role budgets and answer
worker settings used above apply to all four tasks.

| Task | Train / dev / test | Reported metric |
|---|---|---|
| TriviaQA | 1,600 / 200 / 1,000 | EM and token F1 over all reference answers |
| HotpotQA | 1,600 / 200 / 1,000 | Answer EM and token F1 on the supplied passages |
| BIRD | 834 / 200 / 500 | SQLite execution accuracy (EX) |

From the SkillLens repository root, use a fresh output path for each run:

```bash
python -m skilllens.searchqa --benchmark triviaqa --check
python -m skilllens.searchqa --benchmark triviaqa --output runs/triviaqa-original
python -m skilllens.searchqa --benchmark hotpotqa --output runs/hotpotqa-original
python -m skilllens.searchqa --benchmark bird --output runs/bird-original
```

For BIRD, `--db-root` or `BIRD_DB_ROOT` selects the database directory. The
CPU default is `../bird-text-to-sql-260820/data_dev/dev_databases`. BIRD's
`--check` verifies all required database files before any model call. The
answering model receives the complete stored prompt. The scorer executes the
extracted SQL and reference SQL on the same read-only database under one
deadline and compares sets of result rows. The shared timeout defaults to
30 seconds per question. Set `BIRD_SQL_TIMEOUT=300` to allow five minutes in
train, validation and test. The runner prints the effective timeout and
requires a positive finite number of seconds. A syntax error, timeout
or differing result counts as zero. Each phase writes `results.jsonl` and
`eval_summary.json`; BIRD reports EX, model request errors and SQL errors
separately. Extraction uses only training trajectories, with EX as the reward
and SQL execution feedback. The frozen skill is evaluated on dev and test.

For any fixed benchmark, set `LLM_TRACE_DIR=runs/bird-original/traces` to
append one JSON line per successful API response to `target.jsonl` (answering)
or `optimizer.jsonl` (extraction), including retries after invalid JSON and
every tool round. Tracing is off by default. Use a private directory per run.
Traces contain the full prompts, answers, any returned reasoning, tool calls
and provider token usage. Responses API summaries are stored separately.

## ⚙️ Configuration

YAML configs (`configs/example.yaml`, `configs/examples/*.yaml`) describe each extraction run:

```yaml
llm:
  provider: "azure"            # openai | azure | vllm | gemini
  model: "gpt-5.4"

input:
  path: "data/experience_pool/alfworld/gpt54_baseline.json"
  benchmark: "alfworld"

extraction:
  method: "parallel"           # sequential | parallel
  batch_size: 0                # 0 = all trajectories in one batch
  merge_group_size: 10
  max_concurrency: 32
  max_skills: 1
  max_skill_chars: 3000
  include_feedback: true
  max_modes_per_trajectory: 3
```

For Azure: set `AZURE_OPENAI_ENDPOINT` + (`AZURE_OPENAI_API_KEY` or `AZURE_CLIENT_ID` for Managed Identity) in `.env`. For per-model endpoint routing, set `AZURE_DEPLOYMENT_MAP` to a JSON dict mapping model name → `{endpoint, api_version}`.


## 📄 Citation

If you find SkillLens useful in your research, please cite:

```bibtex
@article{huang2026skilllens,
  title         = {From Raw Experience to Skill Consumption: A Systematic Study of Model-Generated Agent Skills},
  author        = {Zisu Huang and Jingwen Xu and Yifan Yang and Ziyang Gong and Qihao Yang and Muzhao Tian and Xiaohua Wang and Changze Lv and Xuemei Gao and Qi Dai and Bei Liu and Kai Qiu and Xue Yang and Dongdong Chen and Xiaoqing Zheng and Chong Luo},
  year          = {2026},
  journal       = {arXiv preprint arXiv:2605.23899},
  eprint        = {2605.23899},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2605.23899}
}
```


## 🤝 Contributing

This project welcomes contributions and suggestions. Most contributions require you to agree to a Contributor License Agreement (CLA) declaring that you have the right to, and actually do, grant us the rights to use your contribution. For details, visit [https://cla.opensource.microsoft.com](https://cla.opensource.microsoft.com).

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/). For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

## 📬 Support & Security

- **Support:** see [SUPPORT.md](SUPPORT.md)
- **Reporting security issues:** see [SECURITY.md](SECURITY.md)

## 📜 License

This project is released under the [MIT License](LICENSE).

## ™️ Trademarks

This project may contain trademarks or logos for projects, products, or services. Authorized use of Microsoft trademarks or logos is subject to and must follow [Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/en-us/legal/intellectualproperty/trademarks/usage/general). Use of Microsoft trademarks or logos in modified versions of this project must not cause confusion or imply Microsoft sponsorship. Any use of third-party trademarks or logos are subject to those third-party's policies.
