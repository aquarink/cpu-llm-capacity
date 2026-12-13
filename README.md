# cpu-llm-capacity-planning

Benchmark harness, raw data, and analysis scripts for an empirical study on **serving LLMs on CPU-only infrastructure**: concurrency tuning (`NUM_PARALLEL`) and capacity planning under a *time-to-first-token* (TTFT) service-level objective (SLO).

This repository provides reproducibility materials for the paper *"Serving Large Language Models (LLMs) on CPU-Only Infrastructure: An Empirical Study of Concurrency Tuning and Capacity Planning"* (manuscript in preparation).

## Overview

Many organizations operate **CPU** servers without GPU accelerators. This study measures:

1. **Single-stream decode rate** across five open-weight 2B–8B models.
2. **The impact of a single runtime concurrency parameter** (`NUM_PARALLEL`) on aggregate throughput and latency (before vs. after).
3. **Throughput saturation** from 1 to 32 concurrent requests, translated into concurrent-user capacity rules under a target TTFT SLO.

Key finding: raising `NUM_PARALLEL` from 1 → 4 (with no additional hardware) increases 8-user throughput by 3.1–3.4× and cuts TTFT by ~5×; aggregate throughput plateaus right at concurrency = `NUM_PARALLEL`.

## Test Environment

| Component | Specification |
|---|---|
| CPU | 2× Intel Xeon Gold 5218 (32 physical cores / 64 threads total), AVX-512 + AVX512_VNNI, no AMX |
| GPU | None (no accelerator) |
| VM | 32 vCPU, 23 GiB RAM |
| Runtime | Ollama 0.30.11 (`llama.cpp` backend), OpenAI-compatible gateway (AnythingLLM) |
| Models | `gemma2:2b`, `qwen2.5:3b`, `llama3.2:3b`, `phi4-mini` (~3.8B), `llama3.1:8b` — all 4-bit quantized (Q4) |

## Repository Structure

```
scripts/
  llmbench.py      # benchmark harness (Python standard library, no dependencies)
  make_figs.py     # generates Figures 1–5 from CSV files
  model_stats.py   # summary statistics for model characterization
data/
  bench-before-np1.csv       # NUM_PARALLEL=1 (baseline)
  bench-after-np4.csv        # NUM_PARALLEL=4 (tuned)
  bench-saturation-np4.csv   # concurrency sweep 1–32, 3 repetitions
  bench-models-single.csv    # 5-model characterization, c=1, 5 repetitions
  bench-models-llama32.csv   # llama3.2 characterization (c=1)
figures/
  fig1..fig5 .png
```

## Reproduction

**Prerequisites:** Python 3 (no external dependencies), Ollama running locally, and the target models already pulled (`ollama pull`).

The harness sends streaming requests directly to the local runtime (`http://127.0.0.1:11434/api/generate`) and records per-batch metrics: aggregate throughput (tok/s), per-request decode rate, TTFT, and p50/max latency.

```bash
python3 scripts/llmbench.py <model1,model2,...> <c1,c2,...> [num_predict] [reps] [label]
```

Commands used to generate each CSV:

```bash
# Baseline (server NUM_PARALLEL=1)
python3 scripts/llmbench.py llama3.1:8b,qwen2.5:3b 1,2,4,8 64 1 before-np1

# Tuned (server NUM_PARALLEL=4)
python3 scripts/llmbench.py llama3.1:8b,qwen2.5:3b 1,2,4,8 64 1 after-np4

# Saturation sweep (3 repetitions)
python3 scripts/llmbench.py llama3.1:8b,qwen2.5:3b 1,2,4,8,16,32 64 3 saturation-np4

# 5-model characterization (c=1, 5 repetitions)
python3 scripts/llmbench.py gemma2:2b,qwen2.5:3b,phi4-mini,llama3.1:8b 1 64 5 models-single
```

> `num_predict` (output length) fixes the per-request decode workload for fair comparisons; it is **independent** of `NUM_PARALLEL`, which controls the number of parallel requests handled by the runtime.

Generate figures from the CSV files:

```bash
python3 scripts/make_figs.py     # check/adjust CSV paths at the top of the script if needed
```

## Runtime Configuration (Ollama Environment Variables)

The **tuned** configuration uses:

```
OLLAMA_NUM_PARALLEL=4        # primary capacity lever (baseline = 1)
OLLAMA_NUM_THREADS=16
OLLAMA_KEEP_ALIVE=24h        # keep models loaded (avoid cold starts)
OLLAMA_MAX_LOADED_MODELS=3
OLLAMA_FLASH_ATTENTION=1
OLLAMA_KV_CACHE_TYPE=q8_0
OLLAMA_HOST=127.0.0.1        # loopback only (not 0.0.0.0) for security
```

## Data Dictionary (CSV Columns)

| Column | Description |
|---|---|
| `model` | Model name |
| `concurrency` | Number of concurrent requests (`c`) |
| `num_predict` | Output length per request (tokens) |
| `ok` / `fail` | Number of succeeded / failed requests |
| `wall_s` | Batch wall-clock time (seconds) |
| `agg_tok_s` | Aggregate throughput (tokens/second) |
| `per_req_tok_s` | Mean per-request decode rate (tokens/second) |
| `ttft_s` | Mean time-to-first-token (seconds) |
| `lat_p50_s` / `lat_max_s` | Median / maximum latency (seconds) |
| `rep` / `label` | Repetition index / experiment label |

## License

- **Code** (`scripts/`): MIT License (see `LICENSE`).
- **Data & figures** (`data/`, `figures/`): CC BY 4.0 — free to reuse with attribution.

## Citation

Manuscript in preparation. Citation details will be added upon publication.
