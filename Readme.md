<div align="center">

<img src="assets/logo.svg" alt="LLM Inference Ops logo" width="150">

# LLM Inference Ops

**A production style LLM serving stack on rented GPUs, built one phase at a time and measured at every step.**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](gateway/Dockerfile)
[![vLLM](https://img.shields.io/badge/vLLM-0.30.0%20%2F%200.34.0-30A2FF)](docker-compose.yml)
[![Model](https://img.shields.io/badge/model-Qwen2.5--7B--Instruct-6E56CF)](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
[![GPU](https://img.shields.io/badge/GPU-up%20to%204×%20RTX%205090-76B900?logo=nvidia&logoColor=white)](specification.md)
[![Kubernetes](https://img.shields.io/badge/Kubernetes-k3s%20%2B%20HAMi-326CE5?logo=kubernetes&logoColor=white)](scripts/setup_k3s.sh)
[![Autoscaling](https://img.shields.io/badge/autoscaling-KEDA-2A4D8F)](notebooks/07_gpu_slicing_hami.ipynb)
[![Observability](https://img.shields.io/badge/observability-Prometheus%20·%20Grafana%20·%20Jaeger-E6522C?logo=prometheus&logoColor=white)](observability/)
[![GPU spend](https://img.shields.io/badge/total%20GPU%20spend-~%2440-2EA44F)](specification.md)

[Results](#quick-summary) · [Architecture](#architecture) · [Phases](#phases) · [Repository](#repository) · [Run it](#running-it) · [Final report](notebooks/99_final_report.ipynb)

</div>

> profile → find the bottleneck → change one thing → benchmark → check quality → repeat

A small-scale version of a production LLM serving stack, built up one phase at a time and measured at every step: a CrewAI agent and load generators, an API gateway with guardrails ("harnesses"), NGINX, and vLLM on rented RTX 5090s, with Prometheus, Grafana and Jaeger on top. It starts with one request on one GPU, breaks a single GPU under load, tunes it, scales out to two and then four GPUs, and runs on Kubernetes with GPU sharing (HAMi) and autoscaling (KEDA). A November round (Phases 9 to 11) went back to what had failed: disaggregated prefill and decode, cache aware routing, and the FP8 KV cache.

The application isn't the point. The point is how an LLM system is run: getting requests in, generating tokens quickly and cheaply, and keeping it stable under load. **The notebooks are the proof**: every number in them is computed from the raw results in [`results/`](results/).

**Start here: [`notebooks/99_final_report.ipynb`](notebooks/99_final_report.ipynb)**

## Quick summary

Model: Qwen2.5-7B-Instruct on vLLM 0.30.0 (Phases 0 to 7) and 0.34.0 (Phases 9 to 11). Hardware: NVIDIA RTX 5090 (32 GB) on Vast.ai, one to four GPUs per session. Total GPU spend: about **$11** for Phases 0 to 8, about **$30** more for the November round.

| | Result |
|---|---|
| One request | **97 to 99.8% of the time is decode** (9.5 ms per token). The gateway, NGINX and HTTP add **under 3 ms** together |
| Breaking one GPU | Peaks at **5,951 output tokens/s** at 192 users. Breaks at 384 users because of vLLM's default cap of 256 running requests, not memory (KV cache 53% full). TTFT jumps from 0.5 s to 5.8 s, with zero errors |
| Tuning | **FP8 weights: +50% throughput** (8,662 tokens/s), tokens a third cheaper, **same eval score as BF16**. The FP8 KV cache (+22%) and a combined config (+99%) broke the model's answers and were rejected by the eval set |
| FP8 KV cache, fixed | Not clipping, not the kernel, not the scale: a **constant key offset in 3 of 28 layers** drowns the signal in FP8 rounding. Keeping those layers in BF16: **GSM8K 91.4% (BF16 cache 92.8%, broken 6.2%), +33% peak throughput, 1.72× KV capacity** |
| Harnesses | Bad requests rejected in **0.27 ms** (p50). Without them the model leaked a secret while refusing to reveal it, and spent 4 s of GPU time on requests that should never have reached it |
| Scaling out | **4 GPUs: 31,724 tokens/s, 3.99× one copy on the same machine** (2 GPUs: 2.02×), zero errors to 2,048 users. Least connections beat round robin by **~10× on tail latency**. Tensor parallel was **13× slower** than two copies on these GPUs (no NVLink or peer to peer). Failover lost only the requests in flight |
| Routing at 4 GPUs | Least connections had the most tokens/s at every load (TTFT p95 0.42 s at 512 users vs 3.8 s for round robin). Every cache based setup **silently fell back** to load or random routing, found from the router's own counters, so cache affinity is still untested |
| Disaggregated serving | vLLM 0.34.0 fixed the Phase 6 crash. On 2 GPUs without a direct link, 1 prefill + 1 decode server **lost ~60%** against two copies: the KV crossed a ~0.3 GB/s TCP link and one GPU did every prefill |
| Mooncake | Reloads an evicted long prompt **2.6× faster** than recomputing it. As a shared store over TCP under load, it cut throughput by up to two thirds |
| GPU sharing (HAMi) | A 7B and a 1.5B model on **one** GPU, each with a memory limit. Same cost per 7B token as a GPU each, with half the GPUs; the small model's TTFT went from 10 to 22 ms and stayed flat under load |
| Autoscaling (KEDA) | 1 → 2 → 1 vLLM pods on requests inside vLLM. A new pod takes **139 to 278 s** to be ready depending on the host. Scaling in dropped 32 streams (0.1%); with a `preStop` wait and a 180 s grace period, **0** |

**Recommended deployment on this hardware:** FP8 weights plus an FP8 KV cache with layers 0, 1 and 27 in BF16, one copy per GPU, NGINX with least connections, harnesses on, autoscaling on vLLM's queue, small models sharing a GPU through HAMi. Within an interactive SLO (TTFT p95 ≤ 0.5 s, ITL p50 ≤ 40 ms), one RTX 5090 serves **128 concurrent streams at ~8,000 output tokens/s, 2.5 to 4.6 cents per million output tokens**.

![The journey: throughput and cost within the SLO at each stage](notebooks/images/99_final_report/journey.png)

## Architecture

```mermaid
flowchart LR
    subgraph clients["Clients"]
        agent["CrewAI agent<br/>3 chained LLM calls per task"]
        locust["Locust load tests<br/>up to 384 users"]
    end

    subgraph box["Rented GPU VM · Vast.ai"]
        gw["API gateway · FastAPI<br/>auth · rate limits · token budgets<br/>prompt injection checks · time limits"]
        nginx["NGINX<br/>least connections · retries<br/>finds new servers by DNS"]
        subgraph gpus["RTX 5090 × 2"]
            v0["vLLM 0<br/>Qwen2.5 7B Instruct"]
            v1["vLLM 1<br/>Qwen2.5 7B Instruct"]
        end
        mc[("Mooncake<br/>KV tier in CPU memory<br/>optional")]
    end

    subgraph obs["Observability"]
        prom["Prometheus + Grafana<br/>38 panel dashboard"]
        jaeger["Jaeger<br/>traces from the agent<br/>into vLLM's scheduler"]
    end

    agent -- "x-run-id per task" --> gw
    locust --> gw
    gw --> nginx
    nginx --> v0
    nginx --> v1
    v0 -. "evicted KV" .-> mc
    v1 -.-> mc
    box -. metrics .-> prom
    gw -. spans .-> jaeger
```

In Phase 7 the same stack runs on k3s, with HAMi slicing GPUs between pods and KEDA scaling vLLM.

## Phases

| Phase | What it asked | Notebook | Headline |
|---|---|---|---|
| 0 | Does the stack come up on a rented GPU? | [00](notebooks/00_setup.ipynb) | 209k tokens of KV cache left after the 14.3 GiB model |
| 1 | Where does one request's time go? | [01](notebooks/01_single_request_walkthrough.ipynb) | Decode is 97 to 99.8%; everything else is under 3 ms |
| 2 | What does a KV cache tier (Mooncake) buy? | [02](notebooks/02_kv_cache_mooncake.ipynb) | Evicted prompts come back 2.6× faster; first visits cost 53% more |
| 3 | Can failures be stopped and seen? | [03](notebooks/03_harnesses_and_traces.ipynb) | 20/22 evals with harnesses vs 16/22 without; 6/6 failure drills |
| 4 | Where does one GPU break? | [04](notebooks/04_breaking_one_gpu.ipynb) | 384 users, at vLLM's 256 request cap, not memory |
| 5 | What fixes it? | [05](notebooks/05_profiling_and_tuning.ipynb) | FP8 weights, +50%, quality unchanged |
| 6 | How does it scale across GPUs? | [06](notebooks/06_scaling_out.ipynb) | 1.84× on 2 GPUs; least connections; copies beat tensor parallel (sticky routing run corrected in Phase 10) |
| 7 | Can GPUs be shared and autoscaled? | [07](notebooks/07_gpu_slicing_hami.ipynb) | HAMi works on RTX 5090; KEDA scales on vLLM's queue; a grace period makes scale down lossless |
| 8 | What does it all add up to? | [99](notebooks/99_final_report.ipynb) | The journey, lessons and a capacity plan |
| 9 | Can disaggregated prefill and decode work now? | [09](notebooks/09_disaggregated_serving.ipynb) | No crash on 0.34.0; ~60% slower than two copies on these GPUs |
| 10 | Does it scale to 4 GPUs, and does routing by cache win? | [10](notebooks/10_routing_four_gpus.ipynb) | 3.99×; least connections wins; the cache routers never engaged |
| 11 | Why did the FP8 KV cache break answers? | [11](notebooks/11_fp8_kv_calibration.ipynb) | A key offset in 3 layers; skip them for full quality and +33% |

The working method throughout: **profile → find the bottleneck → change one thing → benchmark → check quality → repeat.**

## Repository

| Path | What's there |
|---|---|
| [`notebooks/`](notebooks/) | One notebook per phase, plus the final report |
| [`results/`](results/) | Every raw result as JSON, with the code version and environment it came from |
| [`specification.md`](specification.md) | Hardware, software, time, cost and the key numbers for each GPU session |
| [`design_choices/`](design_choices/) | Why each phase was built the way it was, in plain language |
| [`roadmap.md`](roadmap.md) | The original phase by phase plan |
| [`gateway/`](gateway/) | FastAPI gateway with the harnesses, metrics and tracing |
| [`agent/`](agent/) | The CrewAI agent |
| [`loadtest/`](loadtest/) | Locust load tests and the analysis scripts |
| [`evals/`](evals/) | The 22 case eval set and its runner |
| [`vllm/`](vllm/) | Engine configs and the Mooncake image |
| [`observability/`](observability/) | Prometheus config and the Grafana dashboard |
| [`scripts/`](scripts/) | GPU box setup, k3s setup, experiment drivers and one run script per phase |

## Running it

Everything runs on a rented GPU VM (Ubuntu 22.04) and is scripted end to end:

```bash
# Docker Compose stack (Phases 0 to 6)
curl -fsSL https://raw.githubusercontent.com/manuhalapeth/LLM-Inference-Ops/main/scripts/setup_gpu_box.sh | bash
cd ~/LLM-Inference-Ops && ./scripts/run_phase4.sh        # or any run_phaseN.sh

# Kubernetes with HAMi and KEDA (Phase 7)
curl -fsSL https://raw.githubusercontent.com/manuhalapeth/LLM-Inference-Ops/main/scripts/setup_k3s.sh | bash
cd ~/LLM-Inference-Ops && ./scripts/run_phase7.sh

# November follow ups: 2 GPUs (Phase 9), 4 GPUs (Phase 10), 1 GPU (Phase 11)
cd ~/LLM-Inference-Ops && ./scripts/run_phase9.sh   # or run_phase10.sh, run_phase11.sh
```

Then copy `results/` back and run the notebooks.

## Scope

Inference only: no training or fine-tuning. An existing open model, served and measured. This area is usually called LLMOps or inference infrastructure.
