# MoE Disaggregated Deployment

A single-host, multi-GPU evaluation of disaggregated inference for Mixture-of-Experts models using **SGLang** and **NVIDIA Dynamo**.

This repository compares different worker topologies (aggregate TP1, prefill/decode disaggregation, and multi-GPU expert-parallel setups) on the same hardware and model, measuring the practical trade-offs in latency, throughput, and cache efficiency.

## Overview

The project implements and benchmarks a disaggregated inference architecture for `ibm-granite/granite-4.0-h-tiny` (BF16) on **4 × NVIDIA RTX 3090** GPUs.

It evaluates how performance changes when execution, KV-cache management, request routing, and KV-state transfer are distributed across independent SGLang workers, coordinated by NVIDIA Dynamo.

Key dimensions explored:
- Worker topology (4× TP1 vs 1P1D vs 2P2D)
- KV-cache hierarchy (GPU VRAM + HiCache DRAM)
- KV-state transfer backends (NIXL vs Mooncake TCP)
- Routing strategies (standard vs prefix-aware)

## Hardware

| Component       | Specification                  |
|-----------------|--------------------------------|
| GPUs            | 4 × NVIDIA RTX 3090 (24 GB)    |
| Total VRAM      | 96 GB                          |
| CPU             | AMD EPYC 7663                  |
| Host Memory     | ~629 GiB                       |
| Model           | ibm-granite/granite-4.0-h-tiny |
| Precision       | BF16                           |
| Runtime         | SGLang + NVIDIA Dynamo         |

All experiments were run on a single host. Multi-GPU communication used host-staged NCCL (no direct CUDA P2P path was available).

## Configurations Evaluated

| Configuration                        | Topology              | Notes                              |
|--------------------------------------|-----------------------|------------------------------------|
| Baseline (4× TP1)                    | 4 independent workers | Aggregate inference                |
| HiCache DRAM                         | 4× TP1                | L1 GPU + L2 host DRAM cache        |
| NIXL P/D Disaggregation (1P1D)       | 1 Prefill + 1 Decode  | NIXL KV transfer                   |
| Dynamo Prefix-Aware Routing (1P1D)   | 1 Prefill + 1 Decode  | KV-event-based prefix awareness    |
| Multi-GPU EP Disaggregation (2P2D)   | 2P + 2D (TP2/EP2)     | NIXL transfer                      |
| Mooncake TCP (2P2D)                  | 2P + 2D (TP2/EP2)     | Alternative KV transfer (W1 only)  |

## Benchmark Workloads

- **W1** — Tool & Subagent Graph (agent-like DAG, longer context)
- **W2** — Shared-Prefix Workload (prefix reuse focus)
- **W3** — Concurrency Burst Sweep (scaling from concurrency 1 → 32)

## Key Observations

- Aggregate baselines and prefix-aware routing were frequently competitive or stronger than pure disaggregation on this hardware.
- Prefill/decode disaggregation introduced measurable TTFT and latency overhead, largely due to KV transfer costs on a host-staged communication path.
- Cache hit rates improved in some disaggregated + prefix-aware configurations, but the benefit was workload-dependent.
- More disaggregation did not automatically produce better end-to-end performance.

Full numerical results (request throughput, output tokens/s, TTFT, latency percentiles, ITL, and cache read %) are available in the results documentation.

## Repository Structure

```
MoE-Disaggregated-Deployement/
├── README.md                  ← You are here
├── MoE-Disaggregated-Deployment/
│   ├── architecture.md        ← Detailed system architecture
│   ├── results.md             ← Full benchmark tables and analysis
│   └── ...
└── distributed-inference
```

## Getting Started

This repository focuses on the experimental evaluation and architecture. Refer to the architecture documentation for the exact worker topologies, launch configurations, and communication paths used.

## Scope and Limitations

The validated setup is intentionally constrained to a single host with 4× RTX 3090s:

- No multi-node deployment
- No direct GPU P2P or RDMA
- No Kubernetes / autoscaling
- No quantization variants

The results measure the practical trade-offs of the configurations that could be reliably deployed and benchmarked on the available hardware.

