---
name: Benchmark replication
about: Share a controlled comparison of local inference settings
title: "[Replication] "
---

## System and software

- GPU and VRAM, CPU, system RAM
- OS, driver, llama.cpp build and backend
- Model, quantization and optional model hash
- Requested and actual GPU layer counts

## What changed between runs?

Include the benchmark command with local paths removed, run order, warm-up, repetitions, clock settings, power profile and any background workload.

## Results

| Run | PP512 tokens/s ± SD | TG128 tokens/s ± SD | Mean GPU W | Notes |
|---|---|---|---|---|
| Baseline | | | | |
| Variant | | | | |

Include sampling intervals and phase boundaries if available. Mark missing values as unknown.

## Observations

Did the effect repeat? Include any instability or differences from METHODS.md.

Before posting, remove usernames, local paths, device UUIDs and unrelated processes from all logs. Please leave out crash dumps and model files.
