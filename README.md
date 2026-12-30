# RTX 2070 SUPER AI Lab

> How much AI performance can we still extract from a 2019 consumer GPU?

![Platform](https://img.shields.io/badge/Windows-11-2563eb) ![VRAM](https://img.shields.io/badge/VRAM-8_GB-087b62) ![Status](https://img.shields.io/badge/Results-exploratory-925408)

[Compute](#results) · [Inference](#inference) · [Original experiment](#original-experiment) · [Methods](METHODS.md) · [Roadmap](#roadmap)

**Up to 84% higher FP16 throughput. How much faster did the RTX 2070 SUPER generate text?**

At 2048 × 2048, median FP16 throughput rose from **34.90 to 64.27 TFLOPS**. In a separate 15-minute mixed test, the median for FP16 steps rose **67.45%**. Yet Qwen generated only **0.40%** more tokens per second on profile A. For a 512-token prompt and a 128-token reply, that profile saved an estimated **31 ms** overall.

## Results

**30 December 2026 · Stock vs. nv-uefi-unlocker v2.3.0-rc5**

![Median FP16 gains for 2048, 4096 and 8192 square matrices were 84.16%, 67.89% and 75.09%.](compute.svg)

| GPU state | Streaming multiprocessors | BAR1 window | VRAM | Power limit |
|---|---:|---:|---:|---:|
| M1 · Stock | 40 | 256 MiB | 8 GiB | 215 W |
| M2 · Unlocked (RC5) | 46 | 8192 MiB | 8 GiB | 215 W |

The CPU can directly access mapped GPU memory over PCIe through [BAR1](https://docs.nvidia.com/nsight-systems/pdf/UserGuide.pdf#page=214). The unlocked window covers the full 8 GiB. We measured the window size, but how much llama.cpp used it remains unknown.

### Matrix multiplication

TFLOPS measure trillions of floating-point operations per second. The largest relative gain came at 2048, while the highest absolute FP16 throughput came at 8192. FP32 gains were smaller at every size.

| Square matrix | FP16 stock → unlocked | Change | FP32 stock → unlocked | Change |
|---|---:|---:|---:|---:|
| 2048 × 2048 | 34.900 → 64.273 | +84.16% | 9.127 → 9.785 | +7.21% |
| 4096 × 4096 | 39.192 → 65.799 | +67.89% | 9.229 → 10.320 | +11.82% |
| 8192 × 8192 | 39.589 → 69.315 | +75.09% | 9.135 → 10.485 | +14.78% |

[Median TFLOPS by precision and size](data/compute-matrix.csv) · Stock medians come from the console report at three decimals. Unlocked medians come from the benchmark JSON. Both used PyTorch 2.14.1+cu130.

### Did the gain hold over 15 minutes?

Both runs alternated FP16 and FP32. Each completed 62 accuracy checks and reported PASS.

| Metric | Stock | Unlocked | Change |
|---|---:|---:|---:|
| FP16 median (TFLOPS) | 38.639 | 64.702 | +67.45% |
| FP32 median (TFLOPS) | 9.125 | 10.200 | +11.78% |
| Mean sampled GPU power | 197.66 W | 194.53 W | −3.13 W |
| Mean sampled GPU clock | 1933 MHz | 1784 MHz | −149 MHz |
| Peak GPU temperature | 49.3 °C | 50.5 °C | +1.2 °C |

The power figures cover the **whole mixed run** at a 215 W limit with fans set to 80%. They cannot establish FP16 energy efficiency. The [stock](data/compute-stock.csv) and [unlocked](data/compute-unlocked.csv) traces contain 715 and 982 samples. The table uses the console summaries. Rounding each CSV sample before calculating the median gives 38.6395 TFLOPS for stock FP16.

## Inference

**Why did the FP16 gain translate into such a small change in output speed?** The matrix test exercises dense arithmetic. Our quantized llama.cpp workloads also depend on data movement, kernel selection and CPU work. These are possible explanations. We did not isolate them or the individual unlocker features.

The charts compare identical settings across boots. For each model, the same profile gave the shortest estimated response time in both states. These inference runs used automatic fan control.

### Qwen3.5-9B

**The prompt was 9.07% faster to process. Output speed changed by just 0.40%.** Generating the reply accounted for about 87% of the baseline wait, leaving little room for a faster prompt to change the total.

![Qwen A, stock to unlocked. Prompt 1834.71 to 2001.15 tokens/s, generation 66.36 to 66.63 tokens/s, estimated time 2.208 to 2.177 seconds.](qwen-inference.svg)

### Inkling-2-Mini

**Faster generation can still mean a longer wait.** The unlocked GPU saved about 0.26 seconds generating the reply. Processing the prompt took 0.65 seconds longer, more than offsetting that gain.

![Inkling E, stock to unlocked. Prompt 104.39 to 92.16 tokens/s, generation 5.66 to 5.73 tokens/s, estimated time 27.521 to 27.913 seconds.](inkling-inference.svg)

**Reading the charts** · PP measures input tokens processed per second. TG measures output tokens generated per second. Estimated time is `512 / PP + 128 / TG`, excluding model loading. The two phases were timed separately. Power and temperature include startup. Qwen A had 50 stock samples and 30 unlocked samples, so the means cannot establish energy per reply.

### How much did tuning alone save?

| Model | Stock defaults (M1-A) | Fastest stock | Fastest unlocked | Time saved vs. defaults |
|---|---:|---:|---:|---:|
| Qwen | 2.208 s | 2.208 s · A | **2.177 s · A** | 1.40% |
| Inkling | 30.378 s | **27.521 s · E** | 27.913 s · E | 8.11% |

The last column compares the fastest unlocked run with M1-A. On Inkling, changing the profile from A to E **on stock hardware alone saved 2.86 seconds**. Switching both profile and GPU state saved 2.47 seconds. Both profiles use Optimal power and no keepalive.

One boot per state and five internal repeats per phase make these exploratory results. [All profiles and run details](M1-M2.md) · [Benchmark CSV](data/m1-m2-benchmarks.csv) · [GPU telemetry](data/m1-m2-telemetry.csv)

<details>
<summary>Test setup and cooling changes</summary>

### What changed since the first experiment?

The first experiment asked whether keeping the GPU active between bursts helped inference. We repeated those profiles after servicing the card, then compared two GPU configurations. We ran M2 first and M1 second.

- **Cooling** — After observing high GPU temperatures, we applied fresh thermal paste to the GPU and replaced the backplate thermal pads. The rest of the cooling system is original. Both inference retests used automatic fan control.
- **CPU and RAM** — Unchanged (i7-7700K at a 4.7 GHz target, 32 GB DDR4-3200 with XMP).
- **Software** — NVIDIA 621.47 and llama.cpp CUDA build 12977 (`1579b0254`) were common to both series. The benchmark requested 99 GPU layers for Qwen and 12 for Inkling.
- **Model size** — Qwen's roughly 5.2 GiB file fits within the card's capacity. Inkling's roughly 15.4 GiB file requires a split workload on this setup. CPU and system memory performance can therefore influence Inkling. The larger BAR1 aperture adds no VRAM.

Use M1 as the baseline for M2. SM count and BAR1 changed together, so this comparison cannot assign a gain to either one individually. The historical series helps identify which tuning effects survived the retest.

We booted nv-uefi-unlocker v2.3.0-rc5 for M2. Both states used zero core and memory offsets.

</details>

## Original experiment

The first question was whether keeping the GPU active between bursts would speed up Inkling. With a 1500 MHz clock floor already in place, adding a CUDA keepalive raised generation by **6.95%** but reduced prompt throughput by **37.25%**. The estimated wait rose from **31.1 to 32.3 seconds**.

![Inkling throughput and GPU power with and without a background CUDA workload](comparison.svg)

These are exploratory measurements from one Windows desktop. Each configuration has one benchmark invocation per model with five internal repetitions. The observed differences need independent reruns before making deployment recommendations.

<details>
<summary>Original A–J profiles and benchmark results in tokens/s</summary>

| Run | Power mode | Force P2 | GPU range (MHz) | Qwen PP | Qwen TG | Inkling PP | Inkling TG |
|---|---|---|---|---:|---:|---:|---:|
| A | Optimal | On | Auto | 1618.32 | 62.95 | 119.99 | 4.57 |
| B | Maximum | On | Auto | 1801.32 | 65.57 | 109.93 | 4.33 |
| C | Optimal | Off | Auto | 1808.87 | 67.04 | 109.72 | 4.47 |
| D | Maximum | Off | Auto | 1725.86 | 66.63 | 102.68 | 4.04 |
| E | Optimal | Off | 1500–2130 | 1805.70 | 66.65 | 103.86 | 4.89 |
| J | Optimal | Off | 1500–2130 + keepalive | — | — | 65.17 | 5.23 |

- **Qwen** reached its highest generation rate in C. The added clock floor in E gave no measurable practical advantage in this series.
- **Inkling** gained 9.40% in TG from C to E. The additional gain from E to J was 6.95%, with reported TG standard deviation rising from 0.11 to 0.43 tokens/s. The separate Python process also consumes CPU, VRAM and bandwidth.
- At 512 input and 128 output tokens, adding the separate phase estimates gives 31.1 seconds for E and 32.3 for J. Actual conversation latency and energy per request remain unmeasured.

[Benchmark means and standard deviations](data/benchmarks.csv) · [GPU samples](data/telemetry.csv) · [Methods and replication](METHODS.md)

</details>

## Keepalive hypothesis

**Did the keepalive help only when memory clocks fell between bursts?** We can follow the same three profiles across all experiments. C uses automatic clocks, E adds the graphics clock floor and J adds the keepalive to E.

| Inkling series | C TG | E TG | J TG | C → E | E → J | Estimated seconds E → J |
|---|---:|---:|---:|---:|---:|---:|
| Original | 4.47 | 4.89 | 5.23 | +9.4% | +7.0% | 31.11 → 32.33 |
| M1 | 4.799 | 5.660 | 5.629 | +17.9% | −0.5% | 27.52 → 33.25 |
| M2 | 4.957 | 5.725 | 5.504 | +15.5% | −3.9% | 27.91 → 29.04 |

The clock floor helped generation in all three series. The extra generation gain from J appeared only in the first. Even then, slower prompt processing outweighed it at this request length. **E finished ahead of J in every estimate.**

One explanation is that the helper kept memory clocks high during generation. The extra heat could be a consequence of the extra work. A controlled fan-speed test with phase timestamps should help separate these effects. [Temperature and power evidence](M1-M2.md#what-the-temperatures-tell-us)

## Check the numbers

Run `python scripts/plot_compute.py` to reproduce the matrix deltas, redraw the FP16 chart and summarize the two stability traces. [Reporting checklist for future updates](REPORTING.md).

Run from the repository root with Python 3.9 or later. The analysis uses only the standard library and works without a GPU.

```sh
python scripts/analyze.py
```

For the original series, the script recomputes throughput changes, average board power and memory clock distributions. It leaves all system settings untouched.

Run `python scripts/plot_inference.py` to check the M1/M2 estimates, mean power and peak temperatures against the CSVs and regenerate both charts.

For [M1/M2](data/m1-m2-benchmarks.csv), each row contains five samples per phase. Estimate seconds as `512 / pp512 + 128 / tg128`. Compare the same profile using `100 × (M2 seconds / M1 seconds − 1)`. A negative change means less waiting. This estimate excludes loading and combines two separately timed workloads. The [telemetry](data/m1-m2-telemetry.csv) uses elapsed seconds per process. Whole-process means include startup.

## Scope

Independent community measurements using the stock NVIDIA driver. No model weights, drivers or executables are distributed. No affiliation with NVIDIA. The experiment was inspired by a video about GPU power states during local AI inference.

## Roadmap

### Test status

| Status | Experiment | Outcome |
|---|---|---|
| ✅ Complete | A–D · driver profiles | Compared power management and CUDA Force P2 on both models. |
| ✅ Complete | E · graphics clock floor | Inkling generation improved over C in all three series. |
| ❌ Unsupported | Direct VRAM clock lock | The driver rejected `nvidia-smi -lmc` on this card. |
| ✅ Complete | H–I · keepalive sweeps | Ran 14 stages across two sweeps, including repeats. |
| ✅ Complete | J · continuous keepalive | Original TG gain did not recur. E gave a shorter estimate every time. |
| ✅ First pass | M1 and M2 · zero-offset inference | Ran A–E on both models and J on Inkling in each boot. |
| Pending | Independent boots and phase-level logging | Quantify run-to-run variation and investigate M1-J. |
| Pending | M3 and M4 · GPU overclocking | Compare offsets separately in stock and unlocked states. |

### Planned experiments

**Compute follow-up** · Repeat both precisions at all three matrix sizes across independent boots. Log kernel selection and accumulation precision. Where supported, vary SM count, BAR1 and the SS setting individually. Compare the same boots on llama.cpp, then test a GPU-resident FP16 workload.

**Inference follow-up** · Repeat Inkling E and J. The unusually slow M1-J prompt result deserves a separate check before drawing conclusions about the unlock.

<details>
<summary>Inference experiments and comparison protocol</summary>


1. **Repeat Inkling E and J on M1 first.** Use E/J/J/E in fresh processes, then reverse the order. Run one block with automatic fans and one at 80%, alternating block order across boots. Match warm-up, starting temperature and offload. Record ambient temperature, fan RPM, hotspot, CPU load, background activity and helper start/stop times. Mark PP and TG boundaries and report memory clock distributions per phase. Repeat on M2.
2. **Repeat the unlock comparison across boots.** Use M1/M2/M2/M1 with a fresh boot each time. Start with profile A, then repeat the same profile sequence. Record SM count, BAR1, loader status, PCIe link under load, driver, power limit and any crashes or display failures. Keep ambiguous boots separate. Report individual boot results and dispersion.
3. **Measure real request time and energy.** Use fixed prompts and output lengths. Record time to first token, completion time and integrated GPU joules per request. Compare the measured times with the estimates above.
4. **Vary Inkling offload.** Test layer counts around 12, recording actual placement, peak VRAM, host RAM and CPU utilization. Keep the same model hash and context length.
5. **Run the keepalive during generation only.** Compare against E and continuous J. Check whether prompt throughput recovers and whether the helper reduces total request time.
6. **Test GPU offsets.** Compare M3 against M1 and M4 against M2. Test core-only, memory-only and combined offsets separately. Record sustained clocks, power, hotspot, throughput, errors and stability. Retain a zero-offset control in each state.

### Unlocker comparison protocol

**Earlier synthetic tests.** In [Discussion #197](https://github.com/physicsdolphin/nv-uefi-unlocker/discussions/197), I reported **56.06 FP16 TFLOPS** for a 4096 × 4096 matrix multiplication on my RTX 2070 SUPER at PCIe x16 with nv-uefi-unlocker v2.1.10. The earlier x8 run reached 55.63 TFLOPS. The [upstream project](https://github.com/physicsdolphin/nv-uefi-unlocker/blob/HEAD/README.en.md) cites this result alongside a [separate report by jurgensmokedayz-max](https://github.com/physicsdolphin/nv-uefi-unlocker/discussions/174).

Both earlier PCIe runs used the unlocker. The [Phase 3 report](https://github.com/physicsdolphin/nv-uefi-unlocker/discussions/358) covers the later RC5 work. This repository tracks whether those hardware changes affect local inference. For the next matched compute control, repeat 2048 and 4096 matrix workloads on each boot, record FP16 accumulation precision, verify outputs and include FP32. Report compute and inference separately.

</details>

## Share a replication

[Submit a benchmark report](https://github.com/Talgitian/RTX-2070-SUPER-AI-Lab/issues/new?template=replication.md). Runs with no improvement are useful too. Please include the driver, model, offload settings and run order. Remove private paths and device identifiers before uploading logs.

## Licensing

- **Python scripts** · [MIT License](scripts/LICENSE)
- **Datasets, charts and documentation** · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

See [license scope and suggested attribution](LICENSE.md) for reuse details.

