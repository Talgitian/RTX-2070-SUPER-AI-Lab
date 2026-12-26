# RTX 2070 SUPER AI Lab

> How much AI performance can we still extract from a 2019 consumer GPU?

![Platform](https://img.shields.io/badge/Windows-11-2563eb) ![VRAM](https://img.shields.io/badge/VRAM-8_GB-087b62) ![Status](https://img.shields.io/badge/Results-exploratory-925408)

[Results](#results) · [Reproduce the runs](METHODS.md) · [Check the numbers](#check-the-numbers) · [Roadmap](#roadmap)

**Faster generation can still mean a longer wait.** In our Inkling test, a background CUDA workload increased generation speed by 6.95% but slowed prompt processing by 37.25%. For a 512-token prompt and a 128-token answer, the estimated total went from 31.1 to 32.3 seconds.

We compared a 1500 MHz GPU clock floor alone (E) with the same floor plus a 32 MiB CUDA keepalive (J). Mean GPU power in selected 90-second windows rose from 16.62 to 36.90 W.

![Inkling throughput and GPU power with and without a background CUDA workload](comparison.svg)

These are exploratory measurements from one Windows desktop. Each configuration has one benchmark invocation per model with five internal repetitions. The observed differences need independent reruns before making deployment recommendations.

## Results

PP measures prompt processing over 512 tokens. TG measures generation over 128 tokens. All rates are tokens/s. We requested 99 GPU layers for Qwen3.5-9B and 12 for Inkling-2-Mini (26.07B parameters).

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

## Check the numbers

Run from the repository root with Python 3.9 or later. The analysis uses only the standard library and works without a GPU.

```sh
python scripts/analyze.py
```

The script recomputes throughput changes, average board power and memory clock distributions. It leaves all system settings untouched.

## Scope

Independent community measurements using the stock NVIDIA driver. No model weights, drivers or executables are distributed. No affiliation with NVIDIA. The experiment was inspired by a video about GPU power states during local AI inference.

## Roadmap

✅ Completed · ⚠️ Pending · ❌ Failed or unsupported on this system

A check mark means the test ran successfully, regardless of whether performance improved.

### Test status

| Status | Experiment | Outcome |
|---|---|---|
| ✅ | Stock baseline (A) | Measured Qwen and Inkling throughput. |
| ✅ | Power management and CUDA Force P2 (B–D) | Compared three driver profiles against the baseline. |
| ✅ | GPU clock floor (E) | Verified a 1500 MHz minimum in the recorded samples. |
| ❌ | Direct VRAM clock lock | The driver rejected `nvidia-smi -lmc` on this RTX 2070 SUPER. |
| ✅ | CUDA keepalive sweeps (H–I) | Completed 14 stages across two sweeps, including repeats. |
| ✅ | GPU clock floor with keepalive (J) | Measured faster generation and slower prompt processing on Inkling. |

### Planned experiments

1. ⚠️ **Repeat E and J.** Run E/J/J/E in separate processes with identical warm-up and timestamp each phase. Report variation between runs.
2. ⚠️ **Measure time and energy per request.** Use fixed prompts and response lengths. Integrate GPU power over each request and compare against elapsed time.
3. ⚠️ **Vary GPU offload.** Record the actual layer count and peak VRAM as well as the requested layer count.
4. ⚠️ **Test a generation-only keepalive.** Compare it with both E and J to see whether prompt processing recovers.
5. ⚠️ **GPU core and VRAM overclocking with MSI Afterburner.** The RTX 2070 SUPER has already been overclocked with Afterburner outside this benchmark series. Compare core-only, memory-only and combined offsets against the same zero-offset baseline. Record sustained clocks, throughput, power, hotspot temperature and stability.
6. ⚠️ **NVIDIA GPU unlocker (nv-uefi-unlocker).** Document the tool version and verify which limits actually change on this card. Compare disabled and enabled runs at zero clock offsets with the same driver, model and GPU layer count. Report any stability issues alongside performance and power measurements.

The published runs used zero core and memory offsets with the unlocker disabled. Runs E and J set a GPU clock floor. Neither run measures an overclocking or unlocker gain.

### ⚠️ Unlocker comparison protocol

✅ **Prior measurement by Talgitian.** In [Discussion #197](https://github.com/physicsdolphin/nv-uefi-unlocker/discussions/197), I reported **56.06 FP16 TFLOPS** for a 4096 × 4096 matrix multiplication on my RTX 2070 SUPER at PCIe x16 with nv-uefi-unlocker v2.1.10. The earlier x8 run reached 55.63 TFLOPS. The [upstream project](https://github.com/physicsdolphin/nv-uefi-unlocker/blob/HEAD/README.en.md) cites this result alongside a [separate report by jurgensmokedayz-max](https://github.com/physicsdolphin/nv-uefi-unlocker/discussions/174).

⚠️ **Matched comparison pending.** Both PCIe runs used the unlocker. To isolate its effect on tensor throughput and LLM inference, repeat the measurements with the unlocker off and on at the same PCIe link width.

| Check | What to record |
|---|---|
| ⚠️ State verification | Record tool version and in-OS diagnostic status for each boot. Exclude ambiguous states from the paired comparison. |
| ⚠️ Matched settings | Hold PCIe generation and width under load, driver, power limit, cooling and software builds constant. Use zero offsets, automatic clocks, the original driver profile and no keepalive. |
| ⚠️ Compute | Repeat the same matrix workload at 2048 and 4096 with FP16 inputs. Record accumulation precision, verify outputs and include FP32 as a control. |
| ⚠️ Inference | Repeat Qwen and Inkling with the settings in [Methods](METHODS.md). Report prompt and generation rates separately, alongside total request time. |
| ⚠️ Repeatability | Use at least two independent boots per state in an off/on/on/off sequence. Keep warm-up and run order consistent. Report each boot separately, including crashes or display failures. |

## Share a replication

[Submit a benchmark report](https://github.com/Talgitian/RTX-2070-SUPER-AI-Lab/issues/new?template=replication.md). Runs with no improvement are useful too. Please include the driver, model, offload settings and run order. Remove private paths and device identifiers before uploading logs.

## Licensing

- **Python scripts** · [MIT License](scripts/LICENSE)
- **Datasets, charts and documentation** · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

See [license scope and suggested attribution](LICENSE.md) for reuse details.
