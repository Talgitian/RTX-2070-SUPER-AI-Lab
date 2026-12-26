# RTX 2070 SUPER AI Lab

> How much AI performance can we still extract from a 2019 consumer GPU?

How much does GPU downclocking matter for local LLM inference on an 8 GB RTX 2070 SUPER?

**The answer depended on the workload.** On Inkling with 12 GPU layers, adding a 32 MiB CUDA keepalive to a GPU clock floor raised generation throughput from 4.89 to 5.23 tokens/s. Prompt throughput fell from 103.86 to 65.17 tokens/s. Mean GPU power in two selected 90-second windows rose from 16.62 to 36.90 W.

![Inkling throughput and GPU power with and without a background CUDA workload](comparison.svg)

These are exploratory measurements from one Windows desktop. Each configuration has one benchmark invocation per model with five internal repetitions. The observed differences need independent reruns before making deployment recommendations.

## Results

PP measures prompt processing over 512 tokens. TG measures generation over 128 tokens. All rates are tokens/s. Each pair of columns uses a different model and GPU layer count.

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

Independent community measurements using the stock NVIDIA driver. No model weights, drivers or executables are distributed. No affiliation with NVIDIA. The experiment was inspired by [this discussion of GPU power states](https://www.youtube.com/watch?v=7QZ7DuR8fdc&t=403s).

To contribute a replication, open an issue with the hardware, software versions, offload settings, run order, benchmark output and sanitized telemetry. Particularly useful follow-ups would alternate E/J/J/E, mark phase boundaries and capture end-to-end latency.
