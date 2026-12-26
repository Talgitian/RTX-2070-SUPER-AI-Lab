# Measurement notes

## Test system

- GeForce RTX 2070 SUPER, 8 GB, default core and memory offsets, 215 W power limit
- Intel Core i7-7700K, 32 GB DDR4, ASUS PRIME Z270-A
- Windows 11 Pro x64 build 26100, NVIDIA 621.47, WDDM 3.2, hardware scheduling enabled
- llama.cpp CUDA build 1579b0254 (12977), CPU Haswell backend, PowerShell 7.7.1
- Qwen3.5-9B.gguf (reported 8.95 B, 5.23 GiB, Q4_K Medium), requested 99 GPU layers
- Inkling-2-Mini-Uncensored-AD-Q4_K.gguf (reported 26.07 B, 15.38 GiB, Q4_K Medium), requested 12 GPU layers

Model hashes and actual offload allocations were not captured. The layer settings record the requested values. Stock refers to the original driver profile. Other desktop activity, CPU clocks and cache state were uncontrolled.

## Repeat a run

Set Power Management Mode and CUDA Force P2 in the llama-bench application profile according to the table. Keep CUDA Sysmem Fallback Policy at Default. Launch a fresh benchmark process after each change. Supply local paths in PowerShell.

```powershell
$bench = Read-Host 'Path to llama-bench.exe'
$qwen = Read-Host 'Path to Qwen GGUF'
$inkling = Read-Host 'Path to Inkling GGUF'
& $bench -m $qwen -ngl 99 -p 512 -n 128 -r 5
& $bench -m $inkling -ngl 12 -p 512 -n 128 -r 5
```

Only run Inkling for J. For E and J the operator used an elevated PowerShell session to request `nvidia-smi -i 0 -lgc 1500,2130`. These values belong to the test card. Check device identity and supported ranges first. The setting affects the entire GPU and can increase idle power. Restore automatic clocks with `nvidia-smi -i 0 -rgc` immediately after testing, including after errors. The driver rejected memory locking on this system.

For J, start `python scripts/keepalive.py --seconds 300` in a separate CUDA-enabled Python session before launching Inkling. Confirm the helper spans the whole run and stop it with Ctrl+C after completion. This bounded reproduction uses the same operation as the original manually stopped loop. The Python process has its own CUDA context. The benchmark profile may apply differently to that process.

## Telemetry

```powershell
nvidia-smi --query-gpu=timestamp,pstate,clocks.gr,clocks.mem,utilization.gpu,power.draw,temperature.gpu --format=csv -lms 500
```

The requested sampling period was 200 ms for B–E and 500 ms for H–J. Actual intervals vary. The analysis weights each sample equally. Power is GPU-reported watts. Whole-system power was not measured.

The public CSV retains measured values and relative milliseconds. Negative offsets preserve samples before the chosen origin. For B/C/D zero starts a 120-second observation window. For E/J it starts a 90-second window. These approximate generation windows were chosen retrospectively from the trace. The benchmark output did not mark phase boundaries. A has summary results only. F and G were exploratory clock and keepalive checks without paired benchmark results.

For H/I, zero is the first printed stage time, rounded to whole seconds. Each stage ran for approximately 20 seconds. Values below give float32 tensor size in MiB / requested sleep in milliseconds. Each iteration adds one in place, synchronizes CUDA and sleeps. Scheduling overhead changes the actual interval.

- H: 1/256 MiB at 10 ms, 1/256 MiB at 1 ms, then 1/5, 4/5, 4/1, 16/1.
- I: 8/1, 16/2, 16/1, 32/2, 32/1, 64/2, 64/1, 128/1.

I at 32 MiB and 2 ms held 5000 MHz for 39 of 39 samples at 28.04 W. The 128 MiB stage reached 6801 MHz for 36 of 39 samples at a stage mean of 69.38 W. Stages were consecutive and may carry over earlier clock states. These probes measured no inference throughput.
