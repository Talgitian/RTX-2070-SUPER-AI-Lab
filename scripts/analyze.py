"""Recalculate comparisons and sample means with Python 3.9+."""
import csv
from collections import Counter
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parents[1] / "data"


def rows(name):
    with (DATA / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    results = {(r["model"], r["run"]): r for r in rows("benchmarks.csv")}
    samples = rows("telemetry.csv")
    for model, before, after in [("Qwen", "A", "C"), ("Inkling", "C", "E"),
                                 ("Inkling", "E", "J"), ("Inkling", "A", "J")]:
        a, b = results[model, before], results[model, after]
        changes = [100 * (float(b[k]) / float(a[k]) - 1) for k in ("pp512", "tg128")]
        print(f"{model} {before} -> {after}  PP {changes[0]:+.2f}%  TG {changes[1]:+.2f}%")

    def summarize(run, start, duration):
        subset = [r for r in samples if r["run"] == run and
                  start <= int(r["relative_ms"]) < start + duration]
        watts = mean(float(r["gpu_w"]) for r in subset)
        clocks = Counter(int(r["vram_mhz"]) for r in subset)
        print(f"{run} {start/1000:3.0f}s  n={len(subset):3}  {watts:.2f} W  MHz counts {dict(clocks)}")

    for run in "BCDEJ":
        summarize(run, 0, 120000 if run in "BCD" else 90000)
    for run, stages in [("H", 6), ("I", 8)]:
        for stage in range(stages):
            summarize(run, stage * 20000, 20000)


if __name__ == "__main__":
    main()
