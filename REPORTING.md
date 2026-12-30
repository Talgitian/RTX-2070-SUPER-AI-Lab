# Reporting the next experiment

Use this checklist when extending the [lab report](README.md). Keep the README in English.

1. Open with the strongest verified finding, its workload and the practical outcome. Label a best case as such. Give the sustained result separately.
2. Establish the baseline first. Record boot order, hardware state, software versions, cooling and settings held constant. Mark changes and missing controls.
3. Use the original dark blue chart style. Blue represents the reference and mint the test. Label both directly. Show units, absolute values, relative changes, scale and sample window. Generate charts from public CSVs.
4. Follow compute with inference. Separate precision and matrix size, input and output tokens/s, estimated and measured latency, and steady-state versus whole-process telemetry. Pair identical profiles before comparing tuned settings. Show regressions.
5. State the number of independent boots and internal repeats. Separate observations from hypotheses. Include failures and the next test that could distinguish explanations.
6. Preserve prior findings and update the roadmap. Link detailed methods and sanitized data. Check images, links and calculations before publishing.

## Copyable outline

- **Finding** — [measured change] in [workload] compared with [baseline].
- **Practical impact** — [change in time, output rate or energy] for [request].
- **Controls** — [changed settings], [fixed settings], [sample windows and repeats].
- **Evidence** — [chart], [absolute and relative results], [data], [analysis script].
- **Limits and next test** — [unresolved question] and [controlled comparison].

| Metric and unit | Reference | Test | Change | Measurement window |
|---|---:|---:|---:|---|
| [metric] | | | | |
