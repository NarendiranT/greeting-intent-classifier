# Performance benchmarks

[Back to the project](../readme.md)

## Measurement conditions

The [paired report](../reports/model_comparison.json) compares sequential
calls on the same 100 inputs. The [current run](../reports/benchmark_results.json)
records Darwin 27.2.0, NumPy 2.4.6, SciPy 1.15.3, Joblib 1.6.0 and pandas
3.1.2. Both runs used the default 0.90 threshold.

Both models used the same frozen message cycle, INFO logging, Python 3.12.7,
scikit-learn 1.6.1 and 12-logical-CPU arm64 Mac. Initialization took 0.623 ms
for the original and 1.366 ms for the replacement, separately from inference.

| Resource | Original | Replacement |
|---|---:|---:|
| Artifact | 9,488 bytes | 25,680 bytes (25.08 KiB) |
| Vocabulary | 427 | 1,233 |

## Latency and throughput

The timer surrounds `predict` or `predict_batch`. Input preparation, loading,
warm-ups and output are excluded. Each row reports milliseconds per call
except the last two columns.

| Model / batch size | Mean ms | Median ms | P95 ms | Mean ms/message | Messages/s |
|---|---:|---:|---:|---:|---:|
| Original / 1 | 0.0829 | 0.0809 | 0.0945 | 0.0829 | 12,056 |
| Replacement / 1 | 0.0883 | 0.0816 | 0.1130 | 0.0883 | 11,319 |
| Original / 10 | 0.1565 | 0.1638 | 0.1755 | 0.0156 | 63,917 |
| Replacement / 10 | 0.1435 | 0.1412 | 0.1635 | 0.0143 | 69,707 |
| Original / 50 | 0.3743 | 0.3751 | 0.3958 | 0.0075 | 133,594 |
| Replacement / 50 | 0.4264 | 0.4072 | 0.5434 | 0.0085 | 117,249 |

External timing covered 200 single calls after 20 warm-ups and 20 batches
after three warm-ups per size. Median and nearest-rank P95 measure complete
calls. Batch cost per message is amortized. These short in-process runs
depend on hardware and load. They measure neither network latency nor LLM
cost savings. The [earlier 50-message workload](../reports/baseline_v1/benchmark_results.json) had 0.0935 ms single P95
and 10.96× batch-50 throughput relative to its own single calls.

At size 50 the replacement processed 10.36× as many messages per second
as its own single calls. It improved batch-10 throughput over the original,
but single-call P95 rose and batch-50 throughput fell. A caller waiting
for a batch also incurs any time spent filling it. No concurrency, network
or retrieval service was exercised.
