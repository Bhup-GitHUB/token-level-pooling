# token-level-pooling

This Go simulator compares dedicated GPUs, request-level pooling, and token-level pooling on the same bursty, seeded LLM workload. It shows how short token slices and same-model decode batches can reduce the GPU count needed to meet streaming deadlines.

Build with Go 1.22 or later using `go build .`.

```text
$ ./token-level-pooling compare
Policy       GPUs  Models/GPU  Utilization  p99 TTFT    Saving vs dedicated
dedicated    122   1.00        25.63%       23.194075s  0.00%
per-request  40    2.55        78.95%       13.849656s  67.21%
per-token    20    3.50        85.05%       13.414751s  83.61%
```

```text
$ ./token-level-pooling sweep-switch
Switch (ms)  GPUs
10           20
25           22
50           22
100          22
250          22
500          22
1000         23
3000         24
10000        54
30000        132
```

The commands write `compare.csv` and `switch.csv` in the current directory.

The 99% target counts output tokens against their stream deadlines. The first deadline is arrival plus TTFT, and each subsequent deadline advances by TBT. Each token after the first must also arrive within TBT of the previous token. Models/GPU averages each GPU's peak resident model count, and utilization includes switch time.

The token scheduler batches up to eight requests for one model. It can use whole-request dispatch when a switch exhausts both latency budgets or when zero-cost slicing misses the target.

Peking University and Alibaba Cloud report a reduction from 1,192 to 213 NVIDIA H20 GPUs in production in [Aegaeon: Effective GPU Pooling for Concurrent LLM Serving on the Market](https://doi.org/10.1145/3731569.3764815), SOSP 2025.

This simulation illustrates Aegaeon's scheduling idea using synthetic workloads and independently calculated GPU counts.
