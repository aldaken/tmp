# Model requirements

## What the model must do

1. Predict redistribution time as packing + communication + unpacking, using the slowest rank (critical path) for each phase.
2. Represent the redistribution geometry: bytes moved, number of nonempty segments/messages, communicator size, and rank role. Root, slab, pencil, and block exchanges must be representable.
3. Allow machine-dependent parameters. CPU/memory copy rates and MPI costs must be calibrated per CPU and runtime, with NUMA placement available as a parameter.
4. Allow multiple nodes. Distinguish same-socket, cross-socket, and inter-node traffic, with separate latency/bandwidth and shared link/injection limits. Do not claim multi-node validation from single-node data.
5. Account for concurrency and message-size regimes. A single constant bandwidth is not adequate across cache-resident and streaming transfers or across rank counts.
6. Be calibratable from microbenchmarks and checked against full redistribution measurements that were not used to fit the prediction.
7. Report error metrics and the evaluated data scope, so fit quality and unsupported extrapolation are visible.

## Available-data limits

- The checked-in redistribution results have `nodes=1`, use the same Broadwell build, and come from Xeon E5-2630 v4 nodes. The two hostnames are not different CPU architectures.
- CSV summaries contain per-phase times, `max_bytes_per_rank`, and `max_msgs_per_rank`, but not per-rank segment histograms or per-message node destinations. The evaluator uses size/rank/grid features and cannot identify all physical parameters independently.
- `Results/T6.csv` has cold-cache ping-pong and copy microbenchmarks for one CPU/node type. It can seed single-node parameters, but it does not calibrate another CPU or a network between nodes.
- Multi-node and other-CPU support in the equations is a parameterization requirement, not an empirical claim. Calibration and validation data for those cases are still required.

## Acceptance checks

- A command-line evaluator reads the existing `Results/*.csv` files without third-party Python packages.
- It holds out complete tensor sizes (all repetitions at that size) within each case/method group, fits on the remaining sizes, and predicts all three measured phases and total time.
- It writes per-row predictions and a concise summary with median and 90th-percentile absolute percentage error.
- It identifies the available node/host/build scope and clearly flags the absence of multi-node and cross-CPU validation.
