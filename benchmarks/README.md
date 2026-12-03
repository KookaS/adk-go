# Benchmarks

Benchmarks of the framework's own cost, with the model replaced by in-process
fakes and sessions kept in memory. Nothing here calls a model or the network.
Compare runs with [benchstat](https://pkg.go.dev/golang.org/x/perf/cmd/benchstat)
rather than reading absolute values, which depend on the machine.

| Package | Benchmark or test | What it measures |
| :-- | :-- | :-- |
| `runnerbench` | `BenchmarkRunTurn` | CPU, bytes and allocations per conversation of 1 and 10 tool-using turns |
| `runnerbench` | `BenchmarkInFlightInvocationMemory` | heap, stack and goroutines one invocation holds while it waits on the model |
| `runnerbench` | `BenchmarkEvalTurnCost`, `BenchmarkEvalInFlightMemory` | the same two, plus a 10-turn conversation with sliding-window compaction every 2 turns (`turns=10/sw-i2`) |
| `runnerbench` | `BenchmarkEvalCompaction` | one whole scripted session per op under each compaction option: prompt chars per call, peak prompt, prefix reuse, summarizer calls, facts kept, failed turns |
| `runnerbench` | `TestEvalCompaction` | the same sessions at full length, one JSON record per workload and option on lines prefixed `ADKEVAL`; skipped unless `ADKEVAL_COMPACTION=1` |
| `estimatorbench` | `BenchmarkEvalEstimator` | one compaction request processor call that decides not to compact, with and without reported usage |
| `estimatorbench` | `BenchmarkEvalEstimatorContents` | the contents-only token estimate on the same history |

Run from the repository root:

```sh
go test ./benchmarks/runnerbench -run '^$' -bench 'RunTurn|InFlight|EvalTurnCost' -cpu 1 -count 10 > new.txt
go test ./benchmarks/estimatorbench -run '^$' -bench . -count 10 >> new.txt
benchstat old.txt new.txt
```

`BenchmarkEvalCompaction` runs 200-turn sessions per op, so add `-benchtime=1x`.
`ADKEVAL_WORKLOADS` and `ADKEVAL_OPTIONS` (comma-separated) select workloads
and options, and `ADKEVAL_TURNS_<WORKLOAD>` and `ADKEVAL_BENCH_TURNS_<WORKLOAD>`
override the turn counts of the test and the benchmark.
