# Tool-use quality

`benchmark run --profile tools` sends a small fixed set of tool-calling tasks, each once at temperature 0, and checks each answer the same way every time. The share passed is recorded as `quality` beside latency and throughput, with the task set's version (`modelpnt-tools/1`). The score is modelpnt's own measure, not a published benchmark: compare scores only between rows on the same task set. A change to any task makes a new version.
