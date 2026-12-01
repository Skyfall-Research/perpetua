# pp.logs

Write a lifetime's metrics to a file while it runs. A lifetime never
finishes, so there is no end-of-run report to wait for: read the curves
between chunks.

```python
import perpetua as pp

env = pp.make("ContinualGrid-v0", size=8, drift=pp.drift.Cyclic([(7, 7), (0, 0)], 127))
runner = pp.runtime.Runner(env, pp.policies.greedy, ticks=256)
carry = pp.runtime.init_lifetime(env, seed=0)

header = {"provenance": pp.reporting.provenance(), "metadata": dict(runner.metadata)}
with pp.logs.JSONLines("run.jsonl", header=header) as sink:
    for _ in range(4):
        carry = runner(carry)
        row = pp.logs.scalars(carry.metrics, switches=True)
        sink.write(row["tick"], row)
```

`scalars` turns the metrics carry of one lifetime into a row: `tick`,
`reward/mean`, `reward/window`, `reward/ema`, `reward/std` and `healthy`, with
the switch and regret columns on request. Per-agent values are averaged over
the slots unless `agent=` names one. Add your own numbers to the row before
writing it, for example a learner's loss:

```python
with pp.logs.CSV("run.csv") as sink:
    carry = runner(carry)
    sink.write(carry.metrics.ticks.to_int(), {**pp.logs.scalars(carry.metrics), "note": 1.0})
```

## Sinks

| Sink | Writes | Needs |
|---|---|---|
| `JSONLines(path, header=...)` | one JSON object per row; a `{"header": ...}` line each time the file is opened | nothing |
| `CSV(path)` | one line per row, with columns fixed by the first row | nothing |
| `TensorBoard(directory)` | one scalar per value, under its name | the `tensorboard` extra |
| `Many(*sinks)` | the same row to several sinks | — |

Every sink appends, so a lifetime resumed from a checkpoint continues the same
file: `JSONLines` adds a new header line, `CSV` checks that the columns still
match, and `TensorBoard` adds an event file beside the earlier ones. Rows are
flushed as they are written.

A sink runs on the host, between compiled chunks. It stores real scalars only;
an array, text or a value named `step` raises `ValueError`. To use another
tracker, write a class with `write(step, values)` and `close()`.

Put the Oracle exposure in the header: a runner's `metadata` records it, and a
curve from an agent that was told the task is not comparable with one that was
not.

```{eval-rst}
.. automodule:: perpetua.logs
   :members:
```
