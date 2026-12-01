# Stability

Perpetua is an alpha (`0.0.x`). Any release may change the public API, a
trajectory or a checkpoint format. This page says how such changes are made
visible and what to do about them.

## What a release tells you

- The [changelog](https://github.com/Skyfall-Research/perpetua/blob/main/CHANGELOG.md)
  lists every change to results, checkpoints or the public contract. Changes
  that alter a trajectory or a learner's numbers for a given seed are under
  "Changes results".
- Where it is practical, a renamed field or argument keeps working for a
  while and raises a `DeprecationWarning`. `drift_changed`, the earlier name of
  the Oracle's `boundary` field, is an example. During the alpha this is not
  guaranteed.
- A checkpoint records the software that wrote it. Restoring it with a
  different Perpetua, JAX or Orbax version warns and lists the differences:
  exact continuation is only checked on matching software, and a checkpoint
  in an older format does not restore.

## For an experiment you intend to report

- Pin the exact version: `pip install "perpetua-rl==0.0.1a0"`.
- Write `pp.reporting.provenance()` with every result
  (see [reproducibility](reproducibility.md#versions)).
- Before comparing with numbers from another version, read the "Changes
  results" entries between the two.

## Environment IDs

An ID such as `ContinualGrid-v0` ends in a version. During the alpha, a
change to an environment's dynamics, rewards or observations is recorded under
"Changes results" and the ID keeps its suffix. From the first stable release,
such a change is intended to come with a new suffix (`-v1`), so that an ID
names one behaviour.

## Platforms

CI runs the test suite on Linux x86_64 with Python 3.12 and 3.13, and a smoke
job on macOS arm64. The 0.0.1a0 release was also install-checked once on
Windows x86_64 and Linux arm64. Intel macOS is not supported, because JAX
publishes no wheels for it.
