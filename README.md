<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Skyfall-Research/perpetua/main/docs/figures/logo-wordmark-dark.svg">
    <img src="https://raw.githubusercontent.com/Skyfall-Research/perpetua/main/docs/figures/logo-wordmark-light.svg" width="420" alt="Perpetua">
  </picture>
</p>

[![PyPI](https://img.shields.io/pypi/v/perpetua-rl)](https://pypi.org/project/perpetua-rl/)
[![Python](https://img.shields.io/pypi/pyversions/perpetua-rl)](https://pypi.org/project/perpetua-rl/)
[![CI](https://github.com/Skyfall-Research/perpetua/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Skyfall-Research/perpetua/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://skyfall-research.github.io/perpetua/)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-green)](https://github.com/Skyfall-Research/perpetua/blob/main/LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Skyfall-Research/perpetua/blob/main/examples/quickstart.ipynb)

Perpetua is a JAX library of **never-ending, changing worlds** for
reinforcement learning research, and the tools to study agents that keep
learning in them. It is for researchers working on continual RL,
non-stationarity, plasticity and continual multi-agent RL, and for developers
who want to add such worlds.

Most RL training assumes a fixed task split into episodes. Perpetua changes
three things:

- **One lifetime, no resets.** `init` once, `step` forever. A death or a reached
  goal is a *respawn* reported in `info["respawn"]`, not the end of an episode.
- **Drift.** The world changes through parameters that move over time (a goal,
  gravity, a partner's behaviour), set with `drift=` when the environment is
  made. [What drifts](https://github.com/Skyfall-Research/perpetua/blob/main/docs/benchmarks.md#what-drifts-in-wrapped-benchmarks) depends on the
  environment family.
- **Privilege is opt-in.** The agent is not told when the world changed. An
  `Oracle` can expose that, and the choice is recorded with the results.

<p align="center">
  <img src="https://raw.githubusercontent.com/Skyfall-Research/perpetua/main/docs/figures/continual-grid.gif" width="258" alt="An agent walks to an orange goal in a grid; the goal jumps to the opposite corner and the agent turns round">
</p>

**Status:** alpha. Perpetua is on PyPI as
[`perpetua-rl`](https://pypi.org/project/perpetua-rl/), and the API may still
change between releases. Perpetua is released under the [MIT licence](https://github.com/Skyfall-Research/perpetua/blob/main/LICENSE).

## Environments

53 environments in six families, each a lifetime with drift. The
[environment index](https://skyfall-research.github.io/perpetua/environments/index.html) lists them all.

- [Native continual worlds](https://skyfall-research.github.io/perpetua/environments/families/native.html): worlds written for Perpetua in JAX, with a moving goal, changing affordances, agent-driven drift or an open-ended world.
- [Multi-agent worlds](https://skyfall-research.github.io/perpetua/environments/families/multi-agent.html): interacting grids and particle tasks, where a partner's or an opponent's policy drifts.
- [Classic and MuJoCo control](https://skyfall-research.github.io/perpetua/environments/families/control.html): gymnax control tasks and MuJoCo MJX models with drifting physics.
- [MinAtar, bsuite and more](https://skyfall-research.github.io/perpetua/environments/families/gymnax.html): the rest of gymnax through one adapter.
- [Continual benchmarks](https://skyfall-research.github.io/perpetua/environments/families/benchmarks.html): MEAL, Continual World, COOM, AgarCL and MORPHEUS under the lifetime API. None is vendored.
- [CPU bridge](https://skyfall-research.github.io/perpetua/environments/families/cpu-bridge.html): batched C++ simulators through EnvPool, on Linux.

## Install

Python 3.12 or 3.13.

```bash
pip install "perpetua-rl[training]"   # core + the PPO/DQN/SAC learners
python -c "import perpetua as pp; pp.testing.check_env(lambda: pp.make('ContinualGrid-v0')); print('ok')"
```

On macOS this needs Apple Silicon and an arm64 Python, because JAX publishes
no Intel macOS wheels. CI runs the tests on Linux and a smoke job on macOS;
the 0.0.1a0 release was also install-checked once on Windows and Linux arm64
([stability](https://github.com/Skyfall-Research/perpetua/blob/main/docs/introduction/stability.md)).

To work on Perpetua itself, clone the repository and use
[uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/Skyfall-Research/perpetua.git
cd perpetua
uv sync --locked --extra training
```

Other environments and backends are optional extras (`interop` for gymnax,
`marl` for PettingZoo, `cuda13` for NVIDIA GPUs on Linux, ...); see
[installation](https://github.com/Skyfall-Research/perpetua/blob/main/docs/introduction/installation.md).

## A first lifetime

```python
import perpetua as pp

# The goal alternates between two corners every 127 ticks (environment steps).
env = pp.make("ContinualGrid-v0", size=8, drift=pp.drift.Cyclic([(7, 7), (0, 0)], 127))
runner = pp.runtime.Runner(env, pp.policies.random, ticks=1024)  # 1,024 ticks, compiled
carry = runner(pp.runtime.init_lifetime(env, seed=0))
# [0]: agent slot 0. Metrics have a leading agent axis, even with one agent.
print(carry.state.t.to_int(), float(carry.metrics.mean[0]))  # ticks so far, mean reward
```

This prints `1024` and the random policy's mean reward per tick, about 0.005:
random moves rarely find the goal. The [quickstart](https://github.com/Skyfall-Research/perpetua/blob/main/docs/tutorials/quickstart.md)
trains PPO through goal switches and measures recovery and forgetting, in about
five seconds on a laptop CPU.

![Reward per tick over a lifetime: it collapses at each goal switch and recovers](https://raw.githubusercontent.com/Skyfall-Research/perpetua/main/docs/figures/quickstart.svg)

*The quickstart run: reward per tick, averaged over the last 256 ticks. The
goal moves at the dashed lines.*

## Examples

The scripts live in [`examples/`](https://github.com/Skyfall-Research/perpetua/blob/main/examples/README.md) and run from a clone,
for example `uv run python examples/train_ppo.py --drift cyclic`. Each describes
its options with `--help`.

| Level | Example | What it shows |
|---|---|---|
| Simple | [Quickstart notebook](https://github.com/Skyfall-Research/perpetua/blob/main/examples/quickstart.ipynb) ([Colab](https://colab.research.google.com/github/Skyfall-Research/perpetua/blob/main/examples/quickstart.ipynb)) | A first lifetime, then PPO through goal switches, with recovery and forgetting |
| | [`continual_grid.py`](https://github.com/Skyfall-Research/perpetua/blob/main/examples/continual_grid.py) | Batched continuing worlds stepped by scripted agents; no learner |
| | [`custom_env.py`](https://github.com/Skyfall-Research/perpetua/blob/main/examples/custom_env.py) | A minimal custom environment with hidden goal drift |
| Intermediate | [`train_ppo.py`](https://github.com/Skyfall-Research/perpetua/blob/main/examples/train_ppo.py) | Continuing PPO on a small grid, with drift, checkpoint and resume |
| | [`train_marl.py`](https://github.com/Skyfall-Research/perpetua/blob/main/examples/train_marl.py) | IPPO on interacting grids, JaxMARL MPE or a PettingZoo world |
| | [Task switching](https://github.com/Skyfall-Research/perpetua/blob/main/docs/tutorials/task-switching.md) and [evaluation](https://github.com/Skyfall-Research/perpetua/blob/main/docs/tutorials/evaluation.md) tutorials | Several environments in one lifetime; measuring recovery and forgetting |
| Advanced | [Continual World with SAC](https://github.com/Skyfall-Research/perpetua/blob/main/docs/tutorials/continual-world-sac.md) | SAC on robot-arm tasks from the Continual World benchmark, alternating in one lifetime |
| | [`compute_ppo.py`](https://github.com/Skyfall-Research/perpetua/blob/main/examples/compute_ppo.py) | Compute-aware IPPO, where thinking time costs world time |
| | [`compare_benchmarks.py`](https://github.com/Skyfall-Research/perpetua/blob/main/examples/compare_benchmarks.py) | One learner per action type across the continual benchmarks, scored with the same lifetime metrics |

## Coming from Gymnasium or PettingZoo

| Gymnasium | Perpetua |
|---|---|
| `obs, info = env.reset(seed=s)` | `state, obs, info = env.init(key)`, once per lifetime |
| `obs, r, terminated, truncated, info = env.step(a)` | `state, obs, reward, info = env.step(state, action, key)`, a pure function |
| `terminated` / `truncated` | `info["respawn"]`; the lifetime continues |

[Perpetua for Gymnasium users](https://github.com/Skyfall-Research/perpetua/blob/main/docs/introduction/gym-users.md) covers porting a
training loop, seeding, wrappers and PettingZoo's parallel and AEC APIs.

## What's included

- **Drift and task switching:** cyclic, random-walk, procedural and
  agent-driven drift, per-lifetime schedules, and several environments in one
  lifetime. See [lifetimes and drift](https://github.com/Skyfall-Research/perpetua/blob/main/docs/native-api.md) and
  [task switching](https://github.com/Skyfall-Research/perpetua/blob/main/docs/task-switching.md).
- **Learners:** continuing PPO/IPPO, DQN/IQL and SAC in JAX, plus a PyTorch
  bridge. See [training](https://github.com/Skyfall-Research/perpetua/blob/main/docs/training.md).
- **Measurement:** streaming lifetime metrics, recovery, forgetting, regret,
  plasticity probes and IQM reporting. See [evaluation](https://github.com/Skyfall-Research/perpetua/blob/main/docs/evaluation.md).
- **Logging:** JSON Lines, CSV and TensorBoard sinks for a lifetime's metrics
  while it runs. See [logs](https://skyfall-research.github.io/perpetua/api/logs.html).
- **Rendering:** frames of the native worlds as a compiled function, and PNG or
  GIF export of any segment of a lifetime. See
  [rendering](https://skyfall-research.github.io/perpetua/api/rendering.html).
- **Checkpoints:** atomic full-state checkpoints (world, drift, keys, metrics,
  learner) and exact segment replay.
- **Adapters:** Gymnasium, PettingZoo and gymnax environments in, and Perpetua
  environments out to Gymnasium and PettingZoo tools. See
  [adapters](https://github.com/Skyfall-Research/perpetua/blob/main/docs/adapters.md) and [multi-agent](https://github.com/Skyfall-Research/perpetua/blob/main/docs/marl.md).
- **Writing your own environment:** a four-step
  [tutorial](https://github.com/Skyfall-Research/perpetua/blob/main/docs/tutorials/custom-environment/index.md) and the
  `pp.testing.check_env` contract checker.

## Performance

On one NVIDIA H200 GPU, PPO on the JAX-native CartPole lifetime processes 21×
as many environment steps per second as PyTorch PPO on one Gymnasium
`AsyncVectorEnv` worker. [Measured claims](https://github.com/Skyfall-Research/perpetua/blob/main/docs/measurement.md) has the
setup, the comparison with 128 lifetimes side by side, the other claims and
their limits.

## Documentation

The documentation is at [skyfall-research.github.io/perpetua](https://skyfall-research.github.io/perpetua/).

- [Installation](https://skyfall-research.github.io/perpetua/introduction/installation.html), [concepts](https://skyfall-research.github.io/perpetua/introduction/concepts.html)
  and the [quickstart](https://skyfall-research.github.io/perpetua/tutorials/quickstart.html)
- [Tutorials](https://skyfall-research.github.io/perpetua/tutorials/index.html)
- [Environments](https://skyfall-research.github.io/perpetua/environments/index.html) and [benchmarks](https://skyfall-research.github.io/perpetua/presets/index.html)
- [API reference](https://skyfall-research.github.io/perpetua/api/index.html)
- [Stability](https://skyfall-research.github.io/perpetua/introduction/stability.html): what an alpha release may change

The [proposal talk](https://github.com/Skyfall-Research/perpetua/blob/main/docs/slides/Perpetua_Framework.pdf) (PDF, September
2026) gives the motivation. It predates the library, so its API sketch and
planned measurements are intentions, not results.

## Contributing

See [CONTRIBUTING.md](https://github.com/Skyfall-Research/perpetua/blob/main/CONTRIBUTING.md) for the engineering rules and the checks
every change runs.

## Related libraries and acknowledgements

Perpetua builds on other people's work, and we are grateful to the authors. The
PPO learner is adapted from [PureJaxRL](https://github.com/luchris429/purejaxrl)
(Lu et al.). The environments, interfaces and benchmarks Perpetua wraps or
reproduces come from [Gymnasium](https://github.com/Farama-Foundation/Gymnasium),
[PettingZoo](https://github.com/Farama-Foundation/PettingZoo),
[MPE2](https://github.com/Farama-Foundation/MPE2),
[gymnax](https://github.com/RobertTLange/gymnax) (with its JAX versions of
[MinAtar](https://github.com/kenjyoung/MinAtar) and
[bsuite](https://github.com/google-deepmind/bsuite) tasks),
[JaxMARL](https://github.com/bold-lab-ai/JaxMARL),
[Meta-World](https://github.com/Farama-Foundation/Metaworld) and the Continual
World benchmark, [COOM](https://github.com/TTomilin/COOM) and
[ViZDoom](https://github.com/Farama-Foundation/ViZDoom),
[MEAL](https://github.com/TTomilin/MEAL),
[AgarCL](https://github.com/AgarCL/AgarCL),
[EnvPool](https://github.com/sail-sg/envpool),
[MuJoCo and MJX](https://github.com/google-deepmind/mujoco) and the
[MORPHEUS evaluation suite](https://github.com/Skyfall-Research/morpheus-evals).
`BeanWorld-v0` is an original implementation in the style of
[Jelly Bean World](https://github.com/eaplatanios/jelly-bean-world). These are
optional dependencies and are not vendored; each keeps its own licence, listed in
[THIRD_PARTY_NOTICES.md](https://github.com/Skyfall-Research/perpetua/blob/main/THIRD_PARTY_NOTICES.md).

## Citation

If you use Perpetua, please cite it and the benchmarks you run.
[How to cite](https://github.com/Skyfall-Research/perpetua/blob/main/docs/introduction/citing.md) lists their papers.

```bibtex
@misc{perpetua,
  title        = {Perpetua: Never-Ending, Changing Worlds for Continual Reinforcement Learning},
  author       = {{Perpetua contributors}},
  year         = {2026},
  howpublished = {\url{https://github.com/Skyfall-Research/perpetua}},
  note         = {Version 0.0.1a1}
}
```

## Licence

Perpetua is released under the [MIT licence](https://github.com/Skyfall-Research/perpetua/blob/main/LICENSE).
