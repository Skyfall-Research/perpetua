"""Sinks store exactly the rows they are given, and continue a file they are reopened on."""

# JAX transformation annotations are partial.
# pyright: reportUnknownMemberType=false

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import perpetua as pp


def _lifetime(ticks: int = 40, *, reference: Any = None) -> Any:
    env = pp.make(
        "ContinualGrid-v0", size=4, num_agents=2, drift=pp.drift.Cyclic([(3, 3), (0, 0)], 16)
    )
    runner = pp.runtime.Runner(env, pp.policies.greedy, ticks=ticks, reference=reference)
    return runner(pp.runtime.init_lifetime(env, seed=0, window_size=8))


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_scalars_reads_the_carry_averaged_over_agents_or_for_one_slot() -> None:
    state = _lifetime().metrics
    row = pp.logs.scalars(state)
    assert list(row) == [
        "tick",
        "reward/mean",
        "reward/window",
        "reward/ema",
        "reward/std",
        "healthy",
    ]
    assert row["tick"] == 40
    assert type(row["tick"]) is int
    assert row["healthy"] is True
    assert row["reward/mean"] == pytest.approx(float(np.asarray(state.mean).mean()))
    assert row["reward/window"] == pytest.approx(float(np.asarray(state.window_mean).mean()))
    assert row["reward/mean"] > 0
    per_slot = [pp.logs.scalars(state, agent=slot)["reward/mean"] for slot in range(2)]
    assert per_slot == pytest.approx(np.asarray(state.mean).tolist())
    assert per_slot[0] != per_slot[1]


def test_scalars_reports_switches_and_regret_only_on_request() -> None:
    quiet = _lifetime(ticks=8).metrics
    assert pp.logs.scalars(quiet, switches=True)["switch/since"] == -1
    assert pp.logs.scalars(quiet, switches=True)["switch/recovered_at"] == -1
    switched = _lifetime(ticks=40).metrics  # switches at ticks 16 and 32
    row = pp.logs.scalars(switched, switches=True)
    assert row["switch/since"] == int(switched.since_switch)
    assert 0 <= row["switch/since"] < 16
    against = _lifetime(ticks=40, reference=pp.policies.random).metrics
    regret = pp.logs.scalars(against, regret=True)
    assert regret["regret/mean"] == pytest.approx(float(np.asarray(against.regret_mean).mean()))
    assert regret["regret/mean"] < 0  # the greedy policy earns more than the random reference
    assert "regret/mean" not in pp.logs.scalars(against)


def test_scalars_refuses_a_batch_and_an_unknown_slot() -> None:
    state = _lifetime().metrics

    def twice(leaf: jax.Array) -> jax.Array:
        return jnp.stack([leaf, leaf])

    batch = jax.tree.map(twice, state)
    with pytest.raises(ValueError, match="index one lifetime first"):
        pp.logs.scalars(batch)
    with pytest.raises(ValueError, match=r"slot index in \[0, 2\)"):
        pp.logs.scalars(state, agent=2)


def test_json_lines_appends_rows_and_a_header_per_opening(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    with pp.logs.JSONLines(path, header={"seed": 0}) as sink:
        sink.write(1, {"reward": np.float32(0.5), "ticks": jnp.asarray(128), "ok": np.bool_(True)})
        sink.write(2, {"reward": float("nan"), "ticks": 256, "ok": False})
        # Every row is on disk before the sink closes.
        assert len(_rows(path)) == 3
    with pp.logs.JSONLines(path, header={"seed": 0, "resumed": True}) as sink:
        sink.write(3, {"reward": 1.0, "ticks": 384, "ok": True})
    assert _rows(path) == [
        {"header": {"seed": 0}},
        {"step": 1, "reward": 0.5, "ticks": 128, "ok": True},
        {"step": 2, "reward": None, "ticks": 256, "ok": False},
        {"header": {"seed": 0, "resumed": True}},
        {"step": 3, "reward": 1.0, "ticks": 384, "ok": True},
    ]


def test_csv_fixes_its_columns_and_continues_an_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "run.csv"
    with pp.logs.CSV(path) as sink:
        sink.write(1, {"reward": 0.5, "ticks": 128})
        with pytest.raises(ValueError, match="has the columns"):
            sink.write(2, {"reward": 0.5})
    with pp.logs.CSV(path) as sink:
        sink.write(2, {"reward": 0.25, "ticks": 256})
        with pytest.raises(ValueError, match="has the columns"):
            sink.write(3, {"ticks": 384, "reward": 0.5})
    with path.open(newline="") as stored:
        assert list(csv.reader(stored)) == [
            ["step", "reward", "ticks"],
            ["1", "0.5", "128"],
            ["2", "0.25", "256"],
        ]


def test_sinks_refuse_arrays_text_and_a_value_named_step(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    with pp.logs.JSONLines(path) as sink:
        with pytest.raises(ValueError, match="stores real scalars"):
            sink.write(1, {"reward": np.zeros(2)})
        with pytest.raises(ValueError, match="stores real scalars"):
            sink.write(1, {"name": "ppo"})
        with pytest.raises(ValueError, match="sink's own column"):
            sink.write(1, {"step": 3})
        with pytest.raises(ValueError, match="non-negative integer"):
            sink.write(-1, {"reward": 0.0})
    assert path.read_text() == ""


def test_many_writes_the_same_row_everywhere(tmp_path: Path) -> None:
    with pp.logs.Many(
        pp.logs.JSONLines(tmp_path / "a.jsonl"), pp.logs.CSV(tmp_path / "a.csv")
    ) as sink:
        sink.write(5, pp.logs.scalars(_lifetime().metrics))
    row = _rows(tmp_path / "a.jsonl")[0]
    assert row["step"] == 5
    assert row["tick"] == 40
    with (tmp_path / "a.csv").open(newline="") as stored:
        header, values = list(csv.reader(stored))
    assert header == list(row)
    assert float(values[header.index("reward/mean")]) == pytest.approx(row["reward/mean"])
    with pytest.raises(ValueError, match="at least one sink"):
        pp.logs.Many()


def test_tensorboard_stores_each_value_as_a_scalar_at_its_step(tmp_path: Path) -> None:
    pytest.importorskip("tensorboardX")
    reader = pytest.importorskip("tensorboard.backend.event_processing.event_accumulator")
    with pp.logs.TensorBoard(tmp_path / "events") as sink:
        sink.write(1, {"reward/mean": 0.25, "healthy": True})
        sink.write(2, {"reward/mean": 0.5, "healthy": True})
    with pp.logs.TensorBoard(tmp_path / "events") as sink:
        sink.write(3, {"reward/mean": 0.75, "healthy": False})
    events = reader.EventAccumulator(str(tmp_path / "events"))
    events.Reload()
    assert sorted(events.Tags()["scalars"]) == ["healthy", "reward/mean"]
    # Two files opened within one second have no defined order between them.
    stored = sorted((event.step, event.value) for event in events.Scalars("reward/mean"))
    assert stored == [(1, 0.25), (2, 0.5), (3, 0.75)]
    healthy = sorted((event.step, event.value) for event in events.Scalars("healthy"))
    assert healthy == [(1, 1.0), (2, 1.0), (3, 0.0)]


def test_tensorboard_without_its_writer_names_the_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "tensorboardX", None)
    with pytest.raises(ImportError, match=r'pip install "perpetua-rl\[tensorboard\]"'):
        pp.logs.TensorBoard(tmp_path / "events")


def test_a_logged_training_run_matches_the_carry_it_was_read_from(tmp_path: Path) -> None:
    pytest.importorskip("flax")
    from perpetua.agents import PPO, PPOConfig, PPORunner

    env = pp.make("ContinualGrid-v0", size=3, num_agents=4)
    trainer = PPORunner(env, PPO(action_size=5, config=PPOConfig(rollout_steps=32)))
    state = trainer.init(seed=0, window_size=32)
    with pp.logs.JSONLines(tmp_path / "train.jsonl") as sink:
        for _ in range(3):
            state = trainer(state)
            sink.write(state.updates.to_int(), pp.logs.scalars(state.lifetime.metrics))
    rows = _rows(tmp_path / "train.jsonl")
    assert [row["step"] for row in rows] == [1, 2, 3]
    assert [row["tick"] for row in rows] == [32, 64, 96]
    assert rows[-1]["reward/mean"] == pytest.approx(
        float(np.asarray(state.lifetime.metrics.mean).mean())
    )
    assert all(math.isfinite(row["reward/std"]) for row in rows)


def test_csv_refuses_a_file_whose_last_row_was_cut_short(tmp_path: Path) -> None:
    path = tmp_path / "run.csv"
    with pp.logs.CSV(path) as sink:
        sink.write(1, {"reward": 0.5, "ticks": 128})
    path.write_text(path.read_text() + "2,0.2")
    with pytest.raises(ValueError, match="does not end in a newline"):
        pp.logs.CSV(path)
    assert path.read_text().endswith("2,0.2")


def test_json_lines_with_a_header_that_is_not_json_opens_nothing(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    with pytest.raises(ValueError, match="Out of range float values"):
        pp.logs.JSONLines(path, header={"rate": float("nan")})
    assert not path.exists()


def test_many_closes_every_sink_when_one_fails_to_close() -> None:
    closed: list[str] = []

    class Recorder:
        def __init__(self, name: str, *, fails: bool = False) -> None:
            self.name, self.fails = name, fails

        def write(self, step: int, values: Any) -> None:
            del step, values

        def close(self) -> None:
            closed.append(self.name)
            if self.fails:
                raise OSError("disk full")

    sink = pp.logs.Many(Recorder("a", fails=True), Recorder("b"))
    with pytest.raises(OSError, match="disk full"):
        sink.close()
    assert closed == ["a", "b"]


def test_json_lines_refuses_a_file_whose_last_row_was_cut_short(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text('{"step": 1, "reward": 0.5}\n{"step": 2, "rew')
    with pytest.raises(ValueError, match="does not end in a newline"):
        pp.logs.JSONLines(path)
    assert path.read_text().endswith('"rew')


def test_csv_on_a_file_of_blank_lines_writes_its_header(tmp_path: Path) -> None:
    path = tmp_path / "run.csv"
    path.write_text("\n")
    with pp.logs.CSV(path) as sink:
        sink.write(1, {"reward": 0.5})
    with path.open(newline="") as stored:
        assert [row for row in csv.reader(stored) if row] == [["step", "reward"], ["1", "0.5"]]
