"""Write a lifetime's metrics to a file between chunks.

A lifetime never finishes, so its curves are read while it runs. A sink takes
one row of numbers per call, on the host, between compiled chunks:
:func:`scalars` turns a metrics carry into such a row and :class:`JSONLines`,
:class:`CSV` and :class:`TensorBoard` store it. Sinks append, so a resumed
lifetime continues the same file. Nothing here runs inside a compiled tick.
"""

# JAX 0.11 leaves device/tracer members partly untyped; other strict checks stay enabled.
# pyright: reportUnknownMemberType=false

import contextlib
import csv
import json
import math
import uuid
from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol, Self

import numpy as np

from perpetua import metrics
from perpetua.core import JSONValue, as_int, requires_extra

__all__ = [
    "Sink",
    "scalars",
    "JSONLines",
    "CSV",
    "TensorBoard",
    "Many",
]


class Sink(Protocol):
    """Anything that stores one row of named numbers per step."""

    def write(self, step: int, values: Mapping[str, object]) -> None:
        """Store ``values`` at ``step`` (a tick or update count)."""
        ...

    def close(self) -> None:
        """Flush and release the file."""
        ...


def scalars(
    state: metrics.Metrics,
    *,
    agent: int | None = None,
    switches: bool = False,
    regret: bool = False,
) -> dict[str, float | int | bool]:
    """One row of numbers from the metrics carry of one lifetime.

    Per-agent values are averaged over the agent slots, or read from slot
    ``agent``. The row always has ``tick``, ``reward/mean`` (per tick over the
    lifetime), ``reward/window`` (over the recent window), ``reward/ema``,
    ``reward/std`` and ``healthy``. ``switches=True`` adds
    ``switch/since`` (ticks since the last declared switch, -1 before the
    first) and ``switch/recovered_at`` (-1 while unrecovered);
    ``regret=True`` adds ``regret/mean`` and ``regret/window``, which are zero
    unless the runner was given a reference policy. Raises ``ValueError`` for
    a batch of lifetimes: index one first.
    """
    if np.ndim(state.total) != 1:
        raise ValueError(
            "scalars reads the metrics of one lifetime. This carry has leading batch axes "
            f"(total has shape {np.shape(state.total)}); index one lifetime first."
        )
    count = int(np.shape(state.total)[0])
    if agent is not None:
        agent = as_int(agent, f"agent must be a slot index in [0, {count}).", minimum=0)
        if agent >= count:
            raise ValueError(f"agent must be a slot index in [0, {count}). Got {agent}.")

    def read(values: Any) -> float:
        array = np.asarray(values, dtype=np.float64)
        return float(array.mean() if agent is None else array[agent])

    row: dict[str, float | int | bool] = {
        "tick": state.ticks.to_int(),
        "reward/mean": read(state.mean),
        "reward/window": read(state.window_mean),
        "reward/ema": read(state.ema),
        "reward/std": read(state.reward_std),
        "healthy": bool(state.healthy),
    }
    if switches:
        seen = bool(state.has_switch)
        row["switch/since"] = int(state.since_switch) if seen else -1
        row["switch/recovered_at"] = int(state.recovered_at) if seen else -1
    if regret:
        row["regret/mean"] = read(state.regret_mean)
        row["regret/window"] = read(state.regret_window_mean)
    return row


def _plain(value: object) -> float | int | bool:
    """A Python number from a Python, NumPy or JAX scalar."""
    item = np.asarray(value)
    if item.ndim != 0 or item.dtype.kind not in "biuf":
        raise ValueError(f"A sink stores real scalars. Got {item.dtype} with shape {item.shape}.")
    plain = item.item()
    return plain if isinstance(plain, bool | int) else float(plain)


def _row(step: int, values: Mapping[str, object]) -> dict[str, float | int | bool]:
    step = as_int(step, "step must be a non-negative integer.", minimum=0)
    if "step" in values:
        raise ValueError('"step" is the sink\'s own column; name the value differently.')
    return {"step": step, **{name: _plain(value) for name, value in values.items()}}


def _refuse_cut_short(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb") as stored:
        stored.seek(-1, 2)
        if stored.read(1) != b"\n":
            raise ValueError(
                f"{path.name} does not end in a newline, so its last row is "
                "incomplete. Repair or remove that line before continuing the file."
            )


class _File:
    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        raise NotImplementedError


class JSONLines(_File):
    """Append one JSON object per row to ``path``; every row is flushed.

    ``header`` is written once per opening as ``{"header": ...}`` before the
    rows, so a resumed run records the software it resumed with: pass
    ``pp.reporting.provenance()`` and the runner's ``metadata`` there. A
    non-finite value in a row is stored as ``null``; a header that is not
    JSON raises before the file is opened. A file whose last line was cut
    short is refused, not extended.
    """

    def __init__(self, path: str | Path, *, header: Mapping[str, JSONValue] | None = None) -> None:
        self.path = Path(path)
        first = None if header is None else json.dumps({"header": dict(header)}, allow_nan=False)
        _refuse_cut_short(self.path)
        self._file = self.path.open("a", encoding="utf-8")
        if first is not None:
            try:
                self._file.write(first + "\n")
                self._file.flush()
            except OSError:
                self._file.close()
                raise

    def _line(self, record: Mapping[str, object]) -> None:
        self._file.write(json.dumps(record, allow_nan=False) + "\n")
        self._file.flush()

    def write(self, step: int, values: Mapping[str, object]) -> None:
        """Append ``{"step": step, **values}`` as one line."""
        row = _row(step, values)
        self._line(
            {
                name: None if isinstance(value, float) and not math.isfinite(value) else value
                for name, value in row.items()
            }
        )

    def close(self) -> None:
        """Close the file."""
        self._file.close()


class CSV(_File):
    """Append rows to a CSV file whose columns are fixed by its first row.

    Opening an existing file continues it. A row with other columns than the
    file's raises ``ValueError``; nothing is written for it. A file whose last
    line was cut short is refused, not extended.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._columns: list[str] | None = None
        _refuse_cut_short(self.path)
        if self.path.exists() and self.path.stat().st_size > 0:
            with self.path.open(newline="", encoding="utf-8") as existing:
                # A file of blank lines has no header yet.
                self._columns = next(csv.reader(existing), None) or None
        self._file = self.path.open("a", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)

    def write(self, step: int, values: Mapping[str, object]) -> None:
        """Append one row; the first row of a new file also writes the header."""
        row = _row(step, values)
        if self._columns is None:
            self._columns = list(row)
            self._writer.writerow(self._columns)
        if list(row) != self._columns:
            raise ValueError(
                f"{self.path.name} has the columns {self._columns}; this row has {list(row)}."
            )
        self._writer.writerow(row.values())
        self._file.flush()

    def close(self) -> None:
        """Close the file."""
        self._file.close()


class TensorBoard(_File):
    """Write each value as a TensorBoard scalar under its name.

    Needs tensorboardX, which the ``tensorboard`` extra installs. Opening the
    same directory again adds a new event file beside the earlier ones, which
    TensorBoard reads as one run.
    """

    def __init__(self, directory: str | Path) -> None:
        with requires_extra("tensorboard", "Writing TensorBoard events"):
            from tensorboardX import SummaryWriter  # pyright: ignore[reportMissingTypeStubs]

        self.path = Path(directory)
        # tensorboardX names a file by the second it was opened; without a suffix a
        # second opening within that second would replace the first file.
        self._writer: Any = SummaryWriter(
            str(self.path), filename_suffix=f".{uuid.uuid4().hex[:8]}"
        )

    def write(self, step: int, values: Mapping[str, object]) -> None:
        """Add one scalar per value at ``step``."""
        row = _row(step, values)
        for name, value in row.items():
            if name != "step":
                self._writer.add_scalar(name, float(value), row["step"])
        self._writer.flush()

    def close(self) -> None:
        """Flush and close the event file."""
        self._writer.close()


class Many(_File):
    """Write every row to several sinks."""

    def __init__(self, *sinks: Sink) -> None:
        if not sinks:
            raise ValueError("Many needs at least one sink.")
        self.sinks = sinks

    def write(self, step: int, values: Mapping[str, object]) -> None:
        """Write the row to each sink in order."""
        for sink in self.sinks:
            sink.write(step, values)

    def close(self) -> None:
        """Close every sink, also when closing one of them raises."""
        with contextlib.ExitStack() as stack:
            for sink in reversed(self.sinks):
                stack.callback(sink.close)
