"""Frames of a lifetime: draw a state, record a segment, write PNG or GIF.

A frame is drawn from the full state, so it shows what the agent is not told:
the goal, a hidden mass, a partner's slot. Rendering is an evaluator's tool,
like ``env.privileged``; frames never reach a policy through ``obs`` or
``info``.

An environment draws itself with ``render(state) -> uint8 (height, width, 3)``,
a pure function that compiles and vmaps. The native worlds define it; an
environment written against :class:`~perpetua.params.DriftEnv` gets it by
defining ``render(self, state, params)``, which receives the effective
parameters. :func:`board`, :func:`cells` and :func:`discs` are the drawing
primitives the native worlds use.
"""

# JAX 0.11 leaves device/tracer members partly untyped; other strict checks stay enabled.
# pyright: reportUnknownMemberType=false

import math
import struct
import zlib
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from perpetua.core import Environment, as_int, requires_extra
from perpetua.runtime import Lifetime, Policy, tick

__all__ = [
    "AGENT",
    "CLOSED",
    "GOAL",
    "INACTIVE",
    "INK",
    "LINE",
    "OPEN",
    "SURFACE",
    "agents",
    "board",
    "cells",
    "discs",
    "frame",
    "record",
    "save",
]

# sRGB colours shared by the native worlds, matching the documentation figures.
#: An empty cell.
SURFACE = (255, 255, 255)
#: The lines between cells.
LINE = (195, 194, 183)
#: A goal or target cell.
GOAL = (235, 104, 52)
#: A learner-controlled agent.
AGENT = (42, 120, 214)
#: An agent slot that is not active.
INACTIVE = (137, 135, 129)
#: An open door, or a scripted partner.
OPEN = (47, 143, 91)
#: A closed door, or a scripted opponent.
CLOSED = (208, 59, 59)
#: An agent in ``BeanWorld-v0``, or a forager at its largest mass.
INK = (11, 11, 11)


type Color = ArrayLike | tuple[int, int, int]


def _rgb(color: Color) -> jax.Array:
    return jnp.asarray(np.asarray(color) if isinstance(color, tuple) else color).astype(jnp.uint8)


def _pixels(size: int, cell: int) -> tuple[jax.Array, jax.Array]:
    side = jnp.arange(size * cell + 1)
    return side[:, None], side[None, :]


def board(size: int, cell: int = 16) -> jax.Array:
    """An empty ``size`` x ``size`` grid, uint8 (size*cell + 1, size*cell + 1, 3).

    Each cell is ``cell`` pixels wide including its top and left line; the
    extra pixel closes the bottom and right border.
    """
    size = as_int(size, "size must be a positive integer.", minimum=1)
    cell = as_int(cell, "cell must be an integer >= 4.", minimum=4)
    rows, columns = _pixels(size, cell)
    line = (rows % cell == 0) | (columns % cell == 0)
    return jnp.where(line[..., None], _rgb(LINE), _rgb(SURFACE))


def _count(image: jax.Array, cell: int) -> int:
    return (image.shape[0] - 1) // cell


def cells(
    image: jax.Array,
    where: ArrayLike,
    color: Color,
    *,
    cell: int = 16,
    mask: ArrayLike | None = None,
) -> jax.Array:
    """Fill grid cells with an inset square.

    ``where`` is integer (count, 2) rows and columns, ``color`` is (3,) or
    (count, 3) and ``mask`` an optional bool (count,) selecting which to draw.
    Later entries paint over earlier ones.
    """
    where = jnp.asarray(where)
    colors = jnp.broadcast_to(_rgb(color), (where.shape[0], 3))
    shown = jnp.ones(where.shape[0], dtype=jnp.bool_) if mask is None else jnp.asarray(mask)
    rows, columns = _pixels(_count(image, cell), cell)
    inset = max(1, cell // 8)
    inside = (
        (rows % cell > inset)
        & (rows % cell < cell - inset)
        & (columns % cell > inset)
        & (columns % cell < cell - inset)
    )
    for index in range(where.shape[0]):
        hit = inside & (rows // cell == where[index, 0]) & (columns // cell == where[index, 1])
        image = jnp.where((hit & shown[index])[..., None], colors[index], image)
    return image


def discs(
    image: jax.Array,
    where: ArrayLike,
    color: Color,
    *,
    cell: int = 16,
    mask: ArrayLike | None = None,
) -> jax.Array:
    """Draw a disc at the centre of grid cells; arguments as in :func:`cells`."""
    where = jnp.asarray(where)
    colors = jnp.broadcast_to(_rgb(color), (where.shape[0], 3))
    shown = jnp.ones(where.shape[0], dtype=jnp.bool_) if mask is None else jnp.asarray(mask)
    rows, columns = _pixels(_count(image, cell), cell)
    radius = 0.3 * cell
    for index in range(where.shape[0]):
        centre = (where[index].astype(jnp.float32) + 0.5) * cell
        hit = (rows - centre[0]) ** 2 + (columns - centre[1]) ** 2 <= radius**2
        image = jnp.where((hit & shown[index])[..., None], colors[index], image)
    return image


def agents(
    image: jax.Array,
    positions: ArrayLike,
    active: ArrayLike,
    *,
    cell: int = 16,
    color: Color = AGENT,
) -> jax.Array:
    """Draw one disc per agent slot, grey where ``active`` (count,) is False."""
    live = jnp.asarray(active)[:, None]
    colors = jnp.where(live, _rgb(color), _rgb(INACTIVE))
    return discs(image, positions, colors, cell=cell)


def frame(env: Environment[Any], state: Any) -> jax.Array:
    """Draw ``state`` with the environment's ``render``: uint8 (height, width, 3).

    Raises ``ValueError`` for an environment that does not define ``render``.
    """
    render = getattr(env, "render", None)
    if render is None:
        env_id = env.metadata.get("env_id", type(env).__name__)
        raise ValueError(
            f"{env_id} does not define render(state). The native worlds do; for another "
            "environment, define render(self, state, params) on the world a DriftEnv wraps."
        )
    return cast(jax.Array, render(state))


def record[StateT](
    env: Environment[StateT], policy: Policy, carry: Lifetime[StateT], *, ticks: int
) -> tuple[Lifetime[StateT], jax.Array]:
    """Advance ``ticks`` ticks and return the frames seen on the way.

    The lifetime advances exactly as :class:`~perpetua.runtime.Runner` would
    advance it, so recording a segment does not change it. Frame ``i`` shows
    the state before tick ``i``; the result is uint8 (ticks, height, width, 3).
    Compile it with ``jax.jit`` to record more than one segment.
    """
    ticks = as_int(ticks, "ticks must be a positive integer.", minimum=1)
    frame(env, carry.state)

    def advance(state: Lifetime[StateT], _: None) -> tuple[Lifetime[StateT], jax.Array]:
        return tick(env, policy, state), frame(env, state.state)

    return jax.lax.scan(advance, carry, None, length=ticks)


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def _png(frames: np.ndarray, fps: float) -> bytes:
    count, height, width, _ = frames.shape
    packed = [
        zlib.compress(b"".join(b"\x00" + row.tobytes() for row in image), 9) for image in frames
    ]
    out = [
        b"\x89PNG\r\n\x1a\n",
        _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)),
    ]
    if count == 1:
        return b"".join((*out, _chunk(b"IDAT", packed[0]), _chunk(b"IEND", b"")))
    # An animated PNG: every frame replaces the whole canvas and the loop never ends.
    out.append(_chunk(b"acTL", struct.pack(">II", count, 0)))
    # A frame lasts delay / base seconds, both 16-bit: milliseconds while they
    # fit (about 65 s a frame), whole seconds beyond that.
    delay, base = max(1, round(1000 / fps)), 1000
    if delay > 0xFFFF:
        delay, base = round(1 / fps), 1
    if delay > 0xFFFF:
        raise ValueError(f"fps is too low for a PNG frame (at most 65535 s). Got {fps!r}.")
    sequence = 0
    for index, data in enumerate(packed):
        control = struct.pack(">IIIIIHHBB", sequence, width, height, 0, 0, delay, base, 0, 0)
        out.append(_chunk(b"fcTL", control))
        sequence += 1
        if index == 0:
            out.append(_chunk(b"IDAT", data))
        else:
            out.append(_chunk(b"fdAT", struct.pack(">I", sequence) + data))
            sequence += 1
    return b"".join((*out, _chunk(b"IEND", b"")))


def save(path: str | Path, frames: ArrayLike, *, fps: float = 8.0, scale: int = 1) -> None:
    """Write one frame or a sequence of frames to ``path``.

    ``frames`` is uint8 (height, width, 3) or (count, height, width, 3). The
    suffix chooses the format: ``.png`` writes a PNG, animated when there is
    more than one frame, with no extra dependency; ``.gif`` needs Pillow,
    which the ``render`` extra installs. ``scale`` repeats every pixel that
    many times in both directions and ``fps`` sets the playback speed. A GIF
    frame lasts a whole number of hundredths of a second, at least two, so
    its speed is the nearest such value and at most 50 fps; a PNG is exact to
    the millisecond. Raises ``ValueError`` for another suffix, shape or dtype,
    and for an ``fps`` too low for the format (a frame lasts at most 655.35 s
    in a GIF and 65535 s in a PNG).
    """
    scale = as_int(scale, "scale must be a positive integer.", minimum=1)
    if isinstance(fps, bool) or not 0 < fps < math.inf:
        raise ValueError(f"fps must be positive and finite. Got {fps!r}.")
    images = np.asarray(frames)
    if images.ndim == 3:
        images = images[None]
    if images.ndim != 4 or images.shape[-1] != 3 or images.dtype != np.uint8 or 0 in images.shape:
        raise ValueError(
            "frames must be uint8 (height, width, 3) or (count, height, width, 3). "
            f"Got {images.dtype} {images.shape}."
        )
    images = images.repeat(scale, axis=1).repeat(scale, axis=2)
    target = Path(path)
    suffix = target.suffix.lower()
    if suffix == ".png":
        target.write_bytes(_png(images, fps))
    elif suffix == ".gif":
        # Viewers replace a delay under 20 ms with a slow default.
        hundredths = max(2, round(100 / fps))
        if hundredths > 0xFFFF:
            raise ValueError(f"fps is too low for a GIF frame (at most 655.35 s). Got {fps!r}.")
        with requires_extra("render", "Writing a GIF"):
            from PIL import Image

        stills = [Image.fromarray(image) for image in images]
        stills[0].save(
            target,
            save_all=True,
            append_images=stills[1:],
            duration=10 * hundredths,
            loop=0,
        )
    else:
        raise ValueError(f"save writes .png or .gif. Got {target.name!r}.")
