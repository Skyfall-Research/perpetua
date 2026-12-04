"""Frames: what a state draws, that recording leaves the lifetime alone, and the files."""

# JAX transformation annotations are partial.
# pyright: reportUnknownMemberType=false

import sys
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from PIL import Image

import perpetua as pp
from perpetua.envs.door_grid import DoorParams
from perpetua.envs.forager_grid import ForagerParams

NATIVE = (
    "ContinualGrid-v0",
    "DoorGrid-v0",
    "ForagerGrid-v0",
    "BeanWorld-v0",
    "CooperativeGrid-v0",
    "PartnerGrid-v0",
    "OpponentGrid-v0",
)
CELL = 16


def _centre(image: Any, row: int, column: int) -> tuple[int, ...]:
    return tuple(int(v) for v in np.asarray(image)[row * CELL + 8, column * CELL + 8])


def _corner(image: Any, row: int, column: int) -> tuple[int, ...]:
    """A pixel of the cell's inset square that an agent's disc never covers."""
    return tuple(int(v) for v in np.asarray(image)[row * CELL + 3, column * CELL + 3])


@pytest.mark.parametrize("env_id", NATIVE)
def test_every_native_world_draws_itself_compiled_and_batched(env_id: str) -> None:
    env: Any = pp.make(env_id)
    state, _, _ = env.init(jax.random.key(0))
    image = env.render(state)
    assert image.dtype == jnp.uint8
    assert image.ndim == 3
    assert image.shape[-1] == 3
    assert image.shape[0] == image.shape[1]
    compiled: Any = jax.jit(env.render)
    np.testing.assert_array_equal(compiled(state), image)

    def start(key: jax.Array) -> Any:
        return env.init(key)[0]

    def third(leaf: jax.Array) -> jax.Array:
        return leaf[2]

    states = jax.vmap(start)(jax.random.split(jax.random.key(1), 3))
    batch = jax.vmap(env.render)(states)
    assert batch.shape == (3, *image.shape)
    np.testing.assert_array_equal(batch[2], env.render(jax.tree.map(third, states)))


def test_goal_and_agents_are_drawn_where_the_state_puts_them() -> None:
    env: Any = pp.make("ContinualGrid-v0", size=5, num_agents=2)
    state, _, _ = env.init(jax.random.key(0))
    world = state.env._replace(
        positions=jnp.asarray([[1, 2], [3, 0]]), active=jnp.asarray([True, False])
    )
    image = env.render(state._replace(env=world))
    assert image.shape == (5 * CELL + 1, 5 * CELL + 1, 3)
    assert _centre(image, 4, 4) == pp.render.GOAL
    assert _centre(image, 1, 2) == pp.render.AGENT
    assert _centre(image, 3, 0) == pp.render.INACTIVE
    assert _centre(image, 0, 0) == pp.render.SURFACE
    assert tuple(int(v) for v in np.asarray(image)[CELL, 5]) == pp.render.LINE


def test_frame_uses_the_effective_parameters_after_drift() -> None:
    env: Any = pp.make("ContinualGrid-v0", size=5, drift=pp.drift.Cyclic([(4, 4), (0, 0)], 3))
    state, _, _ = env.init(jax.random.key(0))
    before = env.render(state)
    for tick in range(3):
        state, _, _, _ = env.step(state, jnp.zeros(1, jnp.int32), jax.random.key(tick))
    after = env.render(state)
    assert _corner(before, 4, 4) == pp.render.GOAL
    assert _corner(before, 0, 0) == pp.render.SURFACE
    assert _corner(after, 0, 0) == pp.render.GOAL
    assert _corner(after, 4, 4) == pp.render.SURFACE


def test_door_edges_show_which_moves_are_open() -> None:
    env: Any = pp.make("DoorGrid-v0", size=5)
    state, _, _ = env.init(jax.random.key(0))
    image = np.asarray(env.env.render(state.env, DoorParams(jnp.asarray([1.0, 0.0, 0.0, 1.0]))))
    middle = 2 * CELL + 8
    assert tuple(image[0, middle]) == pp.render.OPEN  # up
    assert tuple(image[-1, middle]) == pp.render.CLOSED  # down
    assert tuple(image[middle, 0]) == pp.render.CLOSED  # left
    assert tuple(image[middle, -1]) == pp.render.OPEN  # right


def test_forager_darkens_with_its_hidden_mass() -> None:
    env: Any = pp.make("ForagerGrid-v0", size=4, max_mass=8.0)
    state, _, _ = env.init(jax.random.key(0))
    row, column = (int(v) for v in state.env.positions[0])
    light = env.env.render(state.env, ForagerParams(jnp.asarray([1.0])))
    heavy = env.env.render(state.env, ForagerParams(jnp.asarray([8.0])))
    assert _centre(light, row, column) == pp.render.AGENT
    assert _centre(heavy, row, column) == pp.render.INK


def test_bean_world_draws_items_agents_and_collected_cells() -> None:
    env: Any = pp.make("BeanWorld-v0", size=16)
    state, _, _ = env.init(jax.random.key(0))
    image = np.asarray(env.render(state, cell=2))
    assert image.shape == (32, 32, 3)
    row, column = (int(v) for v in state.env.positions[0])
    assert tuple(image[2 * row, 2 * column]) == pp.render.INK
    items = np.asarray(state.env.items)
    filled = np.argwhere(items > 0)
    filled = filled[(filled != (row, column)).any(axis=1)]
    assert len(filled) > 0
    r, c = (int(v) for v in filled[0])
    assert tuple(image[2 * r, 2 * c]) != pp.render.SURFACE
    emptied = state.env._replace(
        emptied=state.env.emptied.at[r, c].set(True),
        collected=state.env.collected.at[r, c].set(state.env.tick),
    )
    cleared = np.asarray(env.render(state._replace(env=emptied), cell=2))
    assert tuple(cleared[2 * r, 2 * c]) == pp.render.SURFACE


def test_recording_advances_the_lifetime_exactly_as_the_runner_does() -> None:
    env: Any = pp.make("ContinualGrid-v0", size=6, drift=pp.drift.Cyclic([(5, 5), (0, 0)], 7))
    start = pp.runtime.init_lifetime(env, seed=3)

    def segment(carry: Any) -> tuple[Any, jax.Array]:
        return pp.render.record(env, pp.policies.random, carry, ticks=20)

    recorded, frames = cast(tuple[Any, jax.Array], jax.jit(segment)(start))
    expected = pp.runtime.Runner(env, pp.policies.random, ticks=20)(start)
    for got, want in zip(jax.tree.leaves(recorded), jax.tree.leaves(expected), strict=True):
        if jnp.issubdtype(got.dtype, jax.dtypes.prng_key):
            got, want = jax.random.key_data(got), jax.random.key_data(want)
        np.testing.assert_array_equal(got, want)
    assert frames.shape == (20, 6 * CELL + 1, 6 * CELL + 1, 3)
    assert frames.dtype == jnp.uint8
    np.testing.assert_array_equal(frames[0], env.render(start.state))
    # The goal moves at tick 7, so frames 6 and 7 differ in the goal cells.
    assert _corner(frames[6], 5, 5) == pp.render.GOAL
    assert _corner(frames[7], 0, 0) == pp.render.GOAL


def test_oracle_and_one_hot_wrappers_draw_the_wrapped_world() -> None:
    env: Any = pp.make("ContinualGrid-v0", drift=pp.drift.Cyclic([(4, 4), (0, 0)], 3))
    exposed: Any = pp.Oracle(env, expose=["task_id"])
    coded: Any = pp.OneHotObservation(exposed, field="task_id", size=2)
    state, _, _ = coded.init(jax.random.key(0))
    np.testing.assert_array_equal(pp.render.frame(coded, state), env.render(state))
    np.testing.assert_array_equal(pp.render.frame(exposed, state), env.render(state))


def test_an_environment_without_render_is_refused_by_name() -> None:
    pytest.importorskip("gymnax")
    env = pp.make("gymnax/CartPole-v1")
    state, _, _ = env.init(jax.random.key(0))
    with pytest.raises(ValueError, match=r"gymnax/CartPole-v1 does not define render"):
        pp.render.frame(env, state)
    with pytest.raises(ValueError, match=r"does not define render"):
        pp.render.record(env, pp.policies.random, pp.runtime.init_lifetime(env, seed=0), ticks=2)


def test_png_round_trips_one_frame_and_an_animation(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, size=(4, 6, 9, 3), dtype=np.uint8)
    pp.render.save(tmp_path / "one.png", frames[0])
    with Image.open(tmp_path / "one.png") as still:
        assert getattr(still, "n_frames", 1) == 1
        np.testing.assert_array_equal(np.asarray(still.convert("RGB")), frames[0])
    pp.render.save(tmp_path / "many.png", frames, fps=4, scale=2)
    with cast(Any, Image.open(tmp_path / "many.png")) as moving:
        assert moving.n_frames == 4
        assert moving.size == (18, 12)
        for index in range(4):
            moving.seek(index)
            assert moving.info["duration"] == 250
            np.testing.assert_array_equal(
                np.asarray(moving.convert("RGB")), frames[index].repeat(2, 0).repeat(2, 1)
            )


def test_gif_keeps_the_frames_and_the_playback_time(tmp_path: Path) -> None:
    env: Any = pp.make("ContinualGrid-v0", size=4)
    _, frames = pp.render.record(
        env, pp.policies.random, pp.runtime.init_lifetime(env, seed=0), ticks=12
    )
    pp.render.save(tmp_path / "run.gif", frames, fps=5)
    with cast(Any, Image.open(tmp_path / "run.gif")) as moving:
        assert moving.format == "GIF"
        assert moving.size == (65, 65)
        moving.seek(0)
        np.testing.assert_array_equal(np.asarray(moving.convert("RGB")), frames[0])
        # Pillow merges identical neighbouring frames and adds their durations.
        total = 0
        for index in range(moving.n_frames):
            moving.seek(index)
            total += moving.info["duration"]
        assert total == 12 * 200


def test_save_rejects_other_formats_shapes_and_dtypes(tmp_path: Path) -> None:
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match=r"writes \.png or \.gif"):
        pp.render.save(tmp_path / "run.mp4", frame)
    with pytest.raises(ValueError, match="frames must be uint8"):
        pp.render.save(tmp_path / "run.png", frame.astype(np.float32))
    with pytest.raises(ValueError, match="frames must be uint8"):
        pp.render.save(tmp_path / "run.png", np.zeros((4, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="fps must be positive"):
        pp.render.save(tmp_path / "run.png", frame, fps=0)
    assert not list(tmp_path.iterdir())


def test_gif_without_pillow_names_the_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "PIL", None)
    with pytest.raises(ImportError, match=r'pip install "perpetua-rl\[render\]"'):
        pp.render.save(tmp_path / "run.gif", np.zeros((4, 4, 3), dtype=np.uint8))


@pytest.mark.parametrize(("fps", "milliseconds"), [(8, 120), (60, 20), (240, 20), (0.5, 2000)])
def test_gif_frames_last_the_nearest_hundredths_and_never_under_two(
    tmp_path: Path, fps: float, milliseconds: int
) -> None:
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, size=(3, 4, 4, 3), dtype=np.uint8)
    pp.render.save(tmp_path / "run.gif", frames, fps=fps)
    with cast(Any, Image.open(tmp_path / "run.gif")) as moving:
        assert moving.n_frames == 3
        for index in range(3):
            moving.seek(index)
            assert moving.info["duration"] == milliseconds


def test_slow_animated_png_counts_whole_seconds_and_refuses_what_cannot_fit(
    tmp_path: Path,
) -> None:
    frames = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    frames[1] = 255
    pp.render.save(tmp_path / "slow.png", frames, fps=0.01)
    with cast(Any, Image.open(tmp_path / "slow.png")) as moving:
        assert moving.n_frames == 2
        assert moving.info["duration"] == 100_000
    with pytest.raises(ValueError, match="fps is too low for a PNG frame"):
        pp.render.save(tmp_path / "never.png", frames, fps=1e-6)
    assert not (tmp_path / "never.png").exists()


def test_a_wrapper_around_a_world_without_render_is_refused_by_name() -> None:
    inner: Any = pp.make("ContinualGrid-v0")

    class Bare:
        """The same world through the protocol alone, with no ``render``."""

        def __getattr__(self, name: str) -> Any:
            if name == "render":
                raise AttributeError(name)
            return getattr(inner, name)

    exposed: Any = pp.Oracle(cast(Any, Bare()), expose=["task_id"])
    state, _, _ = exposed.init(jax.random.key(0))
    with pytest.raises(ValueError, match=r"ContinualGrid-v0 does not define render"):
        pp.render.frame(exposed, state)
    coded: Any = pp.OneHotObservation(exposed, field="task_id", size=2)
    with pytest.raises(ValueError, match=r"ContinualGrid-v0 does not define render"):
        pp.render.frame(coded, state)


def test_save_refuses_a_speed_no_format_can_store(tmp_path: Path) -> None:
    frames = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    for fps in (float("inf"), float("nan"), True):
        with pytest.raises(ValueError, match="fps must be positive and finite"):
            pp.render.save(tmp_path / "run.png", frames, fps=fps)
    with pytest.raises(ValueError, match="fps is too low for a GIF frame"):
        pp.render.save(tmp_path / "never.gif", frames, fps=0.001)
    assert not (tmp_path / "never.gif").exists()


def test_animated_png_below_one_frame_a_second_keeps_milliseconds(tmp_path: Path) -> None:
    frames = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    pp.render.save(tmp_path / "slow.png", frames, fps=0.75)
    with cast(Any, Image.open(tmp_path / "slow.png")) as moving:
        assert moving.info["duration"] == 1333


def test_wrappers_pass_render_options_to_the_environment() -> None:
    env = pp.Oracle(pp.make("ContinualGrid-v0", size=3), expose=["task_id"])
    state, _, _ = env.init(jax.random.key(0))
    drawn = env.render(state, cell=8)
    inner: Any = env.env
    assert drawn.shape == inner.render(state, cell=8).shape != env.render(state).shape
