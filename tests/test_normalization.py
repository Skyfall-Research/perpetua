"""Running observation and reward statistics: what they hold and where they apply."""

# JAX transformation annotations are partial.
# pyright: reportUnknownMemberType=false

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from helpers import assert_same

import perpetua as pp
from perpetua.agents.ppo import IPPO, PPO, PPOConfig, PPORunner, Rollout

SMALL: dict[str, Any] = {"rollout_steps": 8, "epochs": 2, "minibatches": 2, "hidden_size": 8}
SLOTS, FEATURES, ACTIONS = 3, 4, 5


def _rollout(seed: int, *, steps: int = 8, scale: float = 1.0, shift: float = 0.0) -> Rollout:
    rng = np.random.default_rng(seed)
    active = rng.random((steps, SLOTS)) < 0.8
    active[0] = True
    return Rollout(
        obs=jnp.asarray(rng.normal(shift, scale, (steps, SLOTS, FEATURES)), jnp.float32),
        mask=jnp.ones((steps, SLOTS, ACTIONS), jnp.bool_),
        active=jnp.asarray(active),
        action=jnp.asarray(rng.integers(0, ACTIONS, (steps, SLOTS)), jnp.int32),
        value=jnp.asarray(rng.normal(size=(steps, SLOTS)), jnp.float32),
        reward=jnp.asarray(rng.normal(1.0, 2.0, (steps, SLOTS)), jnp.float32),
        log_prob=jnp.full((steps, SLOTS), -np.log(ACTIONS), jnp.float32),
    )


def _learner(**options: Any) -> tuple[PPO, Any]:
    agent = PPO(action_size=ACTIONS, config=PPOConfig(**SMALL, **options))
    return agent, agent.init(jnp.zeros((SLOTS, FEATURES)), jax.random.key(0))


def _update(agent: PPO, state: Any, rollout: Rollout, seed: int = 1) -> Any:
    return agent.update(state, rollout, jnp.zeros(SLOTS), jax.random.key(seed))[0]


def test_statistics_are_the_moments_of_every_active_sample_seen() -> None:
    agent, state = _learner(normalize_observations=True, normalize_rewards=True, gamma=0.9)
    rollouts = [_rollout(seed, shift=3.0, scale=2.0) for seed in range(3)]
    update: Any = jax.jit(agent.update)
    for rollout in rollouts:
        state = update(state, rollout, jnp.zeros(SLOTS), jax.random.key(1))[0]
    obs = np.concatenate([np.asarray(r.obs) for r in rollouts])
    active = np.concatenate([np.asarray(r.active) for r in rollouts])
    reward = np.concatenate([np.asarray(r.reward) for r in rollouts]).astype(np.float64)
    seen = obs[active].astype(np.float64)
    normalizer: Any = state.normalizer
    assert float(normalizer.samples) == active.sum()
    np.testing.assert_allclose(normalizer.obs_mean, seen.mean(axis=0), rtol=1e-4)
    np.testing.assert_allclose(normalizer.obs_var, seen.var(axis=0), rtol=1e-4)
    # A slot's return discounts over its active steps only and carries across rollouts.
    running = np.zeros(SLOTS)
    returns: list[float] = []
    for step in range(len(reward)):
        running = np.where(active[step], 0.9 * running + reward[step], running)
        returns.extend(running[active[step]])
    np.testing.assert_allclose(normalizer.returns, running, rtol=1e-4)
    np.testing.assert_allclose(normalizer.return_mean, np.mean(returns), rtol=1e-4)
    np.testing.assert_allclose(normalizer.return_var, np.var(returns), rtol=1e-4)


def test_a_step_size_keeps_the_statistics_moving_late_in_a_lifetime() -> None:
    def after_shift(step_size: float) -> float:
        agent, state = _learner(normalize_observations=True, normalization_step_size=step_size)
        for seed in range(6):
            state = _update(agent, state, _rollout(seed))
        state = _update(agent, state, _rollout(9, shift=10.0))
        return float(np.asarray(state.normalizer.obs_mean).mean())

    # After six rollouts around 0, one rollout around 10 is a seventh of the average.
    assert after_shift(0.0) == pytest.approx(10 / 7, abs=0.3)
    assert after_shift(0.5) == pytest.approx(5.0, abs=0.3)


def test_training_uses_the_statistics_the_rollout_was_collected_under() -> None:
    agent, state = _learner(normalize_observations=True, normalize_rewards=True)
    state = _update(agent, state, _rollout(0, shift=3.0, scale=2.0))
    held = state.normalizer
    rollout = _rollout(1, shift=3.0, scale=2.0)
    trained = _update(agent, state, rollout, seed=2)

    # The same update on a plain learner given the inputs the statistics produce.
    plain, plain_state = _learner()
    obs = np.clip((np.asarray(rollout.obs) - held.obs_mean) / np.sqrt(held.obs_var + 1e-8), -10, 10)
    scale = np.sqrt(np.asarray(trained.normalizer.return_var) + 1e-8)
    prepared = rollout._replace(
        obs=jnp.asarray(obs, jnp.float32),
        reward=jnp.asarray(np.clip(np.asarray(rollout.reward) / scale, -10, 10), jnp.float32),
    )
    start = plain_state._replace(
        params=state.params, opt_state=state.opt_state, gradient_steps=state.gradient_steps
    )
    expected = _update(plain, start, prepared, seed=2)
    for got, want in zip(
        jax.tree.leaves(trained.params), jax.tree.leaves(expected.params), strict=True
    ):
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
    assert not np.allclose(trained.normalizer.obs_mean, held.obs_mean)
    logits, _ = agent.evaluate(trained, rollout.obs[0])
    now = trained.normalizer
    inputs = np.clip(
        (np.asarray(rollout.obs[0]) - now.obs_mean) / np.sqrt(now.obs_var + 1e-8), -10, 10
    )
    wanted, _ = plain.evaluate(
        start._replace(params=trained.params), jnp.asarray(inputs, jnp.float32)
    )
    np.testing.assert_allclose(logits, wanted, rtol=1e-5, atol=1e-6)


def test_reward_normalisation_makes_training_independent_of_the_reward_scale() -> None:
    def trained(factor: float, **options: Any) -> list[np.ndarray]:
        agent, state = _learner(**options)
        for seed in range(3):
            rollout = _rollout(seed)
            state = _update(agent, state, rollout._replace(reward=rollout.reward * factor))
        return [np.asarray(leaf) for leaf in jax.tree.leaves(state.params)]

    for small, large in zip(
        trained(1.0, normalize_rewards=True), trained(1000.0, normalize_rewards=True), strict=True
    ):
        np.testing.assert_allclose(small, large, rtol=1e-3, atol=1e-5)
    # Without it the value targets, and so the parameters, follow the scale.
    plain = zip(trained(1.0), trained(1000.0), strict=True)
    assert max(float(np.abs(small - large).max()) for small, large in plain) > 1e-3


def test_the_defaults_leave_the_statistics_untouched() -> None:
    agent, state = _learner()
    trained = _update(agent, state, _rollout(0))
    assert_same(trained.normalizer, state.normalizer)
    assert trained.normalizer.obs_mean.shape == ()
    np.testing.assert_array_equal(
        agent.evaluate(state, _rollout(0).obs[0])[0],
        agent.network.apply(state.params, _rollout(0).obs[0])[0],  # pyright: ignore[reportIndexIssue]
    )


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"normalize_observations": 1}, "normalize_observations must be a boolean"),
        ({"normalize_rewards": "yes"}, "normalize_rewards must be a boolean"),
        ({"normalization_step_size": 1.5}, r"normalization_step_size must be in \[0, 1\]"),
        ({"normalize_observations": True, "torso": "cnn"}, "is for vector observations"),
        ({"normalize_rewards": True, "reward_centering": True}, "not supported together"),
    ],
)
def test_normalisation_config_validation(options: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        PPOConfig(**options)


def test_ppo_trains_with_normalisation_and_checkpoints_exactly(tmp_path: Path) -> None:
    env = pp.make("ContinualGrid-v0", size=3, num_agents=2)
    config = PPOConfig(**SMALL, normalize_observations=True, normalize_rewards=True)
    trainer = PPORunner(env, PPO(action_size=5, config=config))
    state = trainer.init(seed=0, window_size=4)
    for _ in range(3):
        state = trainer(state)
    assert bool(state.healthy)
    assert float(state.agent.normalizer.samples) == 3 * 8 * 2
    assert float(state.agent.normalizer.return_var) != 1.0
    learner = trainer.metadata["learner"]
    assert isinstance(learner, dict)
    assert learner["config"]["normalize_rewards"] is True
    path = tmp_path / "normalised"
    pp.checkpoint.save(path, state, metadata=trainer.metadata)
    template = trainer.init(seed=999, window_size=4)
    restored = pp.checkpoint.restore(path, template, expected_metadata=trainer.metadata)
    assert_same(state, restored)
    assert_same(trainer(state), trainer(restored))


def test_ippo_keeps_separate_statistics_per_agent() -> None:
    env = pp.make("CooperativeGrid-v0", size=3)
    config = PPOConfig(**SMALL, normalize_observations=True, normalize_rewards=True)
    trainer = PPORunner(env, IPPO(action_size=5, config=config))
    state = trainer.init(seed=0, window_size=4)
    for _ in range(2):
        state = trainer(state)
    assert bool(state.healthy)
    normalizer = state.agent.normalizer
    agents = normalizer.samples.shape[0]
    assert agents > 1
    assert normalizer.obs_mean.shape[0] == agents
    assert normalizer.returns.shape == (agents, 1)
    assert not np.allclose(normalizer.obs_mean[0], normalizer.obs_mean[1])
