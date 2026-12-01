# pp.render

Draw a state, record the frames of a segment, and write them as a PNG or a
GIF.

![An agent walks to the goal; the goal moves to the opposite corner and the agent turns round](../figures/continual-grid.gif)

*`ContinualGrid-v0` with a greedy policy. The goal (orange) alternates between
two corners every 24 ticks.*

```python
import jax
import perpetua as pp

env = pp.make("ContinualGrid-v0", size=8, drift=pp.drift.Cyclic([(7, 7), (0, 0)], 24))
carry = pp.runtime.init_lifetime(env, seed=0)

image = env.render(carry.state)  # uint8 (129, 129, 3): 8 cells of 16 pixels and a border
pp.render.save("state.png", image, scale=2)

carry, frames = pp.render.record(env, pp.policies.greedy, carry, ticks=96)
pp.render.save("goal-switch.png", frames, fps=8, scale=2)  # an animated PNG
```

`record` advances the lifetime exactly as `pp.runtime.Runner` does with the
same policy, so recording a segment does not change what follows it. Frame
`i` shows the state before tick `i`. To record more than one segment, compile
it once:

```python
segment = jax.jit(lambda carry: pp.render.record(env, pp.policies.greedy, carry, ticks=96))
carry, frames = segment(carry)
```

`save` chooses the format from the suffix. `.png` needs nothing beyond
Perpetua and is animated when there is more than one frame. `.gif` needs
Pillow, which the `render` extra installs: `pip install "perpetua-rl[render]"`.

## Frames show hidden state

A frame is drawn from the full state and the effective parameters, so it
shows what the agent is not told: where the goal is, which doors are open, a
forager's mass. Use frames to look at a run, not as a policy input; for pixel
observations, write them into the environment's `observe`.

## What draws

The seven native worlds define `render`:

| World | What a frame shows |
|---|---|
| `ContinualGrid-v0` | the goal (orange) and the agents (blue; grey when inactive) |
| `DoorGrid-v0` | the same, with the up, down, left and right doors on the matching edges, green when open and red when closed |
| `ForagerGrid-v0` | the goal and the agents, darkening from blue to black as their mass grows |
| `BeanWorld-v0` | the whole world: jelly beans blue, bananas yellow, onions red, agents black |
| `CooperativeGrid-v0` | one target per slot and the agents |
| `PartnerGrid-v0` | the targets, learners in blue and partners in green |
| `OpponentGrid-v0` | the goal, learners in blue and opponents in red |

`pp.Oracle` and `pp.OneHotObservation` draw the environment they wrap. The
wrapped environments (gymnax, MJX, the continual benchmarks) and task
switching do not define `render`, and `pp.render.frame` raises `ValueError`
for them.

To draw your own environment, define `render(self, state, params)` on the
world that `DriftEnv` wraps. It receives the effective parameters and returns
uint8 `(height, width, 3)`; keep it a pure JAX function so that `record` can
compile it. `board`, `cells`, `discs` and `agents` draw grid worlds.

```{eval-rst}
.. automodule:: perpetua.render
   :members:
```
