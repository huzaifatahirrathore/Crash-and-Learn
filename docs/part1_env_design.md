# Part 1 — Environment design: decision formalism

This document describes the decision problem our agent learns to solve. It covers the state and
observation spaces, the action space, the reward function and the termination conditions, and the
reasons behind each choice.

Related documents:

- `part1_setup_and_weather.md`: training setup and weather model.
- `part1_training.md`: the training algorithm (PPO) and its justification, results, lessons, and the export to
  `submission/driver1/`.

Code: `training/env.py` (environment), `training/features.py` (observation preprocessing, shared with
`agent.py`), `training/test_env.py` (tests).

---

## 1. Formalism: a POMDP, approximated with frame stacking

At every decision step (20 Hz, so every 50 ms) the agent receives an observation, chooses an action,
and the simulator advances by 5 physics sub-steps (100 Hz).

### 1.1 True state (what the simulator knows)

The full state of the system includes:

| Component | Content |
|---|---|
| Vehicle dynamics (single-track model) | position x, y; heading; speed; steering angle; yaw rate; slip angle |
| Track | centerline geometry, per-waypoint half-widths, wall occupancy grid |
| Race bookkeeping | lap odometer, lap count, stagnation history, status (racing / DNF / finished) |
| Weather | current friction, current LiDAR noise level, time remaining before each changes |

### 1.2 Why the problem is partially observable

The agent never sees this full state:

- **No absolute position.** It does not see its coordinates or the track map, only distances to walls
  around it.
- **Hidden dynamics.** Yaw rate and slip angle (how much the car is sliding) are not observed directly.
- **Hidden sensor noise.** The LiDAR noise level is never given to the agent (subject requirement). It
  only sees noisy distances.
- **Unpredictable weather.** When friction or noise will change next is unknown.

The problem is therefore a **POMDP** (partially observable Markov decision process). One observation is
not enough to know the true state: from a single LiDAR scan, the agent cannot tell whether a wall is
getting closer, or how fast the car is turning or sliding.

### 1.3 Handling partial observability without a recurrent network

The usual answer to partial observability is memory. Recurrent networks (GRU/LSTM) are not allowed by the
subject. We therefore give the policy a short, explicit memory: the **last 3 observation frames**,
concatenated. Differences between consecutive frames let the network estimate quantities it cannot
observe directly: closing speed to walls, turning rate, and the effect of its last commands.

With this stack, the policy acts on an approximately Markovian state. Three frames cover 150 ms of
history, enough to estimate first-order dynamics while keeping the input small.

---

## 2. Observation space

`Box(-1, 1, shape=(123,), float32)`: 3 frames × 41 values, oldest frame first.

### 2.1 One frame (41 values)

| Index | Feature | Raw range | Normalisation | Result |
|---|---|---|---|---|
| 0–35 | LiDAR, 36 sectors | 0.1–15 m | min-pool 100 → 36, clip to [0, 15], ÷ 15 | [0, 1] |
| 36 | speed | −2 to 10 m/s | clip, ÷ 10 | [−0.2, 1] |
| 37 | steering angle | ±0.4189 rad | ÷ 0.4189 | [−1, 1] |
| 38 | friction (`info["friction_current"]`) | 0.7–1.0 | (f − 0.7) / 0.3 | [0, 1] |
| 39–40 | previous action (speed, steering commands) | [−1, 1] | none | [−1, 1] |

All inputs are scaled to similar ranges. Without this, large raw values (metres) would dominate small ones
(radians) in the first layer of the network and slow down learning.

### 2.2 LiDAR: 100 rays → 36 sectors, min-pooling

The simulator returns 100 rays covering 360°. Ray *i* points at −178.2° + 3.6°·*i* (negative = right,
positive = left). Straight ahead lies between rays 49 and 50.

- **Fewer inputs.** Adjacent rays are highly correlated. 36 sectors of about 10° keep the track shape
  while reducing the input size, which speeds up learning.
- **Min-pooling.** Each sector keeps its *closest* reading. Averaging could hide a thin obstacle: a
  sector reading [12, 0.6, 12] m averages to 8.2 m, but its minimum correctly reports 0.6 m. For
  collision avoidance, the conservative value is the right one.
- **Left/right symmetry.** Sector boundaries are mirror-symmetric (sector *k* ↔ sector 35−*k*), so the
  left and right sides are represented identically and sectors 17/18 are the two forward sectors. An
  asymmetric split could bias the policy toward turning better in one direction.
- **Robustness.** NaN or infinite values are replaced before normalisation, so a corrupted reading cannot
  produce a NaN action.

### 2.3 Friction and previous action

- **Friction** is available at tournament time (`info["friction_current"]`). With it, the policy can
  adapt directly to rain (brake earlier, corner slower) instead of only inferring the grip from how the
  car slides.
- **Previous action.** Without it, the policy cannot know what it commanded a moment ago, and therefore
  cannot learn to keep its commands smooth. It also helps interpret the observed dynamics: the car's
  current motion is partly the result of the last command.

### 2.4 Observations deliberately left out

| Field | Reason for exclusion |
|---|---|
| `progress`, `lap_count` | "60% of a lap" corresponds to a different corner on each track. Including it would encourage memorising tracks instead of reacting to the visible geometry, which hurts generalisation to the 24 tournament circuits. |
| `rank` | Meaningless with a single car (Part 1). |
| `opponents` | No opponents in Part 1. They will be added for multi-agent training in Part 3. |

### 2.5 Train/serve consistency

`agent.py` may only import `os`, `numpy` and `onnxruntime`. `verify_submission.py` rejects any other
import, including a local `features` module. All preprocessing therefore lives in `features.py`, written
in pure numpy and copied verbatim into `agent.py`. The environment and the submitted agent run the same
code, so the policy sees the same inputs in training and in the tournament.

---

## 3. Action space

`Box(-1, 1, shape=(2,), float32)`: `[a_speed, a_steer]`, converted to physical commands by
`features.action_to_controls`:

```
target_speed = 1.0 + (a_speed + 1) / 2 × (10.0 − 1.0)     →  [1, 10] m/s
steering     = a_steer × 0.4189                            →  [−0.4189, 0.4189] rad  (+ = left)
```

| Choice | Reason |
|---|---|
| Continuous actions | Speed and steering are naturally continuous. Discretising them would force a trade-off between precision and the number of actions, and would give jerkier driving. |
| Normalised to [−1, 1] | The standard range for continuous-action RL algorithms (Gaussian policy with symmetric bounds). |
| Speed lower bound 1 m/s | The simulator allows −2 to 10 m/s. Reversing never helps complete a lap, and standing still for 10 s is a DNF (stagnation). Removing these options shrinks the search space without losing any useful behaviour. |
| Speed upper bound 10 m/s | The simulator's action limit. |
| Out-of-range actions are clipped | The policy's raw output can exceed [−1, 1], and clipping keeps the commands valid. |

The same function is used in `agent.py`, so a given network output produces identical commands in
training and in the tournament.

---

## 4. Reward function

At every step *t*:

```
r_t =  w_progress · Δs_t
     + w_wall     · 1[wall hit at t]
     + w_steer    · |a_steer,t − a_steer,t−1|
     + w_lap      · 1[lap completed at t]
     + w_dnf      · 1[DNF at t]
```

| Term | Weight | Meaning |
|---|---|---|
| `progress_per_m` | +1.0 | per metre of progress along the centerline (negative when driving backwards) |
| `wall_hit` | −1.0 | per step during which the car hits a wall |
| `steer_change` | −0.1 | × change of the steering command (in [0, 2]) |
| `lap` | +5.0 | per completed lap |
| `dnf` | −10.0 | once, when the car is declared DNF |

All weights are stored in one dictionary (`REWARD_WEIGHTS`) so they can be tuned without changing code.
The environment also returns each term separately per episode (`info["reward_terms"]`) for analysis.

### 4.1 Progress: the main objective

`Δs_t` is the distance travelled along the centerline during the step, in metres. The simulator provides
`progress_delta`, a signed fraction of a lap. We multiply it by the track length, computed from the
centerline CSV with the simulator's own parser and loop-closing rule. Our lengths match the simulator's
internal ones on all 24 tracks (largest difference: 9·10⁻¹³ m), and on a test drive the reward distance
(5.30 m) matched the distance actually driven (5.29 m).

- **Metres, not lap fractions.** Tracks range from 164 m to 554 m. In lap fractions, one metre would be
  worth 3.4 times more on the shortest track than on the longest. In metres, the same driving earns the
  same reward on every track.
- **Speed is rewarded implicitly.** Reward is earned per metre and each step is 50 ms, so driving faster
  earns more per unit of time. No separate speed term is needed, and none would risk rewarding speed that
  does not translate into progress (for example, spinning in place).
- **Signed.** Progress is negative when driving backwards. The agent cannot "farm" reward by moving back
  and forth across the same section.

### 4.2 Penalties and bonuses

- **Wall hit (−1 per step).** Hitting a wall costs time and risks getting stuck. The simulator's flag
  is "hit a wall while moving", so the penalty applies for as long as the car keeps pushing into it.
- **Steering change (−0.1 × |Δ steering|).** This is the subject's "Smooth is Good" requirement. Without
  it, a policy can learn to oscillate the steering at 20 Hz, which works in simulation but is wasteful,
  unstable at high speed, and amplifies the effect of sensor noise. The weight is small: at most −0.2 per
  step for a full left-to-right swing. It discourages jitter without preventing quick corrections when
  they are needed.
- **Lap bonus (+5).** A small milestone signal. The main lap incentive already comes from progress (a
  lap is worth 164–554 points of progress reward).
- **DNF (−10).** Leaving the track or getting stuck ends the race, the worst outcome under the tournament
  ranking (a DNF never ranks ahead of a finisher).

### 4.3 Known risk: misaligned incentives

With a random policy, the wall penalty dominates the episode return (example on Monza: progress +6.4,
wall −170, steering −14, DNF −10). This creates a potential misaligned goal: if being pinned against a
wall costs more than a DNF, a policy could learn to end episodes early on purpose.

We expect this risk to be limited, because walls physically stop the car before the off-track limit.
We will monitor it during training: the distribution of `end_reason` and the per-term returns are logged.
A rise in `off_track` endings would indicate this behaviour and lead us to rebalance `wall_hit` against
`dnf`.

---

## 5. Episode termination

| Condition | Gymnasium flag | `end_reason` |
|---|---|---|
| Car leaves the track: lateral offset > local half-width + 1.0 m (`_OFFTRACK_MARGIN_M`) | `terminated` | `off_track` |
| Less than 1 m of progress in 10 s | `terminated` | `stagnation` |
| 3 laps completed | `terminated` | `finished` |
| 4,000 steps (200 s of race time) reached | `truncated` | `time_limit` |

The simulator has no "done" signal of its own. We derive it from `info["agent_status"]` (0 = DNF,
1 = racing, 2 = finished): the episode is terminated as soon as the status is no longer 1.

### 5.1 Terminated vs truncated

The two are kept separate because they mean different things to the learning algorithm:

- **Terminated:** the race is really over, and there is no future reward. The value of the final state
  is zero.
- **Truncated:** we stopped the episode for practical reasons, but the race could have continued. The
  algorithm should still estimate the value of the future (bootstrapping) instead of treating it as zero.

If time limits were treated as terminations, the agent would learn that driving well up to the time
limit leads to "nothing afterwards", and its value estimates near the time limit would be biased.

### 5.2 Why the episode ends at the DNF step

On a DNF or a finish, the simulator moves the car off the map (to (10000, 10000)). Any observation after
that is meaningless, so the episode ends on the same step and that last observation is never used to
choose an action.

### 5.3 Time limit

4,000 steps (200 s) bounds the episode length. Three laps of the longest track (Spa, 1,663 m) at an
average of 6 m/s take about 280 s, so long-track episodes will often be truncated before the finish.
This does not prevent learning: the progress reward is dense, and truncation is handled by
bootstrapping (5.1). The limit can be raised once the policy drives full laps reliably.

---

## 6. Training distribution

### 6.1 Tracks

Following our instructor's guidance, the policy trains on **only 4 tracks** and is tested on tracks it
has never seen. The selection and its justification are in `part1_track_selection.md`.

| Set | Tracks | Purpose |
|---|---|---|
| Training (4) | Montreal, Monza, YasMarina, MoscowRaceway | learning: chosen to be as different as possible |
| Evaluation during training (4) | BrandsHatch, IMS, Spa, Oschersleben | never trained on: one race each every 100,000 steps, same seed each time |
| Final test (20) | all tracks except the 4 training tracks | never trained on: the generalisation exam |

The tournament can use any of the 24 circuits. Measuring performance on tracks never used for training
tells us whether the policy has learned to *read the road* rather than memorise specific tracks.
`train.py` refuses to start if an evaluation track is also in the training set.

**Track switching.** Loading a track takes about 0.5 s, and the parallel workers advance in lockstep: while
one worker loads a track, all the others wait. Each worker therefore stays on its track for 50,000 steps
before moving to a different one. Variety within each PPO update comes from the workers instead: with
8 workers, worker *i* starts on training track *i* mod 4, so every update contains experience from all
4 tracks. A random starting assignment left one track (Montreal) entirely unused in a test run, which is
why the first track is assigned rather than drawn.

### 6.2 Weather

Friction and LiDAR noise change during each episode, at random moments (see `part1_setup_and_weather.md`).
Training uses the full tournament ranges by default, on all 4 training tracks. Evaluation also uses
random weather, drawn from a fixed seed so that every evaluation faces exactly the same conditions.
The environment exposes `set_weather()`, callable on every parallel worker, so training can also follow
a curriculum: dry first, then light rain, then the full ranges.

### 6.3 Parallel workers

The simulator is a single global object per Python process. Consequently:

- only **one environment per process** is allowed (the environment raises an error otherwise, instead
  of silently sharing one car between two environments);
- parallel training uses `SubprocVecEnv`, with one process per environment;
- each process installs the weather patch in the environment's constructor.

---

## 7. Verification (`training/test_env.py`)

### 7.1 Official checkers

| Check | Result |
|---|---|
| `gymnasium.utils.env_checker.check_env` | Pass |
| `stable_baselines3.common.env_checker.check_env` | Pass |

The Gymnasium checker found one real bug, now fixed. The same seed and the same action produced
different observations when the track had changed in between. The simulator's `set_map()` performs a
hidden reset, which drew weather values from the seeded random generator only when the track actually
changed. The weather is now seeded after the track is loaded, so a seed fully determines an episode.

### 7.2 Random-policy episodes

Three episodes with uniformly random actions. For this test only, the weather changes every 1–4 s instead
of 5–30 s, so changes are visible within the short random episodes.

| | Monza | Montreal | Brands Hatch |
|---|---|---|---|
| Observation min / max | −0.999 / 1.000 | −0.995 / 1.000 | −0.983 / 1.000 |
| All values finite and in [−1, 1] | yes | yes | yes |
| Steps | 228 (11.4 s) | 243 (12.2 s) | 224 (11.2 s) |
| End reason | stagnation | stagnation | stagnation |
| Distance | 6.4 m | 10.2 m | 5.5 m |
| Wall hits | 170 | 139 | 162 |
| Episode return | −187.6 | −154.5 | −181.1 |
| Weather changes during the episode | 7 | 9 | 8 |

A random policy wobbles into a wall, stays pinned and is eliminated for stagnation after 10 s. These
returns are the baseline a trained policy must beat by a wide margin.

### 7.3 Parallel workers

With 4 `SubprocVecEnv` workers, each worker ran in its own process with the weather patch active
(`patched=True`) and its own weather, including two workers on the same track with different
conditions. Throughput was about 1,800 environment steps per second, including random crashes and
resets.
