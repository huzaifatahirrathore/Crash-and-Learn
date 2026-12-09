# Part 1 – Observation, environment and reward (steps 3–5)

Files: `training/features.py`, `training/env.py`, `training/tests/test_features.py`, `training/tests/test_env.py`, `training/measure_env.py`.

## 1. Decision formalism: a POMDP

The car does **not** see the full state of the world. It doesn't know its position on the map, the LiDAR noise level, the coming weather changes, or the track beyond 15 m. So this is a **POMDP** (partially observable Markov decision process), not an MDP.

| Element | Our choice |
|---|---|
| State (hidden) | Car pose and velocity, track geometry, friction, LiDAR noise level, weather timers |
| Observation | 165 numbers: the last 3 frames of 55 features (section 2) |
| Action | 2 numbers in [−1, 1]: target speed and steering (section 3) |
| Reward | Metres of progress, minus wall hits, jerky steering and DNF; plus a lap bonus (section 4) |
| Termination | DNF (off-track or too slow) or 3 laps finished |
| Truncation | 3,000 steps (150 s), a time limit, not a failure |

## 2. Observation (`features.py`)

| Values | Content | Scaling |
|---|---|---|
| 50 | LiDAR: 100 rays reduced to 50 by keeping the **closest** distance of each neighbouring pair | ÷ 15 m, clipped to [0, 1] |
| 1 | speed | ÷ 10 m/s |
| 1 | steering angle | ÷ 0.4189 rad |
| 1 | grip (`friction_current`) | 0.7 → 0, 1.0 → 1 |
| 2 | previous action | already in [−1, 1] |

**Memory (frame stacking).** The network sees the last **3 frames** (0.1 s), giving 55 × 3 = 165 inputs. A single frame shows where the walls are; several frames also show how they are moving. The subject rules out recurrent networks (GRU/LSTM) because their hidden state needs extra ONNX inputs and outputs. At the start of a race, the first frame fills all 3 slots.

Choices and alternatives:
- **50 rays, not 100:** fewer inputs make learning faster. Keeping the *closest* reading of each pair is the safe choice, because a near wall seen by only one ray is never lost. We rejected 25 rays: it leaves gaps of 14.4° between readings.
- **÷ 15 (linear), not 1 ÷ distance:** this is simple and keeps every value in [0, 1]. An inverse scale makes close walls stand out, but it explodes near 0.
- **Left out on purpose:** `progress`, `lap_count` and `rank` describe the race, not the road. They could let the car memorise "at 40 % of the lap, turn left", which would not work on an unseen track. Opponents come in Part 3.
- **Grip is included** because the agent is told it (`info["friction_current"]`), so it can learn to brake earlier in the rain. The LiDAR noise level is hidden, so the agent must simply be robust to it.

**Same numbers at the tournament.** `agent.py` may import only `numpy`, `onnxruntime` and `os` (enforced by `verify_submission.py`), so it can't import `features.py`. The file therefore uses only numpy and is self-contained, and it will be pasted into `agent.py`. A test checks that it imports nothing else.

## 3. Action (`env.py: to_controls`)

| Network output | Command |
|---|---|
| a₀ ∈ [−1, 1] | target speed = 1 + (a₀ + 1) / 2 × 9, which gives **1 to 10 m/s** |
| a₁ ∈ [−1, 1] | steering = a₁ × 0.4189 rad |

**No reverse (team decision).** A race is won by going forward. With reverse allowed, a beginner policy often learns to wiggle back and forth, and a 1 m/s minimum stops it from parking. Section 7 measures what this costs.

## 4. Reward

| Term | Value | Why |
|---|---|---|
| Progress | + metres gained along the track (`progress_delta × lap length`) | The main goal. More metres per step means faster, so no separate time penalty is needed. |
| Wall hit | −0.5 per hit | Walls usually end the race (section 7). |
| Jerky steering | −0.1 × change of steering (in [−1, 1] units) | The subject's "Smooth is good". |
| Lap completed | +10 | A milestone bonus. |
| DNF | −20 once | Off-track or too slow. Worth about 4 s of good driving at 5 m/s. |

The lap length comes from the simulator's own arc length, the same length `progress_delta` is measured against, so 1 point means exactly 1 metre. Driving backwards gives negative progress, so the reward can't be farmed by going back and forth over the line.

## 5. Variety: driving well on tracks never seen

| Source of variety | How |
|---|---|
| **Track** | Random choice among **19 training tracks**. **5 are held out for testing only:** Spa (long), YasMarina (the hardest: 14 sharp corners, a hairpin, 6 chicanes), BrandsHatch (wide), Sochi (average) and Budapest (medium curves). |
| **Hard tracks** | Montreal, Hockenheim, MoscowRaceway, MexicoCity, Oschersleben, Austin and example are picked **twice as often**. They hold most of the hairpins, sharp corners, chicanes and narrow sections. |
| **Left and right turns** | Only **45 %** of all turning on the 24 tracks is to the left, and 18 tracks run clockwise. In **50 %** of episodes the world is **mirrored**: LiDAR ray *i* ↔ ray 99 − *i* (an exact flip, since the rays are symmetric around straight ahead), and the steering sign is flipped. The car is symmetric, so a mirrored track is a valid new track. This doubles the tracks and balances left and right. |
| **Start point** | In **50 %** of episodes the car starts at a random point on the centre line, facing the driving direction. Otherwise it starts on the normal grid, which is what the tournament uses. Without this, a beginner that crashes early sees the first corners thousands of times and the rest of the track almost never. |
| **Weather** | Random on every track, changing during the race (see `part1_setup_and_weather.md`). It is deliberately **not tied to a track**: the car must learn to read the grip, not memorise "Montreal is wet". |

Like the weather, the random start replaces a simulator method from our own code; `simulation/` is never edited.

How curvy each track is (measured from the centre lines):

| Track | Lap (m) | Sharp corners (r < 3 m) | Hairpins (r < 1.5 m) | Chicanes | Narrowest half-width (m) |
|---|---|---|---|---|---|
| YasMarina *(test)* | 398 | 14 | 1 | 6 | 0.91 |
| MoscowRaceway | 323 | 9 | 0 | 1 | 1.05 |
| Montreal | 285 | 8 | 1 | 5 | 0.63 |
| MexicoCity | 357 | 7 | 0 | 4 | 1.07 |
| Austin | 421 | 6 | 0 | 0 | 0.96 |
| example | 164 | 6 | 0 | 0 | 1.48 |
| Hockenheim | 360 | 3 | 1 | 0 | 1.01 |
| Budapest *(test)* | 403 | 1 | 0 | 0 | 1.22 |
| Spa *(test)* | 554 | 3 | 0 | 2 | 0.96 |
| Monza | 446 | 2 | 0 | 2 | 0.95 |
| IMS | 293 | 0 | 0 | 0 | 0.95 |

## 6. Bug found while testing

`gymnasium`'s environment checker reported that the same seed did not give the same first step. The cause is in the school simulator: `reset()` keeps the **previous race's last LiDAR noise**, so the first observation of a race depended on the race before. `weather.py` now draws fresh noise at reset. A test (`test_12` in `test_weather.py`) shows the bug and its fix.

## 7. Measurements (`python training/measure_env.py`)

**Escaping a wall.** On each training track, we drove straight from the grid until the first wall hit. A simple driver that steers towards the most open direction ahead then tried to escape, which counts as gaining 5 m within 20 s.

| After the first wall hit | Escaped |
|---|---|
| Forward only, 1 m/s (our action space) | 6 / 19 tracks |
| Reverse 1 s at −2 m/s first (measurement only) | 9 / 19 tracks |

The simulator stops a car dead on wall contact. A car pushing forward re-hits the wall, and steering has no effect while the car isn't moving. Reverse helps a little, but most wall hits end in a "too slow" DNF either way. Conclusion: **avoiding walls matters far more than recovering from them.** This is why every wall hit costs reward. Allowing reverse is a candidate experiment for one driver.

**Speed.** One simulator runs about **130 steps/s** on our machine (resets included). With 8 parallel simulators, 1 million training steps take roughly 15–30 minutes, depending on how well the CPU's 8 threads scale.

## 8. Tests

| File | Checks |
|---|---|
| `test_features.py` (7) | Output size and type; LiDAR pair-min and ÷15 on worked examples; scaling of speed, steering, grip and previous action; clipping; frame order and reset; race-position inputs ignored; numpy-only imports |
| `test_env.py` (20) | `gymnasium` checker; observation bounds; action mapping (4 cases); forward driving pays; DNF ends the episode with −20; time limit truncates; each wall hit costs `k_wall` and is counted; steering changes cost `k_steer`; same seed gives the same episode; hard tracks ×2; mirrored LiDAR is reversed; mirrored steering turns the real car the other way; random starts face forward; grid start when random start is off; `set_weather` changes the rain (used by the curriculum in step 6); test and training tracks are separate |
| `test_weather.py` (12) | See `part1_setup_and_weather.md`, plus the reset-noise fix |

The lap bonus (+10) isn't tested in isolation yet: that needs a car that can already drive a full lap. We'll check it once training produces one.

```bash
python -m pytest training/tests -v           # Windows venv
docker compose run --rm train                # inside the training image
```
