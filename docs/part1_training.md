# Part 1 — Training: algorithm, results and lessons

This document explains how the driver was trained: which algorithm we use and why, the settings, the
two training runs and what they taught us. It ends with how the trained network became the delivered
`submission/driver1/`.

Related documents:

- `part1_env_design.md`: the decision problem (observation, action, reward, termination).
- `part1_track_selection.md`: why we train on 4 tracks and test on the 20 others.
- `part1_setup_and_weather.md`: Docker setup and the random weather.

Code: `training/train.py` (training), `training/evaluate.py` (exam on unseen tracks), `training/watch.py`
(one race → `.npz` + video), `training/export_onnx.py` (ONNX export), `training/check_agent.py`
(submission equivalence test).

---

## 1. Why PPO

We use **PPO** (Proximal Policy Optimization, Schulman et al. 2017), as implemented in
Stable-Baselines3 2.9.2. The table compares it with the two other standard choices.

| Need of our problem | PPO | SAC | DQN |
|---|---|---|---|
| **Continuous actions** (speed in m/s, steering in rad) | Yes: Gaussian policy | Yes | **No**: needs a finite list of actions. A grid of speeds × angles is coarse and produces jerky steering. |
| **Many parallel simulators** (the simulator is cheap: about 0.4 ms per step) | Built for it: 8 workers fill one batch of 8,192 steps | Mostly one gradient step per environment step, so extra workers help less | Same as SAC |
| **Stable learning without heavy tuning** | Clipped update: one batch cannot change the policy too much. The defaults work on most control tasks. | Sensitive to the entropy temperature and to the replay buffer | Not applicable |
| **Exportable to ONNX without recurrence** | The actor is a plain MLP (`Gemm` + `Tanh`) | Also an MLP, but with a `tanh` squash | Not applicable |

**The deciding argument:** our samples are cheap. With 8 workers the simulator delivers about 1,500
steps per second, which is 5 million steps in under an hour. SAC's main advantage is that it needs fewer
samples (it reuses old data through a replay buffer). That matters when every sample is expensive, as
with a real robot. Here it is not. PPO turns cheap parallel samples into stable progress with
near-default settings, which also makes every setting easy to justify.

**Partial observability** (`part1_env_design.md`, §1): the car only sees its LiDAR, so the problem is a
POMDP. Recurrent networks (GRU/LSTM, as in "RecurrentPPO") are forbidden in the submission. We give the
network memory by **stacking the last 3 frames** instead, and keep standard PPO.

## 2. Settings and why

All values are in `train.py` (`PPO_KWARGS`, `POLICY_KWARGS`) and are saved with every run in `config.json`.

| Setting | Value | Why |
|---|---|---|
| Workers (`n_envs`) | 8 (one per CPU core), `SubprocVecEnv` | The simulator is a global singleton: one simulation per process. |
| `n_steps` | 1,024 per worker → **8,192 steps per update** | About 51 s of driving per worker. The workers drive different tracks, so each update mixes the 4 tracks. |
| `batch_size`, `n_epochs` | 512, 10 | 16 mini-batches × 10 passes = 160 gradient steps per update. These are the usual PPO values. |
| `learning_rate` | 3e-4 | The standard PPO/Adam value. |
| `gamma` | 0.99 | The effective horizon is about 100 steps = 5 s at 20 Hz, about 45 m at 9 m/s. That is long enough to "see" the reward of braking before a corner. |
| `gae_lambda`, `clip_range` | 0.95, 0.2 | Standard values from the PPO paper and SB3. |
| `ent_coef` | 0.0 | Exploration comes from the learned standard deviation of the Gaussian. No extra bonus was needed. |
| Network | actor 256-256, critic 256-256, separate, `tanh` | 123 inputs → 2 outputs. Large enough for 36 LiDAR sectors × 3 frames, and small enough for 0.1 ms inference on CPU. Separate networks keep the value estimate from disturbing the steering. |
| `log_std_init` | −0.5 (std ≈ 0.61) | With std = 1, almost a third of the random actions fall outside [−1, 1] and get clipped. Steering is then mostly full-left or full-right at the start, so we start a bit calmer. |
| Reward normalisation | `VecNormalize(norm_obs=False, norm_reward=True)` | Episode returns range from −170 to +1,250, and normalising the reward keeps the critic's loss in a stable range. Observations are **not** normalised: `features.py` already scales them to [−1, 1]. As a result, `agent.py` needs no statistics file. |
| Episode limit | 4,000 steps (200 s), counted as `truncated` | See `part1_env_design.md` §5. |

### Training speed (an engineering problem we had to solve)

The first full run reached only **191 steps/s**. Profiling found three causes:

1. **Loading a track takes about 0.47 s**, and the workers run in lockstep, so one worker changing
   track froze all 8. Fix: a worker stays on a track for 50,000 steps (`steps_per_map`), and worker *i*
   starts on track *i mod 4*, so all 4 tracks are always present in every batch.
2. **Too many threads.** 8 workers plus multi-threaded PyTorch competed for 8 cores. Fix: 1 torch
   thread while collecting, 4 during the update (`TorchThreadsCallback`).
3. **The numba cache was lost** at every container start (the simulator recompiled each time). Fix:
   a persistent cache in `training/.numba_cache/`.

Result: **about 1,400–1,550 steps/s**, 8× faster. The 5M-step run takes 54 minutes instead of about 7 hours.

## 3. Run 1 ("Part A"): does learning work at all?

A short test: **2 tracks** (`example`, BrandsHatch), **dry weather**, 1.2M steps, 15 minutes.

| | Start | End |
|---|---|---|
| Mean episode return | −159 | +752 |
| Races finished (3 laps) | 0% | 100% |
| Mean speed | — | 8.8 m/s |

Videos: on `example` it drove 3 laps of 18.65 / 18.0 / 17.95 s, and on BrandsHatch 3 laps of
38.0 / 37.4 / 37.35 s. The lap times get shorter, so it drives faster as it goes. On **Zandvoort**,
which it had never seen, it managed one lap and then got stuck. The pipeline works, but 2 tracks are
not enough to generalise, which leads to the instructor's 4-track setup.

## 4. Run 2 ("ppo4"): 4 tracks, full random weather

- Training tracks: Montreal, Monza, YasMarina, MoscowRaceway (`part1_track_selection.md`).
- Weather: friction 0.7–1.0 and LiDAR noise 0.001–0.1, both changing every 5–30 s.
- **5,005,312 steps** in 53.8 min (about 1,550 steps/s). Episodes per track: Montreal 1,358,
  Monza 866, YasMarina 1,192, MoscowRaceway 875.
- Every 100k steps, it raced once on each of 4 **never-trained** tracks (BrandsHatch, IMS, Spa,
  Oschersleben), deterministic driving, full weather.

Evaluation during training (4 races each time):

| Steps | Races finished | Share of race completed | Mean speed | Wall hits / race |
|---|---|---|---|---|
| 0.1M | 25% | 28% | 3.1 m/s | 110 |
| 1.1M | 50% | 64% | 4.2 m/s | 75 |
| 1.6M | 75% | 92% | 6.1 m/s | 29 |
| 2.7M | 100% | 100% | 8.6 m/s | 0 |
| 3.1M | 50% | 61% | 6.7 m/s | 43 |
| **4.2M** (saved as `best_model`) | **100%** | **100%** | **9.15 m/s** | **0** |
| 4.6M | 75% | 83% | 8.9 m/s | 37 |
| 5.0M (`final_model`) | 75% | 91% | 9.1 m/s | 36 |

The trend is clear: it gets faster and hits walls less. But from one evaluation to the next the score
jumps by ±25 %, because each point is only 4 races. Lesson 2 comes from this.

### Final exam: the 20 tracks never used for training, 2 races each, full weather

`python training/evaluate.py --checkpoint <zip> --maps unseen` (seed 1000, 40 races per model):

| Model | Finished | Share of race | Mean speed | Wall hits / race | DNF causes |
|---|---|---|---|---|---|
| `best_model` (4.2M) | 45% | 60% | 7.31 m/s | 63.1 | 21 stagnation, 1 off-track |
| **`final_model` (5.0M)** | **60%** | **77%** | **8.30 m/s** | **49.2** | 16 stagnation, 0 off-track |
| `final_model` on its 4 **training** tracks | 62% | 78% | 7.87 m/s | 38.5 | — |

`final_model` per unseen track (finished / 2):

- 2/2: Austin, BrandsHatch, Catalunya, IMS, MexicoCity, Oschersleben, Sochi
- 1/2: Budapest, Hockenheim, Melbourne, Nuerburgring, Sakhir, SaoPaulo, Silverstone, Spa, Zandvoort, example
- 0/2: Sepang, Shanghai, Spielberg

**`final_model` is the delivered driver1.**

## 5. The three lessons

### Lesson 1: it does not memorise tracks; its weakness is reliability

On its 4 training tracks `final_model` finishes 62% of races; on 20 tracks it has never seen, 60%. The
two numbers are almost equal. If the network had memorised its tracks, it would be much better on them.
It has learned a general skill ("read the LiDAR, follow the free space"), and that skill fails *as often*
on known tracks as on new ones. **More tracks would not help much. The skill itself must become more
reliable.** This supports the instructor's "train on 4, test on unseen" approach: 4 well-chosen tracks
were enough to generalise.

### Lesson 2: "best model" was a lucky pick (selection bias)

`best_model` was chosen because it scored 100% at 4.2M. That was the highest of about 50 evaluations,
each made of only 4 races. With such small samples, the maximum is mostly luck (the "winner's curse"):
at the exam it finished **45%**, against **60%** for the plain last model. **Fix:** select on many more
races (e.g. 20 tracks × 2 races), or simply keep the final model when the training curve has
flattened. Never trust a score measured on 4 races.

### Lesson 3: failures are mistakes it cannot recover from

All 16 DNFs of `final_model` are **stagnation** (less than 1 m of progress in 10 s). None is off-track.
Every finished race has 0 to 11 wall hits; every failed race has **80 to 220**. So the car does not
crash randomly. It makes **one** mistake, ends up against a wall, and never gets out. Two reasons, both
visible in the replays:

1. **No reverse gear.** The action space starts at 1 m/s (`features.action_to_controls`), on purpose:
   stopping triggers the stagnation DNF, and reversing never makes a lap faster. The price is that a
   car with its nose against a wall can only push forward along it.
2. **It cannot tell it is going the wrong way (a POMDP limit).** On Shanghai, after the 110 m straight,
   it spins at the tightest hairpin (radius 0.81 m). It then drives the *wrong way* at full speed: to
   the LiDAR, a corridor looks the same in both directions. Progress decreases, the stagnation timer
   expires, DNF.

Positive counterpart: under rain the policy adapts. On Austin (unseen, seed 3), friction stayed
between 0.70 and 0.92 the whole race, below 0.8 for half of it. It finished 3 laps in 49.05 / 49.5 /
48.35 s at 8.6 m/s, with 3 wall hits.

### Improvements this suggests (candidates for driver2–4)

| Idea | Targets |
|---|---|
| Select the model on 40 races instead of 4 | Lesson 2 |
| Add the progress change (`info["progress_delta"]`) to the observation: a "wrong way" signal | Lesson 3.2 |
| Allow a small reverse (down to −2 m/s) so it can back away from a wall | Lesson 3.1 |
| Train longer (10M steps): speed and race share were still improving at 5M | General reliability |

## 6. From checkpoint to `submission/driver1/`

1. **Export** (`training/export_onnx.py`, inside our Docker image with the pinned versions). Only
   the deterministic actor is exported: obs → MLP → mean action → clip to [−1, 1]. The random part
   (std) and the critic are not needed to drive.
   - opset 17;
   - one float32 input `obs [batch, 123]`, one float32 output `action [batch, 2]`;
   - operators: `Gemm, Tanh, Clip, Flatten, Constant` only;
   - 384 KiB, so no `model.onnx.data` file.
   - Checks: `onnx.checker` passes. On 10,000 random inputs the largest difference from PyTorch
     **and** from SB3's own `predict(deterministic=True)` is **9.5 × 10⁻⁷** (rounding only).
2. **`agent.py`** imports only `os`, `numpy`, `onnxruntime`.
   - It contains `features.py` **verbatim** between two marker lines, so the car sees exactly the
     numbers it saw in training.
   - It remembers its last action and starts a new 3-frame memory when a race starts. The tournament
     never calls a reset, so a new race is detected from `info["step_count"]`: first call, value 0 or
     1, or the value going back. The 0/1 rule exists because `agent_loader` makes a dry-run call with
     a fake observation at step 0 before the real race starts at step 1.
   - `predict()` returns two plain Python floats.
3. **`training/check_agent.py`**:
   - checks the imports;
   - checks that the copy is verbatim;
   - drives 3 real races in a row with one agent instance, in full weather, using the same call
     pattern as `sim_recorder.py`, and compares at every step against `features.py` + ONNX +
     `action_to_controls`;
   - runs a synthetic stress sequence (NaN/inf LiDAR, out-of-range values, missing friction, race
     restarts).

   The inputs and outputs were **identical (exact equality)** on all 7,941 + 598 steps.
4. **School tools:**
   - `verify_submission.py --submission submission/driver1/` → "Submission VALID".
   - `sim_recorder.py --submission submission/driver1/ --map Austin --laps 3` (unseen track,
     school default weather) → **finished, 3 laps of 48.0 / 47.4 / 47.6 s**, 8.8 m/s on average.
     `predict()` takes 0.11 ms on average (0.48 ms at worst).

## 7. Reproduce

```bash
docker compose run --rm train python training/train.py --timesteps 5000000 --run-name ppo4
docker compose run --rm train python training/evaluate.py --checkpoint training/runs/<run>/final_model.zip --maps unseen
docker compose run --rm train python training/export_onnx.py --checkpoint training/runs/<run>/final_model.zip --out submission/driver1
docker compose run --rm train python training/check_agent.py --submission submission/driver1
docker compose run --rm train python simulation/verify_submission.py --submission submission/driver1/
docker compose run --rm train python simulation/sim_recorder.py --submission submission/driver1/ --map Austin --laps 3 --steps 6000 --out recordings/driver1_Austin.npz
docker compose run --rm -w /repo/simulation train python viz_replay.py --npz ../recordings/driver1_Austin.npz --record ../recordings/driver1_Austin.mp4
```
