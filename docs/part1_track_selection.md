# Part 1 — Choice of training tracks

## 1. Guidance and principle

Our instructor's guidance: **train on only 4 tracks, then test on tracks the car has never seen.**

This turns generalisation into the central question. The tournament can use any of the 24 circuits, so a
policy that only memorises its training tracks will fail. With 4 tracks, the risk of memorising is high,
so the 4 must cover as many *driving situations* as possible. A car that has practised a narrow track, a
fast track, a twisty track and a track with tight corners should meet nothing completely new elsewhere.

We therefore chose the 4 tracks to be **as different from each other as possible**, based on
measurements rather than on the real-world reputation of the circuits.

---

## 2. Measurements

All values are computed from each track's centerline file (`maps/<Name>/<Name>_centerline.csv`) by
`training/track_stats.py`. The full table is in `docs/track_stats.csv`.

| Metric | How it is computed | What it means for the car |
|---|---|---|
| Length | length of the closed centerline | lap duration |
| Average / minimum width | right + left half-widths from the CSV | room for error (off-track DNF at half-width + 1 m) |
| Turning (°/100 m) | total absolute heading change per 100 m | how twisty the track is overall |
| Tight corners | sections ≥ 1 m long with radius < 3 m | corners requiring hard braking (~5 m/s dry, less in rain) |
| Tightest radius | smallest corner radius | the hardest corner (the car's own limit is 0.74 m) |
| Longest straight | longest section with radius > 25 m | where top speed is reached, and must be shed afterwards |
| Turn direction | share of cornering to the left | risk of a left/right bias |

**Curvature method.** The centerline is resampled every 0.25 m. Heading changes between consecutive
segments are wrapped to ±180°, and the curvature is smoothed over 2 m, so the pixel "staircase" of the
map is not counted as corners. A first version produced radii of 0.16 m, physically impossible for the
car, because of an error at the point where the loop closes. The corrected version passes two sanity
checks: the oval (IMS) is the least twisty track (no tight corner, minimum radius 13.7 m), and Monza,
known for its speed, is the second least twisty.

| Track | Length (m) | Avg width (m) | Min width (m) | Turning (°/100 m) | Tight % | # tight | Min R (m) | Longest straight (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| example | 164 | 3.04 | 3.00 | 527 | 9.2 | 6 | 1.80 | 20 |
| **MoscowRaceway** | 323 | 2.23 | 2.19 | **513** | 8.3 | 12 | 1.11 | 80 |
| Oschersleben | 261 | 2.00 | 1.96 | 510 | 4.5 | 7 | 2.26 | 47 |
| **YasMarina** | 398 | 1.95 | 1.92 | 460 | **8.9** | **16** | 1.10 | 84 |
| Austin | 421 | 2.07 | 2.00 | 442 | 5.6 | 9 | 1.08 | 86 |
| **Montreal** | 285 | **1.44** | **1.39** | 435 | 8.0 | 10 | 1.09 | 43 |
| SaoPaulo | 345 | 2.27 | 2.23 | 422 | 4.6 | 9 | 1.66 | 44 |
| Zandvoort | 388 | 2.11 | 2.07 | 422 | 2.7 | 5 | 1.45 | 60 |
| MexicoCity | 357 | 2.29 | 2.25 | 404 | 7.2 | 11 | 1.23 | 103 |
| Catalunya | 417 | 2.52 | 2.48 | 394 | 3.4 | 6 | 1.42 | 93 |
| Budapest | 403 | 2.58 | 2.55 | 384 | 2.4 | 4 | 1.66 | 70 |
| Shanghai | 498 | 2.56 | 2.52 | 378 | 4.0 | 9 | 0.81 | 110 |
| Nuerburgring | 446 | 2.39 | 2.34 | 369 | 3.1 | 6 | 1.34 | 71 |
| Hockenheim | 360 | 2.18 | 2.14 | 368 | 3.5 | 5 | 1.12 | 49 |
| Sepang | 487 | 2.47 | 2.44 | 356 | 5.0 | 12 | 1.50 | 80 |
| Silverstone | 458 | 2.12 | 2.08 | 352 | 2.2 | 4 | 1.37 | 58 |
| Sochi | 464 | 2.15 | 2.08 | 334 | 5.3 | 12 | 1.31 | 50 |
| Sakhir | 442 | 2.30 | 2.26 | 313 | 4.6 | 9 | 1.10 | 89 |
| Spa | 554 | 2.12 | 2.06 | 306 | 1.8 | 3 | 1.29 | 61 |
| BrandsHatch | 356 | 2.60 | 2.56 | 300 | 1.1 | 1 | 2.16 | 40 |
| Melbourne | 474 | 2.44 | 2.39 | 298 | 3.6 | 9 | 1.40 | 68 |
| Spielberg | 343 | 2.23 | 2.19 | 281 | 2.7 | 4 | 1.04 | 50 |
| **Monza** | 446 | 2.04 | 1.99 | 220 | 2.4 | 5 | 1.22 | 95 |
| IMS | 293 | 2.01 | 1.97 | 125 | 0.0 | 0 | 13.69 | 77 |

---

## 3. The 4 training tracks

| Role | Track | Key numbers | Direction | Skill it teaches |
|---|---|---|---|---|
| Very narrow | **Montreal** | 1.44 m average width | clockwise | precision: staying inside the lines with little margin |
| Long and fast | **Monza** | 446 m, 95 m straight, 2nd least twisty, then 1.22 m chicanes | clockwise | braking from top speed at the right moment |
| Very twisty | **YasMarina** | 16 tight corners (the most), 8.9% of the lap in tight corners | anticlockwise | chaining corner after corner |
| Short, tight corners | **MoscowRaceway** | 323 m, 12 tight corners, 513°/100 m (twistiest real circuit) | anticlockwise | quick left-right sequences with little recovery time |

### Why each track

- **Montreal.** At 1.44 m it is 26% narrower than any other circuit (next: YasMarina, 1.95 m). Driving it
  requires precise steering and line holding. Every other track offers more room, so a policy that
  survives Montreal has margin everywhere else.
- **Monza.** Long straights where the car reaches its top speed, ending in tight chicanes. This trains
  the most demanding skill: braking early enough from high speed. In rain (friction down to 0.7), the
  braking distance grows, so the policy must use the friction it observes.
- **YasMarina.** The highest number of tight corners of all circuits, plus an 84 m straight. It trains
  repeated corner entry, slowing and exit, the bulk of driving on most circuits.
- **MoscowRaceway.** The twistiest real circuit per metre, with 12 tight corners in only 323 m. It provides
  a high density of cornering experience per second of simulation and trains fast transitions between
  opposite corners.

### Why this combination

- **Coverage of extremes.** The set contains the narrowest track, a near-fastest layout, the track with
  the most tight corners and the twistiest real circuit.
- **Balanced turn direction.** A clockwise circuit has mostly right turns. Training only on circuits of
  one direction would bias the policy. Two of our tracks run clockwise (Montreal: 38% left turns;
  Monza: 47%) and two anticlockwise (YasMarina: 62%; MoscowRaceway: 63%), giving about 52% left turns
  overall.
- **Atypical tracks kept for testing.** `example` (a small 3 m-wide toy track) and IMS (an oval without a
  single tight corner) are unrepresentative. They are more useful as tests of how the policy handles
  unusual layouts.

### Known limitation

None of the 4 is a wide track (widest: MoscowRaceway, 2.23 m; the widest circuits reach 2.60 m). We expect
narrow-track skills to transfer to wide tracks, since more room makes driving easier, but the optimal
racing line differs. The evaluation set therefore includes the widest circuit (BrandsHatch) to check
this.

**Alternative considered.** Oschersleben (261 m) is shorter than MoscowRaceway, but its corners are the
gentlest of the twisty tracks (tightest radius 2.26 m vs 1.11 m), so it trains tight cornering less. We
kept it for evaluation instead.

---

## 4. Evaluation on never-seen tracks

| Stage | Tracks | How |
|---|---|---|
| During training | BrandsHatch (widest), IMS (oval), Spa (longest), Oschersleben (short, twisty) | one race per track every 100,000 steps, deterministic policy, random weather from a fixed seed |
| Final exam | all 20 tracks not used for training, and/or a random draw among them | `training/evaluate.py`, several races per track with different weather |

- **Fixed seed.** Every evaluation faces identical conditions (track and weather timeline), so changes
  in the curves reflect changes in the policy, not luck.
- **Model selection.** `best_model.zip` is the checkpoint that completed the largest share of the races on
  the evaluation tracks (ties broken by speed), not the last one. With only 4 training tracks, a policy
  can keep improving on them while getting worse elsewhere (overfitting). Selecting on unseen tracks
  guards against this.
- **Separation.** `train.py` refuses to start if an evaluation track is in the training set.

The 4 evaluation tracks are used to *select* the model, so their scores are slightly optimistic. The final
exam on the other 16 unseen tracks (and random draws) gives the unbiased estimate.

---

## 5. Reproduce

```bash
docker compose run --rm train python training/track_stats.py --csv docs/track_stats.csv
docker compose run --rm train python training/train.py --timesteps 5000000 --run-name ppo4
docker compose run --rm train python training/evaluate.py --checkpoint training/runs/<run>/best_model.zip --maps unseen --races 2
docker compose run --rm train python training/evaluate.py --checkpoint training/runs/<run>/best_model.zip --random 6
```
