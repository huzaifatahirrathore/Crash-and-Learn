"""check_agent.py — prove that a submission's agent.py sees and does exactly what training did.

Checks (all must pass):
  1. agent.py imports only os / numpy / onnxruntime (top-level and nested imports).
  2. The block between the BEGIN/END markers of agent.py is byte-for-byte the code of
     training/features.py (everything after its `import numpy as np`).
  3. Real simulator, full random weather, 3 races in a row with the SAME Agent instances
     (loaded by the school's agent_loader, like the tournament, dry-run call included),
     driven exactly like sim_recorder.py does it. The last race has 2 cars, each driven by
     its own Agent, so reading "our" car via obs["agent_id"] is tested too. At every step the same obs/info go to
     features.ObservationBuilder + model.onnx + features.action_to_controls (the reference)
     and to agent.predict(). The 123 network inputs and the (speed, steering) outputs
     must be IDENTICAL (==, not "close"), and both outputs must be plain Python floats.
  4. Synthetic stress sequence: random LiDAR with NaN/inf, out-of-range speeds and steering,
     random/missing friction, random car id and progress_delta for 4 cars (some NaN or
     missing), a step_count that jumps back (new race): still identical.
     Plus: the progress input really is OUR car's progress_delta x PROGRESS_SCALE.

Usage (train container, repo root):
    python training/check_agent.py                         # submission/driver1
    python training/check_agent.py --submission submission/driver2
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_path  # noqa: F401,E402
import features as F  # noqa: E402
import weather  # noqa: E402

ALLOWED = {"os", "numpy", "onnxruntime"}
BEGIN = "# ======================= BEGIN features.py (verbatim) ======================="
END = "# ======================== END features.py (verbatim) ========================"
RACES = (("Spa", 11, 1), ("Montreal", 12, 1), ("Spa", 13, 2))  # (track, seed, cars); Spa twice = same map reset
MAX_STEPS_PER_RACE = 3000
LAPS = 3


class Reference:
    """What training does: features.py + the ONNX policy + features.action_to_controls."""

    def __init__(self, model_path: Path):
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.name = self.session.get_inputs()[0].name
        self.builder = F.ObservationBuilder()
        self.last_action = np.zeros(F.ACTION_DIM, dtype=np.float32)

    def act(self, obs, info, new_race: bool):
        if new_race:
            x = self.builder.reset(obs, info)
        else:
            x = self.builder.step(obs, info, self.last_action)
        a = self.session.run(None, {self.name: x.reshape(1, F.OBS_SIZE)})[0].reshape(F.ACTION_DIM)
        self.last_action = np.clip(np.nan_to_num(a, nan=0.0), -1.0, 1.0).astype(np.float32)
        return x, F.action_to_controls(self.last_action)


def compare(agent, ref, obs, info, new_race, where):
    out = agent.predict(obs, info)
    x_ref, out_ref = ref.act(obs, info, new_race)
    assert type(out) is tuple and len(out) == 2, f"{where}: predict returned {out!r}"
    assert type(out[0]) is float and type(out[1]) is float, f"{where}: not plain floats: {out!r}"
    assert np.array_equal(agent.last_input, x_ref), \
        f"{where}: network input differs (max {np.max(np.abs(agent.last_input - x_ref)):.3g})"
    assert out == out_ref, f"{where}: controls differ {out} vs {out_ref}"
    return out


# ---------------------------------------------------------------------------
def check_imports(agent_py: Path) -> None:
    tree = ast.parse(agent_py.read_text())
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            found.add((node.module or "<relative>").split(".")[0])
    assert found <= ALLOWED, f"forbidden imports: {sorted(found - ALLOWED)}"
    print(f"[PASS] 1. imports: {sorted(found)}")


def check_verbatim(agent_py: Path) -> None:
    agent_src = agent_py.read_text()
    block = agent_src.split(BEGIN + "\n", 1)[1].split(END, 1)[0]
    feat_src = (Path(F.__file__).read_text().split("import numpy as np\n", 1)[1]).lstrip("\n")
    assert block == feat_src, "agent.py's copy of features.py is out of date: re-copy it"
    print(f"[PASS] 2. agent.py contains features.py verbatim ({len(block.splitlines())} lines)")


def check_simulator(sub: Path) -> None:
    import env_simulation as E
    from agent_loader import validate_and_load_agent

    weather.install(weather.WeatherConfig())          # full tournament weather ranges
    max_cars = max(c for _, _, c in RACES)
    # One Agent per car slot, kept across races (dry-run call included, like the tournament).
    agents = [validate_and_load_agent(sub, team_name=f"check{i}", unique_id=i)[1] for i in range(max_cars)]
    refs = [Reference(sub / "model.onnx") for _ in range(max_cars)]

    total = 0
    for race, (track, seed, n) in enumerate(RACES, 1):
        E.set_map(track, num_cars=n)
        weather.seed(seed)
        E.reset(num_cars=n, seed=seed)
        frictions, prev_obs, prev_info = [], None, None
        first = [True] * n
        done = [False] * n
        step_i = 0
        # Same loop as sim_recorder.py: decide from the previous step's obs/info; step 0 = idle.
        for step_i in range(MAX_STEPS_PER_RACE):
            if prev_obs is not None:
                for c in range(n):
                    if done[c]:
                        continue
                    assert prev_obs[c]["agent_id"] == c
                    speed, steer = compare(agents[c], refs[c], prev_obs[c], prev_info, first[c],
                                           f"race {race} car {c} step {step_i}")
                    first[c] = False
                    E.apply_action(c, speed, steer)
                total += 1
            E.simulation_step()
            prev_info = E.get_step_info()
            prev_obs = [E.get_obs(c) for c in range(n)]
            frictions.append(prev_info["friction_current"])
            for c in range(n):
                if prev_obs[c]["lap_count"] >= LAPS and not done[c]:
                    E._get_sim()._finish(c)
                    done[c] = True
                done[c] = done[c] or prev_info["agent_status"][c] != 1
            if all(done):
                break
        ends = []
        for c in range(n):
            laps, status = prev_obs[c]["lap_count"], prev_info["agent_status"][c]
            ends.append(f"car {c}: {laps} laps " + ("finished" if laps >= LAPS else
                                                    "DNF" if status == 0 else "step limit"))
        print(f"       race {race}: {track:9s} {step_i + 1:4d} steps, {', '.join(ends)}, "
              f"friction {min(frictions):.2f}..{max(frictions):.2f}")
    print(f"[PASS] 3. real simulator: {total} car-steps, inputs and outputs identical at every step")


def check_synthetic(sub: Path) -> None:
    from agent_loader import validate_and_load_agent

    _, agent = validate_and_load_agent(sub, team_name="check", unique_id=1)
    ref = Reference(sub / "model.onnx")
    rng = np.random.default_rng(0)
    step_counts = list(range(1, 300)) + list(range(1, 200)) + list(range(0, 100))  # 2 restarts
    prev = None
    for i, sc in enumerate(step_counts):
        lidar = rng.uniform(0.0, 20.0, 100).astype(np.float32)
        lidar[rng.integers(0, 100, 3)] = rng.choice([np.nan, np.inf, -np.inf, -1.0], 3)
        car = int(rng.integers(0, 4))
        obs = {"agent_id": car, "lidar": lidar, "velocity": float(rng.uniform(-5, 15)),
               "steering": float(rng.uniform(-1, 1)), "progress": 0.0, "lap_count": 0}
        deltas = {k: float(rng.normal(0, 0.003)) for k in range(4)}
        if rng.random() < 0.05:
            deltas[car] = float("nan")
        info = {"step_count": sc, "progress_delta": deltas}
        if rng.random() < 0.05:
            del info["progress_delta"]                    # sometimes missing entirely
        if rng.random() < 0.9:                            # sometimes friction is missing
            info["friction_current"] = float(rng.uniform(0.5, 1.2))
        new_race = prev is None or sc <= 1 or sc <= prev
        compare(agent, ref, obs, info, new_race, f"synthetic {i}")
        if hasattr(F, "progress_feature"):                # v2 input: OUR car, fixed scale
            d = info.get("progress_delta", {}).get(car, 0.0)
            want = 0.0 if not np.isfinite(d) else float(np.clip(d * F.PROGRESS_SCALE, -1, 1))
            got = agent.last_input[-F.FRAME_SIZE + F.LIDAR_RAYS_OUT + 3]
            assert np.isclose(got, want, atol=1e-6), f"synthetic {i}: progress input {got} != {want}"
        prev = sc
    print(f"[PASS] 4. synthetic stress test: {len(step_counts)} steps, 3 race starts, random car ids, "
          f"identical; progress input = own car's delta x {getattr(F, 'PROGRESS_SCALE', '-')}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--submission", default="submission/driver1")
    sub = Path(p.parse_args().submission).resolve()
    agent_py = sub / "agent.py"
    check_imports(agent_py)
    check_verbatim(agent_py)
    check_simulator(sub)
    check_synthetic(sub)
    print("All agent checks passed.")


if __name__ == "__main__":
    main()
