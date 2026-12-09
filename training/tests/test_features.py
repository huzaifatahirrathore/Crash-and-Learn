"""Checks for training/features.py (seam: FeatureBuilder.reset / .build).

Run:  python -m pytest training/tests/test_features.py -v
"""
import numpy as np

from features import OBS_SIZE, FeatureBuilder

FRAME = 55


def make_obs(lidar=None, velocity=0.0, steering=0.0, **extra):
    obs = {
        "lidar": np.full(100, 15.0, dtype=np.float32) if lidar is None else np.asarray(lidar, dtype=np.float32),
        "velocity": velocity,
        "steering": steering,
        "progress": 0.0,
        "lap_count": 0,
        "rank": 1,
        "opponents": {},
    }
    obs.update(extra)
    return obs


def build_once(obs, friction=1.0, prev_action=(0.0, 0.0)):
    fb = FeatureBuilder()
    fb.reset()
    return fb.build(obs, {"friction_current": friction}, prev_action)


def newest(x):
    return x[-FRAME:]


def test_output_is_165_float32_values():
    x = build_once(make_obs())
    assert OBS_SIZE == 165
    assert x.shape == (165,) and x.dtype == np.float32


def test_lidar_keeps_the_closest_distance_of_each_pair_divided_by_15():
    lidar = np.full(100, 15.0)
    lidar[0], lidar[1] = 3.0, 6.0      # pair 0 -> min 3.0 -> 0.2
    lidar[49], lidar[50] = 7.5, 1.5    # the two forward rays: 49 is in pair 24, 50 in pair 25
    lidar[99] = 0.1                    # pair 49 -> 0.1/15
    f = newest(build_once(make_obs(lidar)))
    assert f[0] == np.float32(0.2)
    assert f[24] == np.float32(0.5)    # pair (48, 49): min(15, 7.5) = 7.5
    assert f[25] == np.float32(0.1)    # pair (50, 51): min(1.5, 15) = 1.5
    assert np.isclose(f[49], 0.1 / 15)
    assert np.all(f[[i for i in range(50) if i not in (0, 24, 25, 49)]] == 1.0)


def test_speed_steering_grip_and_previous_action_are_scaled():
    # worked example: 5 m/s, half left lock, grip 0.85 (halfway between rain and dry)
    f = newest(build_once(make_obs(velocity=5.0, steering=0.20945), friction=0.85,
                          prev_action=(0.3, -0.7)))
    np.testing.assert_allclose(f[50:55], [0.5, 0.5, 0.5, 0.3, -0.7], atol=1e-6)


def test_values_outside_their_range_are_clipped():
    f = newest(build_once(make_obs(lidar=np.full(100, 40.0), velocity=25.0, steering=-1.0),
                          friction=0.5, prev_action=(3.0, -3.0)))
    assert np.all(f[:50] == 1.0)
    np.testing.assert_allclose(f[50:55], [1.0, -1.0, 0.0, 1.0, -1.0])
    f = newest(build_once(make_obs(velocity=-2.0), friction=1.2))
    np.testing.assert_allclose(f[50], -0.2, atol=1e-6)   # reversing is allowed in the obs
    assert f[52] == 1.0


def test_first_frame_fills_the_memory_then_frames_shift_oldest_first():
    fb = FeatureBuilder()
    fb.reset()
    info = {"friction_current": 1.0}
    x1 = fb.build(make_obs(velocity=1.0), info, (0, 0))
    assert np.allclose(x1[50], 0.1) and np.allclose(x1[55 + 50], 0.1) and np.allclose(x1[110 + 50], 0.1)
    fb.build(make_obs(velocity=2.0), info, (0, 0))
    x3 = fb.build(make_obs(velocity=3.0), info, (0, 0))
    np.testing.assert_allclose([x3[50], x3[105], x3[160]], [0.1, 0.2, 0.3], atol=1e-6)
    fb.build(make_obs(velocity=4.0), info, (0, 0))
    fb.reset()                                   # new race: old frames forgotten
    x = fb.build(make_obs(velocity=9.0), info, (0, 0))
    np.testing.assert_allclose([x[50], x[105], x[160]], [0.9, 0.9, 0.9], atol=1e-6)


def test_race_position_inputs_and_opponents_are_ignored():
    base = build_once(make_obs())
    other = build_once(make_obs(progress=0.7, lap_count=2, rank=3,
                                opponents={1: {"x_rel": 1.0, "y_rel": 0.0, "status": 1}}))
    np.testing.assert_array_equal(base, other)


def test_features_file_imports_only_numpy():
    """agent.py gets a copy of this file, and the school checker allows only numpy/onnxruntime/os."""
    import ast
    from pathlib import Path
    import features
    tree = ast.parse(Path(features.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert imported <= {"numpy"}, imported
