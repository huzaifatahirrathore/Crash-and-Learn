"""export_onnx.py — turn a trained PPO checkpoint into the model.onnx the tournament runs.

What gets exported
------------------
A PPO policy holds three things: the actor (obs -> mean action), a learned
"randomness" (log_std, used only for exploration during training) and the critic
(value function, used only for learning). At race time we want the car's best
guess, with no dice rolls, so we export ONLY:

    obs (1 x OBS_SIZE float32)  ->  actor MLP  ->  mean action  ->  clip to [-1, 1]  ->  action (1 x 2 float32)
    (OBS_SIZE from features.py: 123 for driver1 v1, 126 for v2, 138 for v3)

This is exactly what SB3's `model.predict(obs, deterministic=True)` does, so we
check the ONNX file against SB3 itself, not just against our own wrapper.

The observation is NOT normalized here: training used VecNormalize with
norm_obs=False (features.py already scales everything to [-1, 1]), so agent.py
feeds the raw output of features.py straight into the model.

Checks done after export (the script stops with an error if one fails)
  1. onnx.checker passes (the file is a valid ONNX graph);
  2. every opset is <= 17, and every operator is a standard ONNX one (domain "");
  3. one float32 input [batch, OBS_SIZE], one float32 output [batch, 2];
  4. onnxruntime == PyTorch wrapper == SB3 predict(deterministic) on many random
     inputs, and the largest difference is printed.

Usage (inside the train container, from the repo root):
    python training/export_onnx.py \
        --checkpoint training/runs/<run>/final_model.zip --out submission/driver1
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_path  # noqa: F401,E402  (hides simulation/gym from SB3, see sim_path.py)
from features import ACTION_DIM, OBS_SIZE  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

OPSET = 17                 # tournament limit (verify_submission.py: MAX_OPSET)
INPUT_NAME = "obs"
OUTPUT_NAME = "action"
N_RANDOM_TESTS = 10_000    # random observations used for the equality check
TOLERANCE = 1e-4           # max allowed |onnx - torch| on an action in [-1, 1]


class DeterministicActor(nn.Module):
    """Only the parts of the SB3 policy needed to drive: features -> actor MLP -> mean -> clip."""

    def __init__(self, policy):
        super().__init__()
        self.features_extractor = policy.pi_features_extractor  # Flatten (no-op on a flat vector)
        self.policy_net = policy.mlp_extractor.policy_net         # 256-tanh-256-tanh
        self.action_net = policy.action_net                       # Linear 256 -> 2 (the mean)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        latent = self.policy_net(self.features_extractor(obs))
        return torch.clamp(self.action_net(latent), -1.0, 1.0)


def export(actor: nn.Module, out_path: Path) -> None:
    dummy = torch.zeros(1, OBS_SIZE, dtype=torch.float32)
    # We pick the classic exporter on purpose (see dynamo=False below); torch warns that it
    # is no longer the default. That warning is expected, so it is silenced here only.
    warnings.filterwarnings("ignore", message=".*legacy TorchScript-based ONNX export.*")
    torch.onnx.export(
        actor,
        (dummy,),
        str(out_path),
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        dynamic_axes={INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}},
        opset_version=OPSET,
        do_constant_folding=True,
        dynamo=False,   # classic exporter: writes opset 17 directly, no down-conversion step
    )


def check_graph(path: Path) -> None:
    onnx.checker.check_model(str(path), full_check=True)
    model = onnx.load(str(path))
    print("  [PASS] onnx.checker (full_check)")

    opsets = {imp.domain or "ai.onnx": imp.version for imp in model.opset_import}
    assert all(v <= OPSET for v in opsets.values()), f"opset too high: {opsets}"
    print(f"  [PASS] opset {opsets} (<= {OPSET})")

    ops = sorted({(n.domain, n.op_type) for n in model.graph.node})
    assert all(domain == "" for domain, _ in ops), f"non-standard operators: {ops}"
    print(f"  [PASS] standard operators only: {', '.join(op for _, op in ops)}")

    banned = {"GRU", "LSTM", "RNN"} & {op for _, op in ops}
    assert not banned, f"recurrent operators are forbidden: {banned}"

    (inp,), (out,) = model.graph.input, model.graph.output
    f32 = onnx.TensorProto.FLOAT
    in_shape = [d.dim_param or d.dim_value for d in inp.type.tensor_type.shape.dim]
    out_shape = [d.dim_param or d.dim_value for d in out.type.tensor_type.shape.dim]
    assert inp.type.tensor_type.elem_type == f32 and in_shape[1:] == [OBS_SIZE], (inp,)
    assert out.type.tensor_type.elem_type == f32 and out_shape[1:] == [ACTION_DIM], (out,)
    print(f"  [PASS] 1 input  '{inp.name}' float32 {in_shape}")
    print(f"  [PASS] 1 output '{out.name}' float32 {out_shape}")


def check_outputs(path: Path, actor: nn.Module, model: PPO) -> None:
    rng = np.random.default_rng(0)
    # Real observations live in [-1, 1]; we also test a wider range (x3) so the clip is exercised.
    obs = rng.uniform(-1.0, 1.0, (N_RANDOM_TESTS, OBS_SIZE)).astype(np.float32)
    obs[: N_RANDOM_TESTS // 5] *= 3.0

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    onnx_batch = session.run([OUTPUT_NAME], {INPUT_NAME: obs})[0]
    # agent.py will call the model one observation at a time, shape (1, OBS_SIZE): test that too.
    onnx_single = np.concatenate(
        [session.run([OUTPUT_NAME], {INPUT_NAME: obs[i : i + 1]})[0] for i in range(1000)]
    )
    with torch.no_grad():
        torch_out = actor(torch.from_numpy(obs)).numpy()
    sb3_out, _ = model.predict(obs, deterministic=True)

    assert onnx_batch.dtype == np.float32 and onnx_batch.shape == (N_RANDOM_TESTS, ACTION_DIM)
    assert np.all(np.abs(onnx_batch) <= 1.0), "action outside [-1, 1]"
    d_torch = float(np.max(np.abs(onnx_batch - torch_out)))
    d_sb3 = float(np.max(np.abs(onnx_batch - sb3_out)))
    d_single = float(np.max(np.abs(onnx_single - onnx_batch[:1000])))
    clipped = float(np.mean(np.abs(onnx_batch) >= 1.0))

    print(f"  random inputs tested        : {N_RANDOM_TESTS} (batch) + 1000 (one by one)")
    print(f"  max |onnx - torch|          : {d_torch:.2e}")
    print(f"  max |onnx - SB3 predict|    : {d_sb3:.2e}")
    print(f"  max |batch - one-by-one|    : {d_single:.2e}")
    print(f"  share of actions at the clip: {clipped:.1%}")
    worst = max(d_torch, d_sb3, d_single)
    assert worst < TOLERANCE, f"difference {worst:.2e} >= {TOLERANCE}"
    print(f"  [PASS] all differences < {TOLERANCE}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="SB3 .zip (e.g. final_model.zip)")
    p.add_argument("--out", required=True, help="destination folder, e.g. submission/driver1")
    args = p.parse_args()

    torch.manual_seed(0)
    model = PPO.load(args.checkpoint, device="cpu")
    policy = model.policy.eval()
    assert policy.observation_space.shape == (OBS_SIZE,), policy.observation_space
    assert policy.action_space.shape == (ACTION_DIM,), policy.action_space
    assert not policy.squash_output, "expected a plain Gaussian policy (no tanh squash)"
    actor = DeterministicActor(policy).eval()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "model.onnx"
    data_path = out_dir / "model.onnx.data"
    data_path.unlink(missing_ok=True)  # never leave a stale weights file from an older export

    print(f"Exporting {args.checkpoint}\n       -> {out_path}")
    export(actor, out_path)
    files = [out_path] + ([data_path] if data_path.exists() else [])
    for f in files:
        print(f"  wrote {f} ({f.stat().st_size / 1024:.1f} KiB)")
    if not data_path.exists():
        print("  (no model.onnx.data: the weights are small enough to sit inside model.onnx)")

    print("Graph checks:")
    check_graph(out_path)
    print("Output checks:")
    check_outputs(out_path, actor, model)
    print("Export OK.")


if __name__ == "__main__":
    main()
