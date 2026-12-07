# Crash&Learn — training image
#
# Builds ON TOP of the school image (crashlearn-sim:base), so the simulation,
# torch, onnx and onnxruntime are exactly the ones the tournament uses.
# We only add the training-only libraries: gymnasium + stable-baselines3.
#
# Build the school image first (once):
#   cd simulation && docker compose build sim

FROM crashlearn-sim:base

# 1. Freeze the pinned packages into a "constraints" file.
#    pip must then keep these exact versions: if gymnasium or SB3 asked for a
#    different torch/numpy/onnx, the build FAILS instead of silently upgrading.
RUN pip freeze | grep -iE '^(numpy|numba|scipy|torch|onnx|onnxscript|onnxruntime)==' \
        > /opt/pinned-constraints.txt \
    && cat /opt/pinned-constraints.txt

# 2. Install the training stack under those constraints.
RUN pip install --no-cache-dir -c /opt/pinned-constraints.txt \
        "gymnasium==1.4.0" \
        "stable-baselines3==2.9.2"

# 3. Double check: every pinned package still has the same version.
RUN pip freeze | grep -iE '^(numpy|numba|scipy|torch|onnx|onnxscript|onnxruntime)==' \
        > /tmp/after.txt \
    && diff /opt/pinned-constraints.txt /tmp/after.txt \
    && echo "OK: pinned versions untouched"

WORKDIR /repo
