"""Check the controller against a recording from the training simulator. No physics engine needed.

    python check_controller.py          # NumPy network
    python check_controller.py --onnx   # policy.onnx through onnxruntime, or the onnx package's slower evaluator
"""

import argparse

import numpy as np

from controller import HERE, KickboxingController

TOLERANCE = 2e-3


def onnx_network():
    path = str(HERE / "policy" / "policy.onnx")
    try:
        import onnxruntime
        run = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"]).run
    except ImportError:
        from onnx.reference import ReferenceEvaluator
        run = ReferenceEvaluator(path).run
    return lambda obs: run(None, {"observation": obs[None].astype(np.float32)})[0][0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx", action="store_true")
    a = p.parse_args()
    v = np.load(HERE / "policy" / "test_vectors_combo_head.npz")
    v = {k: v[k] for k in v.files}
    c = KickboxingController("combo_head", onnx_network() if a.onnx else None)
    worst = dict.fromkeys(("observation", "action", "joint_target"), 0.0)
    n = len(v["action"])
    for i in range(n):
        target = c.step({k: x[i] for k, x in v.items()})
        for k, got in (("observation", c.observation), ("action", c.action), ("joint_target", target)):
            want = np.clip(v[k][i], -6, 6) if k == "action" else v[k][i]
            worst[k] = max(worst[k], float(np.abs(got - want).max()))
    print(f"{n} steps, largest difference:", {k: f"{x:.1e}" for k, x in worst.items()})
    assert max(worst.values()) < TOLERANCE, "the controller does not reproduce the recording"
    print("OK")


if __name__ == "__main__":
    main()
