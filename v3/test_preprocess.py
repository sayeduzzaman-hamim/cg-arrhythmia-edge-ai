"""Synthetic tests only. No ECG data is read. Run: python v3/test_preprocess.py"""
import ast
import json
import pathlib
import types

import numpy as np
from scipy.signal import butter, filtfilt

import preprocess as P

ROOT = pathlib.Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(0)


def v2_extractor(fake_wfdb):
    """Load the real V2 functions from the notebook, with a fake wfdb."""
    nb = json.loads((ROOT / "v2" / "v2_01_dataset_recordwise_split.ipynb").read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and "def extract_records" in src:
            break
    tree = ast.parse("\n".join(l for l in src.splitlines() if not l.startswith("!")))
    wanted = {"AAMI_MAP", "CLASS_NAMES", "FS", "HALF_WIN"}
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef)
            or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in wanted)]
    ns = {"np": np, "butter": butter, "filtfilt": filtfilt, "wfdb": fake_wfdb}
    exec(compile(ast.Module(body=body, type_ignores=[]), "v2", "exec"), ns)
    return ns["extract_records"]


def test_same_as_v2():
    sig = RNG.standard_normal(20000)
    pos = np.cumsum(RNG.integers(150, 420, 70))
    pos = pos[pos < 19990]
    sym = RNG.choice(list("NLRejAaJSVEF/fQ+~"), len(pos)).tolist()
    fake = types.SimpleNamespace(
        rdrecord=lambda *a, **k: types.SimpleNamespace(sig_name=["MLII"], p_signal=sig[:, None]),
        rdann=lambda *a, **k: types.SimpleNamespace(sample=pos, symbol=sym))
    X2, RR2, y2, _ = v2_extractor(fake)(["x"], "t")
    X3, RR3, y3 = P.extract_beats(P.bandpass(sig), pos, sym)
    assert np.array_equal(y2, y3)
    np.testing.assert_allclose(X3, X2, atol=1e-6)
    np.testing.assert_allclose(RR3, RR2, atol=1e-6)


def test_rr_values_and_rr_only_beat():
    sig = RNG.standard_normal(3000).astype(np.float32)
    X, RR, y = P.extract_beats(sig, [200, 560, 920, 1100, 1640, 2000], list("NNVnNN"))
    assert y.tolist() == [0, 2, 0]  # first, last and "n" are not scored
    np.testing.assert_allclose(RR[0], [1.0, 1.0, 1.0, 1.0 / (1.0 + 1e-6)], rtol=1e-6)
    assert abs(RR[1][1] - 0.5) < 1e-6  # post_rr of V ends at the "n" beat
    assert abs(RR[2][0] - 1.5) < 1e-6  # pre_rr of the next beat starts there
    assert X.shape == (3, 256)


def test_window_edges_and_plus():
    sig = RNG.standard_normal(1000).astype(np.float32)
    _, _, y = P.extract_beats(sig, [10, 100, 300, 500, 950, 990], list("NNN+NN"))
    assert len(y) == 1  # 100 and 950 fall off the edges; "+" is ignored


def test_resampling_and_alignment():
    samples = np.arange(100, 4000, 211)
    scaled = P.scale_indices(samples)
    P.check_alignment(samples, scaled, 6000)
    try:
        P.check_alignment(samples, scaled + 1, 6000)
    except RuntimeError:
        pass
    else:
        raise AssertionError("alignment check did not fail")
    X, RR, y = P.incart_record(RNG.standard_normal(4200), samples, ["N"] * len(samples))
    assert len(y) == len(samples) - 2
    np.testing.assert_allclose(RR[:, 0], 211 / 257, atol=1 / 360)


def test_arms():
    rr = RNG.standard_normal((5, 4)).astype(np.float32)
    out = P.apply_arm(rr, "NoPostRR")
    assert np.all(out[:, 1] == 0) and np.array_equal(out[:, [0, 2, 3]], rr[:, [0, 2, 3]])
    assert np.array_equal(P.apply_arm(rr, "FULL"), rr) and rr[:, 1].any()


if __name__ == "__main__":
    tests = [f for n, f in list(globals().items()) if n.startswith("test_")]
    for f in tests:
        f()
        print("PASS", f.__name__)
    print(len(tests), "tests passed")
