"""M12 P1 palette registry gui/web/data/palettes.json: oracle O1.1 (docs/m12_preregistration.md sections 5, 7).

The declared class of every palette is checked from the STORED 8-bit LUT with an OKLab conversion written here
(Ottosson 2020; sRGB -> linear -> LMS -> OKLab), independent of the generator:
  sequential : lightness monotonic (largest reversal <= 0.002, 8-bit quantisation)
  diverging  : lightness extremum (max, or min for a dark-centre map) at the centre (index 127 or 128); each half
               monotonic towards it (reversal <= 0.002); end lightness |L_0 - L_255| <= 0.1
  cyclic     : wraps: OKLab distance between the last and first entries <= 0.02
  rainbow    : legacy FEM rainbows; their lightness is NOT monotonic (reversal > 0.002), which is what the label says
Precision of the pre-registered "symmetric ends" wording (not numerically specified there): |L_0 - L_255| <= 0.1, set
before this test was written; PuOr (0.198) and bwr (0.176) were replaced by Spectral and berlin.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / "gui" / "web" / "data" / "palettes.json"


def oklab(hexes):
    rgb = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in hexes]) / 255.0
    c = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    lms = c @ np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                        [0.2119034982, 0.6806995451, 0.1073969566],
                        [0.0883024619, 0.2817188376, 0.6299787005]]).T
    return np.cbrt(lms) @ np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                                    [1.9779984951, -2.4285922050, 0.4505937099],
                                    [0.0259040371, 0.7827717662, -0.8086757660]]).T


@pytest.fixture(scope="module")
def reg():
    return json.loads(REG.read_text(encoding="utf-8"))


def test_registry_shape_and_provenance(reg):
    pals = reg["palettes"]
    assert 25 <= len(pals) <= 30 and len({p["id"] for p in pals}) == len(pals)
    cls = [p["class"] for p in pals]
    assert cls.count("rainbow") >= 3 and cls.count("sequential") >= 8 and cls.count("diverging") >= 6 and cls.count("cyclic") >= 3
    for p in pals:
        assert len(p["lut"]) == reg["n"] == 256 and all(len(h) == 7 and h[0] == "#" for h in p["lut"])
        assert p["source"] and p["licence"] and p["cyclic"] == (p["class"] == "cyclic")
        assert p["legacy"] == (p["class"] == "rainbow" or p["id"] == "hsv")
        if p["legacy"]:
            assert "not perceptually uniform" in p["note"]
    ids = {p["id"] for p in pals}
    assert set(reg["defaults"].values()) <= ids
    assert next(p for p in pals if p["id"] == reg["defaults"]["phase"])["class"] == "cyclic"
    assert next(p for p in pals if p["id"] == reg["defaults"]["magnitude"])["class"] == "sequential"
    assert next(p for p in pals if p["id"] == reg["defaults"]["signed"])["class"] == "diverging"


def test_O1_1_declared_class_matches_the_lut(reg):
    for p in reg["palettes"]:
        lab = oklab(p["lut"])
        L = lab[:, 0]
        if p["class"] == "sequential":
            d = np.diff(L) * np.sign(L[-1] - L[0])
            assert d.min() >= -0.002, p["id"]
        elif p["class"] == "diverging":
            light = L[127:129].mean() > 0.5 * (L[0] + L[-1])
            ext = int(np.argmax(L) if light else np.argmin(L))
            assert ext in (127, 128), (p["id"], ext)
            s = 1 if light else -1
            assert (s * np.diff(L[:128])).min() >= -0.002 and (-s * np.diff(L[128:])).min() >= -0.002, p["id"]
            assert abs(L[0] - L[-1]) <= 0.1, (p["id"], abs(L[0] - L[-1]))
        elif p["class"] == "cyclic":
            assert np.linalg.norm(lab[-1] - lab[0]) <= 0.02, p["id"]
        else:
            d = np.diff(L) * np.sign(L[-1] - L[0])
            assert d.min() < -0.002, p["id"]                  # legacy label is justified: lightness reverses


def test_registry_is_reproducible_from_the_generator():
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "m12" / "build_palettes.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0 and "identical" in r.stdout
