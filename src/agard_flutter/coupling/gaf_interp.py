"""Interpolation of tabulated complex GAF matrices Q(M, k) in reduced frequency (M6, formulation §4.2).

Q(k) [m] is known at table nodes 0 = k_0 < k_1 < ... < k_N = k_max (k = omega b_ref / V).
Re Q and Im Q of every matrix entry are interpolated separately with the SAME scheme and nodes:

* 'linear' : piecewise linear;
* 'pchip'  : shape-preserving piecewise cubic Hermite (Fritsch-Carlson; no overshoot);
* 'cubic'  : C2 cubic spline, not-a-knot end conditions.

Low-frequency treatment (``lowk='klnk'``). The unsteady aerodynamic operator is not analytic at
k = 0: like Theodorsen's C(k) (G(k) ~ k (ln(k/2) + gamma_E) as k -> 0, M2) the 3-D GAFs behave as

    Im Q(k) = a k + b k ln k + O(k^2 ln k),       Re Q(k) = Re Q(0) + O(k^2 ln k)

(verified on the M5 tables, M5 report §6). A polynomial in k cannot represent k ln k (infinite slope
of Im Q at k = 0). With ``lowk='klnk'`` the imaginary part on 0 < k < k_1 is replaced by the two-term
asymptotic form fitted EXACTLY through the nodes k_1 and k_2 (Im Q(0) = 0 is built in); the real
part keeps the selected scheme. With ``lowk='none'`` the selected scheme is used down to k = 0.

No extrapolation: k < 0 or k > k_max raises ValueError (k_max is the verified table range).
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline, PchipInterpolator

from .gaf import GAFTable

METHODS = ("linear", "pchip", "cubic")
LOWK = ("none", "klnk")


class GAFInterpolator:
    """Callable Q(k) -> (n, n) complex [m] for a subset of the table's modes.

    Parameters
    ----------
    table : GAFTable at one Mach number (k nodes must start at 0 and be strictly increasing)
    method : 'linear' | 'pchip' | 'cubic'
    lowk : 'none' | 'klnk'
    mode_ids : modes to retain (1-based ids, subset of table.mode_ids, in the requested order);
               truncation = rows AND columns of the retained modes (Galerkin projection)
    """

    def __init__(self, table: GAFTable, method: str = "cubic", lowk: str = "klnk",
                 mode_ids: tuple[int, ...] | None = None):
        if method not in METHODS:
            raise ValueError(f"unknown interpolation method {method!r}")
        if lowk not in LOWK:
            raise ValueError(f"unknown low-k treatment {lowk!r}")
        k = np.asarray(table.k, dtype=float)
        if k[0] != 0.0 or np.any(np.diff(k) <= 0):
            raise ValueError("GAF k nodes must start at 0 and increase strictly")
        mode_ids = tuple(table.mode_ids) if mode_ids is None else tuple(mode_ids)
        idx = [table.mode_ids.index(m) for m in mode_ids]
        Q = np.asarray(table.Q)[:, idx][:, :, idx]
        self.k_nodes = k
        self.k_max = float(k[-1])
        self.method, self.lowk, self.mode_ids = method, lowk, mode_ids
        self.mach, self.b_ref = table.mach, table.b_ref
        self.meta = dict(table.meta)
        self.n = len(idx)
        self._Q = Q
        flat_re = Q.real.reshape(len(k), -1)
        flat_im = Q.imag.reshape(len(k), -1)
        if method == "linear":
            self._re = lambda kk: np.array([np.interp(kk, k, c) for c in flat_re.T])
            self._im = lambda kk: np.array([np.interp(kk, k, c) for c in flat_im.T])
        else:
            cls = PchipInterpolator if method == "pchip" else (lambda x, y: CubicSpline(x, y, bc_type="not-a-knot"))
            fr, fi = cls(k, flat_re), cls(k, flat_im)
            self._re, self._im = fr, fi
        if lowk == "klnk":
            if len(k) < 3:
                raise ValueError("k ln k treatment needs nodes k_1 and k_2")
            k1, k2 = k[1], k[2]
            A = np.array([[k1, k1 * np.log(k1)], [k2, k2 * np.log(k2)]])
            self._ab = np.linalg.solve(A, np.vstack([flat_im[1], flat_im[2]]))      # (2, n*n)
        self._k1 = float(k[1])

    def __call__(self, k: float) -> NDArray[np.complex128]:
        k = float(k)
        if not (0.0 <= k <= self.k_max * (1 + 1e-12)):
            raise ValueError(f"k = {k!r} outside the tabulated range [0, {self.k_max}] (no extrapolation)")
        k = min(k, self.k_max)
        re = np.asarray(self._re(k)).reshape(self.n, self.n)
        if self.lowk == "klnk" and 0.0 < k < self._k1:
            im = (self._ab[0] * k + self._ab[1] * k * np.log(k)).reshape(self.n, self.n)
        elif k == 0.0:
            im = self._Q[0].imag.copy()          # tabulated node value (= 0 for the DLM GAFs, M5)
        else:
            im = np.asarray(self._im(k)).reshape(self.n, self.n)
        return re + 1j * im

    def describe(self) -> dict:
        return {"method": self.method, "lowk": self.lowk, "k_nodes": self.k_nodes.tolist(), "k_max": self.k_max,
                "mode_ids": list(self.mode_ids), "mach": self.mach, "b_ref_m": self.b_ref}


def table_from_raw(raw: dict, variant: str, mach_index: int, mach: float, b_ref: float,
                   mode_ids: tuple[int, ...], k: NDArray, meta: dict | None = None) -> GAFTable:
    """GAFTable from an M5/M6 raw array dict (keys 'Q_<variant>', shape (n_M, n_k, n, n))."""
    return GAFTable(mach=float(mach), k=np.asarray(k, float), Q=np.asarray(raw[f"Q_{variant}"][mach_index]),
                    b_ref=float(b_ref), mode_ids=tuple(mode_ids), meta=dict(meta or {}, interpolation=variant))
