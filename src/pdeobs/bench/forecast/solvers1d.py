"""Native 1-D Kuramoto-Sivashinsky numerics on the periodic interval [0, L) (grid kind :data:`~.grids.KS_GRID_KIND`):
candidate library {1, u, u^2, u^3} x {1, d_x, d_xx, d_xxx, d_xxxx} (20 terms), spectral derivatives, and the batched
ETDRK4 solver (Kassam and Trefethen 2005) with per-record linear operators and 2/3 dealiasing. The same solver generates the
data (true coefficients, fixed step h) and rolls out discovered equations (fitted coefficients, the stability step count).
float64 throughout.

Port of ``pf5/lib1d.py`` (blob 53e029d5, cohort pf5-20261109), unchanged in arithmetic:
  DERIVS / POLY / TRUE / LENGTH / MAX_STEPS :10-14, terms :17-22, TERMS / NAMES :25-26, wavenumbers :29-30,
  derivatives :33-44, library :47-57, Solver :60-154 (split :75-89, etd_coefficients :91-99, substeps :101-111,
  rollout :113-154), rollout_np :157-167, true_support :170-171.

Batch coupling (part of the method, not an implementation detail): when ``steps`` is not given, the step count of a batch
follows the largest |u| and the largest coefficient of that batch (:meth:`Solver.substeps`, bounded by MAX_STEPS = 4,000).
:func:`rollout_np` cuts the records into batches of ``batch`` (512) in input order, so a replay reproduces stored numbers
only with the same record order and batch size.
"""
from __future__ import annotations

import math

import numpy as np

DERIVS = {"": 0, "u_x": 1, "u_xx": 2, "u_xxx": 3, "u_xxxx": 4}
POLY = {0: "", 1: "u", 2: "uu", 3: "uuu"}
TRUE = {"u*u_x": -1.0, "u_xx": -1.0, "u_xxxx": -1.0}   # u_t = -u u_x - u_xx - u_xxxx
LENGTH = 22.0
MAX_STEPS = 4000


def terms() -> list:
    out = []
    for p in range(4):
        for d in DERIVS:
            out.append((("%s*%s" % (POLY[p], d)).strip("*") or "1", p, d))
    return out


TERMS = terms()
NAMES = [t[0] for t in TERMS]


def wavenumbers(n: int, length: float = LENGTH) -> np.ndarray:
    return 2.0 * np.pi * np.fft.rfftfreq(n, d=length / n)


def derivatives(u: np.ndarray, length: float = LENGTH, kmax: int | None = None) -> dict:
    """u (..., N) float64 -> state (optionally low-passed to mode index <= kmax) and derivatives up to order 4."""
    n = u.shape[-1]
    k = wavenumbers(n, length)
    uh = np.fft.rfft(u)
    if kmax is not None:
        uh = uh * (np.arange(len(k)) <= kmax)
    out = {"u0": np.fft.irfft(uh, n=n)}
    for name, o in DERIVS.items():
        if name:
            out[name] = np.fft.irfft(uh * (1j * k) ** o, n=n)
    return out


def library(u: np.ndarray, length: float = LENGTH, kmax: int | None = None) -> np.ndarray:
    """(frames, N) -> rows x 20 design matrix."""
    d = derivatives(u, length, kmax)
    base = d["u0"]
    cols = []
    for name, p, dn in TERMS:
        f = np.ones_like(base) if not dn else d[dn]
        if p:
            f = f * base ** p
        cols.append(f.ravel())
    return np.stack(cols, axis=1)


class Solver:
    """ETDRK4 for u_t = L u + N(u) per record. Linear part: terms with p = 0 and an x-derivative, and the term u (p = 1, no
    derivative); the constant term forces the mean; all other terms are explicit, pseudospectral, 2/3 dealiased. torch, CPU
    or GPU."""

    def __init__(self, n: int, length: float = LENGTH, device: str = "cpu", contour: int = 64):
        import torch
        self.torch, self.device, self.n, self.length = torch, device, n, length
        k = wavenumbers(n, length)
        self.k = torch.tensor(k, device=device, dtype=torch.float64)[None, :]
        m = np.arange(len(k))
        self.alias = torch.tensor((m <= n // 3).astype(np.float64), device=device)[None, :]
        self.kmax = float(2.0 * np.pi * (n // 3) / length)
        j = np.arange(contour)
        self.r = torch.tensor(np.exp(2j * np.pi * (j + 0.5) / contour), device=device, dtype=torch.complex128)

    def split(self, support, coef):
        torch = self.torch
        L = torch.zeros((coef.shape[0], self.k.shape[1]), device=self.device, dtype=torch.complex128)
        nonlinear, forcing = [], torch.zeros(coef.shape[0], device=self.device, dtype=torch.float64)
        for j, name in enumerate(support):
            p, dn = TERMS[NAMES.index(name)][1:]
            if p == 0 and dn:
                L = L + coef[:, j, None] * (1j * self.k) ** DERIVS[dn]
            elif p == 1 and not dn:
                L = L + coef[:, j, None]
            elif p == 0 and not dn:
                forcing = forcing + coef[:, j]
            else:
                nonlinear.append((j, p, dn))
        return L, nonlinear, forcing

    def etd_coefficients(self, L, h: float):
        torch = self.torch
        z = h * L[..., None] + self.r[None, None, :]
        ez = torch.exp(z)
        Q = h * ((torch.exp(z / 2) - 1) / z).mean(-1)
        f1 = h * ((-4 - z + ez * (4 - 3 * z + z ** 2)) / z ** 3).mean(-1)
        f2 = h * ((2 + z + ez * (-2 + z)) / z ** 3).mean(-1)
        f3 = h * ((-4 - 3 * z - z ** 2 + ez * (4 - z)) / z ** 3).mean(-1)
        return torch.exp(h * L), torch.exp(h * L / 2), Q, f1, f2, f3

    def substeps(self, u0, nonlinear, coef, dt_frame: float, hmax: float) -> int:
        umax = float(u0.abs().max())
        speed = 0.0
        for j, p, dn in nonlinear:
            c = float(coef[:, j].abs().max())
            o = DERIVS[dn]
            speed += c * max(umax, 1e-6) ** p * (self.kmax ** o if o else max(p, 1) / max(umax, 1e-6))
        h = min(hmax, 0.5 / max(speed, 1e-12))
        # bounded: a discovered high-order nonlinear term with a large coefficient cannot be followed explicitly; a rollout
        # that blows up within this budget is a recorded numerical failure
        return min(MAX_STEPS, max(1, int(math.ceil(dt_frame / h - 1e-9))))

    def rollout(self, u0, support, coef, dt_frame: float, n_frames: int = 3, hmax: float = 0.025, steps: int | None = None):
        """u0 (B, N) float64 tensor -> (B, n_frames, N)."""
        torch = self.torch
        coef = torch.as_tensor(coef, device=self.device, dtype=torch.float64)
        if coef.dim() == 1:
            coef = coef[None].expand(u0.shape[0], -1)
        L, nonlinear, forcing = self.split(support, coef)
        n = self.n
        has_force = bool(float(forcing.abs().max()) > 0)

        def N(vh):
            out = torch.zeros_like(vh)
            if nonlinear:
                v = torch.fft.irfft(vh, n=n)
                r = 0.0
                for j, p, dn in nonlinear:
                    f = torch.fft.irfft(vh * (1j * self.k) ** DERIVS[dn], n=n) if dn else torch.ones_like(v)
                    r = r + coef[:, j, None] * v ** p * f
                out = torch.fft.rfft(r) * self.alias
            if has_force:
                out = out.clone()
                out[:, 0] = out[:, 0] + forcing * n
            return out

        if steps is None:
            steps = self.substeps(u0, nonlinear, coef, dt_frame, hmax)
        h = dt_frame / steps
        E, E2, Q, f1, f2, f3 = self.etd_coefficients(L, h)
        vh = torch.fft.rfft(u0)
        frames = []
        for _ in range(n_frames):
            for _ in range(steps):
                Nv = N(vh)
                a = E2 * vh + Q * Nv
                Na = N(a)
                b = E2 * vh + Q * Na
                Nb = N(b)
                c = E2 * a + Q * (2 * Nb - Nv)
                Nc = N(c)
                vh = E * vh + Nv * f1 + 2 * (Na + Nb) * f2 + Nc * f3
            frames.append(torch.fft.irfft(vh, n=n))
        return torch.stack(frames, 1)


def rollout_np(solver: Solver, u0: np.ndarray, support, coef, dt_frame: float, n_frames: int = 3, batch: int = 512, hmax: float = 0.025,
               steps: int | None = None) -> np.ndarray:
    torch = solver.torch
    coef = np.asarray(coef, dtype=np.float64)
    out = []
    with torch.no_grad():
        for s in range(0, len(u0), batch):
            c = coef if coef.ndim == 1 else coef[s:s + batch]
            out.append(solver.rollout(torch.as_tensor(u0[s:s + batch], device=solver.device, dtype=torch.float64), support, c, dt_frame, n_frames,
                                      hmax=hmax, steps=steps).cpu().numpy())
    return np.concatenate(out)


def true_support():
    return list(TRUE.keys()), np.array(list(TRUE.values()), dtype=np.float64)


__all__ = ["DERIVS", "LENGTH", "MAX_STEPS", "NAMES", "POLY", "Solver", "TERMS", "TRUE", "derivatives", "library", "rollout_np", "terms",
           "true_support", "wavenumbers"]
