"""2-D candidate libraries and differentiable spectral solvers on the unit periodic square (grid kind ``grid:periodic_2d``,
128^2, spectral derivatives), for the PDE-FIND hybrid of the paper temporal families.

Two cohorts, two code paths (both kept, because both produced stored results):
  ``pf5`` (cohort pf5-20261109): port of ``pf5/lib2d.py`` (blob 3e4b15dd), unchanged in arithmetic. Scalar families
      (Heat, Burgers, reaction-diffusion): poly(u) x D u, poly in {1, u, u^2, u^3}, D in {1, d_x, d_y, d_xx, d_xy, d_yy}
      (24 terms). Navier-Stokes (state = vorticity w): poly(w) in {1, w, w^2} x D w (18), the advective products of the
      declared periodic Biot-Savart velocity (U = psi_y, V = -psi_x, psi_hat = w_hat / |k|^2; a disclosed closure, never test
      velocity) with the first derivatives of w (4), and time-constant forcing fields sin / cos of 2 pi (x + y), (x - y),
      x, y (8): 30 terms. Integrating-factor RK4 (:class:`Solver`, at most 256 substeps per frame).
      Sources: DERIVS / POLY / FORCING / ADVECT / MAX_SUBSTEPS :14-19, terms_for :22-34, wave :37-40, grid_xy :43-46,
      forcing_fields :49-55, derivatives :58-70, biot_savart :73-82, library :85-106, true_terms :109-128,
      Solver :131-266, rollout_np :269-277.
  ``rev_pdefind_v1`` (REV-PDEFIND, the old cohort whose Heat / Burgers discovery and encoders pf5 reused): the 18-term
      library {1, u, u^2} x D of ``reb/pdefind.py`` (blob fc271bf7; TERMS :27-34, spectral_terms :128-140, library
      :143-153) and its own solver (:class:`SolverRev`, Solver :254-351 with at most 64 substeps and its own CFL estimate;
      rollout_np :354-362). pf5 evaluated the reused Heat / Burgers artefacts with the pf5 :class:`Solver`; the old
      solver only decides the old cohort's development rollouts (its recipe choice).

Term names keep "u" for the state; reports map u -> w for Navier-Stokes.

Batch coupling (part of the method): when ``substeps`` is not given, the substep count of a batch follows that batch's
largest |u|, largest coefficient and (Navier-Stokes) largest velocity. :func:`rollout_np` (batch 32) and
:func:`rollout_np_rev` (batch 64) cut the records in input order, so a replay reproduces stored numbers only with the same
record order and batch size. Linear supports (Heat) are exact in time and batch-independent.
"""
from __future__ import annotations

import math

import numpy as np

DERIVS = {"": (0, 0), "u_x": (1, 0), "u_y": (0, 1), "u_xx": (2, 0), "u_xy": (1, 1), "u_yy": (0, 2)}
POLY = {0: "", 1: "u", 2: "uu", 3: "uuu"}
FORCING = {"F:s(x+y)": ("sin", 1, 1), "F:c(x+y)": ("cos", 1, 1), "F:s(x-y)": ("sin", 1, -1), "F:c(x-y)": ("cos", 1, -1),
           "F:s(x)": ("sin", 1, 0), "F:c(x)": ("cos", 1, 0), "F:s(y)": ("sin", 0, 1), "F:c(y)": ("cos", 0, 1)}
ADVECT = {"Ux*u_x": ("U", "u_x"), "Uy*u_y": ("V", "u_y"), "Ux*u_y": ("U", "u_y"), "Uy*u_x": ("V", "u_x")}
MAX_SUBSTEPS = 256
MAX_SUBSTEPS_REV = 64
LIBRARIES = ("pf5", "rev_pdefind_v1")


def terms_for(family: str, lib: str = "pf5") -> list:
    """Ordered term list [(name, kind, power, derivative or field)] of a family's library. ``lib="rev_pdefind_v1"``: the
    18-term REV-PDEFIND list (scalar Heat / Burgers only), same names and order as reb.pdefind.TERMS."""
    if lib not in LIBRARIES:
        raise ValueError("lib must be one of %s" % (LIBRARIES,))
    out = []
    if lib == "rev_pdefind_v1":
        if family not in ("heat", "burgers"):
            raise ValueError("the REV-PDEFIND library covers the scalar Heat / Burgers families only")
        pmax = 2
    else:
        pmax = 2 if family == "navier_stokes" else 3
    for p in range(pmax + 1):
        for d in DERIVS:
            out.append((("%s*%s" % (POLY[p], d)).strip("*") or "1", "poly", p, d))
    if family == "navier_stokes" and lib == "pf5":
        for name, (vel, d) in ADVECT.items():
            out.append((name, "advect", vel, d))
        for name in FORCING:
            out.append((name, "force", 0, name))
    return out


def wave(h: int, w: int):
    ky = 2.0 * np.pi * np.fft.fftfreq(h, d=1.0 / h)
    kx = 2.0 * np.pi * np.fft.rfftfreq(w, d=1.0 / w)
    return kx, ky


def grid_xy(h: int, w: int):
    """The generator's cell-centred coordinates (j + 0.5) / n, rows = y, columns = x (pdeobs.pdes.common.grid)."""
    y, x = np.meshgrid((np.arange(h) + 0.5) / h, (np.arange(w) + 0.5) / w, indexing="ij")
    return x, y


def forcing_fields(h: int, w: int) -> dict:
    x, y = grid_xy(h, w)
    out = {}
    for name, (fn, a, b) in FORCING.items():
        arg = 2.0 * np.pi * (a * x + b * y)
        out[name] = np.sin(arg) if fn == "sin" else np.cos(arg)
    return out


def derivatives(u: np.ndarray, kmax: int | None = None) -> tuple:
    """u (..., H, W) float64 -> ({state (optionally low-passed), every derivative}, the state spectrum); spectral."""
    h, w = u.shape[-2:]
    kx, ky = wave(h, w)
    uh = np.fft.rfft2(u)
    if kmax is not None:
        keep = (np.abs(kx)[None, :] / (2 * np.pi) <= kmax) & (np.abs(ky)[:, None] / (2 * np.pi) <= kmax)
        uh = uh * keep
    out = {"u0": np.fft.irfft2(uh, s=(h, w))}
    for name, (px, py) in DERIVS.items():
        if name:
            out[name] = np.fft.irfft2(uh * (1j * kx)[None, :] ** px * (1j * ky)[:, None] ** py, s=(h, w))
    return out, uh


def biot_savart(uh: np.ndarray, h: int, w: int):
    """Velocity of a vorticity spectrum on the unit square: psi_hat = w_hat / |k|^2 (k = 0 removed), U = psi_y, V = -psi_x
    (the generator's convention)."""
    kx, ky = wave(h, w)
    k2 = kx[None, :] ** 2 + ky[:, None] ** 2
    k2[0, 0] = 1.0
    psi = uh / k2
    psi[..., 0, 0] = 0.0
    U = np.fft.irfft2(psi * (1j * ky)[:, None], s=(h, w))
    V = np.fft.irfft2(-psi * (1j * kx)[None, :], s=(h, w))
    return U, V


def library(u: np.ndarray, family: str, kmax: int | None = None, lib: str = "pf5") -> np.ndarray:
    """(frames, H, W) -> rows x terms design matrix, rows = frames * H * W. For the REV-PDEFIND library the columns are the
    first 18 pf5 scalar columns (identical values: reb.pdefind.library computes the same products)."""
    terms = terms_for(family, lib)
    d, uh = derivatives(u, kmax)
    base = d["u0"]
    h, w = u.shape[-2:]
    cols = []
    U = V = None
    F = forcing_fields(h, w) if (family == "navier_stokes" and lib == "pf5") else {}
    for name, kind, p, dn in terms:
        if kind == "poly":
            f = np.ones_like(base) if not dn else d[dn]
            if p:
                f = f * base ** p
        elif kind == "advect":
            if U is None:
                U, V = biot_savart(uh, h, w)
            f = (U if p == "U" else V) * d[dn]
        else:
            f = np.broadcast_to(F[dn], base.shape)
        cols.append(np.ascontiguousarray(f).ravel())
    return np.stack(cols, axis=1)


def true_terms(family: str, meta: dict) -> dict:
    """Generator equation of a record (reporting and the separately labelled privileged diagnostics only)."""
    regime = str(meta["regime"])
    if family == "heat":
        from ...pdes.heat import DIFFUSIVITY_BY_REGIME as M
        k = float(M[regime])
        return {"u_xx": k, "u_yy": k}
    if family == "burgers":
        from ...pdes.burgers import VISCOSITY_BY_REGIME as M
        k = float(M[regime])
        return {"u_xx": k, "u_yy": k, "u*u_x": -1.0, "u*u_y": -1.0}
    if family == "reaction_diffusion":
        from ...pdes.reaction_diffusion import DEFAULT_DIFFUSIVITY as D, REACTION_RATE_BY_REGIME as M
        r = float(M[regime])
        return {"u_xx": float(D), "u_yy": float(D), "u": r, "uuu": -r}
    if family == "navier_stokes":
        from ...pdes.navier_stokes import VISCOSITY_BY_REGIME as M
        nu = float(M[regime])
        return {"u_xx": nu, "u_yy": nu, "Ux*u_x": -1.0, "Uy*u_y": -1.0, "F:s(x+y)": 0.1, "F:c(x+y)": 0.1}
    raise ValueError(family)


class Solver:
    """pf5 integrating-factor RK4 on the unit periodic square for u_t = sum_j c_j term_j(u). Terms without a state factor
    beyond D u (p = 0, D != 1) and the linear reaction (p = 1, D = 1) form the linear operator, exact in the integrating
    factor; everything else is explicit, pseudospectral, 2/3 dealiased. The constant term forces the mean; forcing fields
    are added in Fourier space. Differentiable (torch)."""

    def __init__(self, h: int, w: int, family: str, device: str = "cpu"):
        import torch
        self.torch, self.device, self.family = torch, device, family
        self.h, self.w = h, w
        self.terms = terms_for(family)
        self.names = [t[0] for t in self.terms]
        kx, ky = wave(h, w)
        self.kx = torch.tensor(kx, device=device, dtype=torch.float64)[None, None, :]
        self.ky = torch.tensor(ky, device=device, dtype=torch.float64)[None, :, None]
        k2 = self.kx ** 2 + self.ky ** 2
        self.inv_k2 = torch.where(k2 > 0, 1.0 / torch.where(k2 > 0, k2, torch.ones_like(k2)), torch.zeros_like(k2))
        lim_x, lim_y = (2.0 / 3.0) * np.pi * w, (2.0 / 3.0) * np.pi * h
        self.alias = ((torch.abs(self.kx) <= lim_x) & (torch.abs(self.ky) <= lim_y)).to(torch.float64)
        self.kmax = float(max(lim_x, lim_y))
        F = forcing_fields(h, w) if family == "navier_stokes" else {}
        self.force_hat = {n: torch.fft.rfft2(torch.as_tensor(v, device=device, dtype=torch.float64))[None] for n, v in F.items()}

    def symbol(self, name: str):
        px, py = DERIVS[name]
        s = self.torch.ones(1, self.h, self.w // 2 + 1, device=self.device, dtype=self.torch.complex128)
        for _ in range(px):
            s = s * (1j * self.kx)
        for _ in range(py):
            s = s * (1j * self.ky)
        return s

    def split(self, support: list, coef):
        torch = self.torch
        L = torch.zeros((coef.shape[0], self.h, self.w // 2 + 1), device=self.device, dtype=torch.complex128)
        nonlinear, forcing, fields = [], torch.zeros(coef.shape[0], device=self.device, dtype=torch.float64), []
        for j, name in enumerate(support):
            t = self.terms[self.names.index(name)]
            if t[1] == "poly" and t[2] == 0 and t[3]:
                L = L + coef[:, j, None, None] * self.symbol(t[3])
            elif t[1] == "poly" and t[2] == 1 and not t[3]:
                L = L + coef[:, j, None, None]
            elif t[1] == "poly" and t[2] == 0 and not t[3]:
                forcing = forcing + coef[:, j]
            elif t[1] == "force":
                fields.append((j, t[3]))
            else:
                nonlinear.append((j, t))
        return L, nonlinear, forcing, fields

    def rhs_factory(self, coef, nonlinear, forcing, fields):
        torch = self.torch
        h, w = self.h, self.w
        any_force = bool(fields) or bool(float(forcing.abs().max()) > 0)
        needs_vel = any(t[1] == "advect" for _, t in nonlinear)

        def N(uh):
            rh = torch.zeros_like(uh)
            if nonlinear:
                u = torch.fft.irfft2(uh, s=(h, w))
                if needs_vel:
                    psi = uh * self.inv_k2
                    U = torch.fft.irfft2(psi * (1j * self.ky), s=(h, w))
                    V = torch.fft.irfft2(-psi * (1j * self.kx), s=(h, w))
                r = 0.0
                for j, t in nonlinear:
                    if t[1] == "advect":
                        f = torch.fft.irfft2(uh * self.symbol(t[3]), s=(h, w))
                        r = r + coef[:, j, None, None] * (U if t[2] == "U" else V) * f
                    else:
                        f = torch.fft.irfft2(uh * self.symbol(t[3]), s=(h, w)) if t[3] else torch.ones_like(u)
                        r = r + coef[:, j, None, None] * (u ** t[2]) * f
                rh = torch.fft.rfft2(r) * self.alias
            if any_force:
                rh = rh.clone()
                if float(forcing.abs().max()) > 0:
                    rh[:, 0, 0] = rh[:, 0, 0] + forcing * h * w
                for j, name in fields:
                    rh = rh + coef[:, j, None, None] * self.force_hat[name]
            return rh
        return N, (bool(nonlinear) or any_force)

    def choose_substeps(self, u0, nonlinear, coef, dt_frame) -> int:
        torch = self.torch
        umax = float(u0.abs().max())
        speed = 0.0
        vmax = None
        for j, t in nonlinear:
            c = float(coef[:, j].abs().max())
            if t[1] == "advect":
                if vmax is None:
                    uh = torch.fft.rfft2(u0)
                    psi = uh * self.inv_k2
                    vmax = float(torch.fft.irfft2(psi * (1j * self.ky), s=(self.h, self.w)).abs().max()) + float(torch.fft.irfft2(-psi * (1j * self.kx), s=(self.h, self.w)).abs().max())
                speed += c * max(vmax, 1e-6) * self.kmax
                continue
            px, py = DERIVS[t[3]]
            order = px + py
            a = c * max(umax, 1e-6) ** t[2]
            if order == 0:
                speed += c * max(umax, 1e-6) ** max(t[2] - 1, 0) * max(t[2], 1)
            elif order == 1:
                speed += a * self.kmax
            else:
                speed += a * self.kmax ** 2 / 4.0
        return min(MAX_SUBSTEPS, max(4, int(math.ceil(dt_frame * speed / 0.4))))

    def rollout(self, u0, support: list, coef, dt_frame: float, n_frames: int = 3, substeps: int | None = None):
        """u0 (B, H, W) float64 tensor, coef (B, S) or (S,); returns (B, n_frames, H, W)."""
        torch = self.torch
        coef = torch.as_tensor(coef, device=self.device, dtype=torch.float64)
        if coef.dim() == 1:
            coef = coef[None].expand(u0.shape[0], -1)
        L, nonlinear, forcing, fields = self.split(support, coef)
        N, has_n = self.rhs_factory(coef, nonlinear, forcing, fields)
        uh = torch.fft.rfft2(u0)
        out = []
        if not has_n:
            Ef = torch.exp(L * dt_frame)
            for _ in range(n_frames):
                uh = uh * Ef
                out.append(torch.fft.irfft2(uh, s=(self.h, self.w)))
            return torch.stack(out, 1)
        if substeps is None:
            substeps = self.choose_substeps(u0, nonlinear, coef, dt_frame)
        dt = dt_frame / substeps
        E = torch.exp(L * dt)
        E2 = torch.exp(L * dt / 2.0)
        for _ in range(n_frames):
            for _ in range(substeps):
                k1 = N(uh)
                k2 = N(E2 * (uh + dt / 2 * k1))
                k3 = N(E2 * uh + dt / 2 * k2)
                k4 = N(E * uh + dt * E2 * k3)
                uh = E * uh + dt / 6 * (E * k1 + 2 * E2 * (k2 + k3) + k4)
            out.append(torch.fft.irfft2(uh, s=(self.h, self.w)))
        return torch.stack(out, 1)


def rollout_np(solver: Solver, u0: np.ndarray, support, coef, dt_frame: float, batch: int = 32, n_frames: int = 3) -> np.ndarray:
    torch = solver.torch
    coef = np.asarray(coef, dtype=np.float64)
    out = []
    with torch.no_grad():
        for s in range(0, len(u0), batch):
            c = coef if coef.ndim == 1 else coef[s:s + batch]
            out.append(solver.rollout(torch.as_tensor(u0[s:s + batch], device=solver.device, dtype=torch.float64), support, c, dt_frame, n_frames).cpu().numpy())
    return np.concatenate(out)


# ------------------------------------------------------------------------------------------------- REV-PDEFIND solver
REV_TERMS = [(t[0], t[2], t[3]) for t in terms_for("heat", "rev_pdefind_v1")]   # (name, power, derivative): reb.pdefind.TERMS
REV_TERM_NAMES = [t[0] for t in REV_TERMS]


class SolverRev:
    """reb.pdefind.Solver (reb/pdefind.py:254-351): integrating-factor RK4 for u_t = sum_j c_j poly_j(u) D_j u on the unit
    periodic square with the 18-term REV-PDEFIND library; terms without a polynomial factor are the linear operator (exact
    in the integrating factor); the rest pseudospectral with 2/3 dealiasing; the constant term forces the mean. Its CFL
    estimate and its bound (64 substeps) differ from :class:`Solver`."""

    def __init__(self, h: int, w: int, device: str = "cpu"):
        import torch
        self.torch = torch
        self.device = device
        self.h, self.w = h, w
        kx, ky = wave(h, w)
        self.kx = torch.tensor(kx, device=device, dtype=torch.float64)[None, None, :]
        self.ky = torch.tensor(ky, device=device, dtype=torch.float64)[None, :, None]
        lim_x, lim_y = (2.0 / 3.0) * np.pi * w, (2.0 / 3.0) * np.pi * h
        self.alias = ((torch.abs(self.kx) <= lim_x) & (torch.abs(self.ky) <= lim_y)).to(torch.float64)

    def symbol(self, name: str):
        """Explicit products: a complex power at wave number zero is not safe in every torch build."""
        px, py = DERIVS[name]
        s = self.torch.ones(1, self.h, self.w // 2 + 1, device=self.device, dtype=self.torch.complex128)
        for _ in range(px):
            s = s * (1j * self.kx)
        for _ in range(py):
            s = s * (1j * self.ky)
        return s

    def rollout(self, u0, support: list, coef, dt_frame: float, n_frames: int = 3, substeps: int | None = None):
        """u0 (B, H, W), coef (B, len(support)) or (len(support),), returns (B, n_frames, H, W). Differentiable."""
        torch = self.torch
        coef = torch.as_tensor(coef, device=self.device, dtype=torch.float64)
        if coef.dim() == 1:
            coef = coef[None].expand(u0.shape[0], -1)
        L = torch.zeros((u0.shape[0], self.h, self.w // 2 + 1), device=self.device, dtype=torch.complex128)
        nonlinear = []
        forcing = torch.zeros(u0.shape[0], device=self.device, dtype=torch.float64)
        for j, name in enumerate(support):
            term = REV_TERMS[REV_TERM_NAMES.index(name)]
            if term[1] == 0 and term[2]:
                L = L + coef[:, j, None, None] * self.symbol(term[2])
            elif term[1] == 1 and not term[2]:
                L = L + coef[:, j, None, None]
            elif term[1] == 0 and not term[2]:
                forcing = forcing + coef[:, j]
            else:
                nonlinear.append((j, term))
        if substeps is None:
            substeps = self.choose_substeps(u0, nonlinear, coef, dt_frame)
        dt = dt_frame / substeps
        E = torch.exp(L * dt)
        E2 = torch.exp(L * dt / 2.0)

        def N(uh):
            if not nonlinear and forcing.abs().max() == 0:
                return torch.zeros_like(uh)
            u = torch.fft.irfft2(uh, s=(self.h, self.w))
            r = 0.0
            for j, term in nonlinear:
                f = torch.fft.irfft2(uh * self.symbol(term[2]), s=(self.h, self.w)) if term[2] else torch.ones_like(u)
                r = r + coef[:, j, None, None] * (u ** term[1]) * f
            rh = torch.fft.rfft2(r) * self.alias if nonlinear else torch.zeros_like(uh)
            if forcing.abs().max() > 0:
                rh = rh.clone()
                rh[:, 0, 0] = rh[:, 0, 0] + forcing * self.h * self.w
            return rh

        uh = torch.fft.rfft2(u0)
        out = []
        if not nonlinear and forcing.abs().max() == 0:  # linear: exact in time
            Ef = torch.exp(L * dt_frame)
            for _ in range(n_frames):
                uh = uh * Ef
                out.append(torch.fft.irfft2(uh, s=(self.h, self.w)))
            return torch.stack(out, 1)
        for _ in range(n_frames):
            for _ in range(substeps):
                k1 = N(uh)
                k2 = N(E2 * (uh + dt / 2 * k1))
                k3 = N(E2 * uh + dt / 2 * k2)
                k4 = N(E * uh + dt * E2 * k3)
                uh = E * uh + dt / 6 * (E * k1 + 2 * E2 * (k2 + k3) + k4)
            out.append(torch.fft.irfft2(uh, s=(self.h, self.w)))
        return torch.stack(out, 1)

    def choose_substeps(self, u0, nonlinear, coef, dt_frame) -> int:
        """Advective CFL estimate of the nonlinear terms with a safety factor; at least 4 per frame (bound 64)."""
        umax = float(u0.abs().max())
        speed = 0.0
        for j, term in nonlinear:
            if term[2]:
                px, py = DERIVS[term[2]]
                order = px + py
                c = float(coef[:, j].abs().max())
                a = c * max(umax, 1e-6) ** term[1]
                if order == 1:
                    speed += a * max(self.w, self.h)
                elif order == 2:
                    speed += a * (np.pi * max(self.w, self.h)) ** 2 / 4.0
        return min(MAX_SUBSTEPS_REV, max(4, int(math.ceil(dt_frame * speed / 0.4))))


def rollout_np_rev(solver: SolverRev, u0: np.ndarray, support, coef, dt_frame: float, batch: int = 64) -> np.ndarray:
    """reb.pdefind.rollout_np (reb/pdefind.py:354-362): three frames, batches of 64 records in input order."""
    torch = solver.torch
    out = []
    coef = np.asarray(coef, dtype=np.float64)
    with torch.no_grad():
        for s in range(0, len(u0), batch):
            c = coef if coef.ndim == 1 else coef[s:s + batch]
            out.append(solver.rollout(torch.as_tensor(u0[s:s + batch], device=solver.device, dtype=torch.float64), support, c, dt_frame).cpu().numpy())
    return np.concatenate(out)


__all__ = ["ADVECT", "DERIVS", "FORCING", "LIBRARIES", "MAX_SUBSTEPS", "MAX_SUBSTEPS_REV", "POLY", "REV_TERMS", "REV_TERM_NAMES", "Solver",
           "SolverRev", "biot_savart", "derivatives", "forcing_fields", "grid_xy", "library", "rollout_np", "rollout_np_rev", "terms_for",
           "true_terms", "wave"]
