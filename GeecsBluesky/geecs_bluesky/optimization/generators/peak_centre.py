"""``peak_centre``: a peak's centre to a target standard error, in as few steps as that takes.

Sequential optimal experimental design over one variable. The objective
is modelled as a known shape (GEECS-Analysis' ``fit_curve``: a
``supergaussian``, every parameter free, or a ``gaussian``), weighted by
each step's own standard error (the ``noise`` observable, a ``sem``
measurement of the same signal). The quantity sought is the fitted
centre; the run ends as soon as its standard error is at most
``target_stderr``, and the recommendation — what ``on_finish: best``
moves to — is that fitted centre, never the best observed step.

The rules:

- **Openers.** One step per model parameter, evenly spaced across the
  variable's domain less ``margin`` at each end, in ascending order. They
  must bracket the peak (below).
- **Each later step** goes where it shrinks the centre's predicted
  variance most: for a candidate ``x`` with parameter gradient ``g`` and
  the fit's covariance ``C``, the variance after one more step of error
  ``s`` is ``C_cc − (C g)_c² / (s² + gᵀ C g)`` (one rank-one update), with
  ``s`` the pooled step error so far. On a flat-topped peak that is on
  the slopes, not the top. Without a usable fit — none made, an
  undefined centre error, or a fit that is noise (no significant peak,
  or one the wrong way) — the step fills the widest gap in the measured
  positions instead, so a peak narrower than the openers' spacing is
  still searched for.
- **A step's error** is its ``noise`` value, floored at the pooled
  error (the root mean square over the steps, whose square is unbiased),
  so a step whose few shots happened to agree is not trusted above the
  rest. A median floor reads low — five shots' standard error scatters by
  about a third — and inflates χ² into false rejections.
- **Accepted fit**: it converged, the centre's error is finite, the
  amplitude has the objective's sign (a peak for ``MAXIMIZE``, a dip for
  ``MINIMIZE``), the peak is significant (the χ² gained over a flat line,
  on ``parameters − 1`` degrees of freedom, has probability below
  ``min_fit_probability`` — never the amplitude's own error, which the
  offset shares when the scan barely reaches the baseline), the power is
  off its bound, and the peak is **bracketed**: on each side of the
  centre a measured step clearly below the fitted peak (by three of its
  errors and a quarter of the measured contrast). A peak beyond the range
  fits a fake centre at its edge; this refuses it.
- **Done** when the fit is accepted, at least ``min_points`` steps are in
  (default: one more than the parameters, so the χ² test has a degree
  of freedom) and the centre's error is at most ``target_stderr``.
  **Also done, with no recommendation**, when the model is rejected —
  χ² of the weighted residuals has probability below
  ``min_fit_probability`` — since more steps cannot fix a wrong shape.
  The plan's ``max_iterations`` stays the budget: a run that reaches it
  first ends with no recommendation, so ``on_finish: best`` restores the
  starting position.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
from gest_api.vocs import MaximizeObjective, MinimizeObjective
from pydantic import Field, PrivateAttr, model_validator
from xopt.generator import Generator

#: The models and their parameter count; the centre is parameter 1 of both.
_PARAMETERS = {"gaussian": 4, "supergaussian": 5}
_CENTRE, _AMPLITUDE = 1, 0


@dataclass(frozen=True)
class _Assessment:
    """What the steps so far say: the fit, whether to stop, and what to recommend."""

    status: str
    fit: Any = None  # geecs_analysis CurveFit, when one was made
    usable: bool = False  # covariance fit to steer the next step
    done: bool = False
    centre: float | None = None  # the recommendation, when there is one


class PeakCentreGenerator(Generator):
    """Find the centre of a peak (or dip) in one variable to a target standard error."""

    name: ClassVar[str] = "peak_centre"
    #: The driver's random cold start is skipped: the openers are this generator's.
    owns_cold_start: ClassVar[bool] = True
    supports_single_objective: bool = True

    model: Literal["gaussian", "supergaussian"] = Field(
        "supergaussian", description="The peak's shape, every parameter fitted."
    )
    target_stderr: float = Field(
        gt=0,
        description="Stop once the fitted centre's standard error is this or less.",
    )
    noise: str = Field(
        description="Observable holding each step's standard error of the objective."
    )
    min_points: int | None = Field(
        None, ge=2, description="Fewest steps before stopping; default parameters + 1."
    )
    margin: float = Field(
        0.05, ge=0, lt=0.5, description="Openers start this fraction inside each bound."
    )
    min_fit_probability: float = Field(
        1e-4, gt=0, lt=1, description="Below this χ² probability the model is rejected."
    )
    grid_points: int = Field(
        201, ge=11, description="Candidate positions searched for each later step."
    )

    _cache: tuple[int, _Assessment] | None = PrivateAttr(None)

    @model_validator(mode="after")
    def _one_variable_one_objective(self) -> PeakCentreGenerator:
        if len(self.vocs.variables) != 1 or len(self.vocs.objectives) != 1:
            raise ValueError("peak_centre needs exactly one variable and one objective")
        objective = next(iter(self.vocs.objectives.values()))
        if not isinstance(objective, (MaximizeObjective, MinimizeObjective)):
            raise ValueError("peak_centre's objective must be MAXIMIZE or MINIMIZE")
        if self.noise not in self.vocs.observables:
            raise ValueError(
                f"peak_centre: noise {self.noise!r} must be one of the vocs observables"
            )
        if self.min_points is not None and self.min_points < self.parameters:
            raise ValueError(
                f"min_points must be at least the {self.parameters} model parameters"
            )
        return self

    # -- the problem ---------------------------------------------------------

    @property
    def parameters(self) -> int:
        """The model's parameter count (also the number of openers)."""
        return _PARAMETERS[self.model]

    @property
    def _variable(self) -> str:
        return next(iter(self.vocs.variables))

    @property
    def _objective(self) -> str:
        return next(iter(self.vocs.objectives))

    @property
    def _maximize(self) -> bool:
        return isinstance(self.vocs.objectives[self._objective], MaximizeObjective)

    @property
    def _domain(self) -> tuple[float, float]:
        lo, hi = self.vocs.variables[self._variable].domain
        return float(lo), float(hi)

    def openers(self) -> np.ndarray:
        """The opening positions, ascending."""
        lo, hi = self._domain
        inset = self.margin * (hi - lo)
        return np.linspace(lo + inset, hi - inset, self.parameters)

    def _steps(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The valid steps' positions, objective values and floored errors."""
        names = [self._variable, self._objective, self.noise]
        if self.data is None or self.data.empty:
            return np.empty(0), np.empty(0), np.empty(0)
        frame = self.data[names].astype(float)
        frame = frame[np.isfinite(frame).all(axis=1) & (frame[self.noise] > 0)]
        x, y, s = (frame[n].to_numpy() for n in names)
        if s.size:
            s = np.maximum(s, np.sqrt(np.mean(s**2)))
        return x, y, s

    # -- the assessment ------------------------------------------------------

    def assess(self) -> _Assessment:
        """Fit the steps so far and decide (cached until a step is added)."""
        count = 0 if self.data is None else len(self.data)
        if self._cache is None or self._cache[0] != count:
            self._cache = (count, self._assess())
        return self._cache[1]

    def _assess(self) -> _Assessment:
        from scipy.stats import chi2

        x, y, s = self._steps()
        if x.size < self.parameters:
            return _Assessment(f"opening: {x.size} of {self.parameters} steps")
        fit = self._best_fit(x, y, s)
        if not fit.ok:
            return _Assessment(f"no fit: {fit.error}")
        centre = fit.parameters[_CENTRE]
        usable = all(math.isfinite(v) for row in fit.covariance for v in row)
        dof = x.size - self.parameters
        probability = float(chi2.sf(fit.chi2, dof)) if dof >= 1 else 1.0
        if probability < self.min_fit_probability:
            return _Assessment(
                f"model rejected: chi2 {fit.chi2:.1f} on {dof} dof"
                f" (probability {probability:.1e})",
                fit,
                done=True,
            )
        if not math.isfinite(centre.stderr):
            return _Assessment("the centre's error is undefined", fit)
        status = f"centre {centre.value:.4g} ± {centre.stderr:.2g}"
        problem, steers = self._problem(x, y, s, fit)
        if problem:
            return _Assessment(f"{status}: {problem}", fit, usable and steers)
        enough = x.size >= (self.min_points or self.parameters + 1)
        if centre.stderr <= self.target_stderr and enough:
            return _Assessment(
                f"{status} (target {self.target_stderr:g}) after {x.size} steps",
                fit,
                usable,
                done=True,
                centre=centre.value,
            )
        return _Assessment(status, fit, usable)

    def _problem(
        self, x: np.ndarray, y: np.ndarray, s: np.ndarray, fit: Any
    ) -> tuple[str | None, bool]:
        """Why an otherwise good fit is not accepted, and whether it may still steer.

        A fit with no peak, or one the wrong way, is noise: steering by it
        spends the budget around a spurious feature, so the next step
        fills a gap instead. One whose power is pinned, or whose peak is
        not yet bracketed, is a peak still being measured, and steers.
        """
        from geecs_analysis.algorithms.curve_fit import POWER_BOUNDS
        from scipy.stats import chi2

        flat = float((((y - np.average(y, weights=s**-2)) / s) ** 2).sum())
        if (fit.parameters[_AMPLITUDE].value > 0) != self._maximize:
            return "the fitted peak points the wrong way", False
        if chi2.sf(flat - fit.chi2, self.parameters - 1) >= self.min_fit_probability:
            return "no significant peak: a flat line fits as well", False
        if self.model == "supergaussian" and any(
            math.isclose(fit.parameters[3].value, b, rel_tol=1e-3) for b in POWER_BOUNDS
        ):
            return "the power sits on its bound", True
        if not self._bracketed(x, y, s, fit, fit.parameters[_CENTRE].value):
            return "the peak is not bracketed by the measured positions", True
        return None, True

    def _best_fit(self, x: np.ndarray, y: np.ndarray, s: np.ndarray) -> Any:
        """The lowest-χ² fit over several starts (a single start can land in a local minimum).

        The starts: the data's own guess, the previous step's fit, and a
        peak at the extreme step with the range's third as its width at
        several powers.
        """
        from geecs_analysis.algorithms.curve_fit import fit_curve

        sign = 1.0 if self._maximize else -1.0
        top = int(np.argmax(sign * y))
        base = float(y[np.argmin(sign * y)])
        width = float(np.ptp(x)) / 3 or 1.0
        shape = [width] if self.model == "gaussian" else [[width, p] for p in (2, 4, 8)]
        starts: list[list[float] | None] = [None]
        previous = self._cache[1].fit if self._cache else None
        if previous is not None and previous.ok:
            starts.append([q.value for q in previous.parameters])
        for extra in shape:
            extra = extra if isinstance(extra, list) else [extra]
            starts.append([float(y[top]) - base, float(x[top]), *extra, base])
        with np.errstate(over="ignore", invalid="ignore"):  # a wild start overflows
            fits = [
                fit_curve(x, y, self.model, sigma=s, initial=start) for start in starts
            ]
        made = [f for f in fits if f.ok and math.isfinite(f.chi2)]
        return min(made, key=lambda f: f.chi2) if made else fits[0]

    @staticmethod
    def _bracketed(
        x: np.ndarray, y: np.ndarray, s: np.ndarray, fit: Any, centre: float
    ) -> bool:
        """A step clearly below the fitted peak on each side of the centre.

        Clearly: by three of its errors and by a quarter of the measured
        contrast. Half height cannot be the test: when the scan barely
        reaches the baseline the fitted offset, and with it half height,
        is barely determined.
        """
        sign = 1.0 if fit.parameters[_AMPLITUDE].value > 0 else -1.0
        top = sign * float(fit.evaluate([centre])[0])
        drop = top - sign * y
        contrast = top - float((sign * y).min())
        clear = (drop >= 3 * s) & (drop >= 0.25 * contrast)
        return bool(np.any(clear & (x < centre)) and np.any(clear & (x > centre)))

    @property
    def is_done(self) -> bool:
        """Whether the run should stop: the target is met or the model rejected."""
        return self.assess().done

    @property
    def status(self) -> str:
        """One line on where the search stands, for the run's log."""
        return self.assess().status

    def recommended(self) -> dict[str, float] | None:
        """The fitted centre and the curve's value there, once the target is met."""
        verdict = self.assess()
        if verdict.centre is None:
            return None
        peak = float(verdict.fit.evaluate([verdict.centre])[0])
        return {self._variable: verdict.centre, self._objective: peak}

    # -- the next step -------------------------------------------------------

    def generate(self, n_candidates: int) -> list[dict[str, float]]:
        """The next ``n_candidates`` positions (one is the useful number)."""
        return [{self._variable: self._next()} for _ in range(n_candidates or 1)]

    def _next(self) -> float:
        x, _, s = self._steps()
        openers = self.openers()
        if x.size < openers.size:
            return float(openers[x.size])
        verdict = self.assess()
        if verdict.usable:
            return self._most_informative(verdict.fit, float(np.mean(s**2)))
        return self._widest_gap(x)

    def _most_informative(self, fit: Any, noise2: float) -> float:
        lo, hi = self._domain
        grid = np.linspace(lo, hi, self.grid_points)
        cov = np.asarray(fit.covariance, dtype=float)
        g = fit.gradient(grid)  # (grid, parameters)
        cg = g @ cov  # row k: (C g_k)ᵀ, C symmetric
        gain = cg[:, _CENTRE] ** 2 / (noise2 + np.einsum("kp,kp->k", cg, g))
        return float(grid[int(np.argmax(gain))])

    def _widest_gap(self, x: np.ndarray) -> float:
        lo, hi = self._domain
        edges = np.unique(np.concatenate([[lo, hi], np.clip(x, lo, hi)]))
        widest = int(np.argmax(np.diff(edges)))
        return float((edges[widest] + edges[widest + 1]) / 2)
