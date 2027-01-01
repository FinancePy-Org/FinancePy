"""
Created on Sun Sep 27 20:31:07 2026

@author: Dominic
"""

from dataclasses import dataclass
import math
import numpy as np

from .error import FinError
from .math import norminvcdf


@dataclass(frozen=True)
class MCResult:
    """Standardised result from a Monte Carlo valuation.

    Attributes
    ----------
    value : float
        Estimated present value (sample mean of discounted payoffs).
    std_err : float
        Non-negative Monte Carlo standard error of ``value``.
    """

    value: float
    std_err: float

    def __post_init__(self) -> None:
        val = float(self.value)
        err = float(self.std_err)
        if math.isnan(err) or err < 0.0:
            raise FinError("Monte Carlo standard error must be non-negative.")
        object.__setattr__(self, "value", val)
        object.__setattr__(self, "std_err", err)

    def confidence_interval(
        self, confidence: float = 0.95
    ) -> tuple[float, float]:
        """Return the symmetric normal confidence interval ``(lower, upper)``.

        Parameters
        ----------
        confidence : float, optional
            Two-sided confidence level strictly between 0 and 1 (default 0.95).
        """
        if not (0.0 < confidence < 1.0):
            raise FinError(
                "Confidence level must lie strictly between 0 and 1."
            )
        z = float(norminvcdf(0.5 * (1.0 + confidence)))
        half_width = z * self.std_err
        return (self.value - half_width, self.value + half_width)

    @classmethod
    def from_samples(cls, samples) -> "MCResult":
        """Build an ``MCResult`` from 1-D independent discounted payoff samples."""
        arr = np.asarray(samples, dtype=np.float64).ravel()
        n = arr.size
        if n == 0:
            raise FinError("Monte Carlo samples must be non-empty.")
        val = float(np.mean(arr))
        if n == 1:
            return cls(val, 0.0)
        err = float(np.std(arr, ddof=1) / math.sqrt(n))
        return cls(val, err)

    @classmethod
    def from_antithetic_samples(cls, payoffs_1, payoffs_2) -> "MCResult":
        """Build an ``MCResult`` from paired antithetic discounted payoffs."""
        a1 = np.asarray(payoffs_1, dtype=np.float64).ravel()
        a2 = np.asarray(payoffs_2, dtype=np.float64).ravel()
        if a1.size != a2.size:
            raise FinError("Antithetic payoff arrays must have equal length.")
        if a1.size == 0:
            raise FinError("Monte Carlo samples must be non-empty.")
        pair_means = 0.5 * (a1 + a2)
        return cls.from_samples(pair_means)

    def __str__(self) -> str:
        return f"{self.value:.6f} +/- {self.std_err:.6f}"
