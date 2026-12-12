"""Shared Gaussian factors for the credit copulas."""

import numpy as np


def correlate_normals(corr_matrix, x):
    """Apply a correlation matrix to independent standard normal rows."""
    corr = np.asarray(corr_matrix)
    n = x.shape[0]
    if corr.shape != (n, n):
        raise ValueError("Expected a square correlation matrix matching the credits")
    if corr.dtype.kind not in "iuf" or not np.isfinite(corr).all():
        raise ValueError("Correlation matrix must contain finite real numbers")

    if (corr == 1.0).all():
        # Preserve the common factor and seeded paths for perfect correlation.
        return np.broadcast_to(x[:1], x.shape).copy()

    if corr.dtype != np.float32:
        corr = corr.astype(float, copy=False)
    eps = np.finfo(corr.dtype).eps
    if np.any(np.abs(corr.diagonal() - 1.0) > 8 * eps):
        raise ValueError("Correlation matrix must have a unit diagonal")
    if not np.array_equal(corr, corr.T) and not np.allclose(
        corr, corr.T, rtol=0.0, atol=8 * eps
    ):
        raise ValueError("Correlation matrix must be symmetric")

    # A rounded Cholesky pivot can be positive even for duplicate rows.
    # Exact positive or negative pairs necessarily imply singularity.
    if not np.any(np.abs(np.tril(corr, k=-1)) == 1.0):
        try:
            return np.linalg.cholesky(corr) @ x
        except np.linalg.LinAlgError:
            pass

    # Work in double precision. Bound input roundoff by the maximum
    # absolute row sum, and eigensolver roundoff by the spectral scale.
    corr = corr.astype(float, copy=False)
    values, vectors = np.linalg.eigh(corr)
    solver_tol = n * np.finfo(float).eps * values[-1]
    input_tol = eps * np.linalg.norm(corr, ord=np.inf)
    if values[0] < -max(input_tol, solver_tol):
        raise np.linalg.LinAlgError("Correlation matrix must be positive semidefinite")

    # A large unrelated block can inflate the global bound. Clipping negative
    # modes must also leave each individual variance unchanged to roundoff.
    negative = values < 0.0
    correction = (vectors[:, negative] ** 2) @ (-values[negative])
    if np.max(correction) > max(8 * eps, solver_tol):
        raise np.linalg.LinAlgError("Correlation matrix must be positive semidefinite")

    # Only discard positive modes at the double precision solver's noise floor.
    values[values <= solver_tol] = 0.0
    factor = vectors * np.sqrt(values)
    return factor @ x
