import numpy as np


def woodbury_solve(sigma_diag: np.ndarray, X: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Solve (Sigma + X @ X.T) @ Y = B without forming any N x N matrix,
    using the Woodbury matrix identity:
        (Sigma + X @ X.T)^{-1} B = Sigma^{-1} B - Sigma^{-1} X (I + X.T Sigma^{-1} X)^{-1} X.T Sigma^{-1} B

    Parameters
    ----------
    sigma_diag : array_like, shape (N,)
        Diagonal entries of the N x N diagonal matrix Sigma.
    X : array_like, shape (N, D)
        Low-rank factor matrix.
    B : array_like, shape (N,) or (N, K)
        Right-hand side vector or block of vectors.

    Returns
    -------
    np.ndarray
        Solution Y with the same shape as B.
    """
    sigma_diag = np.asarray(sigma_diag, dtype=float)
    X = np.asarray(X, dtype=float)
    B = np.asarray(B, dtype=float)

    if sigma_diag.ndim != 1:
        raise ValueError("sigma_diag must be a 1D array of length N.")
    if np.any(np.isclose(sigma_diag, 0.0, atol=1e-12)):
        raise ValueError("sigma_diag contains zero entries; Sigma is singular.")

    N = sigma_diag.shape[0]
    if X.ndim != 2 or X.shape[0] != N:
        raise ValueError("X must have shape (N, D) matching sigma_diag.")

    is_1d = B.ndim == 1
    B_mat = B[:, None] if is_1d else B
    if B_mat.shape[0] != N:
        raise ValueError("B must have first dimension N matching sigma_diag.")

    D = X.shape[1]
    inv_sigma = 1.0 / sigma_diag

    # Sigma^{-1} X (N x D) and Sigma^{-1} B (N x K)
    Sigma_inv_X = inv_sigma[:, None] * X
    Sigma_inv_B = inv_sigma[:, None] * B_mat

    # Form the small D x D capacitance matrix: C = I_D + X.T Sigma^{-1} X
    C = np.eye(D) + X.T @ Sigma_inv_X

    # Solve C @ Z = X.T @ Sigma^{-1} B
    try:
        Z = np.linalg.solve(C, X.T @ Sigma_inv_B)
    except np.linalg.LinAlgError as err:
        raise ValueError("Capacitance matrix (I + X.T Sigma^{-1} X) is singular.") from err

    Y = Sigma_inv_B - Sigma_inv_X @ Z
    return Y.ravel() if is_1d else Y


def sherman_morrison(A_inv: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Compute (A + u @ v.T)^{-1} in O(n^2) time given A^{-1} and vectors u, v:
        (A + u v^T)^{-1} = A^{-1} - (A^{-1} u v^T A^{-1}) / (1 + v^T A^{-1} u)
    """
    A_inv = np.asarray(A_inv, dtype=float)
    u = np.asarray(u, dtype=float).reshape(-1, 1)
    v = np.asarray(v, dtype=float).reshape(-1, 1)

    if A_inv.ndim != 2 or A_inv.shape[0] != A_inv.shape[1]:
        raise ValueError("A_inv must be a square 2D matrix.")
    n = A_inv.shape[0]
    if u.shape[0] != n or v.shape[0] != n:
        raise ValueError("Vectors u and v must have length matching A_inv.")

    A_inv_u = A_inv @ u          # (n, 1)
    v_T_A_inv = v.T @ A_inv      # (1, n)
    denom = float(1.0 + (v.T @ A_inv_u).item())

    if np.isclose(denom, 0.0, atol=1e-12):
        raise ValueError("1 + v^T A^{-1} u is zero; the updated matrix is singular.")

    return A_inv - (A_inv_u @ v_T_A_inv) / denom


def logdet_rank_one_update(
    logdet_A: float, A_inv: np.ndarray, u: np.ndarray, v: np.ndarray
) -> float:
    """
    Compute log|A + u @ v.T| using the matrix determinant lemma:
        log|A + u v^T| = log|A| + log(1 + v^T A^{-1} u)
    """
    A_inv = np.asarray(A_inv, dtype=float)
    u = np.asarray(u, dtype=float).reshape(-1, 1)
    v = np.asarray(v, dtype=float).reshape(-1, 1)

    if A_inv.ndim != 2 or A_inv.shape[0] != A_inv.shape[1]:
        raise ValueError("A_inv must be a square 2D matrix.")
    n = A_inv.shape[0]
    if u.shape[0] != n or v.shape[0] != n:
        raise ValueError("Vectors u and v must have length matching A_inv.")

    factor = float(1.0 + (v.T @ (A_inv @ u)).item())
    if factor <= 0.0 or np.isclose(factor, 0.0, atol=1e-12):
        raise ValueError("1 + v^T A^{-1} u must be strictly positive for real log-determinant.")

    return float(logdet_A + np.log(factor))
