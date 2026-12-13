import numpy as np

def partitioned_inverse(M: np.ndarray, k: int) -> np.ndarray:
    """
    Compute the inverse of a square matrix M using block partitioning at index k,
    via the Schur complement M/E = H - G @ E^{-1} @ F.
    """
    M = np.asarray(M, dtype=float)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError("M must be a square 2D matrix.")
    n = M.shape[0]
    if not (0 < k < n):
        raise ValueError("Split index k must satisfy 0 < k < n.")

    E = M[:k, :k]
    F = M[:k, k:]
    G = M[k:, :k]
    H = M[k:, k:]

    try:
        E_inv = np.linalg.inv(E)
        E_inv_F = np.linalg.solve(E, F)
        G_E_inv = np.linalg.solve(E.T, G.T).T

        S = H - G @ E_inv_F
        S_inv = np.linalg.inv(S)
    except np.linalg.LinAlgError as err:
        raise ValueError("Matrix or Schur complement is singular.") from err

    top_left = E_inv + E_inv_F @ S_inv @ G_E_inv
    top_right = -E_inv_F @ S_inv
    bottom_left = -S_inv @ G_E_inv
    bottom_right = S_inv

    return np.block([
        [top_left, top_right],
        [bottom_left, bottom_right]
    ])


def block_slogdet(M: np.ndarray, k: int) -> tuple[float, float]:
    """
    Compute (sign, logabsdet) of M using |M| = |E| * |M/E|.
    """
    M = np.asarray(M, dtype=float)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError("M must be a square 2D matrix.")
    n = M.shape[0]
    if not (0 < k < n):
        raise ValueError("Split index k must satisfy 0 < k < n.")

    E = M[:k, :k]
    F = M[:k, k:]
    G = M[k:, :k]
    H = M[k:, k:]

    sign_E, logdet_E = np.linalg.slogdet(E)
    if sign_E == 0:
        raise ValueError("Leading block E is singular; cannot compute Schur complement.")

    S = H - G @ np.linalg.solve(E, F)
    sign_S, logdet_S = np.linalg.slogdet(S)

    if sign_S == 0:
        return 0.0, -np.inf

    return float(sign_E * sign_S), float(logdet_E + logdet_S)


def bordered_inverse(A_inv: np.ndarray, b: np.ndarray, c: float) -> np.ndarray:
    """
    Given A^{-1} (n x n), column vector b (n,), and scalar c, compute the inverse of:
        M = [[A,   b],
             [b.T, c]]
    in O(n^2) time without inverting M from scratch.
    """
    A_inv = np.asarray(A_inv, dtype=float)
    b = np.asarray(b, dtype=float).reshape(-1, 1)

    if A_inv.ndim != 2 or A_inv.shape[0] != A_inv.shape[1]:
        raise ValueError("A_inv must be a square 2D matrix.")
    if A_inv.shape[0] != b.shape[0]:
        raise ValueError("Dimension mismatch between A_inv and b.")

    u = A_inv @ b
    s = float(c - (b.T @ u).item())

    if np.isclose(s, 0.0, atol=1e-12):
        raise ValueError("Schur complement is zero; the bordered matrix is singular.")

    s_inv = 1.0 / s

    top_left = A_inv + s_inv * (u @ u.T)
    top_right = -s_inv * u
    bottom_left = -s_inv * u.T
    bottom_right = np.array([[s_inv]])

    return np.block([
        [top_left, top_right],
        [bottom_left, bottom_right]
    ])
