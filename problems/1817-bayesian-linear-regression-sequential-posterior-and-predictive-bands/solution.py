
import numpy as np


def posterior(X, y, m0, S0, sigma2):
    """
    Compute Bayesian linear regression posterior.

    Returns:
        mN: Posterior mean
        SN: Posterior covariance
    """
    S0_inv = np.linalg.inv(S0)

    SN = np.linalg.inv(
        S0_inv + X.T @ X / sigma2
    )

    mN = SN @ (
        S0_inv @ m0 + X.T @ y / sigma2
    )

    return mN, SN


def sequential_posterior(X, y, m0, S0, sigma2):
    """
    Update posterior one observation at a time.

    Returns:
        mN: Final posterior mean
        SN: Final posterior covariance
        means: Posterior means after each observation
    """
    mN = m0.copy()
    SN = S0.copy()

    means = []

    for i in range(len(y)):
        x = X[i]

        SN_inv = np.linalg.inv(SN)

        SN = np.linalg.inv(
            SN_inv + np.outer(x, x) / sigma2
        )

        mN = SN @ (
            SN_inv @ mN + x * y[i] / sigma2
        )

        means.append(mN.copy())

    return mN, SN, np.array(means)


def predictive(X_test, mN, SN, sigma2):
    """
    Compute posterior predictive distribution.

    Returns:
        mean: Predictive mean
        var: Predictive variance
    """
    mean = X_test @ mN

    var = sigma2 + np.sum(
        (X_test @ SN) * X_test,
        axis=1
    )

    return mean, var


# -------------------------------
# Test case
# -------------------------------

rng = np.random.default_rng(0)

x = rng.uniform(-1, 1, 20)
X = np.column_stack([np.ones(20), x])

y = -0.3 + 0.5 * x + rng.normal(0, 0.2, 20)

m, S = posterior(
    X, y,
    np.zeros(2),
    0.5 * np.eye(2),
    0.04
)

m2, S2, means = sequential_posterior(
    X, y,
    np.zeros(2),
    0.5 * np.eye(2),
    0.04
)

print(
    np.round(m, 5).tolist(),
    bool(np.allclose(m, m2)),
    bool(np.allclose(S, S2))
)

print(
    np.round(means[[0, 1, 4, 19]], 4).tolist()
)
