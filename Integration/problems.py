"""Integrands and reference values used by the integration studies."""

import numpy as np

SINC_INTEGRAL = 1.6054129768026948  # Si(2), over [0, 2]
SINGULAR_INTEGRAL = 2.0  # Over [0, 1]


def sinc(x):
    """Return sin(x)/x, including its continuous extension at zero."""
    x = np.asarray(x, dtype=float)
    return np.divide(np.sin(x), x, out=np.ones_like(x), where=x != 0)


def inverse_sqrt(x):
    """Integrable endpoint singularity on (0, 1]."""
    return 1.0 / np.sqrt(x)


def transformed_inverse_sqrt(t):
    """Integrand after x=t², extended continuously to t=0."""
    return np.full_like(t, 2.0, dtype=float)
