
import numpy as np
from collections.abc import Callable


def propagate(
    rng: np.random.Generator,
    inputs: list[tuple],
    func: Callable[..., float],
    n_samples: int
) -> np.ndarray:
 """
    Propagate uncertainties using Monte Carlo simulation.

    Parameters:
    
    rng : np.random.Generator
        Random number generator used for reproducibility.

    inputs : list of tuples
        Specifications of the uncertain inputs.
        Supported distributions:

        ("constant", value)
        ("normal", mean, std)
        ("poisson", lam)
        ("empirical", values)

    func : Callable
        Function that takes the sampled input values and calculates the output.

    n_samples : int
        Number of random samples to generate.

    Returns:

    np.ndarray
        Array containing all propagated output samples.
    """
