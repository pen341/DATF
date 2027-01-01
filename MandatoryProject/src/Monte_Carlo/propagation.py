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
        ("uniform", low, high)
        ("empirical", values)

    func : Callable
        Function that takes the sampled input values and calculates the output.

    n_samples : int
        Number of random samples to generate.

    Returns:

    np.ndarray
        Array containing all propagated output samples.
    """

    # Check that the number of samples is positive
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")

    # Generate random samples for each input
    input_samples = []

    for specification in inputs:

        distribution = specification[0]

        if distribution == "constant":
            value = specification[1]
            samples = np.full(n_samples, value)

        elif distribution == "normal":
            mean = specification[1]
            std = specification[2]
            samples = rng.normal(mean, std, size=n_samples)

        elif distribution == "poisson":
            lam = specification[1]
            samples = rng.poisson(lam, size=n_samples)

        elif distribution == "empirical":
            values = specification[1]
            samples = rng.choice(values, size=n_samples)
        
        elif distribution == "uniform":
            low = specification[1]
            high = specification[2]
            samples = rng.uniform(low, high, size=n_samples)

        else:
            raise ValueError(
                f"Unknown input distribution: {distribution}"
            )

        input_samples.append(samples)

    # Propagate each sample through the given function
    output_samples = []

    for i in range(n_samples):

        # Collect the i-th sample from each input
        sample = [samples[i] for samples in input_samples]

        # Evaluate the function using the sampled inputs
        output = func(*sample)

        output_samples.append(output)

    # Return the complete output distribution
    return np.array(output_samples)
