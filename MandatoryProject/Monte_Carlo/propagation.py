
import numpy as np
from collections.abc import Callable


def propagate(
    rng: np.random.Generator,
    inputs: list[tuple],
    func: Callable[..., float],
    n_samples: int
) -> np.ndarray:
