import numpy as np

def create_gifts(rng):

    # Create 100 bad gifts initially, I will represent bad gifts with 0 and good gifts with 1
    gifts = np.zeros(100, dtype=int)

    # Randomly select 2 indices to be good gifts
    good_positions = rng.choice(100, size=2, replace=False)

    # Place the two good gifts
    gifts[good_positions] = 1

    return gifts