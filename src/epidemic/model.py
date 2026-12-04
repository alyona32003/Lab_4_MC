import numpy as np
from scipy.ndimage import convolve




def initialize_space(m, n, q, num_patients_zero, rng=None):
    grid = np.zeros((m, n), dtype=int)
    max_infected = q // 2
    total_cells = m * n
    num_patients_zero = min(num_patients_zero, total_cells)

    if rng is None:
        flat_indices = np.random.choice(total_cells, size=num_patients_zero,
                                        replace=False)
        stages = np.random.randint(1, max_infected + 1,
                                   size=num_patients_zero)
    else:
        flat_indices = rng.choice(total_cells, size=num_patients_zero,
                                  replace=False)
        stages = rng.integers(1, max_infected + 1,
                              size=num_patients_zero)

    grid.flat[flat_indices] = stages
    return grid







def infection_probability(num_infected_neighbors, k, s):





    
    if s <= 0:
        raise ValueError("s должно быть > 0; для детерминированного режима "
                         "передайте infection_s=None в update_grid")
    n = np.asarray(num_infected_neighbors, dtype=float)


    z = (n - k + 0.5) / s
    p = 0.5 * (1.0 + np.tanh(0.5 * z))



   
    p = np.where(n >= 1.0, p, 0.0)



    return p


def update_grid(grid, immunity_timer, q, k, immunity_duration,
                boundary="wrap", infection_s=None, rng=None):





    
    m, n = grid.shape
    max_infected = q // 2





    kernel = np.array([[1, 1, 1],
                       [1, 0, 1],
                       [1, 1, 1]])

    infected_mask = (grid >= 1) & (grid <= max_infected)
    infected_neighbors = convolve(infected_mask.astype(int), kernel,
                                  mode=boundary, cval=0)

    new_grid = grid.copy()
    new_timer = immunity_timer.copy()

    susceptible = (grid == 0)





    
    if infection_s is None:
        new_infections = susceptible & (infected_neighbors >= k)
    else:
        if infection_s <= 0:
            raise ValueError("infection_s должно быть > 0 "
                             "(или None для детерминированного режима)")
        if rng is None:
            rng = np.random.default_rng()
        p = infection_probability(infected_neighbors, k, infection_s)
        new_infections = susceptible & (rng.random(grid.shape) < p)

    new_grid[new_infections] = 1




    
    mildly_sick = (grid >= 1) & (grid < max_infected)
    new_grid[mildly_sick] = grid[mildly_sick] + 1

    becoming_recovered = (grid == max_infected)
    new_grid[becoming_recovered] = max_infected + 1





    
    if immunity_duration == 0:
        progressing_R = (grid > max_infected) & (grid < q - 1)
        new_grid[progressing_R] = grid[progressing_R] + 1
    else:
        new_timer[becoming_recovered] = immunity_duration

        already_R = (grid > max_infected)
        new_timer[already_R] = immunity_timer[already_R] - 1

        expiring = already_R & (immunity_timer == 1)
        new_grid[expiring] = 0
        new_timer[expiring] = 0

        still_immune = already_R & (immunity_timer > 1)
        new_grid[still_immune] = max_infected + 1

    return new_grid, new_timer