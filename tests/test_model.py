import numpy as np
import pytest

from epidemic.model import initialize_space, update_grid, infection_probability






def test_initialize_grid_shape_and_dtype():
    g = initialize_space(m=10, n=15, q=10, num_patients_zero=5)
    assert g.shape == (10, 15)
    assert g.dtype == int


def test_initialize_num_infected_matches_requested():
    g = initialize_space(m=20, n=20, q=10, num_patients_zero=50)
    assert int(np.sum(g > 0)) == 50


def test_initialize_caps_at_total_cells():
    g = initialize_space(m=5, n=5, q=10, num_patients_zero=1000)
    assert int(np.sum(g > 0)) == 25


def test_initialize_stages_within_range():
    q = 10
    max_inf = q // 2
    g = initialize_space(m=30, n=30, q=q, num_patients_zero=200)
    nonzero = g[g > 0]
    assert nonzero.min() >= 1
    assert nonzero.max() <= max_inf



def test_infection_threshold_k1_infects_neighbors():
    g = np.zeros((3, 3), dtype=int)
    g[1, 1] = 1
    t = np.zeros_like(g)
    g2, _ = update_grid(g, t, q=10, k=1, immunity_duration=0)
    assert int(np.sum(g2 >= 1)) == 9


def test_no_infection_when_below_threshold():
    g = np.zeros((5, 5), dtype=int)
    g[2, 2] = 1
    t = np.zeros_like(g)
    g2, _ = update_grid(g, t, q=10, k=5, immunity_duration=0)
    assert int(np.sum(g2 > 0)) == 1


def test_last_stage_becomes_recovered():
    q = 10
    max_inf = q // 2
    g = np.full((3, 3), max_inf, dtype=int)
    t = np.zeros_like(g)
    g2, _ = update_grid(g, t, q=q, k=1, immunity_duration=0)
    assert (g2 == max_inf + 1).all()


def test_temporary_immunity_expires_to_susceptible():
    q = 10
    max_inf = q // 2
    g = np.full((3, 3), max_inf, dtype=int)
    t = np.zeros_like(g)

    g1, t1 = update_grid(g, t, q=q, k=1, immunity_duration=1)
    assert (g1 == max_inf + 1).all()
    assert (t1 == 1).all()

    g2, t2 = update_grid(g1, t1, q=q, k=1, immunity_duration=1)
    assert (g2 == 0).all()
    assert (t2 == 0).all()


def test_permanent_immunity_stays_recovered():
    q = 10
    max_inf = q // 2
    g = np.full((3, 3), max_inf + 1, dtype=int)
    t = np.zeros_like(g)
    g2, _ = update_grid(g, t, q=q, k=1, immunity_duration=0)
    assert (g2 >= max_inf + 1).all()




def test_probability_zero_without_infected_neighbors():
    for s in (0.01, 0.5, 1.0, 5.0):
        p = infection_probability(np.arange(9), k=3, s=s)
        assert p[0] == 0.0


def test_probability_monotonic_in_n():
    n = np.arange(9)
    p = infection_probability(n, k=3, s=1.0)
    assert np.all(np.diff(p) >= 0)


def test_probability_limit_small_s_is_step_function():
    k = 3
    n = np.arange(9)
    p = infection_probability(n, k=k, s=0.01)
    expected = (n >= k).astype(float)
    assert np.allclose(p, expected, atol=1e-9)


def test_probability_at_threshold_is_half_when_s_large():
    p = infection_probability(np.arange(1, 9), k=3, s=1e6)
    assert np.allclose(p, 0.5, atol=1e-3)


def test_update_grid_stochastic_reproducible():
    def run(seed):
        rng = np.random.default_rng(seed)
        g = initialize_space(20, 20, q=10, num_patients_zero=20, rng=rng)
        t = np.zeros_like(g)
        for _ in range(10):
            g, t = update_grid(g, t, q=10, k=2, immunity_duration=0,
                               infection_s=0.5, rng=rng)
        return g
    assert np.array_equal(run(seed=123), run(seed=123))


def test_update_grid_stochastic_p_zero_never_infects():
    g = np.zeros((5, 5), dtype=int)
    g[2, 2] = 1
    t = np.zeros_like(g)
    rng = np.random.default_rng(0)
    g2, _ = update_grid(g, t, q=10, k=3, immunity_duration=0,
                        infection_s=0.001, rng=rng)
    assert int(np.sum(g2 > 0)) == 1