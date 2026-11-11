"""Tests for the certified reduced basis (``ecoqs.reduced``)."""

import numpy as np

from ecoqs.network import solve_exact
from ecoqs.reduced import (build_affine, class_mu, greedy, min_theta, theta_terms,
                           truth_solve)


def _landscape(seed: int = 0, n: int = 24):
    rng = np.random.default_rng(seed)
    terrain = rng.integers(1, 6, size=(n, n))
    habitat = np.zeros((n, n))
    habitat[3:8, 3:9] = 1.0
    habitat[15:20, 12:18] = 1.0
    table = {1: 0.9, 2: 0.6, 3: 0.3, 4: 0.0, 5: 0.75}
    return terrain, habitat, table


def test_truth_matches_exact_visits():
    terrain, habitat, table = _landscape()
    net = build_affine(terrain, habitat, table)
    theta, q = 1.7, 0.02
    psi, _ = truth_solve(net, class_mu(net, table, theta), q)
    p = np.vectorize(lambda c: table[int(c)])(terrain) ** theta
    p[habitat > 0] = 1.0
    exact = solve_exact(p, q, habitat)
    assert np.allclose(net.to_map(psi), exact.visits, rtol=1e-7, atol=1e-10)


def test_positive_decomposition_and_min_theta():
    terrain, habitat, table = _landscape(3)
    net = build_affine(terrain, habitat, table)
    mu, q = class_mu(net, table, 2.2), 0.03
    mu_ref, q_ref = class_mu(net, table, 1.0), 0.01
    n = net.source.size
    lap = np.eye(n) - net.adjacency.toarray() / 8
    th = theta_terms(net, mu, q)
    rebuilt = sum(th[k] * np.diag((net.classes == k).astype(float))
                  for k in range(net.n_classes)) + th[-1] * lap
    m = net.matrix(mu, (1 - q) / 8).toarray()
    assert np.allclose(rebuilt, m)
    x = net.matrix(mu_ref, (1 - q_ref) / 8).toarray()
    alpha = min_theta(th, theta_terms(net, mu_ref, q_ref))
    assert np.linalg.eigvalsh(m - alpha * x).min() >= -1e-10


def test_bound_dominates_true_error_and_residual_dual_norm():
    terrain, habitat, table = _landscape(1)
    net = build_affine(terrain, habitat, table)
    rng = np.random.default_rng(2)
    train = [(class_mu(net, table, th), q) for th, q in
             zip(rng.uniform(0.5, 4.0, 40), rng.uniform(0.005, 0.1, 40))]
    mu_ref, q_ref = class_mu(net, table, 1.4), 0.02
    rb, _ = greedy(net, train, tol=1e-12, max_size=6, mu_ref=mu_ref, q_ref=q_ref,
                   log=lambda *_: None)
    x = rb.x.toarray()
    for th, q in [(0.8, 0.01), (2.5, 0.05), (3.9, 0.007)]:
        mu = class_mu(net, table, th)
        coef, bound, approx_norm = rb.solve(mu, q)
        approx = rb.expand(coef)
        truth, _ = truth_solve(net, mu, q)
        residual = net.source - net.matrix(mu, (1 - q) / 8) @ approx
        dual = np.sqrt(residual @ np.linalg.solve(x, residual))
        alpha = min_theta(theta_terms(net, mu, q), rb.theta_ref)
        assert np.isclose(dual / alpha, bound, rtol=1e-5, atol=1e-9)
        assert np.isclose(approx_norm, rb.x_norm(approx))
        assert rb.x_norm(truth - approx) <= bound * (1 + 1e-8) + 1e-12
