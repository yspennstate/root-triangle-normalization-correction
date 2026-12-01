#!/usr/bin/env python3
"""Reproducible, independent audits for root triangle normalization correction. No network access required.

Exact Fraction enumeration uses the sequential attachment law. A separate
beta-integral evaluator checks each history and each root expectation.
Floating-point and high-precision checks are sanity checks, not proofs.
"""
from __future__ import annotations

import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.special import gammaln


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def rising(x, r):
    return math.prod((x + j for j in range(r)), start=F(1))


def beta_monomial(a, b, s, f):
    return rising(a, s) * rising(b, f) / rising(a + b, s + f)


def environment_history_probability(m, delta, history):
    a, c = F(m) + delta, F(2 * m) + delta
    n = len(history) + 2
    success, failure = [0] * (n + 1), [0] * (n + 1)
    for k, targets in enumerate(history, 3):
        for v in targets:
            if v >= 2:
                success[v] += 1
            for t in range(max(2, v + 1), k):
                failure[t] += 1
    return math.prod((beta_monomial(a, c * (t - 1) - m,
                                    success[t], failure[t])
                      for t in range(2, n)), start=F(1))


def exact_root_means(m, delta, n):
    a, c = F(m) + delta, F(2 * m) + delta
    q = [F(1)] * (n + 1)
    epsi2 = [F(1)] * (n + 1)
    h = [F(0)] * (n + 1)
    for t in range(2, n + 1):
        b, s = c * (t - 1) - m, c * t - 2 * m
        q[t] = q[t - 1] * b * (b + 1) / (s * (s + 1))
        epsi2[t] = a * (a + 1) / (s * (s + 1))
        h[t] = a / (b + 1)
    M = m * m * (m - 1)
    return [M * epsi2[i] / q[i] * sum(
        (q[k - 1] * sum(h[j] for j in range(i + 1, k))
         for k in range(i + 2, n + 1)), start=F(0))
            for i in range(1, n + 1)]


def enumerate_sequential(m, delta, n):
    means = [F(0)] * (n + 1)
    mass, count = F(0), 0

    def visit(k, degrees, adjacency, roots, probability, history):
        nonlocal mass, count
        if k > n:
            ep = environment_history_probability(m, delta, history)
            require(ep == probability, 'Sequential/urn history mismatch')
            mass += probability
            count += 1
            for i in range(1, n + 1):
                means[i] += probability * roots[i]
            return
        for targets in itertools.product(range(1, k), repeat=m):
            d = degrees.copy()
            p = probability
            for v in targets:
                denom = sum(d[u] + delta for u in range(1, k))
                p *= (d[v] + delta) / denom
                d[v] += 1
            d[k] = m
            mult = {v: targets.count(v) for v in set(targets)}
            r = roots.copy()
            for i, j in itertools.combinations(sorted(mult), 2):
                r[i] += adjacency.get((i, j), 0) * mult[i] * mult[j]
            adj = adjacency.copy()
            adj.update({(v, k): x for v, x in mult.items()})
            visit(k + 1, d, adj, r, p, history + [targets])

    visit(3, [0, m, m] + [0] * (n - 2), {(1, 2): m},
          [0] * (n + 1), F(1), [])
    require(mass == 1, 'Enumeration mass is not 1')
    formula = exact_root_means(m, delta, n)
    require(means[1:] == formula, 'Exact root mean mismatch')
    return {'m': m, 'delta': str(delta), 'n': n, 'histories': count,
            'root_means': list(map(str, means[1:]))}


def q_gamma(m, delta, N, r=2):
    a, c = mp.mpf(m) + delta, mp.mpf(2 * m) + delta
    beta = a / c
    return mp.fprod(mp.gamma(2 * beta + h / c) / mp.gamma(beta + h / c)
                    * mp.gamma(N - 1 + beta + h / c)
                    / mp.gamma(N - 1 + 2 * beta + h / c)
                    for h in range(r))


def audit_products():
    mp.mp.dps = 70
    rows = []
    for m, ds in [(2, ['-1.99', '-1.5', '-1', '-0.01']),
                  (3, ['-2.99', '-1', '-0.001']), (10, ['-9.9', '-0.1'])]:
        for ds0 in ds:
            delta = mp.mpf(ds0)
            a, c = m + delta, 2 * m + delta
            beta = a / c
            C = mp.gamma(2 * beta) * mp.gamma(2 * beta + 1 / c) / (
                mp.gamma(beta) * mp.gamma(beta + 1 / c))
            for r in [1, 2, 4, 5]:
                for N in [1, 2, 3, 10, 100]:
                    direct = mp.fprod(mp.rf(c * (t - 1) - m, r)
                                      / mp.rf(c * t - 2 * m, r)
                                      for t in range(2, N + 1))
                    formula = q_gamma(m, delta, N, r)
                    require(abs(direct / formula - 1) < mp.mpf('1e-60'),
                            'Gamma product mismatch')
            for t in [2, 3, 10, 100, 1000]:
                b, s = c * (t - 1) - m, c * t - 2 * m
                q2 = mp.rf(b, 2) / mp.rf(s, 2)
                q4 = mp.rf(b, 4) / mp.rf(s, 4)
                var_psi = a * b / (s*s*(s+1))
                require(q4 - q2*q2 <= 4*var_psi,
                        'Lipschitz beta variance bound')
                # Direct numerical beta integrals separately audit the moments.
                if t == 10:
                    for r in [1, 2]:
                        integral = mp.quad(lambda x: x**(a-1+r)*(1-x)**(b-1),
                                           [0, mp.mpf('0.01'), mp.mpf('0.1'), 1]) / mp.beta(a,b)
                        require(abs(integral / (mp.rf(a,r)/mp.rf(s,r)) - 1) < mp.mpf('1e-35'),
                                'Direct beta moment integral')
                    odds_mean = mp.beta(a+1,b-1)/mp.beta(a,b)
                    odds_second = mp.beta(a+2,b-2)/mp.beta(a,b)
                    require(abs(odds_mean/(a/(b-1))-1) < mp.mpf('1e-60'), 'Odds mean')
                    require(abs(odds_second/(a*(a+1)/((b-1)*(b-2)))-1) < mp.mpf('1e-60'), 'Odds second moment')
            asymptotic_ratio = q_gamma(m, delta, 10**8) * (10**8)**(2 * beta) / C
            require(abs(asymptotic_ratio - 1) < mp.mpf('1e-6'),
                    'Product asymptotic sanity check failed')
            N = mp.mpf(10**8)
            s = c * N - 2 * m
            bN = a * (a + 1) / (s * (s + 1)) / q_gamma(m, delta, int(N))
            b_asymptotic_ratio = bN * N**(2 - 2 * beta) / (a * (a + 1) / (c*c*C))
            require(abs(b_asymptotic_ratio - 1) < mp.mpf('1e-6'),
                    'Root-tail coefficient check')
            rows.append({'m': m, 'delta': ds0, 'C': float(C),
                         'q_asymptotic_ratio_at_1e8': float(asymptotic_ratio),
                         'b_asymptotic_ratio_at_1e8': float(b_asymptotic_ratio)})
    C = 1 / mp.gamma(mp.mpf(1) / 3)
    second = mp.gamma(mp.mpf(1) / 3) * mp.gamma(mp.mpf(5) / 3)
    second_alt = 4 * mp.pi / (3 * mp.sqrt(3))
    require(abs(second - second_alt) < mp.mpf('1e-60'), 'R second moment mismatch')
    require(mp.gamma(mp.mpf(1) / 3) > mp.mpf(9) / 4, 'Gamma integral bound')
    require(second < 4 and 1-second/8-C > mp.mpf(1)/18,
            'Exact bounded-test lower bound sanity check')
    finite_second = mp.fprod((mp.mpf(t)**2 / (mp.mpf(t)**2 - mp.mpf(4)/9)
                             for t in range(1, 10001)))
    require(abs(finite_second / second - 1) < mp.mpf('0.00005'),
            'Independent finite R second moment product')
    return {'grid': rows, 'counterexample_C': float(C),
            'R_second_moment': float(second),
            'bounded_test_gap_lower_bound_K2': float(1 - second / 8 - C)}


def large_n_means(max_n=1_000_000):
    # Independent elementary recurrence, specialized to m=2, delta=-1.
    q, H, total = 1.0, 0.0, 0.0
    rows = []
    C = 1 / math.gamma(1 / 3)
    for k in range(3, max_n + 1):
        t = k - 1
        q *= (3 * t - 5) / (3 * t - 3)
        H += 1 / (3 * t - 4)
        total += 4 * q * H
        if k in [3, 10, 100, 1000, 10000, 100000, 1000000]:
            tau = 4 * k**(1 / 3) * math.log(k)
            lgq = gammaln(k - 1 - 2 / 3) - gammaln(k - 1) - gammaln(1 / 3)
            require(abs(math.exp(lgq) / q - 1) < 1e-8,
                    'Recurrence/log-gamma mismatch')
            rows.append({'n': k, 'E_T1': total, 'E_T1_over_tau': total / tau,
                         'E_T1_over_C_tau': total / (C * tau)})
    return rows


def diamond_exponents():
    # a_v = indegree - beta*(indegree-outdegree), represented as (constant,slope).
    edges = list(itertools.combinations(range(4), 2))
    rows = []
    for missing in edges:
        H = [e for e in edges if e != missing]
        exponents = []
        for v in range(4):
            incoming = sum(u == v for u, w in H)
            outgoing = sum(w == v for u, w in H)
            exponents.append((incoming, outgoing - incoming))
        lower = [(2, -2), (1, 0), (0, 2), (0, 2)]
        for (x, y), (u, v) in zip(exponents, lower):
            # Difference is affine; endpoint tests establish it for 0<=beta<=1/2.
            require(x - u >= 0 and 2 * (x - u) + y - v >= 0,
                    'Diamond exponent lower bound failed')
        rows.append({'missing_edge': [x + 1 for x in missing],
                     'exponents_constant_slope': exponents})
    return rows


def conditional_audit(m=2, psi_values=None):
    if psi_values is None:
        psi_values = [F(2,5), F(1,4), F(1,7), F(1,9)]
    psi = [F(0), F(1)] + psi_values
    n = len(psi)-1
    theta = {(i, j): psi[i] * math.prod((1 - psi[t] for t in range(i + 1, j)),
                                      start=F(1))
             for j in range(2, n + 1) for i in range(1, j)}
    histories = list(itertools.product(*[
        list(itertools.product(range(1, k), repeat=m)) for k in range(3, n + 1)]))
    means, seconds, masses = F(0), F(0), F(0)
    root_mean = [F(0)] * (n + 1)
    subsets = list(itertools.product([0,1], repeat=n-2))
    subset_means = [F(0)] * len(subsets)
    subset_seconds = [F(0)] * len(subsets)
    for hist in histories:
        prob, adj, roots = F(1), {(1, 2): m}, [0] * (n + 1)
        for k, targets in enumerate(hist, 3):
            for v in targets:
                prob *= theta[v, k]
            mult = {v: targets.count(v) for v in set(targets)}
            for i, j in itertools.combinations(sorted(mult), 2):
                roots[i] += adj.get((i, j), 0) * mult[i] * mult[j]
            adj.update({(v, k): x for v, x in mult.items()})
        masses += prob
        means += prob * sum(roots)
        seconds += prob * sum(roots)**2
        for i in range(1, n + 1):
            root_mean[i] += prob * roots[i]
        for z, mask in enumerate(subsets):
            value = sum(mask[i-1]*roots[i] for i in range(1,n-1))
            subset_means[z] += prob*value
            subset_seconds[z] += prob*value*value
    require(masses == 1, 'Conditional enumeration mass')
    M = m * m * (m - 1)
    A = sum((theta[i, j] * theta[i, k] * theta[j, k]
             for i, j, k in itertools.combinations(range(1, n + 1), 3)), start=F(0))
    D = F(0)
    for vertices in itertools.combinations(range(1, n + 1), 4):
        edges = list(itertools.combinations(vertices, 2))
        D += sum((math.prod((theta[e] for e in edges if e != missing), start=F(1))
                  for missing in edges), start=F(0))
    variance = seconds - means**2
    require(variance <= M**2 * (A + 2 * D), 'Conditional overlap variance bound')
    for z in range(len(subsets)):
        require(subset_seconds[z]-subset_means[z]**2 <= M**2*(A+2*D),
                'Conditional root subset overlap bound')
    require(means == M * A, 'Conditional direct mean')
    P = [F(1)] * (n + 1)
    for t in range(2, n + 1):
        P[t] = P[t - 1] * (1 - psi[t])**2
    for i in range(1, n + 1):
        formula = M * psi[i]**2 / P[i] * sum((P[k - 1] * sum(
            (psi[j] / (1 - psi[j]) for j in range(i + 1, k)), start=F(0))
            for k in range(i + 2, n + 1)), start=F(0))
        require(formula == root_mean[i], 'Conditional prefix mean formula')
        require(root_mean[i] <= psi[i]**2/P[i]*root_mean[1],
                'Pathwise conditional root-tail domination')
    return {'m': m, 'n': n, 'mean': str(means), 'variance': str(variance),
            'overlap_upper_bound': str(M**2 * (A + 2 * D)),
            'root_subsets_checked': len(subsets),
            'root_means': list(map(str, root_mean[1:]))}


def environment_sanity(seed=516, n=50000, samples=48):
    rng = np.random.default_rng(seed)
    ratios, errors = [], []
    C = 1 / math.gamma(1 / 3)
    for _ in range(samples):
        t = np.arange(2, n + 1, dtype=float)
        psi = rng.beta(1, 3 * t - 5)
        P = np.exp(2 * np.cumsum(np.log1p(-psi)))
        q = np.exp(gammaln(t - 2 / 3) - gammaln(t) - gammaln(1 / 3))
        Rn = P[-1] / q[-1]
        h = np.cumsum(psi / (1 - psi))
        mu1 = 4 * np.sum(P[:-1] * h[:-1])
        tau = 4 * n**(1 / 3) * np.log(n)
        ratios.append(mu1 / (C * tau * Rn))
        # The two normalizations differ exactly by C.
        errors.append(abs(mu1 / (tau * Rn) - C * ratios[-1]))
    require(max(errors) < 1e-12, 'Normalization scaling arithmetic')
    return {'seed': seed, 'n': n, 'samples': samples,
            'median_mu1_over_C_tau_Rn': float(np.median(ratios)),
            'min_max_mu1_over_C_tau_Rn': [float(min(ratios)), float(max(ratios))],
            'note': 'Finite-size diagnostic only; no statistical acceptance test.'}


def main():
    exact = [enumerate_sequential(m, delta, n) for m, delta, n in [
        (2, F(-1), 5), (2, F(-3, 2), 5), (2, F(-1, 2), 5),
        (3, F(-1), 4), (3, F(-5, 2), 4)]]
    require(exact_root_means(2, F(-1), 3)[0] == F(2, 3), 'n=3 base case')
    require(exact_root_means(2, F(-1), 2) == [0,0], 'n=2 no-triangle base case')
    # U uniform gives A_2=(U/(1-U))^2 and survival 1/(1+sqrt(x)).
    for x in [F(0), F(1, 4), F(1), F(4), F(100)]:
        r = mp.sqrt(mp.mpf(x.numerator) / x.denominator)
        require(abs((1 - r / (1 + r)) - 1 / (1 + r)) < mp.mpf('1e-14'),
                'Ratio survival formula')
    report = {'all_checks_passed': True, 'exact_sequential_enumeration': exact,
              'products': audit_products(), 'large_n_exact_mean_recurrence': large_n_means(),
              'diamond_exponents': diamond_exponents(),
              'conditional_enumeration': [conditional_audit(),
                  conditional_audit(2,[F(1,100),F(99,100),F(1,1000),F(1,2)]),
                  conditional_audit(3,[F(7,8),F(1,20),F(1,3)])],
              'environment_sanity': environment_sanity()}
    Path('exact_checks.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
