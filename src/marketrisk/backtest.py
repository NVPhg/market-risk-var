"""VaR and ES backtests."""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2


def _xlogy(x, y):
    return 0.0 if x == 0 else x * np.log(y)


def kupiec_pof(exceptions: np.ndarray, p: float) -> dict:
    """Kupiec (1995) proportion-of-failures test. H0: exception rate = p."""
    t = len(exceptions)
    x = int(np.sum(exceptions))
    phat = x / t
    ll0 = _xlogy(t - x, 1 - p) + _xlogy(x, p)
    ll1 = _xlogy(t - x, 1 - phat) + _xlogy(x, phat)
    lr = -2 * (ll0 - ll1)
    return {"exceptions": x, "days": t, "expected": p * t, "rate": phat,
            "lr": lr, "p_value": 1 - chi2.cdf(lr, 1)}


def christoffersen(exceptions: np.ndarray, p: float) -> dict:
    """Christoffersen (1998) independence and conditional-coverage tests.

    Independence asks whether an exception today makes one tomorrow more likely
    (clustering), which a model that ignores volatility regimes tends to show.
    """
    e = np.asarray(exceptions, dtype=int)
    prev, curr = e[:-1], e[1:]
    n00 = int(np.sum((prev == 0) & (curr == 0)))
    n01 = int(np.sum((prev == 0) & (curr == 1)))
    n10 = int(np.sum((prev == 1) & (curr == 0)))
    n11 = int(np.sum((prev == 1) & (curr == 1)))
    pi01 = n01 / max(n00 + n01, 1)
    pi11 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    ll_ind0 = _xlogy(n00 + n10, 1 - pi) + _xlogy(n01 + n11, pi)
    ll_ind1 = (_xlogy(n00, 1 - pi01) + _xlogy(n01, pi01)
               + _xlogy(n10, 1 - pi11) + _xlogy(n11, pi11))
    lr_ind = -2 * (ll_ind0 - ll_ind1)
    lr_cc = kupiec_pof(e, p)["lr"] + lr_ind
    return {"n11": n11, "pi01": pi01, "pi11": pi11,
            "lr_ind": lr_ind, "p_ind": 1 - chi2.cdf(lr_ind, 1),
            "lr_cc": lr_cc, "p_cc": 1 - chi2.cdf(lr_cc, 2)}


# Basel traffic light for 99% VaR over 250 days: exceptions -> (zone, plus factor)
_PLUS = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.40, 6: 0.50, 7: 0.65, 8: 0.75, 9: 0.85}


def traffic_light(n_exceptions: int) -> tuple[str, float]:
    if n_exceptions <= 4:
        return "Green", 0.0
    if n_exceptions <= 9:
        return "Yellow", _PLUS[n_exceptions]
    return "Red", 1.0


def rolling_exceptions(exceptions: np.ndarray, window: int = 250) -> np.ndarray:
    c = np.concatenate([[0], np.cumsum(exceptions)])
    return c[window:] - c[:-window]


def acerbi_szekely_z2(pnl: np.ndarray, var: np.ndarray, es: np.ndarray,
                      alpha: float = 0.025) -> float:
    """Acerbi & Szekely (2014) Z2 test of Expected Shortfall.

    pnl is realised P&L; var and es are the positive loss forecasts at tail
    probability alpha (2.5% for FRTB). Z2 = 0 when ES is right on average and
    negative when tail losses are bigger than forecast. The paper reports
    approximate critical values of -0.70 (5% significance) and -1.8 (0.01%).
    """
    hit = pnl < -var
    return float(np.sum(pnl * hit / es) / (len(pnl) * alpha) + 1.0)
