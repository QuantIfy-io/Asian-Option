"""Asian (average-price) vs Black-76 valuation for energy commodity options."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import norm

Cp = Literal["call", "put"]
DAYS_PER_YEAR = 365.0
TRADING_DAYS = 252.0


@dataclass(frozen=True)
class PriceResult:
    model: str
    style: str
    cp: str
    F: float
    K: float
    T: float
    sigma: float
    sigma_eff: float
    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    note: str = ""


def _phi(x: float | np.ndarray) -> float | np.ndarray:
    return norm.pdf(x)


def _N(x: float | np.ndarray) -> float | np.ndarray:
    return norm.cdf(x)


def black76(
    F: float,
    K: float,
    T: float,
    sigma: float,
    r: float = 0.0,
    cp: Cp = "call",
) -> PriceResult:
    """Vanilla futures option (Black-76)."""
    F = float(max(F, 1e-12))
    K = float(max(K, 1e-12))
    T = float(max(T, 1e-8))
    sigma = float(max(sigma, 1e-8))
    disc = float(np.exp(-r * T))
    vol_sqrt = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma * sigma * T) / vol_sqrt
    d2 = d1 - vol_sqrt
    if cp == "call":
        price = disc * (F * _N(d1) - K * _N(d2))
        delta = disc * _N(d1)
    else:
        price = disc * (K * _N(-d2) - F * _N(-d1))
        delta = -disc * _N(-d1)
    gamma = disc * _phi(d1) / (F * vol_sqrt)
    vega = disc * F * _phi(d1) * np.sqrt(T)  # per 1.0 vol (not 1%)
    theta = (
        -disc * F * _phi(d1) * sigma / (2.0 * np.sqrt(T))
        + (r * disc * (K * _N(d2 if cp == "call" else -d2) * (1 if cp == "call" else -1)))
    )
    # Cleaner Black-76 theta (r=0 common in energy marks):
    if abs(r) < 1e-12:
        theta = -disc * F * _phi(d1) * sigma / (2.0 * np.sqrt(T))
    return PriceResult(
        model="Black-76",
        style="vanilla (expiry print)",
        cp=cp,
        F=F,
        K=K,
        T=T,
        sigma=sigma,
        sigma_eff=sigma,
        price=float(price),
        delta=float(delta),
        gamma=float(gamma),
        vega=float(vega),
        theta=float(theta),
        note="Payoff on F_T only",
    )


def _geom_moments_futures(F: float, sigma: float, T: float, n_fixings: int) -> tuple[float, float]:
    """
    Geometric-average moments for discrete futures fixings (equal weight).
    Returns (F_geom_adj, sigma_geom) so Black-76(F_geom_adj, sigma_geom) prices the geo Asian.
    """
    n = max(int(n_fixings), 1)
    # Times of fixings as fractions of T (end-of-day style: i/n * T for i=1..n)
    # Var(ln A_G) = (σ² T / n²) * Σ_{i=1}^n (2i - 1) * (n - i + 1) / n
    # Closed form for equal spacing on [Δt, 2Δt, ..., T]:
    # σ_G² = σ² T (n+1)(2n+1) / (6 n²)
    sigma_g = sigma * np.sqrt((n + 1) * (2 * n + 1) / (6.0 * n * n))
    # E[A_G] = F * exp(-0.5 σ² Δt * Σ w) → F_adj = E[A_G] * exp(+0.5 σ_G² T)
    # With zero-drift futures: E[ln F_{t_i}] = ln F - 0.5 σ² t_i
    # E[ln A] = ln F - 0.5 σ² T (n+1)/(2n)
    # F_adj for Black uses mean of lognormal: exp(E[ln A] + 0.5 Var)
    e_ln = np.log(F) - 0.5 * sigma * sigma * T * (n + 1) / (2.0 * n)
    var_ln = (sigma_g**2) * T
    f_adj = float(np.exp(e_ln + 0.5 * var_ln))
    return f_adj, float(sigma_g)


def geometric_asian(
    F: float,
    K: float,
    T: float,
    sigma: float,
    n_fixings: int = 21,
    r: float = 0.0,
    cp: Cp = "call",
) -> PriceResult:
    """Closed-form geometric average-price option on a futures (Kemna–Vorst style)."""
    f_adj, sig_g = _geom_moments_futures(F, sigma, T, n_fixings)
    base = black76(f_adj, K, T, sig_g, r=r, cp=cp)
    # Delta w.r.t. F: chain rule through f_adj ∝ F
    bump = max(F * 1e-4, 1e-6)
    up = black76(f_adj * (F + bump) / F, K, T, sig_g, r=r, cp=cp).price
    dn = black76(f_adj * (F - bump) / F, K, T, sig_g, r=r, cp=cp).price
    delta = (up - dn) / (2.0 * bump)
    return PriceResult(
        model="Geometric Asian",
        style="average price (geo)",
        cp=cp,
        F=float(F),
        K=float(K),
        T=float(T),
        sigma=float(sigma),
        sigma_eff=float(sig_g),
        price=base.price,
        delta=float(delta),
        gamma=base.gamma * (f_adj / F) ** 2,
        vega=base.vega,  # approx; shown for comparison scale
        theta=base.theta,
        note=f"σ_eff ≈ {sig_g / sigma:.3f}×σ  ({n_fixings} fixings)",
    )


def _arith_moments_futures(F: float, sigma: float, T: float, n_fixings: int) -> tuple[float, float]:
    """
    First two moments of the discrete arithmetic average of a zero-drift futures.
    Returns (M1, M2) = (E[A], E[A²]).
    """
    n = max(int(n_fixings), 1)
    dt = T / n
    # Fixing times t_i = i * dt, i=1..n
    # E[F_i] = F
    m1 = F
    # E[F_i F_j] = F² exp(σ² min(t_i, t_j))
    # E[A²] = F² / n² * Σ_i Σ_j exp(σ² min(t_i, t_j))
    idx = np.arange(1, n + 1, dtype=float)
    t = idx * dt
    # Efficient double sum: Σ_i Σ_j e^{σ² min(ti,tj)} = Σ_k e^{σ² t_k} * (2*(n-k)+1)
    expo = np.exp(sigma * sigma * t)
    weight = 2.0 * (n - idx) + 1.0
    m2 = (F * F / (n * n)) * float(np.sum(expo * weight))
    return float(m1), float(m2)


def arithmetic_asian(
    F: float,
    K: float,
    T: float,
    sigma: float,
    n_fixings: int = 21,
    r: float = 0.0,
    cp: Cp = "call",
) -> PriceResult:
    """
    Arithmetic average-price option via Levy / Turnbull–Wakeman moment matching:
    match E[A], E[A²] to a lognormal, then Black-76.
    Delta / gamma / vega are finite differences w.r.t. F and σ.
    """
    F = float(max(F, 1e-12))
    K = float(max(K, 1e-12))
    T = float(max(T, 1e-8))
    sigma = float(max(sigma, 1e-8))
    m1, m2 = _arith_moments_futures(F, sigma, T, n_fixings)
    var_ln = float(np.log(max(m2 / (m1 * m1), 1.0 + 1e-12)))
    sig_a = float(np.sqrt(max(var_ln / T, 1e-16)))
    mid = arithmetic_asian_price_only(F, K, T, sigma, n_fixings, r, cp)

    bump_f = max(F * 1e-4, 1e-6)
    up = arithmetic_asian_price_only(F + bump_f, K, T, sigma, n_fixings, r, cp)
    dn = arithmetic_asian_price_only(F - bump_f, K, T, sigma, n_fixings, r, cp)
    delta = (up - dn) / (2.0 * bump_f)
    gamma = (up - 2.0 * mid + dn) / (bump_f * bump_f)

    bump_s = max(sigma * 1e-4, 1e-6)
    vega = (
        arithmetic_asian_price_only(F, K, T, sigma + bump_s, n_fixings, r, cp)
        - arithmetic_asian_price_only(F, K, T, max(sigma - bump_s, 1e-8), n_fixings, r, cp)
    ) / (2.0 * bump_s)

    base = black76(m1, K, T, sig_a, r=r, cp=cp)
    return PriceResult(
        model="Arithmetic Asian",
        style="average price (arith / APO)",
        cp=cp,
        F=F,
        K=K,
        T=T,
        sigma=sigma,
        sigma_eff=sig_a,
        price=float(mid),
        delta=float(delta),
        gamma=float(gamma),
        vega=float(vega),
        theta=base.theta,
        note=f"σ_eff ≈ {sig_a / sigma:.3f}×σ  (~1/√3={1/np.sqrt(3):.3f}); {n_fixings} fixings",
    )


def arithmetic_asian_price_only(
    F: float,
    K: float,
    T: float,
    sigma: float,
    n_fixings: int,
    r: float,
    cp: Cp,
) -> float:
    m1, m2 = _arith_moments_futures(F, sigma, T, n_fixings)
    var_ln = float(np.log(max(m2 / (m1 * m1), 1.0 + 1e-12)))
    sig_a = float(np.sqrt(max(var_ln / T, 1e-16)))
    return black76(m1, K, T, sig_a, r=r, cp=cp).price


def effective_vol_rule_of_thumb(sigma: float, n_fixings: int) -> float:
    """Discrete full-window average: σ √((2n+1)/(6(n+1))) → σ/√3 as n→∞."""
    n = max(int(n_fixings), 1)
    return float(sigma * np.sqrt((2 * n + 1) / (6.0 * (n + 1))))


def compare_models(
    F: float,
    K: float,
    T: float,
    sigma: float,
    n_fixings: int = 21,
    r: float = 0.0,
    cp: Cp = "call",
) -> pd.DataFrame:
    vanilla = black76(F, K, T, sigma, r=r, cp=cp)
    geo = geometric_asian(F, K, T, sigma, n_fixings=n_fixings, r=r, cp=cp)
    arith = arithmetic_asian(F, K, T, sigma, n_fixings=n_fixings, r=r, cp=cp)
    rows = []
    for res in (vanilla, geo, arith):
        rows.append(
            {
                "Model": res.model,
                "Payoff style": res.style,
                "Price": res.price,
                "vs Black-76 %": (res.price / vanilla.price - 1.0) * 100.0
                if vanilla.price > 1e-12
                else np.nan,
                "σ_eff": res.sigma_eff,
                "σ_eff / σ": res.sigma_eff / sigma if sigma > 0 else np.nan,
                "Delta": res.delta,
                "Gamma": res.gamma,
                "Vega (per 1.0 σ)": res.vega,
                "Note": res.note,
            }
        )
    return pd.DataFrame(rows)


def pros_cons_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Dimension": "Payoff match to physical",
                "Asian (APO)": "Matches monthly / delivery-period average exposure",
                "Black-76 vanilla": "Matches a single expiry / prompt print only",
            },
            {
                "Dimension": "Premium / hedge budget",
                "Asian (APO)": "Cheaper — averaging cuts effective vol (~1/√3 full window)",
                "Black-76 vanilla": "Richer premium for the same strike and tenor",
            },
            {
                "Dimension": "Pin / expiry risk",
                "Asian (APO)": "Low — one day is ~1/n of the average",
                "Black-76 vanilla": "High gamma / pin risk into a single settlement",
            },
            {
                "Dimension": "Manipulation / squeeze risk",
                "Asian (APO)": "Harder to move the month average",
                "Black-76 vanilla": "More sensitive to a one-day squeeze",
            },
            {
                "Dimension": "Greeks through the window",
                "Asian (APO)": "Delta bleeds with each fixing; optionality in unfixed tail",
                "Black-76 vanilla": "Full delta until expiry; gamma peaks at expiry",
            },
            {
                "Dimension": "Hedge unwind",
                "Asian (APO)": "Must unwind futures fixing-by-fixing",
                "Black-76 vanilla": "Static-ish delta until near expiry, then sharp",
            },
            {
                "Dimension": "Pricing / model risk",
                "Asian (APO)": "Arithmetic needs approx or MC; smile/seasonality matter",
                "Black-76 vanilla": "Closed form; liquid listed vanillas & vol surface",
            },
            {
                "Dimension": "Liquidity (energy)",
                "Asian (APO)": "Core OTC / exchange APO on WTI, Brent, HH swaps",
                "Black-76 vanilla": "Deepest liquidity in listed monthly/weekly options",
            },
            {
                "Dimension": "Best use case",
                "Asian (APO)": "Refiner, airline, LDC, producer monthly average hedges",
                "Black-76 vanilla": "Event risk, prompt spike, directional / vol trading",
            },
        ]
    )


@dataclass
class FixingState:
    """In-window Asian with some fixings already locked."""

    n_total: int
    n_fixed: int
    running_sum: float
    F: float
    K: float
    T_remain: float
    sigma: float
    r: float
    cp: Cp


def _asian_window_price(state: FixingState) -> float:
    """Mid-window arithmetic APO price only (no greeks)."""
    n = state.n_total
    m = state.n_fixed
    rem = n - m
    disc = float(np.exp(-state.r * max(state.T_remain, 0.0)))
    if rem <= 0:
        avg = state.running_sum / n
        intrinsic = max(avg - state.K, 0.0) if state.cp == "call" else max(state.K - avg, 0.0)
        return disc * intrinsic

    # max(A-K,0) = (rem/n) max(A_rem - K*, 0),  K* = (nK - S_m) / rem
    k_star = n * state.K - state.running_sum
    strike_rem = k_star / rem
    scale = rem / n

    if state.cp == "call" and strike_rem <= 0:
        ea = (state.running_sum + rem * state.F) / n
        return disc * max(ea - state.K, 0.0)
    if state.cp == "put" and strike_rem <= 0:
        return 0.0

    return float(
        scale
        * arithmetic_asian_price_only(
            max(state.F, 1e-12),
            max(strike_rem, 1e-8),
            max(state.T_remain, 1e-8),
            max(state.sigma, 1e-8),
            rem,
            state.r,
            state.cp,
        )
    )


def asian_in_window(state: FixingState) -> dict[str, float]:
    """
    Reprice mid-window APO: A = (S_fixed + sum remaining) / n.
    Delta / gamma / vega via finite differences on the mid-window price
    w.r.t. F and σ (so residual strike and (n-m)/n scaling are consistent).
    """
    n = state.n_total
    m = state.n_fixed
    rem = n - m
    price = _asian_window_price(state)

    if rem <= 0:
        avg = state.running_sum / n
        return {
            "price": float(price),
            "delta": 0.0,
            "gamma": 0.0,
            "vega": 0.0,
            "unfixed_frac": 0.0,
            "fixed_avg": float(avg),
            "eff_strike": float(state.K),
        }

    k_star = n * state.K - state.running_sum
    strike_rem = k_star / rem

    bump_f = max(abs(state.F) * 1e-4, 1e-6)
    st_up = FixingState(**{**state.__dict__, "F": state.F + bump_f})
    st_dn = FixingState(**{**state.__dict__, "F": max(state.F - bump_f, 1e-12)})
    p_up = _asian_window_price(st_up)
    p_dn = _asian_window_price(st_dn)
    delta = (p_up - p_dn) / (2.0 * bump_f)
    gamma = (p_up - 2.0 * price + p_dn) / (bump_f * bump_f)

    bump_s = max(state.sigma * 1e-4, 1e-6)
    st_su = FixingState(**{**state.__dict__, "sigma": state.sigma + bump_s})
    st_sd = FixingState(**{**state.__dict__, "sigma": max(state.sigma - bump_s, 1e-8)})
    vega = (_asian_window_price(st_su) - _asian_window_price(st_sd)) / (2.0 * bump_s)

    return {
        "price": float(price),
        "delta": float(delta),
        "gamma": float(gamma),
        "vega": float(vega),
        "unfixed_frac": rem / n,
        "fixed_avg": state.running_sum / m if m else np.nan,
        "eff_strike": float(strike_rem),
    }


def fixing_path_greeks(
    F: float,
    K: float,
    T: float,
    sigma: float,
    n_fixings: int = 21,
    r: float = 0.0,
    cp: Cp = "call",
    path: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Walk through a fixing window. If `path` is None, assume flat path at F
    (isolates mechanical greek bleed). Otherwise use realized fixings.

    Asian γ, ν: finite differences on the mid-window APO value.
    Black-76 γ, ν: analytical Black-76 on the same F and remaining tenor to month LTD.
    """
    n = max(int(n_fixings), 1)
    if path is None:
        path = np.full(n, float(F))
    else:
        path = np.asarray(path, dtype=float)
        n = len(path)

    rows = []
    running = 0.0
    for m in range(0, n + 1):
        if m > 0:
            running += float(path[m - 1])
        t_rem = T * (n - m) / n
        f_now = float(path[m]) if m < n else float(path[-1])
        st = FixingState(
            n_total=n,
            n_fixed=m,
            running_sum=running,
            F=f_now,
            K=K,
            T_remain=max(t_rem, 0.0),
            sigma=sigma,
            r=r,
            cp=cp,
        )
        g = asian_in_window(st)

        if m < n:
            van = black76(f_now, K, max(t_rem, 1e-8), sigma, r=r, cp=cp)
            van_price, van_delta, van_gamma, van_vega = (
                van.price,
                van.delta,
                van.gamma,
                van.vega,
            )
        else:
            last = float(path[-1])
            van_price = max(last - K, 0.0) if cp == "call" else max(K - last, 0.0)
            itm = (last > K) if cp == "call" else (last < K)
            van_delta = 1.0 if (cp == "call" and itm) else (-1.0 if (cp == "put" and itm) else 0.0)
            van_gamma = 0.0
            van_vega = 0.0

        rows.append(
            {
                "fixings_done": m,
                "fixings_left": n - m,
                "unfixed_frac": g["unfixed_frac"],
                "asian_price": g["price"],
                "asian_delta": g["delta"],
                "asian_gamma": g["gamma"],
                "asian_vega": g["vega"],
                "vanilla_price": van_price,
                "vanilla_delta": van_delta,
                "vanilla_gamma": van_gamma,
                "vanilla_vega": van_vega,
                "running_avg": running / m if m else np.nan,
                "spot": f_now,
            }
        )
    return pd.DataFrame(rows)


def realized_month_settlement(
    fixes: pd.Series,
    strike: float,
    cp: Cp = "call",
) -> dict[str, float]:
    """Ex-post Asian vs vanilla settlement on a historical month of fixings."""
    arr = fixes.dropna().astype(float)
    if arr.empty:
        raise ValueError("No fixings in month")
    avg = float(arr.mean())
    last = float(arr.iloc[-1])
    asian_pay = max(avg - strike, 0.0) if cp == "call" else max(strike - avg, 0.0)
    van_pay = max(last - strike, 0.0) if cp == "call" else max(strike - last, 0.0)
    return {
        "n_fixings": int(len(arr)),
        "average": avg,
        "last_print": last,
        "strike": float(strike),
        "asian_payoff": asian_pay,
        "vanilla_payoff": van_pay,
        "payoff_gap": asian_pay - van_pay,
        "avg_vs_last_pct": (avg / last - 1.0) * 100.0 if last else np.nan,
    }


def premium_ratio_grid(
    F: float,
    T: float,
    sigma: float,
    n_fixings: int,
    moneyness: np.ndarray | None = None,
    cp: Cp = "call",
) -> pd.DataFrame:
    """Asian / Black-76 premium ratio across strikes."""
    if moneyness is None:
        moneyness = np.linspace(0.85, 1.15, 13)
    rows = []
    for m in moneyness:
        K = F * float(m)
        van = black76(F, K, T, sigma, cp=cp).price
        asn = arithmetic_asian(F, K, T, sigma, n_fixings=n_fixings, cp=cp).price
        rows.append(
            {
                "moneyness": float(m),
                "K": K,
                "black76": van,
                "asian": asn,
                "asian_over_black76": asn / van if van > 1e-12 else np.nan,
                "discount_pct": (1.0 - asn / van) * 100.0 if van > 1e-12 else np.nan,
            }
        )
    return pd.DataFrame(rows)
