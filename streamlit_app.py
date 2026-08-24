"""Streamlit: Asian Greeks through the fixing window — vs Black-76 (energy APOs)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from asian_engine import (
    DAYS_PER_YEAR,
    arithmetic_asian,
    black76,
    compare_models,
    effective_vol_rule_of_thumb,
    fixing_path_greeks,
    geometric_asian,
    premium_ratio_grid,
    pros_cons_table,
    realized_month_settlement,
)
from market_data import (
    PRODUCTS,
    available_months,
    fetch_all_products,
    month_window,
    realized_vol,
    snapshot_table,
)

st.set_page_config(
    page_title="Asian Greeks through the fixing window",
    page_icon="📉",
    layout="wide",
)

COLOR_ASIAN = "#4c8bf5"
COLOR_VAN = "#e07a3d"
COLOR_GEO = "#c9a227"
COLOR_MUTED = "#8a93a3"
COLOR_FIXED = "#3d8b6e"
COLOR_UNFIXED = "#c9a227"
COLOR_WTI = PRODUCTS["WTI"].color
COLOR_BRENT = PRODUCTS["BRENT"].color
COLOR_HH = PRODUCTS["HH"].color

PLOTLY_LEGEND_BELOW = dict(
    orientation="h",
    yanchor="top",
    y=-0.18,
    xanchor="center",
    x=0.5,
    bgcolor="rgba(0,0,0,0)",
)

QUOTE = (
    "Asian risk is scheduled risk: delta bleeds with each fixing, "
    "optionality lives in the unfixed tail, and hedges must unwind fixing by fixing. "
    "Vanilla intuition is a slow leak."
)


def _enable_plotly_mathjax() -> None:
    st.components.v1.html(
        """
        <script>
        (function () {
          var doc = window.parent.document;
          if (doc.getElementById("plotly-mathjax")) return;
          window.parent.MathJax = {
            tex: { inlineMath: [['$', '$'], ['\\\\(', '\\\\)']] },
            svg: { fontCache: 'global' }
          };
          var s = doc.createElement('script');
          s.id = 'plotly-mathjax';
          s.async = true;
          s.src = 'https://cdnjs.cloudflare.com/ajax/libs/mathjax/2.7.5/MathJax.js?config=TeX-AMS-MML_SVG';
          doc.head.appendChild(s);
        })();
        </script>
        """,
        height=0,
    )


_enable_plotly_mathjax()


def _init_state() -> None:
    for k, v in {
        "series": None,
        "status": None,
        "fetch_error": None,
    }.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


def _formulas_expander() -> None:
    with st.expander("Formulas — valuing Asian vs Black-76", expanded=False):
        st.markdown("### Valuation steps — side by side")
        left, right = st.columns(2)

        with left:
            st.markdown(
                r"""
**Black-76 vanilla (futures option)**

**Step 1 — Payoff.** Settle on the *expiry* print only:

$$
\text{Payoff}=\max(\omega(F_T-K),0),\quad
\omega=+1\ \mathrm{(call)},\ -1\ \mathrm{(put)}
$$

**Step 2 — Dynamics.** Under the futures measure,
$F$ is a driftless lognormal with vol $\sigma$:

$$
\mathrm{d}F=\sigma F\,\mathrm{d}W
$$

**Step 3 — Closed form.** With $T$ to expiry and discount $e^{-rT}$:

$$
d_{1,2}=\frac{\ln(F/K)\pm\tfrac12\sigma^2 T}{\sigma\sqrt{T}}
$$

$$
C=e^{-rT}\bigl[F\,N(d_1)-K\,N(d_2)\bigr]
$$

(put via put–call parity / sign flip on $N$).

**Step 4 — Greeks.**

$$
\Delta=e^{-rT}N(d_1),\quad
\Gamma=\frac{e^{-rT}\phi(d_1)}{F\sigma\sqrt{T}},\quad
\nu=e^{-rT}F\phi(d_1)\sqrt{T}
$$

**Step 5 — What you marked.** One number: optionality on $F_T$ until the
option expiry date (last print).
                """
            )

        with right:
            st.markdown(
                r"""
**Arithmetic Asian / energy APO**

**Step 1 — Payoff.** Settle on the *average* of $n$ fixings over the contract month.
Option expires on the **last trading day (LTD)** of that month (last fixing):

$$
A=\frac1n\sum_{i=1}^{n}F_{t_i},\qquad
\text{Payoff}=\max(\omega(A-K),0)
$$

**Step 2 — Moments.** $A$ is not lognormal. Match
$\mathbb{E}[A]=M_1$ and $\mathbb{E}[A^2]=M_2$
(zero-drift futures, equal-spaced fixings):

$$
M_1=F,\qquad
M_2=\frac{F^2}{n^2}\sum_{i,j}\mathrm{e}^{\sigma^2\min(t_i,t_j)}
$$

**Step 3 — Effective forward & vol.** Lognormal proxy:

$$
\sigma_{\mathrm{eff}}=\sqrt{\frac{1}{T}\ln\!\bigl(M_2/M_1^2\bigr)}
$$

(Levy / Turnbull–Wakeman). Geometric Asian has a closed form with
$\sigma_G\to\sigma/\sqrt{3}$.

**Step 4 — Price via Black-76.** Run Black-76 on
$(F_{\mathrm{eff}}=M_1,\ \sigma_{\mathrm{eff}},\ K,\ T)$:

$$
C_{\mathrm{APO}}=\mathrm{Black76}(M_1,K,T,\sigma_{\mathrm{eff}})
$$

**Step 5 — Mid-window.** After $m$ fixings with running sum $S_m$,
rescale onto the unfixed tail only (see 2–4 below).
                """
            )

        st.markdown("---")
        st.markdown(
            r"""
### Scheduled risk through the fixing window

**1. The Reminder.** In energy, the Asian is the standard — physical books settle on a month of fixings, not one print. Black-76 is the special case for $F_T$. Vanilla Greek intuition inside the averaging window misreads the book.

**2. Delta Bleed.** Each fixing locks a slice of $A$ (dead exposure). Live delta scales with what is still open:

$$
\Delta_{\mathrm{live}}\;\approx\;\Delta_0\times\frac{n-m}{n}
=\Delta_0\times\text{(unfixed fraction)}
$$

Mid-window, delta is roughly half of $\Delta_0$.

**3. Where Gamma & Vega Live.** Optionality sits only in the **unfixed tail**. After running sum $S_m$:

$$
\max(A-K,0)=\frac{n-m}{n}\,\max\!\left(A_{\mathrm{rem}}-K^\star,0\right),
\quad K^\star=\frac{nK-S_m}{n-m}
$$

As fixings accrue, the residual option gets shorter-dated — $\Gamma$ and $\nu$ compress. Late vol shocks move Asians far less than Black-76 vanillas.

**4. Hedging Implication.** Fixings accrue → average locks → $\Delta$ falls → **unwind futures in line with fixings**. Residual if you keep a full static hedge: $\Delta_0-\Delta_{\mathrm{live}}$ (largest late in the window).

**5. The Pricing Edge.** Full-window effective vol:

$$
\sigma_{\mathrm{eff}}\approx\sigma\sqrt{\frac{2n+1}{6(n+1)}}
\;\xrightarrow{n\to\infty}\;
\frac{\sigma}{\sqrt{3}}
$$

Lower $\sigma_{\mathrm{eff}}$ → lower premium than Black-76. The mid-window remainder is **not** a vanilla — marking it that way overvalues.
            """
        )


@st.cache_data(ttl=6 * 3600, show_spinner=True)
def _load_markets() -> tuple[dict[str, pd.Series], dict[str, str]]:
    return fetch_all_products()


def _ensure_markets() -> tuple[dict[str, pd.Series], dict[str, str]] | None:
    if st.session_state["series"] is None:
        try:
            series, status = _load_markets()
            st.session_state["series"] = series
            st.session_state["status"] = status
            st.session_state["fetch_error"] = None
        except Exception as exc:  # noqa: BLE001
            st.session_state["fetch_error"] = str(exc)
            return None
    return st.session_state["series"], st.session_state["status"]


def _fmt_money(x: float, unit: str, *, escape_md: bool = False) -> str:
    if "MMBtu" in unit:
        s = f"${x:,.3f}"
    else:
        s = f"${x:,.2f}"
    return s.replace("$", r"\$") if escape_md else s


def _fmt_money_md(x: float, unit: str) -> str:
    """Currency string safe inside Streamlit markdown (avoids $…$ KaTeX)."""
    return _fmt_money(x, unit, escape_md=True)


def _option_expiry_from_window(w: pd.Series) -> pd.Timestamp:
    """Demo APO/vanilla expiry = last business-day fixing in the averaging month (LTD)."""
    return pd.Timestamp(w.dropna().index.max()).normalize()


def _option_expiry_md(lab: str, expiry: pd.Timestamp) -> str:
    return (
        f"Contract month **{lab}**; "
        f"option expiry / last trading day (last fixing) "
        f"**{expiry.date().isoformat()}**."
    )

def _fixed_unfixed_blocks(n: int, m: int) -> go.Figure:
    """Visual: solid FIXED blocks vs dashed UNFIXED TAIL (concept from the cover)."""
    n = max(int(n), 1)
    m = int(np.clip(m, 0, n))
    fig = go.Figure()
    for i in range(n):
        fixed = i < m
        fig.add_trace(
            go.Bar(
                x=[i + 1],
                y=[1],
                marker=dict(
                    color=COLOR_FIXED if fixed else "rgba(201,162,39,0.15)",
                    line=dict(color=COLOR_FIXED if fixed else COLOR_UNFIXED, width=2),
                ),
                name="Fixed (locked)" if fixed and i == 0 else (
                    "Unfixed tail" if (not fixed and i == m) else None
                ),
                showlegend=(i == 0) or (i == m and m < n),
                hovertemplate=f"Fixing {i+1}: {'LOCKED — no optionality' if fixed else 'UNFIXED — optionality lives here'}<extra></extra>",
            )
        )
    fig.update_layout(
        barmode="group",
        title=f"Fixings over the window — {m} locked, {n-m} in the unfixed tail",
        xaxis_title="Fixing #",
        yaxis=dict(visible=False, range=[0, 1.35]),
        height=220,
        margin=dict(t=40, b=40, l=20, r=20),
        legend=dict(orientation="h", y=1.15),
    )
    fig.add_annotation(
        x=0.5,
        y=1.15,
        xref="paper",
        yref="y",
        text="FIXED (LOCKED) — no optionality" if m else "",
        showarrow=False,
        font=dict(size=11, color=COLOR_FIXED),
        xanchor="left",
    )
    return fig


def _staircase_delta_fig(greeks: pd.DataFrame, delta0: float) -> go.Figure:
    x = greeks["fixings_done"]
    rule = delta0 * greeks["unfixed_frac"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=greeks["asian_delta"],
            name="Asian live Δ (model)",
            line=dict(color=COLOR_ASIAN, width=2.5, shape="hv"),
            mode="lines",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=rule,
            name="Rule of thumb: Δ₀ × unfixed fraction",
            line=dict(color=COLOR_GEO, width=2, dash="dash", shape="hv"),
            mode="lines",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=greeks["vanilla_delta"],
            name="Black-76 Δ (no bleed)",
            line=dict(color=COLOR_VAN, width=2, dash="dot"),
            mode="lines",
        )
    )
    fig.update_layout(
        title="Delta bleed as fixings accrue",
        xaxis_title="Fixings accrued",
        yaxis_title="Delta",
        height=380,
        legend=PLOTLY_LEGEND_BELOW,
        margin=dict(b=80),
    )
    return fig


def _window_shared_column_formulas_md() -> str:
    """LaTeX for shared mid-window columns used in delta / gamma / vega calc tables."""
    return r"""
**Shared window columns**

| Column | Formula |
|--------|---------|
| $m$ | fixings accrued ($0,\ldots,n$) |
| $n-m$ | fixings left |
| $(n-m)/n$ | unfixed fraction |
| $F$ | futures level on that step (path print; last print if $m=n$) |
| $\bar{A}_m$ | $\displaystyle \bar{A}_m=\frac{1}{m}\sum_{i=1}^{m}F_{t_i}$ (blank at $m=0$) |
| $S_m$ | $\displaystyle S_m=m\,\bar{A}_m=\sum_{i=1}^{m}F_{t_i}$ ($S_0=0$) |
| $T_{\mathrm{rem}}$ | $\displaystyle T_{\mathrm{rem}}=\frac{n-m}{n}\,T$, with $T=n/252$ |
| $K^\star$ | $\displaystyle K^\star=\frac{nK-S_m}{n-m}$ (undefined at $m=n$) |
"""


def _delta_calc_formulas_md() -> str:
    return (
        _window_shared_column_formulas_md()
        + r"""
**Plot columns (staircase lines)**

| Column | Formula |
|--------|---------|
| $\Delta_0$ | $\displaystyle \Delta_0=\Delta_{\mathrm{Asian}}(F,K,T,\sigma)$ at $m=0$ (FD $\partial C/\partial F$) |
| Rule | $\displaystyle \Delta_0\times\frac{n-m}{n}$ |
| Asian live $\Delta$ | mid-window FD: $\displaystyle \Delta=\frac{C(F+\varepsilon)-C(F-\varepsilon)}{2\varepsilon}$ on APO value with residual $K^\star$, $T_{\mathrm{rem}}$, $n-m$ fixings |
| Black-76 $\Delta$ | $\displaystyle \Delta_{\mathrm{B76}}=e^{-rT_{\mathrm{rem}}}N(d_1)$ (call) on $(F,K,T_{\mathrm{rem}},\sigma)$; no $(n-m)/n$ scale |
"""
    )


def _gamma_calc_formulas_md() -> str:
    return (
        _window_shared_column_formulas_md()
        + r"""
**Plot columns (Gamma compresses)**

| Column | Formula |
|--------|---------|
| Asian $\Gamma$ | mid-window FD: $\displaystyle \Gamma=\frac{C(F+\varepsilon)-2C(F)+C(F-\varepsilon)}{\varepsilon^2}$ on APO value |
| Black-76 $\Gamma$ | $\displaystyle \Gamma_{\mathrm{B76}}=\frac{e^{-rT_{\mathrm{rem}}}\,\phi(d_1)}{F\,\sigma\sqrt{T_{\mathrm{rem}}}}$ on $(F,K,T_{\mathrm{rem}},\sigma)$ |
| Asian $\Gamma/\Gamma_0$ (%) | $\displaystyle 100\times\Gamma_m/\Gamma_0$, with $\Gamma_0=$ Asian $\Gamma$ at $m=0$ |
"""
    )


def _vega_calc_formulas_md() -> str:
    return (
        _window_shared_column_formulas_md()
        + r"""
**Plot columns (Vega compresses)**

| Column | Formula |
|--------|---------|
| Asian $\nu$ | mid-window FD: $\displaystyle \nu=\frac{C(\sigma+\varepsilon)-C(\sigma-\varepsilon)}{2\varepsilon}$ (per $1.0$ vol unit) on APO value |
| Black-76 $\nu$ | $\displaystyle \nu_{\mathrm{B76}}=e^{-rT_{\mathrm{rem}}}F\,\phi(d_1)\sqrt{T_{\mathrm{rem}}}$ on $(F,K,T_{\mathrm{rem}},\sigma)$ |
| Asian $\nu/\nu_0$ (%) | $\displaystyle 100\times\nu_m/\nu_0$, with $\nu_0=$ Asian $\nu$ at $m=0$ |
"""
    )


def _hedge_calc_formulas_md() -> str:
    return (
        _window_shared_column_formulas_md()
        + r"""
**Plot columns (hedge residual)**

| Column | Formula |
|--------|---------|
| $\Delta_0$ | Asian live $\Delta$ at $m=0$ (full-window FD) |
| Asian live $\Delta$ | mid-window FD $\partial C/\partial F$ on APO (target hedge) |
| Static residual | $\displaystyle \Delta_0-\Delta_{\mathrm{live}}$ — exposure left if you keep the full day-one hedge |
| Unwind residual | $0$ — perfect unwind tracks $\Delta_{\mathrm{live}}$ as fixings accrue |
"""
    )


def _hedge_residual_fig(greeks: pd.DataFrame, delta0: float) -> go.Figure:
    """Static full hedge vs unwind-in-line: residual directional exposure."""
    x = greeks["fixings_done"]
    live = greeks["asian_delta"]
    static_residual = delta0 - live
    unwind_residual = np.zeros(len(greeks))  # perfect unwind tracks live delta
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=static_residual,
            name="Residual if you keep full Δ₀ hedge",
            fill="tozeroy",
            line=dict(color=COLOR_VAN, width=2.5, shape="hv"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=unwind_residual,
            name="Residual if you unwind with fixings",
            line=dict(color=COLOR_FIXED, width=2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=live,
            name="Asian live Δ (target hedge)",
            line=dict(color=COLOR_ASIAN, width=2, shape="hv"),
        )
    )
    fig.update_layout(
        title="Hedging implication — static full hedge creates directional risk",
        xaxis_title="Fixings accrued",
        yaxis_title="Futures exposure",
        height=380,
        legend=PLOTLY_LEGEND_BELOW,
        margin=dict(b=80),
    )
    return fig


def main() -> None:
    st.title("The Greeks of Asian Options")
    st.caption("How risk changes through the fixing window — energy APOs on WTI, Brent, and Henry Hub vs Black-76.")
    st.info(QUOTE)
    _formulas_expander()

    loaded = _ensure_markets()
    if loaded is None:
        st.error(f"Could not load market data: {st.session_state['fetch_error']}")
        st.stop()
    series_map, status_map = loaded

    snap = snapshot_table(series_map)
    st.subheader("Energy benchmarks (EIA / FRED)")
    st.dataframe(
        snap.style.format(
            {"Last": "{:.3f}", "Chg %": "{:+.2f}", "21d RV %": "{:.1f}", "N fixes": "{:,}"}
        ),
        use_container_width=True,
        hide_index=True,
    )
    with st.expander("Data sources", expanded=False):
        st.caption(
            "App loads committed `data/energy_spots.parquet` by default "
            "(works on Streamlit Cloud without live FRED). "
            "Refresh locally with `python refresh_market_data.py`, then push."
        )
        for pid, stxt in status_map.items():
            st.write(f"**{pid}** — {stxt}")

    tabs = st.tabs(
        [
            "1 · The Reminder",
            "2 · History · Month & long series",
            "3 · Delta Bleed",
            "4 · Gamma & Vega (unfixed tail)",
            "5 · Hedging Implication",
            "6 · Pricing Edge vs Black-76",
        ]
    )

    # ── 1. Reminder ───────────────────────────────────────────────
    with tabs[0]:
        st.markdown(
            """
### In commodities, the Asian is the standard — not the vanilla

Most energy hedges settle on an **average of daily or monthly fixings**. Applying Black-76 /
vanilla Greek intuition during the fixing window misreads the risk.
            """
        )
        st.markdown(
            """
**Energy APO — typical specs**

| Spec | WTI / Brent APO | Henry Hub / gas APO |
|------|-----------------|---------------------|
| Style | Asian average price, auto-exercise | Asian on monthly average / index |
| Underlying | 1st-line futures or swap future | HH spot / NG-related index |
| Averaging | Business-day settlements in the month | Calendar-month daily fixings |
| Expiry (LTD) | Last trading day of the contract month | Last trading day of the contract month |
| Contract size | 1,000 bbl | ~10,000 MMBtu |
| Hedge | Swap future / calendar swap | HH swap / NG strip |
| Why | Month oil exposure (refiner, airline, producer) | Month gas exposure (LDC, generator, producer) |
            """
        )
        st.subheader("Pros and cons — Asian APO vs Black-76 vanilla")
        st.dataframe(pros_cons_table(), use_container_width=True, hide_index=True)
        st.success(
            "Same strike, tenor, and expiry are not the same product: "
            "Asian = month average through LTD; Black-76 = one print at expiry."
        )

    def _month_history_inputs(key_prefix: str):
        """Product + calendar month → n, σ, path from EIA/FRED history."""
        c0, c1, c2, c3 = st.columns(4)
        pid = c0.selectbox("Product", list(PRODUCTS.keys()), index=0, key=f"{key_prefix}_pid")
        p = PRODUCTS[pid]
        s = series_map[pid].dropna()
        months = available_months(s)
        if not months:
            st.warning("No history for this product.")
            return None
        month_labels = [f"{y}-{m:02d}" for y, m in months]
        lab = c1.selectbox(
            "Month",
            month_labels[::-1],
            index=min(1, len(month_labels) - 1),
            key=f"{key_prefix}_month",
        )
        cp = c2.selectbox("Call / put", ["call", "put"], index=0, key=f"{key_prefix}_cp")
        side = c3.selectbox("Position", ["long", "short"], index=0, key=f"{key_prefix}_side")
        pos = 1.0 if side == "long" else -1.0

        y, mo = map(int, lab.split("-"))
        w = month_window(s, y, mo)
        if len(w) < 3:
            st.warning(f"Not enough fixings in {lab} ({len(w)}). Pick another month.")
            return None

        # n and σ from the month history (no manual sliders)
        n = int(len(w))
        rets = np.log(w.astype(float) / w.astype(float).shift(1)).replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        if len(rets) >= 2 and float(rets.std()) > 1e-12:
            sigma = float(np.clip(rets.std() * np.sqrt(252.0), 0.05, 2.5))
            vol_note = f"month realized vol ({len(rets)} returns)"
        else:
            # fallback: trailing 21d RV ending at month start
            prior = s.loc[s.index < w.index.min()].tail(40)
            rv = realized_vol(prior, 21).dropna()
            sigma = float(rv.iloc[-1]) if not rv.empty else float(p.default_vol)
            sigma = float(np.clip(sigma, 0.05, 2.5))
            vol_note = "trailing 21d RV into month start (month too short)"

        F = float(w.iloc[0])
        K = float(w.iloc[0])  # ATM vs month-start
        T = max(n / 252.0, 1.0 / 252.0)
        path = w.to_numpy(dtype=float)
        greeks = fixing_path_greeks(F, K, T, sigma, n_fixings=n, path=path, cp=cp)
        # Long / short: flip P&L and all greeks (short = −1 × long unit)
        g_cols = [
            "asian_price",
            "asian_delta",
            "asian_gamma",
            "asian_vega",
            "vanilla_price",
            "vanilla_delta",
            "vanilla_gamma",
            "vanilla_vega",
        ]
        greeks = greeks.copy()
        greeks[g_cols] = greeks[g_cols] * pos
        delta0 = float(greeks.iloc[0]["asian_delta"])
        return {
            "pid": pid,
            "p": p,
            "lab": lab,
            "w": w,
            "F": F,
            "K": K,
            "T": T,
            "sigma": sigma,
            "n": n,
            "path": path,
            "greeks": greeks,
            "delta0": delta0,
            "vol_note": vol_note,
            "cp": cp,
            "side": side,
            "pos": pos,
        }

    # ── 2. History ────────────────────────────────────────────────
    with tabs[1]:
        st.markdown(
            "### Realized month average vs last print — and long EIA history\n\n"
            "Asian settles on **A**; Black-76 settles on the **last print**. "
            "Shared history floor is 1997 (Henry Hub start; FRED / EIA)."
        )

        which = st.multiselect("Long history series", list(PRODUCTS.keys()), default=list(PRODUCTS.keys()))
        history_floor = pd.Timestamp("1997-01-01")  # HH start; shared window floor
        max_years = max(5, int((pd.Timestamp.today().normalize() - history_floor).days / 365.25))
        years = st.slider("Show last N years", 5, max_years, min(15, max_years))
        if which:
            cutoff = max(
                pd.Timestamp.today().normalize() - pd.DateOffset(years=years),
                history_floor,
            )
            fig = make_subplots(
                rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35],
                subplot_titles=("Spot", "21-day realized vol %"), vertical_spacing=0.08,
            )
            colors = {"WTI": COLOR_WTI, "BRENT": COLOR_BRENT, "HH": COLOR_HH}
            for pid4 in which:
                s4 = series_map[pid4].dropna()
                s4 = s4.loc[s4.index >= cutoff]
                fig.add_trace(
                    go.Scatter(x=s4.index, y=s4.values, name=pid4, line=dict(color=colors[pid4], width=1.5)),
                    row=1, col=1,
                )
                rv4 = realized_vol(s4, 21).dropna()
                fig.add_trace(
                    go.Scatter(x=rv4.index, y=rv4.values * 100.0, name=f"{pid4} RV",
                               line=dict(color=colors[pid4], width=1.2), showlegend=False),
                    row=2, col=1,
                )
            fig.update_layout(height=520, legend=PLOTLY_LEGEND_BELOW, margin=dict(b=80))
            st.plotly_chart(fig, use_container_width=True)

            pid5 = st.selectbox("Monthly avg vs last print for", which, index=0)
            s5 = series_map[pid5].dropna().loc[lambda x: x.index >= cutoff]
            monthly = s5.resample("ME").agg(["mean", "min", "max", "last"])
            fig2 = go.Figure()
            fig2.add_trace(
                go.Scatter(
                    x=list(monthly.index) + list(monthly.index[::-1]),
                    y=list(monthly["max"]) + list(monthly["min"][::-1]),
                    fill="toself",
                    fillcolor="rgba(138,147,163,0.25)",
                    line=dict(color="rgba(0,0,0,0)"),
                    name="Month high–low Interval",
                    hoverinfo="skip",
                )
            )
            custom = np.column_stack(
                [
                    monthly["max"].to_numpy(dtype=float),
                    monthly["min"].to_numpy(dtype=float),
                    monthly["mean"].to_numpy(dtype=float),
                    monthly["last"].to_numpy(dtype=float),
                ]
            )
            hover = (
                "%{x|%b %Y}<br>"
                "High: %{customdata[0]:.3f}<br>"
                "Low: %{customdata[1]:.3f}<br>"
                "Average (APO): %{customdata[2]:.3f}<br>"
                "Last print: %{customdata[3]:.3f}"
                "<extra></extra>"
            )
            fig2.add_trace(
                go.Scatter(
                    x=monthly.index,
                    y=monthly["mean"],
                    name="Month average (APO)",
                    line=dict(color=COLOR_ASIAN, width=2.5),
                    customdata=custom,
                    hovertemplate=hover,
                )
            )
            fig2.add_trace(
                go.Scatter(
                    x=monthly.index,
                    y=monthly["last"],
                    name="Month last print (vanilla-ish)",
                    line=dict(color=COLOR_VAN, width=1.5, dash="dot"),
                    hoverinfo="skip",
                )
            )
            fig2.update_layout(
                title=f"{pid5}: monthly average vs last print",
                height=380,
                legend=PLOTLY_LEGEND_BELOW,
                yaxis_title=PRODUCTS[pid5].unit,
                margin=dict(b=80),
                hovermode="x unified",
            )
            st.plotly_chart(fig2, use_container_width=True)

        st.divider()
        st.markdown(
            r"""
### Single-month replay — Asian settlement vs Black-76

Pick a calendar month of daily EIA/FRED fixes. First see the **underlying** path for
that month. Then compare how an **Asian (APO)** settles on the average $A$ of those
fixings versus a **Black-76 vanilla** on the **last** print $F_T$ only.
Both options in this replay **expire on the last fixing day of the month** (LTD).

- **Month average** $A$ — the APO underlying (what the Asian option pays against)
- **Last print** $F_T$ — the vanilla expiry-style settlement on the option expiry date;
  $A$ vs $F_T$ is how far the average finished from that final day
- **Asian payoff** — $\max(A-K,0)$ for a call (or put mirror), settled at month LTD
- **Black-76 payoff** — $\max(F_T-K,0)$ for the same $K$ and same expiry; the **gap**
  is pure product design, not a model error
            """
        )
        r0, r1 = st.columns(2)
        pid3 = r0.selectbox("Product", list(PRODUCTS.keys()), index=0, key="real_pid")
        p3 = PRODUCTS[pid3]
        s3 = series_map[pid3].dropna()
        months = available_months(s3)
        month_labels = [f"{y}-{m:02d}" for y, m in months]
        lab = r1.selectbox("Month", month_labels[::-1], index=min(1, len(month_labels) - 1))
        y, m = map(int, lab.split("-"))
        w = month_window(s3, y, m)
        if w.empty:
            st.warning("No fixings in that month.")
        else:
            color_daily = "#3d8b6e"
            color_avg = COLOR_ASIAN
            fig_u = go.Figure()
            fig_u.add_trace(
                go.Scatter(
                    x=w.index,
                    y=w.values,
                    name=f"{pid3} underlying",
                    line=dict(color=p3.color, width=2.5),
                    mode="lines+markers",
                    marker=dict(size=5),
                )
            )
            fig_u.update_layout(
                title=f"{pid3} {lab} — underlying (month filter)",
                height=360,
                legend=PLOTLY_LEGEND_BELOW,
                yaxis_title=p3.unit,
                margin=dict(b=80),
            )
            st.plotly_chart(fig_u, use_container_width=True)
            expiry = _option_expiry_from_window(w)
            st.markdown(_option_expiry_md(lab, expiry))
            st.caption(
                f"{len(w)} business-day fixes in {lab} "
                f"({w.index.min().date()} → {w.index.max().date()}). "
                "These prints are the averaging window for the APO below."
            )

            r2, r3, r4 = st.columns(3)
            month_start_px = float(w.iloc[0])
            month_avg_px = float(w.mean())
            strike_mode = r2.selectbox(
                "Strike",
                [
                    f"ATM vs month-start ({_fmt_money(month_start_px, p3.unit)})",
                    f"ATM vs month average ({_fmt_money(month_avg_px, p3.unit)})",
                    "Custom",
                ],
                key="real_strike_mode",
            )
            cp3 = r3.selectbox("Call / put", ["call", "put"], key="real_cp")
            side3 = r4.selectbox("Position", ["long", "short"], index=0, key="real_side")
            pos3 = 1.0 if side3 == "long" else -1.0
            if strike_mode.startswith("ATM vs month-start"):
                K3 = month_start_px
            elif strike_mode.startswith("ATM vs month average"):
                K3 = month_avg_px
            else:
                K3 = st.number_input(
                    "Custom strike",
                    value=month_avg_px,
                    format="%.3f",
                    key="real_custom_k",
                )
            with r2:
                st.markdown(
                    rf"$K = {float(K3):.3f}$ ({p3.unit}); "
                    rf"Asian & Black-76 expiry $= {expiry.date().isoformat()}$ · "
                    rf"**{side3} {cp3}**"
                )

            sett = realized_month_settlement(w, K3, cp=cp3)
            asian_pnl = pos3 * float(sett["asian_payoff"])
            van_pnl = pos3 * float(sett["vanilla_payoff"])
            gap = asian_pnl - van_pnl
            a1, a2, a3, a4 = st.columns(4)
            with a1:
                st.markdown(r"**Month average** $A$")
                st.metric(
                    "Month average A",
                    _fmt_money(sett["average"], p3.unit),
                    label_visibility="collapsed",
                    help="Arithmetic average of every business-day fix in the chosen month — the APO settlement underlying.",
                )
            with a2:
                st.markdown(r"**Last print** $F_T$")
                _a_vs_ft = (
                    f"A is {abs(sett['avg_vs_last_pct']):.2f}% below last print"
                    if sett["avg_vs_last_pct"] < 0
                    else (
                        f"A is {sett['avg_vs_last_pct']:.2f}% above last print"
                        if sett["avg_vs_last_pct"] > 0
                        else "A equals last print"
                    )
                )
                st.metric(
                    "Last print F_T",
                    _fmt_money(sett["last_print"], p3.unit),
                    _a_vs_ft,
                    delta_color="off",
                    label_visibility="collapsed",
                    help=(
                        "Last business-day fix in the month — what a Black-76 / expiry-style settle would use. "
                        "The grey line is (A/F_T − 1)×100: how far the month average A finished vs this last print. "
                        "Negative / “below” means A < F_T. Not a P&L signal."
                    ),
                )
            with a3:
                st.markdown(
                    rf"**Asian P&L** ({side3} {cp3}) · expiry ${expiry.date().isoformat()}$"
                )
                st.metric(
                    "Asian P&L",
                    _fmt_money(asian_pnl, p3.unit),
                    label_visibility="collapsed",
                    help=(
                        f"Long payoff max(A−K,0) for a call (put mirror); short = −payoff. "
                        f"Expires {expiry.date().isoformat()} (last fixing / LTD)."
                    ),
                )
            with a4:
                st.markdown(
                    rf"**Black-76 P&L** ({side3} {cp3}) · expiry ${expiry.date().isoformat()}$"
                )
                st.metric(
                    "Black-76 P&L",
                    _fmt_money(van_pnl, p3.unit),
                    f"gap {gap:+.3f}",
                    delta_color="off",
                    label_visibility="collapsed",
                    help=(
                        f"Long payoff max(F_T−K,0) for a call (put mirror); short = −payoff. "
                        f"Same expiry {expiry.date().isoformat()}. "
                        "Gap = Asian P&L − vanilla P&L for the same K and position."
                    ),
                )
            _rel = (
                "below"
                if sett["avg_vs_last_pct"] < 0
                else "above"
                if sett["avg_vs_last_pct"] > 0
                else "in line with"
            )
            st.markdown(
                rf"""
$A$ vs $F_T$ $= {sett['avg_vs_last_pct']:+.2f}\%$ means month average
$A = {sett['average']:.2f}$ ({p3.unit}) finished **{_rel}** the last print
$F_T = {sett['last_print']:.2f}$.

$$
\left(\frac{{A}}{{F_T}} - 1\right)\times 100 = {sett['avg_vs_last_pct']:+.2f}\%
$$
                """
            )

            running = w.expanding().mean()
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=w.index,
                    y=w.values,
                    name="Daily fix",
                    line=dict(color=color_daily, width=2),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=running.index,
                    y=running.values,
                    name="Running average A",
                    line=dict(color=color_avg, width=2.5),
                )
            )
            fig.add_hline(y=K3, line_dash="dash", line_color=COLOR_MUTED, annotation_text=f"K={K3:.3f}")
            fig.add_hline(y=sett["last_print"], line_dash="dot", line_color=COLOR_VAN, annotation_text="Last print")
            fig.update_layout(
                title=f"{pid3} {lab} — average path vs last print",
                height=400,
                legend=PLOTLY_LEGEND_BELOW,
                yaxis_title=p3.unit,
                margin=dict(b=80),
            )
            st.plotly_chart(fig, use_container_width=True)
            gap_dir = (
                "Asian P&L below vanilla on this path (for a long call: average below the last print)."
                if gap < 0 and cp3 == "call" and side3 == "long"
                else (
                    "Asian P&L above vanilla on this path."
                    if gap > 0
                    else "Asian and vanilla P&L matched on this path."
                )
            )
            _pay_lbl = "P&L" if side3 == "long" else "P&L (short = −payoff)"
            _intr_a = (
                rf"\max(A-K,0)" if cp3 == "call" else rf"\max(K-A,0)"
            )
            _intr_v = (
                rf"\max(F_T-K,0)" if cp3 == "call" else rf"\max(K-F_T,0)"
            )
            st.markdown(
                rf"""
**{sett['n_fixings']} fixings** in {lab}. Position: **{side3} {cp3}**.
Both the **Asian APO** and the **Black-76**
comparison expire on **{expiry.date().isoformat()}** (last fixing / LTD).
The APO underlying finished at
$A = {sett['average']:.2f}$ ({p3.unit}) — the average of those daily prints.
A Black-76-style settle would have used only the last day,
$F_T = {sett['last_print']:.2f}$. With strike $K = {float(K3):.2f}$:

$$
\begin{{aligned}}
\Pi_{{\mathrm{{Asian}}}} &= ({pos3:+.0f})\cdot{_intr_a} = {asian_pnl:.2f} \\
\Pi_{{\mathrm{{B76}}}} &= ({pos3:+.0f})\cdot{_intr_v} = {van_pnl:.2f} \\
\text{{gap}} &= \Pi_{{\mathrm{{Asian}}}} - \Pi_{{\mathrm{{B76}}}} = {gap:+.3f}
\end{{aligned}}
$$

({_pay_lbl}.) {gap_dir} That gap is why commercial month hedges buy APOs: they match the average
you actually pay or receive, not a single expiry print.
                """
            )

    # ── 3. Delta Bleed ────────────────────────────────────────────
    with tabs[2]:
        st.markdown(
            r"""
### Each fixing locks a part of the average — that part is dead exposure

**Live delta** $\approx$ **original delta** $\times$ **unfixed fraction**

**Why delta bleed matters.** An energy APO’s settlement is the *month average*, not
the last print. Once a daily fixing prints, that slice of $A$ can no longer move —
so the option’s sensitivity to the futures (**delta**) must fall on a *schedule*,
not only when the market jumps. Mid-window you are roughly half-hedged relative to
day one. If risk systems or traders keep marking and hedging with a full Black-76
delta, they:

- **Over-hedge** futures into the second half of the month (invented directional risk)
- **Mis-read P&L** when the curve moves late in the window (too much futures gain/loss
  vs a shrinking option delta)
- **Mis-size limits / VaR** that assume vanilla-style delta until expiry

That is the significance of delta bleed: it turns the fixing calendar into a
*risk schedule*. Black-76 does **not** bleed with that calendar — applying vanilla
delta intuition to an APO is a slow leak.

Pick a historical month of the underlying. Fixings $n$ and vol $\sigma$ are taken from
that month’s EIA/FRED path (no manual sliders). Walk $m$ fixings accrued to see live
Asian delta shrink while Black-76 delta stays near full.
            """
        )
        bleed = _month_history_inputs("bleed")
        if bleed is not None:
            pid, p, lab = bleed["pid"], bleed["p"], bleed["lab"]
            w, n, sigma = bleed["w"], bleed["n"], bleed["sigma"]
            greeks, delta0 = bleed["greeks"], bleed["delta0"]
            F, K = bleed["F"], bleed["K"]

            fig_u = go.Figure()
            fig_u.add_trace(
                go.Scatter(
                    x=w.index,
                    y=w.values,
                    name=f"{pid} underlying",
                    line=dict(color=p.color, width=2.5),
                    mode="lines+markers",
                    marker=dict(size=5),
                )
            )
            fig_u.update_layout(
                title=f"{pid} {lab} — underlying (delta-bleed window)",
                height=360,
                legend=PLOTLY_LEGEND_BELOW,
                yaxis_title=p.unit,
                margin=dict(b=80),
            )
            st.plotly_chart(fig_u, use_container_width=True)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Fixings n (from month)", f"{n}")
            m2.metric("Vol σ (from history)", f"{sigma:.1%}", bleed["vol_note"])
            m3.metric("F (month start)", f"{F:.3f}")
            m4.metric("K (ATM vs start)", f"{K:.3f}")
            st.caption(
                f"Option book: **{bleed['side']} {bleed['cp']}** "
                f"(greeks & hedge sized for that position; short = −1 × long unit)."
            )
            expiry_b = _option_expiry_from_window(w)
            st.markdown(
                rf"{_option_expiry_md(lab, expiry_b)} "
                rf"Asian delta-bleed path uses this expiry. "
                rf"{n} business-day fixes "
                rf"({w.index.min().date()} → {w.index.max().date()}). "
                rf"$\sigma = {100.0 * sigma:.1f}\%$ via {bleed['vol_note']}; "
                rf"$T = n/252 = {bleed['T']:.4f}$ years."
            )

            m_slide = st.slider(
                "Fixings accrued (walk the staircase)",
                0,
                int(n),
                int(n // 2),
                key="bleed_m",
            )
            row = greeks.iloc[m_slide]
            live_rule = delta0 * (n - m_slide) / n
            rem = n - m_slide
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("Original Asian Δ₀", f"{delta0:.3f}")
                st.markdown(r"$\Delta_{\mathrm{Asian}}$ at $m = 0$")
            with c2:
                st.metric("Unfixed fraction", f"{rem / n:.0%}")
                st.markdown(rf"$\dfrac{{n-m}}{{n}}={rem / n:.3f}$")
            with c3:
                st.metric(
                    "Rule-of-thumb live Δ",
                    f"{live_rule:.3f}",
                    f"Δ₀ × {(n - m_slide) / n:.2f}",
                )
                st.markdown(
                    rf"$\Delta_0\times\dfrac{{n-m}}{{n}}={live_rule:.3f}$"
                )
            with c4:
                st.metric(
                    "Model live Δ",
                    f"{row['asian_delta']:.3f}",
                    f"Black-76 still {row['vanilla_delta']:.3f}",
                )
                st.markdown(r"scaled $\Delta(A_{\mathrm{rem}}; K^{\star})$")

            with st.expander(
                "What Δ_Asian and Δ(·) mean in this app",
                expanded=False,
            ):
                st.markdown(
                    rf"""
**1. Full-window Asian delta** $\Delta_{{\mathrm{{Asian}}}}(F,K,T,\sigma)$  
(used for **Original Asian** $\Delta_0$ at $m=0$)

Arithmetic APO via Levy / Turnbull–Wakeman → Black-76 on matched moments, then delta
w.r.t. the futures level $F$:

$$
M_1=\mathbb{{E}}[A]=F,\qquad
M_2=\mathbb{{E}}[A^2]=\frac{{F^2}}{{n^2}}\sum_{{i,j=1}}^{{n}}
\mathrm{{e}}^{{\sigma^2\min(t_i,t_j)}}
$$

$$
\sigma_{{\mathrm{{eff}}}}=\sqrt{{\frac{{1}}{{T}}\ln\!\left(\frac{{M_2}}{{M_1^2}}\right)}},
\qquad
C_{{\mathrm{{Asian}}}}=\mathrm{{Black76}}(M_1,K,T,\sigma_{{\mathrm{{eff}}}})
$$

$$
\Delta_{{\mathrm{{Asian}}}}(F,K,T,\sigma)
=\frac{{\partial C_{{\mathrm{{Asian}}}}}}{{\partial F}}
\approx
\frac{{
C_{{\mathrm{{Asian}}}}(F+\varepsilon)-C_{{\mathrm{{Asian}}}}(F-\varepsilon)
}}{{2\varepsilon}}
$$

With current month inputs:
$F={F:.3f}$, $K={K:.3f}$, $T={bleed['T']:.4f}$,
$\sigma={100.0 * sigma:.1f}\%$, $n={n}$
$\Rightarrow$ $\Delta_0=\Delta_{{\mathrm{{Asian}}}}={delta0:.3f}$.

**2. Residual-average delta** $\Delta(A_{{\mathrm{{rem}}}};K^\star)$  
(building block of **Model live** $\Delta$)

After $m$ fixings with running sum $S_m$, the APO payoff factors as

$$
\max(A-K,0)
=\frac{{n-m}}{{n}}\,
\max\!\left(A_{{\mathrm{{rem}}}}-K^\star,0\right),
\quad
K^\star=\frac{{nK-S_m}}{{n-m}},
\quad
A_{{\mathrm{{rem}}}}=\frac{{1}}{{n-m}}\sum_{{\text{{unfixed}}}} F_{{t_i}}.
$$

So $\Delta(A_{{\mathrm{{rem}}}};K^\star)$ is the **same** $\Delta_{{\mathrm{{Asian}}}}$
function, but on the *remaining* window only:

$$
\Delta(A_{{\mathrm{{rem}}}};K^\star)
=
\Delta_{{\mathrm{{Asian}}}}\!\left(
F,\,K^\star,\,T_{{\mathrm{{rem}}}}=\tfrac{{n-m}}{{n}}T,\,\sigma;\,
n_{{\mathrm{{fix}}}}=n-m
\right).
$$

**Model live delta** scales that residual delta by the unfixed weight:

$$
\Delta_{{\mathrm{{live}}}}^{{\mathrm{{model}}}}
=\frac{{n-m}}{{n}}\,
\Delta(A_{{\mathrm{{rem}}}};K^\star)
={row['asian_delta']:.3f}
\quad (m={m_slide},\; n-m={rem}).
$$

Black-76 delta on the same $F,K,T_{{\mathrm{{rem}}}}$ stays near
${row['vanilla_delta']:.3f}$ — it does **not** multiply by $(n-m)/n$.
                    """
                )

            st.plotly_chart(_staircase_delta_fig(greeks, delta0), use_container_width=True)
            st.caption(
                f"At {m_slide}/{n} fixings: model Asian Δ = {row['asian_delta']:.3f} vs "
                f"rule of thumb {live_rule:.3f}. Black-76 Δ stays near {row['vanilla_delta']:.3f} — "
                "no schedule bleed."
            )

            # Intermediate calcs → the three staircase lines
            g = greeks.copy()
            m_arr = g["fixings_done"].astype(int)
            rem_arr = g["fixings_left"].astype(int)
            frac = g["unfixed_frac"].astype(float)
            running = g["running_avg"].astype(float)
            s_m = np.where(m_arr > 0, running * m_arr, 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                k_star = np.where(
                    rem_arr > 0,
                    (n * K - s_m) / rem_arr,
                    np.nan,
                )
            t_rem = bleed["T"] * frac
            calc = pd.DataFrame(
                {
                    "m (fixings accrued)": m_arr,
                    "n−m (left)": rem_arr,
                    "(n−m)/n": frac,
                    "F (spot)": g["spot"].astype(float),
                    "Ā_m (running avg)": running,
                    "S_m = m·Ā_m": s_m,
                    "T_rem (yr)": t_rem,
                    "K* = (nK−S_m)/(n−m)": k_star,
                    "Δ₀ (Asian @ m=0)": delta0,
                    "Rule: Δ₀×(n−m)/n": delta0 * frac,
                    "Asian live Δ (model)": g["asian_delta"].astype(float),
                    "Black-76 Δ (no bleed)": g["vanilla_delta"].astype(float),
                }
            )
            st.markdown(
                "#### Intermediate calculations (staircase lines)\n\n"
                "Each row is one step on the plot: "
                "**Rule** = Δ₀ × (n−m)/n · "
                "**Asian live Δ** = model mid-window delta · "
                "**Black-76 Δ** = vanilla delta on the same F and T_rem."
            )
            st.dataframe(
                calc.style.format(
                    {
                        "(n−m)/n": "{:.3f}",
                        "F (spot)": "{:.3f}",
                        "Ā_m (running avg)": "{:.3f}",
                        "S_m = m·Ā_m": "{:.3f}",
                        "T_rem (yr)": "{:.4f}",
                        "K* = (nK−S_m)/(n−m)": "{:.3f}",
                        "Δ₀ (Asian @ m=0)": "{:.4f}",
                        "Rule: Δ₀×(n−m)/n": "{:.4f}",
                        "Asian live Δ (model)": "{:.4f}",
                        "Black-76 Δ (no bleed)": "{:.4f}",
                    },
                    na_rep="—",
                ),
                use_container_width=True,
                hide_index=True,
                height=min(420, 38 + 28 * len(calc)),
            )
            st.markdown(_delta_calc_formulas_md())

    # ── 4. Gamma & Vega ───────────────────────────────────────────
    with tabs[3]:
        st.markdown(
            r"""
### Optionality only exists in the unfixed tail

Fixed fixings are **locked — no optionality**. As the window progresses, the residual
option gets shorter-dated: **gamma and vega compress**. Late vol shocks move Asians
far less than Black-76 vanillas.

Pick a historical month — fixings $n$ and vol $\sigma$ come from that path (same as
Delta Bleed). The APO expires on the **last fixing day** of the month.
            """
        )
        gv = _month_history_inputs("gv")
        if gv is not None:
            pid, p, lab = gv["pid"], gv["p"], gv["lab"]
            w, n, sigma = gv["w"], gv["n"], gv["sigma"]
            greeks = gv["greeks"]
            F, K = gv["F"], gv["K"]
            expiry_g = _option_expiry_from_window(w)

            fig_u = go.Figure()
            fig_u.add_trace(
                go.Scatter(
                    x=w.index,
                    y=w.values,
                    name=f"{pid} underlying",
                    line=dict(color=p.color, width=2.5),
                    mode="lines+markers",
                    marker=dict(size=5),
                )
            )
            fig_u.update_layout(
                title=f"{pid} {lab} — underlying (γ / ν window)",
                height=360,
                legend=PLOTLY_LEGEND_BELOW,
                yaxis_title=p.unit,
                margin=dict(b=80),
            )
            st.plotly_chart(fig_u, use_container_width=True)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Fixings n (from month)", f"{n}")
            m2.metric("Vol σ (from history)", f"{sigma:.1%}", gv["vol_note"])
            m3.metric("F (month start)", f"{F:.3f}")
            m4.metric("K (ATM vs start)", f"{K:.3f}")
            st.caption(
                f"Option book: **{gv['side']} {gv['cp']}** "
                f"(γ / ν signed for that position; short = −1 × long unit)."
            )
            st.markdown(
                rf"{_option_expiry_md(lab, expiry_g)} "
                rf"Asian APO (and Black-76 comparison) expire on that date. "
                rf"{n} business-day fixes "
                rf"({w.index.min().date()} → {w.index.max().date()}). "
                rf"$\sigma = {100.0 * sigma:.1f}\%$ via {gv['vol_note']}; "
                rf"$T = n/252 = {gv['T']:.4f}$ years."
            )

            m_gv = st.slider(
                "Fixings accrued",
                0,
                int(n),
                int(n // 2),
                key="gv_m",
            )
            st.plotly_chart(_fixed_unfixed_blocks(n, m_gv), use_container_width=True)

            x = greeks["fixings_done"]
            g_col, v_col = st.columns(2)

            fig_g = go.Figure()
            fig_g.add_trace(
                go.Scatter(
                    x=x,
                    y=greeks["asian_gamma"],
                    name="Asian Γ",
                    line=dict(color=COLOR_ASIAN, width=2.5),
                )
            )
            fig_g.add_trace(
                go.Scatter(
                    x=x,
                    y=greeks["vanilla_gamma"],
                    name="Black-76 Γ",
                    line=dict(color=COLOR_VAN, width=2, dash="dot"),
                )
            )
            fig_g.add_vline(x=m_gv, line_dash="dash", line_color=COLOR_MUTED)
            fig_g.update_layout(
                title="Gamma compresses",
                xaxis_title="Fixings accrued",
                yaxis_title="Γ",
                height=400,
                legend=PLOTLY_LEGEND_BELOW,
                margin=dict(b=80, t=50),
            )
            g_col.plotly_chart(fig_g, use_container_width=True)

            fig_v = go.Figure()
            fig_v.add_trace(
                go.Scatter(
                    x=x,
                    y=greeks["asian_vega"],
                    name="Asian ν",
                    line=dict(color=COLOR_ASIAN, width=2.5),
                )
            )
            fig_v.add_trace(
                go.Scatter(
                    x=x,
                    y=greeks["vanilla_vega"],
                    name="Black-76 ν",
                    line=dict(color=COLOR_VAN, width=2, dash="dot"),
                )
            )
            fig_v.add_vline(x=m_gv, line_dash="dash", line_color=COLOR_MUTED)
            fig_v.update_layout(
                title="Vega compresses",
                xaxis_title="Fixings accrued",
                yaxis_title="ν",
                height=400,
                legend=PLOTLY_LEGEND_BELOW,
                margin=dict(b=80, t=50),
            )
            v_col.plotly_chart(fig_v, use_container_width=True)

            row = greeks.iloc[m_gv]
            g0, v0 = float(greeks.iloc[0]["asian_gamma"]), float(greeks.iloc[0]["asian_vega"])
            g_pct = 100.0 * float(row["asian_gamma"]) / g0 if abs(g0) > 1e-12 else 0.0
            v_pct = 100.0 * float(row["asian_vega"]) / v0 if abs(v0) > 1e-12 else 0.0
            st.warning(
                f"At {m_gv}/{n} fixings (expiry {expiry_g.date().isoformat()}): "
                f"Asian γ is {g_pct:.0f}% of start "
                f"and ν is {v_pct:.0f}% of start "
                f"(Black-76 γ still {row['vanilla_gamma']:.4f}). "
                "Do not mark the residual like a full vanilla."
            )

            # Intermediate calcs → gamma & vega plot lines
            g = greeks.copy()
            m_arr = g["fixings_done"].astype(int)
            rem_arr = g["fixings_left"].astype(int)
            frac = g["unfixed_frac"].astype(float)
            running = g["running_avg"].astype(float)
            s_m = np.where(m_arr > 0, running * m_arr, 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                k_star = np.where(
                    rem_arr > 0,
                    (n * K - s_m) / rem_arr,
                    np.nan,
                )
            t_rem = gv["T"] * frac
            asian_g = g["asian_gamma"].astype(float)
            van_g = g["vanilla_gamma"].astype(float)
            asian_v = g["asian_vega"].astype(float)
            van_v = g["vanilla_vega"].astype(float)
            shared = {
                "m (fixings accrued)": m_arr,
                "n−m (left)": rem_arr,
                "(n−m)/n": frac,
                "F (spot)": g["spot"].astype(float),
                "Ā_m (running avg)": running,
                "S_m = m·Ā_m": s_m,
                "T_rem (yr)": t_rem,
                "K* = (nK−S_m)/(n−m)": k_star,
            }
            calc_g = pd.DataFrame(
                {
                    **shared,
                    "Asian Γ (model)": asian_g,
                    "Black-76 Γ": van_g,
                    "Asian Γ / Γ₀ (%)": np.where(
                        abs(g0) > 1e-12, 100.0 * asian_g / g0, np.nan
                    ),
                }
            )
            calc_v = pd.DataFrame(
                {
                    **shared,
                    "Asian ν (model)": asian_v,
                    "Black-76 ν": van_v,
                    "Asian ν / ν₀ (%)": np.where(
                        abs(v0) > 1e-12, 100.0 * asian_v / v0, np.nan
                    ),
                }
            )
            fmt_shared = {
                "(n−m)/n": "{:.3f}",
                "F (spot)": "{:.3f}",
                "Ā_m (running avg)": "{:.3f}",
                "S_m = m·Ā_m": "{:.3f}",
                "T_rem (yr)": "{:.4f}",
                "K* = (nK−S_m)/(n−m)": "{:.3f}",
            }
            tbl_h = min(420, 38 + 28 * len(calc_g))
            st.markdown(
                "#### Intermediate calculations — Gamma plot\n\n"
                "Each row is one step on **Gamma compresses**: "
                "**Asian Γ** = mid-window FD ∂²C/∂F² · "
                "**Black-76 Γ** = closed-form on the same F and T_rem."
            )
            st.dataframe(
                calc_g.style.format(
                    {
                        **fmt_shared,
                        "Asian Γ (model)": "{:.5f}",
                        "Black-76 Γ": "{:.5f}",
                        "Asian Γ / Γ₀ (%)": "{:.1f}",
                    },
                    na_rep="—",
                ),
                use_container_width=True,
                hide_index=True,
                height=tbl_h,
            )
            st.markdown(_gamma_calc_formulas_md())
            st.markdown(
                "#### Intermediate calculations — Vega plot\n\n"
                "Each row is one step on **Vega compresses**: "
                "**Asian ν** = mid-window FD ∂C/∂σ (per 1.0 vol) · "
                "**Black-76 ν** = closed-form on the same F and T_rem."
            )
            st.dataframe(
                calc_v.style.format(
                    {
                        **fmt_shared,
                        "Asian ν (model)": "{:.4f}",
                        "Black-76 ν": "{:.4f}",
                        "Asian ν / ν₀ (%)": "{:.1f}",
                    },
                    na_rep="—",
                ),
                use_container_width=True,
                hide_index=True,
                height=tbl_h,
            )
            st.markdown(_vega_calc_formulas_md())

    # ── 5. Hedging Implication ────────────────────────────────────
    with tabs[4]:
        st.markdown(
            r"""
### Fixings accrue → delta falls → hedge must reduce

| Step | What happens |
|------|----------------|
| 1. Fixings accrue | Average locks |
| 2. Delta falls | Live Δ declines mechanically |
| 3. Hedge reduces | Unwind futures **in line with fixings** |

Keeping a **full static hedge** creates unintended directional exposure.
Risk drift is largest near the end of the window.

Pick a historical month — fixings $n$ and vol $\sigma$ come from that path (same as
Delta Bleed / Gamma & Vega). No manual $n$ or $\sigma$ sliders.
            """
        )
        hedge = _month_history_inputs("hedge")
        if hedge is not None:
            pid, p, lab = hedge["pid"], hedge["p"], hedge["lab"]
            w, n, sigma = hedge["w"], hedge["n"], hedge["sigma"]
            greeks, delta0 = hedge["greeks"], hedge["delta0"]
            F, K = hedge["F"], hedge["K"]
            expiry_h = _option_expiry_from_window(w)

            fig_u = go.Figure()
            fig_u.add_trace(
                go.Scatter(
                    x=w.index,
                    y=w.values,
                    name=f"{pid} underlying",
                    line=dict(color=p.color, width=2.5),
                    mode="lines+markers",
                    marker=dict(size=5),
                )
            )
            fig_u.update_layout(
                title=f"{pid} {lab} — underlying (hedge residual window)",
                height=360,
                legend=PLOTLY_LEGEND_BELOW,
                yaxis_title=p.unit,
                margin=dict(b=80),
            )
            st.plotly_chart(fig_u, use_container_width=True)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Fixings n (from month)", f"{n}")
            m2.metric("Vol σ (from history)", f"{sigma:.1%}", hedge["vol_note"])
            m3.metric("F (month start)", f"{F:.3f}")
            m4.metric("K (ATM vs start)", f"{K:.3f}")
            st.caption(
                f"Option book: **{hedge['side']} {hedge['cp']}** "
                f"(target hedge / residual signed for that position; short = −1 × long unit)."
            )
            st.markdown(
                rf"{_option_expiry_md(lab, expiry_h)} "
                rf"Hedge residual path uses this expiry. "
                rf"{n} business-day fixes "
                rf"({w.index.min().date()} → {w.index.max().date()}). "
                rf"$\sigma = {100.0 * sigma:.1f}\%$ via {hedge['vol_note']}; "
                rf"$T = n/252 = {hedge['T']:.4f}$ years."
            )

            m_h = st.slider(
                "Fixings accrued",
                0,
                int(n),
                int(n * 0.75),
                key="hedge_m",
            )
            row = greeks.iloc[m_h]
            residual = delta0 - float(row["asian_delta"])
            h1, h2, h3 = st.columns(3)
            h1.metric("Target hedge (live Δ)", f"{row['asian_delta']:.3f}")
            h2.metric("If you still hold Δ₀", f"{delta0:.3f}")
            h3.metric("Unintended residual", f"{residual:+.3f}", "largest late in window")

            st.info(
                r"""
**Why “Residual if you unwind with fixings” is always 0.**  
Residual = futures you hold − live Asian target Δ.

| Strategy | What you hold | Residual |
|----------|---------------|----------|
| Keep full day-one hedge | Δ₀ all month | Δ₀ − Δ_live (grows as fixings accrue) |
| Unwind with fixings | always match Δ_live | Δ_live − Δ_live = **0** |

The dashed line is the **reference** (perfect fixing-by-fixing unwind). The filled
line is the **leak** from a static full hedge. Green **Asian live Δ** is the hedge
you should hold.
                """
            )
            st.plotly_chart(_hedge_residual_fig(greeks, delta0), use_container_width=True)
            st.error(
                f"Late window ({m_h}/{n}): residual from a static full hedge ≈ **{residual:+.2f}** "
                "futures delta you no longer want. That is the slow leak from vanilla intuition."
            )

            g = greeks.copy()
            m_arr = g["fixings_done"].astype(int)
            rem_arr = g["fixings_left"].astype(int)
            frac = g["unfixed_frac"].astype(float)
            running = g["running_avg"].astype(float)
            s_m = np.where(m_arr > 0, running * m_arr, 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                k_star = np.where(
                    rem_arr > 0,
                    (n * K - s_m) / rem_arr,
                    np.nan,
                )
            t_rem = hedge["T"] * frac
            live = g["asian_delta"].astype(float)
            calc_h = pd.DataFrame(
                {
                    "m (fixings accrued)": m_arr,
                    "n−m (left)": rem_arr,
                    "(n−m)/n": frac,
                    "F (spot)": g["spot"].astype(float),
                    "Ā_m (running avg)": running,
                    "S_m = m·Ā_m": s_m,
                    "T_rem (yr)": t_rem,
                    "K* = (nK−S_m)/(n−m)": k_star,
                    "Δ₀ (Asian @ m=0)": delta0,
                    "Asian live Δ (target)": live,
                    "Static residual: Δ₀−Δ_live": delta0 - live,
                    "Unwind residual": 0.0,
                }
            )
            st.markdown(
                "#### Intermediate calculations (hedge residual lines)\n\n"
                "Each row is one step on the plot: "
                "**Asian live Δ** = target hedge · "
                "**Static residual** = Δ₀ − Δ_live · "
                "**Unwind residual** = 0 (tracks live delta)."
            )
            st.dataframe(
                calc_h.style.format(
                    {
                        "(n−m)/n": "{:.3f}",
                        "F (spot)": "{:.3f}",
                        "Ā_m (running avg)": "{:.3f}",
                        "S_m = m·Ā_m": "{:.3f}",
                        "T_rem (yr)": "{:.4f}",
                        "K* = (nK−S_m)/(n−m)": "{:.3f}",
                        "Δ₀ (Asian @ m=0)": "{:.4f}",
                        "Asian live Δ (target)": "{:.4f}",
                        "Static residual: Δ₀−Δ_live": "{:+.4f}",
                        "Unwind residual": "{:.4f}",
                    },
                    na_rep="—",
                ),
                use_container_width=True,
                hide_index=True,
                height=min(420, 38 + 28 * len(calc_h)),
            )
            st.markdown(_hedge_calc_formulas_md())

    # ── 6. Pricing Edge ───────────────────────────────────────────
    with tabs[5]:
        st.markdown(
            r"""
### Averaging lowers effective vol — Asians are cheaper than vanillas

Rule of thumb: a **full-life average** cuts vol by about $\sqrt{3}$
($\sigma_{\mathrm{eff}}\approx\sigma/\sqrt{3}\approx 0.577\,\sigma$).

Lower effective vol → lower premium → better for budget-conscious hedges.
The mid-window residual is **not** a Black-76 vanilla — marking it that way overvalues.
            """
        )
        px_mode = st.radio(
            "Input mode",
            ["Manual", "From year–month history"],
            horizontal=True,
            key="px_mode",
            help="Manual: set F, n, σ, window yourself. "
            "Year–month: F, n, σ, T, expiry from EIA/FRED month path.",
        )
        vol_note = "manual σ"

        if px_mode == "Manual":
            c0, c1, c2, c3, c4 = st.columns(5)
            pid = c0.selectbox("Product", list(PRODUCTS.keys()), index=0, key="px_pid")
            p = PRODUCTS[pid]
            s = series_map[pid].dropna()
            F_default = float(s.iloc[-1])
            rv = realized_vol(s, 21).dropna()
            vol_default = float(rv.iloc[-1]) if not rv.empty else p.default_vol

            F = c1.number_input(
                f"Forward F ({p.unit})",
                value=round(F_default, 3),
                format="%.3f",
                key="px_F",
            )
            moneyness = c2.slider(
                "Strike moneyness K/F", 0.80, 1.20, 1.0, 0.01, key="px_mny"
            )
            K = F * moneyness
            c2.caption(f"K = {_fmt_money(K, p.unit)}")
            cp = c3.selectbox("Call / put", ["call", "put"], index=0, key="px_cp")
            side = c4.selectbox("Position", ["long", "short"], index=0, key="px_side")
            pos = 1.0 if side == "long" else -1.0

            d1, d2, d3, d4 = st.columns(4)
            days = d1.slider(
                "Calendar days in averaging window", 5, 90, 30, key="px_days"
            )
            n_fix = d2.slider("Number of fixings n", 5, 31, 21, key="px_n")
            sigma = d3.slider(
                "Vol σ (decimal)",
                0.10,
                1.50,
                float(np.clip(vol_default, 0.10, 1.50)),
                0.01,
                key="px_sig",
            )
            r = d4.number_input(
                "Rate r", value=0.0, step=0.005, format="%.3f", key="px_r"
            )
            T = days / DAYS_PER_YEAR
            asof = pd.Timestamp.today().normalize()
            expiry_px = asof + pd.Timedelta(days=int(days))
            st.markdown(
                f"Valuation date **{asof.date().isoformat()}**. "
                f"**{side} {cp}**. "
                f"**Black-76**, **arithmetic Asian**, and **geometric Asian** all expire "
                f"**{expiry_px.date().isoformat()}** "
                f"({days} calendar days; averaging window ends on expiry). "
                f"Short = −1 × long unit premium and greeks."
            )
        else:
            c0, c1, c2, c3 = st.columns(4)
            pid = c0.selectbox(
                "Product", list(PRODUCTS.keys()), index=0, key="px_hist_pid"
            )
            p = PRODUCTS[pid]
            s = series_map[pid].dropna()
            months = available_months(s)
            if not months:
                st.warning("No history for this product.")
                st.stop()
            month_labels = [f"{y}-{m:02d}" for y, m in months]
            lab = c1.selectbox(
                "Month",
                month_labels[::-1],
                index=min(1, len(month_labels) - 1),
                key="px_hist_month",
            )
            cp = c2.selectbox(
                "Call / put", ["call", "put"], index=0, key="px_hist_cp"
            )
            side = c3.selectbox(
                "Position", ["long", "short"], index=0, key="px_hist_side"
            )
            pos = 1.0 if side == "long" else -1.0

            y, mo = map(int, lab.split("-"))
            w = month_window(s, y, mo)
            if len(w) < 3:
                st.warning(
                    f"Not enough fixings in {lab} ({len(w)}). Pick another month."
                )
                st.stop()

            n_fix = int(len(w))
            rets = (
                np.log(w.astype(float) / w.astype(float).shift(1))
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
            )
            if len(rets) >= 2 and float(rets.std()) > 1e-12:
                sigma = float(np.clip(rets.std() * np.sqrt(252.0), 0.05, 2.5))
                vol_note = f"month realized vol ({len(rets)} returns)"
            else:
                prior = s.loc[s.index < w.index.min()].tail(40)
                rv = realized_vol(prior, 21).dropna()
                sigma = float(rv.iloc[-1]) if not rv.empty else float(p.default_vol)
                sigma = float(np.clip(sigma, 0.05, 2.5))
                vol_note = "trailing 21d RV into month start (month too short)"

            F = float(w.iloc[0])
            T = max(n_fix / 252.0, 1.0 / 252.0)
            expiry_px = _option_expiry_from_window(w)
            asof = pd.Timestamp(w.index.min()).normalize()

            e0, e1, e2, e3 = st.columns(4)
            moneyness = e0.slider(
                "Strike moneyness K/F", 0.80, 1.20, 1.0, 0.01, key="px_hist_mny"
            )
            K = F * moneyness
            e0.caption(f"K = {_fmt_money(K, p.unit)} (F = month-start)")
            r = e1.number_input(
                "Rate r", value=0.0, step=0.005, format="%.3f", key="px_hist_r"
            )
            e2.metric("F (from month start)", f"{F:.3f}")
            e3.metric("n / σ (from history)", f"{n_fix} / {sigma:.1%}", vol_note)

            st.markdown(
                rf"{_option_expiry_md(lab, expiry_px)} "
                rf"Valuation as of month start **{asof.date().isoformat()}**. "
                rf"**{side} {cp}**. "
                rf"Derived: $F$ = first fixing, $n={n_fix}$, "
                rf"$T=n/252={T:.4f}$, $\sigma={100.0 * sigma:.1f}\%$ ({vol_note}). "
                rf"Still adjustable: moneyness, call/put, long/short, $r$. "
                rf"Short = −1 × long unit premium and greeks."
            )

            fig_u = go.Figure()
            fig_u.add_trace(
                go.Scatter(
                    x=w.index,
                    y=w.values,
                    name=f"{pid} underlying",
                    line=dict(color=p.color, width=2.5),
                    mode="lines+markers",
                    marker=dict(size=5),
                )
            )
            fig_u.update_layout(
                title=f"{pid} {lab} — month path (pricing inputs)",
                height=300,
                legend=PLOTLY_LEGEND_BELOW,
                yaxis_title=p.unit,
                margin=dict(b=80),
            )
            st.plotly_chart(fig_u, use_container_width=True)

        sig_eff = effective_vol_rule_of_thumb(sigma, n_fix)
        e1, e2, e3 = st.columns(3)
        e1.metric(
            "Vanilla σ",
            f"{sigma:.3f}",
            vol_note if px_mode != "Manual" else None,
        )
        e2.metric("σ_eff (rule of thumb)", f"{sig_eff:.3f}", f"{sig_eff / sigma:.3f} × σ")
        e3.metric("1 / √3 benchmark", f"{1 / np.sqrt(3):.3f}", "full-life continuous limit")

        cmp = compare_models(F, K, T, sigma, n_fixings=n_fix, r=r, cp=cp)
        for col in ("Price", "Delta", "Gamma", "Vega (per 1.0 σ)"):
            cmp[col] = cmp[col] * pos
        st.subheader(
            f"Asian vs Black-76 — {side} {cp} · same F, K, T, σ · "
            f"expiry {expiry_px.date().isoformat()}"
        )
        st.dataframe(
            cmp.style.format(
                {
                    "Price": "{:.4f}",
                    "vs Black-76 %": "{:+.1f}",
                    "σ_eff": "{:.4f}",
                    "σ_eff / σ": "{:.3f}",
                    "Delta": "{:.3f}",
                    "Gamma": "{:.5f}",
                    "Vega (per 1.0 σ)": "{:.4f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        van = black76(F, K, T, sigma, r=r, cp=cp)
        asn = arithmetic_asian(F, K, T, sigma, n_fixings=n_fix, r=r, cp=cp)
        geo = geometric_asian(F, K, T, sigma, n_fixings=n_fix, r=r, cp=cp)
        van_px, asn_px, geo_px = pos * van.price, pos * asn.price, pos * geo.price
        exp_s = expiry_px.date().isoformat()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"Black-76 · {side} · exp {exp_s}", f"{van_px:.4f}")
        m2.metric(
            f"Arithmetic Asian · {side} · exp {exp_s}",
            f"{asn_px:.4f}",
            f"{(asn.price / van.price - 1) * 100:+.1f}%" if abs(van.price) > 1e-12 else "—",
        )
        m3.metric(
            f"Geometric Asian · {side} · exp {exp_s}",
            f"{geo_px:.4f}",
            f"{(geo.price / van.price - 1) * 100:+.1f}%" if abs(van.price) > 1e-12 else "—",
        )
        m4.metric(
            "Pricing edge (discount)",
            f"{(1 - asn.price / van.price) * 100:.1f}%" if abs(van.price) > 1e-12 else "—",
            "cheaper than vanilla (|long| premium)",
        )

        # Three-way comparison cards matching the cover's "lower vol / lower premium / not a vanilla"
        st.markdown(
            """
| Asian vs vanilla | What it means |
|------------------|---------------|
| **Lower effective vol** | Averaging damps the distribution (~σ/√3 full window) |
| **Lower premium** | Same strike costs less — budget-friendly commercial hedge |
| **Residual ≠ vanilla** | Mid-window remainder is still an average-price option |
            """
        )

        grid = premium_ratio_grid(F, T, sigma, n_fix, cp=cp)
        px_col, ratio_col = st.columns(2)

        fig_px = go.Figure()
        fig_px.add_trace(
            go.Scatter(
                x=grid["moneyness"],
                y=grid["black76"],
                name="Black-76",
                line=dict(color=COLOR_VAN, width=2.5),
            )
        )
        fig_px.add_trace(
            go.Scatter(
                x=grid["moneyness"],
                y=grid["asian"],
                name="Arithmetic Asian",
                line=dict(color=COLOR_ASIAN, width=2.5),
            )
        )
        fig_px.update_layout(
            title="Premium by strike",
            xaxis_title="K / F",
            yaxis_title=f"Premium ({p.unit})",
            height=400,
            legend=PLOTLY_LEGEND_BELOW,
            margin=dict(t=50, b=80),
        )
        px_col.plotly_chart(fig_px, use_container_width=True)

        fig_ratio = go.Figure()
        fig_ratio.add_trace(
            go.Scatter(
                x=grid["moneyness"],
                y=grid["asian_over_black76"],
                name="Asian ÷ Black-76",
                line=dict(color=COLOR_GEO, width=2.5),
            )
        )
        fig_ratio.add_hline(y=1.0, line_dash="dot", line_color=COLOR_MUTED)
        fig_ratio.update_layout(
            title="Pricing edge: Asian premium ÷ Black-76 (vs K/F)",
            xaxis_title="K / F",
            yaxis_title="Asian ÷ Black-76",
            height=400,
            legend=PLOTLY_LEGEND_BELOW,
            margin=dict(t=50, b=80),
        )
        ratio_col.plotly_chart(fig_ratio, use_container_width=True)

    st.divider()
    st.markdown(f"*{QUOTE}*")
    st.caption(
        "Demo only — not trading advice. Arithmetic Asians via moment matching. "
        "Data: FRED/EIA daily spots."
    )


if __name__ == "__main__":
    main()
