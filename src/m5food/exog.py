"""Outside variables (exogenous features) for the 30 store x dept FOODS series.

Small functions only. Every function returns a DataFrame indexed by date, one column per feature.
Calendar features are known in advance. Price and stock-out features are not (see KNOWN_AHEAD).
"""
import numpy as np
import pandas as pd

STATES = ["CA", "TX", "WI"]


def _clean(name: str) -> str:
    return name.lower().replace("'", "").replace(" ", "_").replace("-", "_")


# ---------- calendar: same for every series ----------

def event_dummies(cal: pd.DataFrame, min_count: int = 4) -> pd.DataFrame:
    """One 0/1 column per named event (event_name_1 or _2) that happens at least min_count times."""
    names = pd.concat([cal.event_name_1, cal.event_name_2]).dropna()
    keep = names.value_counts()[lambda s: s >= min_count].index
    out = {f"ev_{_clean(n)}": ((cal.event_name_1 == n) | (cal.event_name_2 == n)).astype(int) for n in sorted(keep)}
    return pd.DataFrame(out).set_axis(cal.date)


def event_type_dummies(cal: pd.DataFrame) -> pd.DataFrame:
    """4 event types (Cultural, National, Religious, Sporting). Base level = no event. Plus any-event flag."""
    types = sorted(pd.concat([cal.event_type_1, cal.event_type_2]).dropna().unique())
    out = {f"type_{t.lower()}": ((cal.event_type_1 == t) | (cal.event_type_2 == t)).astype(int) for t in types}
    out = pd.DataFrame(out).set_axis(cal.date)
    out["any_event"] = out.max(axis=1)
    return out


def event_windows(cal: pd.DataFrame, cap: int = 30) -> pd.DataFrame:
    """Day before / after an event, event within +/-3 days, days since last and until next event (capped).
    'until next' and 'day before' are LEADS: an extension beyond the book."""
    ev = cal.event_name_1.notna().to_numpy()
    pos = np.arange(len(ev))
    ev_pos = pos[ev]
    since = np.array([p - ev_pos[ev_pos <= p].max() if (ev_pos <= p).any() else cap for p in pos])
    until = np.array([ev_pos[ev_pos >= p].min() - p if (ev_pos >= p).any() else cap for p in pos])
    out = pd.DataFrame({
        "day_after_event": np.r_[0, ev[:-1]].astype(int),
        "day_before_event_LEAD": np.r_[ev[1:], 0].astype(int),
        "event_pm3_LEAD": (np.minimum(since, until) <= 3).astype(int),
        "days_since_event": np.minimum(since, cap),
        "days_until_event_LEAD": np.minimum(until, cap),
    }, index=cal.date)
    for t in sorted(cal.event_type_1.dropna().unique()):
        is_t = (cal.event_type_1 == t).astype(int)
        out[f"{t.lower()}_pm3_LEAD"] = is_t.rolling(7, center=True, min_periods=1).max().astype(int).to_numpy()
    return out


def holiday_specifics(cal: pd.DataFrame) -> pd.DataFrame:
    """Hand-made holiday windows. Weeks that end on the holiday look ahead: marked LEAD.
    Single-day flags (Christmas closure, Super Bowl, 4 July, Ramadan start) are already event dummies: not repeated."""
    d = cal.set_index("date")
    def on(n):                   # exact event name, in either event column
        return ((d.event_name_1 == n) | (d.event_name_2 == n)).astype(int)
    def week_before(n):          # the 7 days ending on the event day
        return on(n)[::-1].rolling(7, min_periods=1).max()[::-1].astype(int)
    memorial = on("MemorialDay")
    out = pd.DataFrame({
        "easter_week_LEAD": week_before("Easter"),
        "thanksgiving_week_LEAD": week_before("Thanksgiving"),
        "memorial_weekend_LEAD": (memorial | memorial.shift(-1, fill_value=0) | memorial.shift(-2, fill_value=0)).astype(int),
        "ramadan_30d": on("Ramadan starts").rolling(30, min_periods=1).max().astype(int),
    }, index=d.index)
    return out


def day_of_month(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Day-of-month buckets (6 levels, 5 dummies; base = day 26 to month end) and payday proxies."""
    dom = dates.day
    bucket = pd.cut(dom, [0, 5, 10, 15, 20, 25, 31], labels=["1_5", "6_10", "11_15", "16_20", "21_25", "26_end"])
    out = pd.get_dummies(bucket, prefix="dom", dtype=int).drop(columns="dom_26_end")
    out.index = dates
    last = dates.is_month_end
    out["payday_1st"] = (dom == 1).astype(int)
    out["payday_15th"] = (dom == 15).astype(int)
    out["month_last_day"] = last.astype(int)
    wom = (dom - 1) // 7 + 1                                     # week of month 1..5, base = week 1
    for w in range(2, 6):
        out[f"week_of_month_{w}"] = (wom == w).astype(int)
    weekend = dates.dayofweek >= 5
    out["payday_weekend"] = (weekend & np.isin(dom, [1, 2, 3, 15, 16, 17])).astype(int)
    return out


def month_dummies(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """11 dummies, base = January."""
    out = pd.get_dummies(pd.Categorical(dates.month, categories=range(1, 13)), prefix="month", dtype=int)
    out.index = dates
    return out.drop(columns="month_1")


def fourier(dates: pd.DatetimeIndex, k: int) -> pd.DataFrame:
    """k sine/cosine pairs of day of year (period 365.25 days). Book 10.5."""
    t = dates.dayofyear.to_numpy()
    out = {}
    for j in range(1, k + 1):
        out[f"sin{j}_K{k}"] = np.sin(2 * np.pi * j * t / 365.25)
        out[f"cos{j}_K{k}"] = np.cos(2 * np.pi * j * t / 365.25)
    return pd.DataFrame(out, index=dates)


def trend(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Linear trend in years from the first day. Book 7.7."""
    return pd.DataFrame({"trend_years": (dates - dates[0]).days / 365.25}, index=dates)


# ---------- SNAP: one set per state ----------

def snap_features(cal: pd.DataFrame, state: str) -> pd.DataFrame:
    """SNAP flag, position inside the monthly window, first/last day, days since start, lags 1 and 2."""
    s = cal.set_index("date")[f"snap_{state}"].astype(int)
    start = (s == 1) & (s.shift(1, fill_value=0) == 0)
    window_id = start.cumsum()
    day_no = s.groupby(window_id).cumsum() * s
    since = s.index.to_series().groupby(window_id).transform(lambda x: (x - x.iloc[0]).dt.days)
    since = since.where(window_id > 0, 99).clip(upper=31)
    return pd.DataFrame({
        "snap": s,
        "snap_day_no": day_no,
        "snap_first": start.astype(int),
        "snap_last_LEAD": ((s == 1) & (s.shift(-1, fill_value=0) == 0)).astype(int),
        "days_since_snap_start": since,
        "snap_lag1": s.shift(1, fill_value=0),
        "snap_lag2": s.shift(2, fill_value=0),
    })


# ---------- price and stock-out: one set per store x dept ----------

def price_features(prices: pd.DataFrame, sales: pd.DataFrame, cal: pd.DataFrame, weight_days: list[str]) -> dict:
    """Weekly price features, sales-weighted up to store x dept, then spread to days.
    Weight of an item = its units in weight_days (the last training year), so the weights use no test data.
    Returns {(store_id, dept_id): DataFrame by date}."""
    p = prices.sort_values(["store_id", "item_id", "wm_yr_wk"]).copy()
    g = p.groupby(["store_id", "item_id"]).sell_price
    p["median_52w"] = g.transform(lambda x: x.rolling(52, min_periods=4).median())
    p["rel_price"] = np.log(p.sell_price / p.median_52w)
    p["chg_vs_last_week"] = np.log(p.sell_price / g.shift(1))
    p["drop_10pct"] = (p.sell_price <= 0.9 * g.shift(1)).astype(int)
    p["on_sale"] = (p.sell_price <= 0.9 * p.median_52w).astype(int)
    w = sales.set_index(["store_id", "item_id"])[weight_days].sum(axis=1).rename("w")
    p = p.join(w, on=["store_id", "item_id"])
    p["dept_id"] = p.item_id.str.rsplit("_", n=1).str[0]
    p = p[p.w > 0]

    def wavg(df, col):
        ok = df[col].notna()
        return (df.loc[ok, col] * df.loc[ok, "w"]).sum() / df.loc[ok, "w"].sum()
    weekly = p.groupby(["store_id", "dept_id", "wm_yr_wk"]).apply(lambda df: pd.Series({
        "price_index_LOGREL": wavg(df, "rel_price"),
        "price_chg_vs_last_week": wavg(df, "chg_vs_last_week"),
        "share_items_drop_10pct": df.drop_10pct.mean(),
        "n_items_on_sale": df.on_sale.sum(),
    }), include_groups=False)
    day_week = cal.set_index("date").wm_yr_wk
    out = {}
    for (store, dept), wk in weekly.groupby(level=[0, 1]):
        wk = wk.droplevel([0, 1])
        out[(store, dept)] = wk.reindex(day_week.to_numpy()).set_axis(day_week.index).ffill().fillna(0)
    return out


def stockout_share(sales: pd.DataFrame, days: list[str], dates: pd.DatetimeIndex, lag: int) -> dict:
    """Share of items with 0 units per store x dept per day, shifted by `lag` days.
    Only lag >= horizon is known for every forecast day. Returns {(store_id, dept_id): Series}."""
    zero = (sales[days] == 0).groupby([sales.store_id, sales.dept_id]).mean().T.set_axis(dates)
    return {k: zero[k].shift(lag).rename(f"stockout_share_lag{lag}") for k in zero.columns}


# ---------- what is known on the forecast days ----------

KNOWN_AHEAD = {
    "calendar (events, SNAP, day of month, month, Fourier, trend)": "yes, fixed in the calendar",
    "price": "no: scenario. We plug in the real test prices, which a live forecast would not have",
    "stock-out share, lag 28": "yes, past data only (lag >= 28 days covers the whole horizon)",
    "stock-out share, lag 7": "only for the first 7 forecast days",
}


def vif(x: pd.DataFrame) -> pd.Series:
    """Variance inflation factor per column (book 7.8). Above 10 = strong overlap with the others."""
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    x = x.dropna().astype(float)
    x = x.loc[:, x.std() > 0]
    xc = np.column_stack([np.ones(len(x)), x.to_numpy()])
    out = pd.Series([variance_inflation_factor(xc, i + 1) for i in range(x.shape[1])], index=x.columns)
    return out.where(out < 1e6, np.inf)            # exact overlap: one column is a sum of others


def level_shift(y: pd.Series, half_window_weeks: int = 26, edge_weeks: int = 26) -> tuple:
    """Simple change-point check on weekly means: the week where the 26-week mean after
    differs most from the 26-week mean before (scaled by the pooled std). Returns (date, score, % change)."""
    wk = y.resample("W").mean()
    h = half_window_weeks
    best = (None, 0.0, 0.0)
    for i in range(max(h, edge_weeks), len(wk) - h):
        before, after = wk.iloc[i - h:i], wk.iloc[i:i + h]
        score = abs(after.mean() - before.mean()) / np.sqrt((before.var() + after.var()) / 2)
        if score > best[1]:
            best = (wk.index[i], score, (after.mean() / before.mean() - 1) * 100)
    return best


# ---------- fitting: one series, one model, one variable set ----------
# Module-level functions so they can run in parallel processes.

def independent_columns(x: np.ndarray) -> list[int]:
    """Indexes of columns to keep: drop constant columns and any column that is an exact
    sum of earlier ones (example: California SNAP = day-of-month buckets 1-5 + 6-10)."""
    keep, base = [], np.ones((len(x), 1))
    for j in range(x.shape[1]):
        col = x[:, [j]]
        if np.nanstd(col) == 0:
            continue
        trial = np.hstack([base, col])
        if np.linalg.matrix_rank(trial) > base.shape[1]:
            base, keep = trial, keep + [j]
    return keep


def _quiet():
    import warnings
    warnings.filterwarnings("ignore")


def _x_coef(fit) -> np.ndarray:
    """Coefficients of the outside variables (ex_1, ex_2, ...) in column order."""
    c = fit.model_["coef"]
    return np.array([c[k] for k in sorted((k for k in c if k.startswith("ex_")), key=lambda k: int(k[3:]))])


def fit_forecast(task: dict) -> dict:
    """task: kind, y (train array), X ((n + h) x k array with train rows then future rows, or None), h, order,
    D (sarima only: weekly difference fixed to 0 or 1; None = seasonal test decides).
    kinds: 'snaive', 'ets', 'ets_reg_log', 'ets_reg_raw', 'arima_wdiff', 'arima_wdiff_fixed', 'sarima'.
    Returns forecast, aicc, arma orders, innovation residuals, kept column indexes."""
    _quiet()
    from statsforecast.models import ARIMA, AutoARIMA, AutoETS
    kind, y, X, h = task["kind"], np.asarray(task["y"], dtype=float), task.get("X"), task["h"]
    n, m = len(y), 7
    out = {"aicc": np.nan, "arma": None, "residuals": None, "kept": [], "n_x": 0, "coef_x": np.array([])}
    if X is not None and X.shape[1] == 0:
        X = None

    if kind == "snaive":
        out["forecast"] = np.tile(y[-m:], h // m + 1)[:h]
        return out

    if kind == "ets":
        fit = AutoETS(season_length=m).fit(y)
        out.update(forecast=fit.predict(h=h)["mean"], aicc=fit.model_["aicc"], residuals=fit.model_["residuals"],
                   arma=fit.model_["method"])
        return out

    if kind in ("ets_reg_log", "ets_reg_raw"):
        z = np.log1p(y) if kind == "ets_reg_log" else y
        if X is None:
            xt, xf, b = np.ones((n, 1)), np.ones((h, 1)), None
        else:
            kept = independent_columns(X[:n])
            out["kept"], out["n_x"] = kept, len(kept)
            xt = np.column_stack([np.ones(n), X[:n, kept]])
            xf = np.column_stack([np.ones(h), X[n:, kept]])
        b = np.linalg.lstsq(xt, z, rcond=None)[0]
        fit = AutoETS(season_length=m).fit(z - xt @ b)
        f = xf @ b + fit.predict(h=h)["mean"]
        out["coef_x"] = b[1:]
        out.update(forecast=np.expm1(f) if kind == "ets_reg_log" else f, aicc=fit.model_["aicc"],
                   residuals=fit.model_["residuals"], arma=fit.model_["method"])
        return out

    if kind in ("arima_wdiff", "arima_wdiff_fixed"):
        yd = y[m:] - y[:-m]
        xd_tr = xd_fu = None
        if X is not None:
            xd = X[m:] - X[:-m]                      # difference the variables the same way (book 10.1)
            kept = independent_columns(xd[: n - m])
            out["kept"], out["n_x"] = kept, len(kept)
            if kept:
                xd_tr, xd_fu = xd[: n - m, kept], xd[n - m:, kept]
        if kind == "arima_wdiff":
            fit = AutoARIMA(season_length=1).fit(yd, X=xd_tr)
        else:
            p, q = task["order"]
            fit = ARIMA(order=(p, 0, q), include_mean=True).fit(yd, X=xd_tr)
        change = fit.predict(h=h, X=xd_fu)["mean"]
        ext = list(y)
        for i in range(h):                            # add back: y(t) = y(t-7) + change(t)
            ext.append(ext[-m] + change[i])
        out.update(forecast=np.array(ext[n:]), aicc=fit.model_["aicc"], arma=tuple(fit.model_["arma"]),
                   residuals=fit.model_["residuals"], coef_x=_x_coef(fit))
        return out

    if kind == "sarima":
        xt = xf = None
        if X is not None:
            kept = independent_columns(X[:n])
            out["kept"], out["n_x"] = kept, len(kept)
            if kept:
                xt, xf = X[:n, kept], X[n:, kept]
        fit = AutoARIMA(season_length=m, D=task.get("D")).fit(y, X=xt)     # D=None: seasonal test decides
        out.update(forecast=fit.predict(h=h, X=xf)["mean"], aicc=fit.model_["aicc"], arma=tuple(fit.model_["arma"]),
                   residuals=fit.model_["residuals"], coef_x=_x_coef(fit))
        return out
    raise ValueError(kind)


def run_many(tasks: list[dict], n_jobs: int = 8) -> list[dict]:
    """Run fit_forecast over many tasks in parallel processes. Order of results = order of tasks."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    if n_jobs <= 1:
        return [fit_forecast(t) for t in tasks]
    # 'spawn': fresh processes. 'fork' crashes on macOS once numba threads are running.
    with ProcessPoolExecutor(n_jobs, mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(fit_forecast, tasks, chunksize=1))
