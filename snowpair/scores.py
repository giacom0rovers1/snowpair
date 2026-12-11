"""Pairs and scores of the comparison.

Each comparison point pairs the CPR average at one level of the overlap
layer with the ground average at the same level: Ze against the MRR
converted to the W band, Vd against the native K-band MRR, positive downward
on both sides: a negative bias of Vd is a CPR that sees the snow fall more
slowly. The scores are the squared Pearson correlation, the bias (CPR minus ground), the RMSE and
the slope of an orthogonal distance regression weighted by the 95 % intervals
of both coordinates, with the spread they leave out (sigma_int) added in
quadrature (`intrinsic_spread`). With few overpasses, every score
is also given with its leave-one-out range, the range it spans when each
overpass is left out in turn. The levels of one overpass are not
independent, so the effective sample is closer to the number of overpasses
than to the number of levels.
"""

import numpy as np
import pandas as pd
import scipy.odr
from scipy import optimize, stats

#: Levels of the comparison (m a.s.l.), and the lowest one of the overlap
#: layer: below it the CPR is inside the surface clutter.
LEVELS = np.arange(0.0, 1201.0, 100.0)
OVERLAP_BOTTOM = 500.0

#: The ground reference of each moment.
REFERENCE = {"Ze": "mrr_W", "Vd": "mrr_K"}


def pairs(frame, ground, cpr, levels=LEVELS):
    """Comparison points of one overpass.

    `ground` maps ``mrr_K`` and ``mrr_W`` to their window profiles, `cpr`
    each product to its segment profile (:func:`snowpair.average.profile`).
    Returns one row per product, moment and level where both sides have a
    value, with the half-widths of the intervals as uncertainties.
    """
    rows = []
    for name, p in cpr.items():
        for var, ref in REFERENCE.items():
            g = ground[ref].sel(height=levels)
            c = p.sel(height=levels)
            for i, h in enumerate(levels):
                x, y = float(g[var][i]), float(c[var][i])
                if np.isfinite(x) and np.isfinite(y):
                    rows.append(dict(
                        frame=frame, name=name, var=var, height=h, x=x, y=y,
                        sx=float(g[var + "_upper"][i] - g[var + "_lower"][i]) / 2,
                        sy=float(c[var + "_upper"][i] - c[var + "_lower"][i]) / 2))
    return pd.DataFrame(rows)


def _odr(d, s_int=0.0):
    """ODR weighted by the intervals (95 % half-widths, so sigma = half-width / 1.96),
    with s_int**2 / 2 added to the variance of each coordinate.

    An uncertainty that is missing or zero takes the median of the others.
    """
    sx, sy = d.sx.values.astype(float).copy(), d.sy.values.astype(float).copy()
    for s in (sx, sy):
        ok = np.isfinite(s) & (s > 0)
        s[~ok] = np.nanmedian(s[ok]) if ok.any() else 1.0
    e = s_int ** 2 / 2.0
    sx, sy = np.sqrt((sx / 1.96) ** 2 + e), np.sqrt((sy / 1.96) ** 2 + e)
    return scipy.odr.ODR(scipy.odr.RealData(d.x.values, d.y.values, sx=sx, sy=sy),
                         scipy.odr.unilinear, beta0=[1.0, 0.0]).run()


def intrinsic_spread(d):
    """The spread of the comparison points that their intervals leave out.

    The intervals are those of the two layer averages, so they do not hold what
    differs from one overpass to the next (the CPR footprint against the ground
    column, the air motion, the assumptions of the retrieval). sigma_int is the
    standard deviation that, added in quadrature and split evenly between the
    two coordinates (it belongs to the pair, not to one instrument), brings the
    reduced chi-square of the weighted ODR to one. At slope one it is the
    spread of y - x beyond the intervals. Zero when they already account for
    the scatter.
    """
    f = lambda s: _odr(d, s).res_var - 1.0                       # noqa: E731
    if f(0.0) <= 0:
        return 0.0
    hi = max(float(np.nanstd(d.y - d.x)), 1e-3)
    while f(hi) > 0:
        hi *= 2.0
    return optimize.brentq(f, 0.0, hi, xtol=1e-4)


def odr_fit(d, intrinsic=True):
    """Slope, intercept and standard error of the slope of the ODR, and sigma_int.

    With ``intrinsic``, the method of the paper, the weights carry the
    spread the intervals leave out (`intrinsic_spread`); without it they are the
    intervals alone. With the intervals alone the overpasses
    with the narrowest intervals set the line, whatever the spread of the others.
    """
    if len(d) < 3:
        return np.nan, np.nan, np.nan, np.nan
    s = intrinsic_spread(d) if intrinsic else 0.0
    out = _odr(d, s)
    return out.beta[0], out.beta[1], np.sqrt(out.cov_beta[0, 0]), s


def odr_slope(d, intrinsic=True):
    """Slope of the orthogonal distance regression and its standard error."""
    a, _, err, _ = odr_fit(d, intrinsic)
    return a, err


def score(d):
    """N, R^2, bias, RMSE and ODR slope of a set of pairs."""
    x, y = d.x.values.astype(float), d.y.values.astype(float)
    if len(d) < 3:
        return dict(n=len(d), r2=np.nan, bias=np.nan, rmse=np.nan,
                    slope=np.nan, slope_err=np.nan, s_int=np.nan)
    slope, _, err, s_int = odr_fit(d)
    return dict(n=len(d), r2=stats.pearsonr(x, y)[0] ** 2, bias=np.mean(y - x),
                rmse=np.sqrt(np.mean((y - x) ** 2)), slope=slope, slope_err=err,
                s_int=s_int)


def leave_one_out(p, bottom=OVERLAP_BOTTOM):
    """Scores of every product and moment in the overlap layer, pooled over
    the overpasses (``dropped == 'none'``) and with each overpass left out."""
    out = []
    p = p[p.height >= bottom]
    for (name, var), d in p.groupby(["name", "var"], sort=False):
        frames = sorted(d.frame.unique())
        out.append(dict(name=name, var=var, dropped="none", frames=len(frames), **score(d)))
        for f in frames:
            out.append(dict(name=name, var=var, dropped=f, frames=len(frames) - 1,
                            **score(d[d.frame != f])))
    return pd.DataFrame(out)


def summary(loo):
    """One row per product and moment: the pooled scores and the
    leave-one-out range of each."""
    rows = []
    for (name, var), d in loo.groupby(["name", "var"], sort=False):
        all_ = d[d.dropped == "none"].iloc[0]
        rest = d[d.dropped != "none"]
        row = dict(name=name, var=var, n=int(all_.n))
        for k in ("r2", "bias", "rmse", "slope"):
            row[k] = all_[k]
            row[k + "_min"], row[k + "_max"] = rest[k].min(), rest[k].max()
        rows.append(row)
    return pd.DataFrame(rows)


def offsets(p, bottom=OVERLAP_BOTTOM):
    """Mean CPR minus ground offset of each overpass in the overlap layer."""
    b = p[p.height >= bottom].assign(d=lambda t: t.y - t.x)
    return (b.groupby(["var", "name", "frame"])
             .agg(n=("d", "size"), ground=("x", "mean"), offset=("d", "mean"))
             .reset_index())
