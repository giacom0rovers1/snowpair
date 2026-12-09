"""Selection of the averaging scales (Sect. 3.5 of the paper).

The ground window tau and the CPR segment lambda are chosen in two steps; the
delay of the Parsivel window is fixed beforehand by the fall of the snow
(:data:`snowpair.compare.DELAY`).

1. Coupling. The second-order structure function of the reflectivity,
   D(s) = < [Z(x + s) - Z(x)]^2 >, in dBZ, with Z the linear average over
   the overlap layer, 500-1100 m a.s.l., along the track of the CPR (complete
   C-FMR frames, split at the gaps) and in time for the MRR (the 5 min
   archive). Both are the fields as each instrument measures them, on their
   own bins and gates. With the plateau
   2 sigma^2, twice the variance of the series, the autocorrelation is
   r(s) = 1 - D(s) / 2 sigma^2. A segment and a window are coupled when
   r_CPR(lambda) = r_MRR(tau): the two averages keep the same fraction of the
   variability of their own field, and the coupled pairs form a family with
   one parameter, sampled every 10 min of tau from 20 to 120 min.
2. Information. Along the family, the mutual information between the CPR
   and the ground, I = -1/2 ln(1 - R^2) (Martin et al., 2026), the median of
   C-FMR and CPR_CLP, with its leave-one-out range: the range it spans when
   each overpass is left out in turn. The windows considered start at the
   shortest one from which, window by window, the lower end of the range of
   I(Ze) does not fall below the lowest lower end of the longer windows.
   Among them the window is the one where the information of Vd stays
   highest when any one overpass is left out (the lower end of its range).

Along the track the lag is counted in seconds of flight, the unit of the
segment: profiles of C-FMR times their interval, 0.137 s (0.99 km at the
speed of the footprint, :data:`snowpair.cpr.GROUND_SPEED`).
"""

import warnings

import h5py
import numpy as np
import pandas as pd
import xarray as xr

from .cpr import GROUND_SPEED

#: The layer of the reflectivity (m a.s.l.), the height of the MRR above sea
#: level (its archive gives the range), and the floor below which a value is
#: not a detection.
BAND = (500.0, 1100.0)
MRR_ELEVATION = 20.0
ZE_MIN = -20.0

#: A lag enters the structure function with at least this many pairs.
MIN_PAIRS = 200

#: Along the track: a step longer than this (km) splits a frame, and a piece
#: needs more than MIN_PIECE profiles. The geoid offset where C-FMR leaves it
#: as fill (m).
MAX_GAP_KM = 2.0
MIN_PIECE = 50
GEOID_FILL = -56.0

#: Lags: profiles along the track up to 1500, 5 min steps in time up to 20
#: days, linear at the start and geometric beyond.
LAGS_CPR = np.unique(np.concatenate([np.arange(1, 20),
                                     np.round(np.geomspace(20, 1500, 90)).astype(int)]))
LAGS_MRR = np.unique(np.concatenate([np.arange(1, 13),
                                     np.round(np.geomspace(12, 5760, 90)).astype(int)]))

#: The windows of the family (min), and the products of the information.
TAUS = np.arange(20.0, 121.0, 10.0)
PRODUCTS = ("C-FMR", "CPR_CLP")


def cpr_series(paths):
    """Layer reflectivity (dBZ) along each C-FMR frame, split at the gaps.

    The heights of each profile are referred to the geoid with its own
    offset. Bins without echo carry the fill of `reflectivity_corrected` and
    count as missing.
    """
    out = []
    for path in paths:
        with h5py.File(path, "r") as fh:
            g = fh["ScienceData"]
            lat, lon = g["latitude"][:], g["longitude"][:]
            h = g["height"][:]
            z = g["reflectivity_corrected"][:].astype(float)
            geo = g["geoid_offset"][:].astype(float)
        z[np.abs(z) > 1e30] = np.nan
        geo = np.where(np.abs(geo) < 1e3, geo, GEOID_FILL)
        h = h - geo[:, None]
        layer = np.where((h >= BAND[0]) & (h <= BAND[1]), z, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ze = 10.0 * np.log10(np.nanmean(10.0 ** (layer / 10.0), axis=1))
        ze = np.where(np.isfinite(ze) & (ze >= ZE_MIN), ze, np.nan)
        step = 111.32 * np.hypot(np.diff(lat),
                                 np.diff(lon) * np.cos(np.radians(0.5 * (lat[:-1] + lat[1:]))))
        out += [p for p in np.split(ze, np.flatnonzero(step > MAX_GAP_KM) + 1)
                if len(p) > MIN_PIECE]
    return out


def profile_interval(paths):
    """Time between two profiles of C-FMR (s), the median over the frames."""
    steps = []
    for path in paths:
        with h5py.File(path, "r") as fh:
            steps.append(np.median(np.diff(fh["ScienceData/time"][:])))
    return float(np.median(steps))


def mrr_series(paths):
    """Layer reflectivity (dBZ) of each monthly file of the 5 min archive, on
    the regular 5 min grid of the month."""
    out = []
    for path in paths:
        with xr.open_dataset(path) as ds:
            t = pd.to_datetime(ds["time_UTC"].values)
            z = ds["Ze"].values.astype(float)            # (range, time)
            h = ds["height"].values.astype(float) + MRR_ELEVATION
        if z.shape[1] != len(t):
            z, h = z.T, h.T
        layer = np.where((h >= BAND[0]) & (h <= BAND[1]), z, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ze = 10.0 * np.log10(np.nanmean(10.0 ** (layer / 10.0), axis=0))
        ze = np.where(np.isfinite(ze) & (ze >= ZE_MIN), ze, np.nan)
        s = pd.Series(ze, index=t).sort_index()
        s = s[~s.index.duplicated()]
        out.append(s.reindex(pd.date_range(s.index[0], s.index[-1], freq="5min")).values)
    return out


def autocorrelation(series, lags, min_pairs=MIN_PAIRS):
    """r(s) = 1 - D(s) / 2 sigma^2 at each lag (in samples), pooled over the
    series. Pairs that straddle a gap drop out; a lag with fewer than
    `min_pairs` pairs is NaN. The plateau is twice the variance of all the
    samples with a value."""
    num = np.zeros(len(lags))
    cnt = np.zeros(len(lags), dtype=int)
    for s in series:
        for i, lag in enumerate(lags):
            if lag < len(s):
                d = s[lag:] - s[:-lag]
                ok = np.isfinite(d)
                num[i] += (d[ok] ** 2).sum()
                cnt[i] += int(ok.sum())
    D = np.where(cnt >= min_pairs, num / np.maximum(cnt, 1), np.nan)
    v = np.concatenate(series)
    return 1.0 - D / (2.0 * np.var(v[np.isfinite(v)]))


def family(r_cpr, r_mrr, interval, taus=TAUS):
    """The coupled segments of the windows `taus` (min).

    `r_cpr` and `r_mrr` are the autocorrelations at LAGS_CPR and LAGS_MRR,
    `interval` the time between two CPR profiles (:func:`profile_interval`).
    The lag that matches r_MRR(tau) is found to 0.01 profile. Returns a
    DataFrame with tau, the segment in seconds of flight (to 0.01 s), its
    length on the ground (km) and r."""
    lag = np.linspace(1, 300, 29901)
    rc = np.interp(lag, LAGS_CPR, r_cpr)
    r = np.interp(taus, 5.0 * LAGS_MRR, r_mrr)
    s = np.array([lag[np.argmin(np.abs(rc - x))] for x in r]) * interval
    return pd.DataFrame(dict(tau=taus, seconds=np.round(s, 2), km=s * GROUND_SPEED, r=r))


def information(pairs, products=PRODUCTS):
    """I(Ze) and I(Vd) of the pairs, median over `products`, and their
    leave-one-out minimum and maximum."""
    def mi(d):
        v = []
        for _, g in d.groupby("name"):
            ok = np.isfinite(g.x) & np.isfinite(g.y)
            if ok.sum() >= 3:
                r2 = np.corrcoef(g.x[ok], g.y[ok])[0, 1] ** 2
                v.append(-0.5 * np.log(1 - r2))
        return np.median(v) if v else np.nan

    pairs = pairs[pairs.name.isin(products)]
    out = {}
    for var in ("Ze", "Vd"):
        d = pairs[pairs["var"] == var]
        loo = [mi(d[d.frame != f]) for f in sorted(d.frame.unique())]
        out.update({"I_" + var: mi(d), "I_%s_lo" % var: np.nanmin(loo),
                    "I_%s_hi" % var: np.nanmax(loo)})
    return out


def span(table):
    """First and last tau of the windows considered (see the module)."""
    t = table.reset_index(drop=True)
    lo = t["I_Ze_lo"].values
    ok = [k == len(t) - 1 or lo[k] >= np.nanmin(lo[k + 1:]) for k in range(len(t))]
    first = next(i for i in range(len(t)) if all(ok[i:]))
    return t["tau"][first], t["tau"].iloc[-1]


def choose(table):
    """The window of the span where I(Vd) stays highest without any one
    overpass, as a row of `table`."""
    lo, hi = span(table)
    on = table[(table.tau >= lo) & (table.tau <= hi)]
    return on.loc[on["I_Vd_lo"].idxmax()]
