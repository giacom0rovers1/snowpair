"""Conversion of the MRR spectra from the K to the W band (K2W), Sect. 3.2 of the paper.

The spectral method of Bracci et al. (2023). Each Doppler bin of the
spectrum is read as particles of one diameter, through a fall-speed relation
v = a D^b measured by the Parsivel, and its spectral reflectivity is
rescaled by the ratio of the W- and K-band backscattering cross sections of
snow aggregates at that diameter,

    eta_W(v) = eta_K(v) * R(D),   D = (v / a)^(1/b).

R is the ratio for the aggregates of the database of Kuo et al. (2016): the
median cross section of every aggregate per diameter bin, smoothed in
log-log space (`data/k2w_aggregate_ratio.csv`, rebuilt from the database by
:mod:`snowpair.kuo`). It starts at the Rayleigh ratio of the two frequencies
for the small particles and decreases for the large ones, so the conversion
lowers the weight of the large aggregates in the spectrum. Bins with upward
velocities have no diameter and take the ratio of the slowest downward bin.

The relation is fitted on the Parsivel only in the minutes of precipitation
at the lowest range gate of the MRR (the class of snowreach) with the wind of
Eneide below 6 m/s, over 25 min centred on the minute plus the delay of the
Parsivel, on the Parsivel minutes with the same wind and at least 10
particles (Bracci et al., 2023, after Scarchilli et al., 2020). The fit uses
the diameter classes from 1.2 to 6 mm with at least three particles in the
window, weighted with the standard error of their mean fall speed. Every
other minute, and every window where the fit fails, takes the fixed relation
v = 0.75 D^0.27 of the station.

References: Bracci et al. (2023), Remote Sensing of Environment,
doi:10.1016/j.rse.2023.113630. Kuo et al. (2016), Journal of Applied
Meteorology and Climatology, doi:10.1175/JAMC-D-15-0130.1. Scarchilli et al.
(2020), Journal of Glaciology, doi:10.1017/jog.2020.70.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import curve_fit

from .ground import parsivel_psvd, rain_speed

#: Length of the moving window of the fit (min) and the fewest particles a
#: Parsivel minute needs to enter it.
MOVING = 25.0
MIN_PARTICLES = 10

#: The diameter classes of the fit (mm) and the fewest particles a class
#: needs in the window. Below 1.2 mm the class means of the Parsivel increase
#: towards the smallest sizes, which would flatten the relation.
D_RANGE = (1.2, 6.0)
MIN_CLASS = 3
#: A class mean at or above this fall speed (m/s) is not snow.
VD_MAX = 5.0

#: Bounds of the fall-speed coefficients (a in m s-1 mm-b), the range found
#: for Antarctic snowfall (Locatelli and Hobbs, 1974; Scarchilli et al.,
#: 2020; Bracci et al., 2022).
BOUNDS = ([0.01, 0.16], [2.90, 0.91])

#: The fixed relation of the station, fitted on the class means of the
#: Parsivel in the minutes of January to June 2025 that meet the conditions
#: of the fit (Fig. 4b of the paper).
FIXED = (0.75, 0.27)

#: The class of snowreach of the minutes the fit is made in (precipitation).
PRECIPITATION = 1

#: The ratio R(D) of the aggregates: diameter (mm) and ratio (dB).
RATIO_FILE = Path(__file__).resolve().parents[1] / "data" / "k2w_aggregate_ratio.csv"


def fit_fall_speed(par, window, elevation=20.0):
    """Fit v = a D^b on the Parsivel minutes of `window` (a slice of times).

    The size and velocity distribution is averaged over the window first, so
    the fit sees one mean velocity per diameter class, weighted by its
    standard error. Returns ``(a, b, converged)``; when the fit fails, the
    fixed relation is returned with ``converged=False``.
    """
    w = par.sel(time=window)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # classes outside the mask
        psvd = parsivel_psvd(w, elevation).mean("time", skipna=True)
        inside = w["velocity"] < rain_speed(w["diameter"], elevation)
        n_class = w["spectrum"].where(inside).sum(("time", "velocity")).values
        dv, V = par["velocity_width"], par["velocity"]
        psd = (psvd * dv).sum("velocity")
        vd = ((V * psvd * dv).sum("velocity") / psd)
        vd_std = np.sqrt(((V - vd) ** 2 * psvd * dv).sum("velocity") / psd)
        vd = vd.where((vd_std > 0) & (vd_std / np.sqrt(psd) > 0)).values
        se = vd_std.values / np.sqrt(n_class)
    D = par["diameter"].values
    vd = np.where((D >= D_RANGE[0]) & (D <= D_RANGE[1]), vd, np.nan)
    try:
        a, b = _curve_fit(D, vd, se, n_class)
        return a, b, True
    except Exception:
        return FIXED[0], FIXED[1], False


def moving_fit(par, mrr, delay, minutes=MOVING, min_particles=MIN_PARTICLES,
               elevation=20.0):
    """a and b of the fall-speed relation at each MRR minute of `mrr`.

    The fit is made at the minutes of precipitation with calm air (`calm` of
    the ground file), on the Parsivel minutes with calm air and at least
    `min_particles` particles inside the mask of
    :func:`snowpair.ground.parsivel_psvd`, within `minutes` centred on the MRR
    minute plus `delay` (min). Every other minute takes the fixed relation.
    Returns two DataArrays over ``time``.
    """
    inside = par["velocity"] < rain_speed(par["diameter"], elevation)
    counts = par["spectrum"].where(inside).sum(("diameter", "velocity"))
    par = par.isel(time=np.flatnonzero((counts.values >= min_particles) & (par["calm"].values == 1)))
    times = pd.DatetimeIndex(mrr["time"].values)
    active = (mrr["snowreach_class"].values == PRECIPITATION) & (mrr["calm"].values == 1)
    half = pd.Timedelta(minutes=minutes / 2)
    a, b = np.full(len(times), FIXED[0]), np.full(len(times), FIXED[1])
    for i in np.flatnonzero(active):
        c = times[i] + pd.Timedelta(minutes=delay)
        a[i], b[i], _ = fit_fall_speed(par, slice(c - half, c + half), elevation)
    coords = dict(time=times.values)
    return xr.DataArray(a, dims="time", coords=coords), xr.DataArray(b, dims="time", coords=coords)


def _curve_fit(D, vd, se, n_class):
    def f(x, a, b):
        return a * x ** b

    # first guess from the classes around 1 mm and e mm, where v = a and
    # v = a e^b, else from the slower half of the classes; clipped to the bounds
    one = int(np.argmin(np.abs(D - 1)))
    e = int(np.argmin(np.abs(D - 2.718)))
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # classes without particles
        a0 = np.nanmean(vd[one - 1:one + 2])
        b0 = np.log(np.nanmean(vd[e - 2:e + 1]) / a0)
        if not (np.isfinite(a0) and np.isfinite(b0)):
            a0 = np.nanmean(vd[:len(vd) // 2])
            b0 = np.log10(np.nanmax(vd))
    a0 = np.nanmin([np.nanmax([a0, BOUNDS[0][0]]), BOUNDS[1][0]])
    b0 = np.nanmin([np.nanmax([b0, BOUNDS[0][1]]), BOUNDS[1][1]])

    use = np.isfinite(vd) & (n_class >= MIN_CLASS) & (vd < VD_MAX) & (se > 0)
    x, y, s = D[use], vd[use], se[use]
    try:
        (a, b), _ = curve_fit(f, x, y, p0=[a0, b0], sigma=s, bounds=BOUNDS,
                              method="trf", absolute_sigma=True)
    except Exception:
        (a, b), _ = curve_fit(f, x, y, p0=[a0, b0], sigma=s, bounds=BOUNDS,
                              method="dogbox", absolute_sigma=True)
    return float(a), float(b)


def read_ratio(path=RATIO_FILE):
    """The ratio R(D) of the aggregates, as ``(D in mm, R in dB)``."""
    tab = pd.read_csv(path)
    return tab["D_mm"].values, tab["ratio_dB"].values


def factor(velocity, a, b, ratio=None):
    """K2W factor R(D) of each Doppler bin, over ``time`` and ``velocity``.

    `a` and `b` are the fall-speed coefficients of each minute
    (:func:`moving_fit`). R is interpolated in log D and held at the ends of
    the table, 0.22 and 16.5 mm. The upward bins take the factor of the
    slowest downward bin.
    """
    D_tab, r_tab = read_ratio() if ratio is None else ratio
    v = xr.DataArray(np.asarray(velocity, dtype=float), dims="velocity",
                     coords=dict(velocity=np.asarray(velocity)))
    with np.errstate(divide="ignore", invalid="ignore"):
        D = (v / a) ** (1 / b)
        logD = np.log10(np.clip(D.values, D_tab.min(), D_tab.max()))
    r_dB = np.where(np.isfinite(logD), np.interp(np.nan_to_num(logD), np.log10(D_tab), r_tab), np.nan)
    out = xr.DataArray(10 ** (r_dB / 10), dims=D.dims, coords=D.coords).transpose("time", "velocity")
    filled = pd.DataFrame(out.values).bfill(axis=1).ffill(axis=1).values
    return out.copy(data=filled)
