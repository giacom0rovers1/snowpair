"""Window averages and their confidence intervals.

The samples within a window are autocorrelated, in time for the ground
instruments and along the track for the CPR, so the 95 % interval of a
window average comes from a circular block bootstrap (Kunsch, 1989; Politis
and Romano, 1992) with 1000 replicates. Reflectivity is averaged in linear
units, and only the samples with a value enter: the average is conditional
on detection.

The block length of each series is the optimal length of Politis and White
(2004) with the correction of Patton et al. (2009), the median over the
series of the scored overpasses, rounded half up (Sect. S5 of the Supplement
of the paper).
`BLOCK` lists the lengths, in samples (minutes for the ground, profiles for
the CPR), at the adopted window of 60 min and segment of 4.14 s.
"""

import warnings

import numpy as np
import xarray as xr

NBOOT = 1000
ALPHA = 0.05
SEED = 42

BLOCK = {
    "mrr_K": {"Ze": 11, "Vd": 7},
    "mrr_W": {"Ze": 9, "Vd": 7},
    "C-FMR": {"Ze": 6, "Vd": 3},
    "CPR_CLP": {"Ze": 6, "Vd": 1},
    "C-CLD": {"Ze": 4, "Vd": 7},
    "C-CLD+att": {"Ze": 4, "Vd": 7},
    "ACM-CAP": {"Ze": 6, "Vd": 6},
}


def block_indices(rng, n, block):
    """Indices of one circular block-bootstrap replicate of a series of n.

    The blocks start anywhere in the series and wrap around its end, so every
    sample has the same probability of being drawn.
    """
    nblocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=nblocks)
    return ((starts[:, None] + np.arange(block)).ravel() % n)[:n]


def window_mean(da, dim, block, nboot=NBOOT, alpha=ALPHA, seed=SEED):
    """Mean of `da` over `dim` with its bootstrap interval, at every level.

    Returns ``(mean, lower, upper)`` as DataArrays over the remaining
    dimension. A block longer than half the series is shortened to half.
    """
    other = [d for d in da.dims if d != dim]
    x = da.transpose(dim, *other).values
    n = x.shape[0]
    if n < 2 or block >= n:
        raise ValueError("%d samples cannot be resampled in blocks of %d" % (n, block))
    block = min(block, n // 2)
    rng = np.random.default_rng(seed)
    boot = np.empty((nboot,) + x.shape[1:])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # levels without echo
        for i in range(nboot):
            boot[i] = np.nanmean(x[block_indices(rng, n, block)], axis=0)
        lower = np.nanpercentile(boot, 100 * alpha / 2, axis=0)
        upper = np.nanpercentile(boot, 100 * (1 - alpha / 2), axis=0)
    coords = {d: da[d] for d in other if d in da.coords}
    mean = da.mean(dim, skipna=True)
    return (mean, xr.DataArray(lower, dims=other, coords=coords),
            xr.DataArray(upper, dims=other, coords=coords))


def profile(ds, dim, block):
    """Window profile of Ze (dBZ, averaged in linear units) and Vd.

    `ds` holds ``Ze`` and ``Vd`` over `dim` and ``height``, `block` the block
    lengths of the two moments. Returns a Dataset with ``Ze``, ``Ze_lower``,
    ``Ze_upper``, ``Vd``, ``Vd_lower`` and ``Vd_upper`` over ``height``.
    """
    out = {}
    zz = 10 ** (ds["Ze"] / 10)
    with np.errstate(divide="ignore", invalid="ignore"):
        for k, v in zip(("Ze", "Ze_lower", "Ze_upper"),
                        window_mean(zz, dim, block["Ze"])):
            out[k] = 10 * np.log10(v)
    for k, v in zip(("Vd", "Vd_lower", "Vd_upper"),
                    window_mean(ds["Vd"], dim, block["Vd"])):
        out[k] = v
    out = xr.Dataset(out)
    return out.where(np.isfinite(out))
