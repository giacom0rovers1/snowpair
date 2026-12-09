"""The ratio of the K2W conversion, rebuilt from the database of Kuo et al. (2016).

`data/k2w_aggregate_ratio.csv` holds the ratio R(D) of the W- and K-band
backscattering cross sections of snow aggregates that :mod:`snowpair.k2w`
uses. This module rebuilds it from two files of the database, distributed
through OpenSSP (<https://particlescattering.org/OpenSSP/>) and not part of
this package: `023.816GHz.h5` and `094.065GHz.h5`.

    python -m snowpair.kuo path/to/kuo

Every aggregate of the database enters, with no selection by habit. For each
frequency the cross sections are binned by the maximum dimension of the
particle (29 bins evenly spaced in log D from 0.2 to 25 mm), the median of
each bin is taken, and the medians are smoothed with a LOESS in log-log space
(Cleveland, 1979). R is the ratio of the two smoothed curves on the bins that
both frequencies populate.

The cross section of a particle is sigma_b = 4 pi Q_bk pi r^2, with r the
radius of the sphere of equal ice volume. OpenSSP stores Q_bk as a
differential efficiency, per steradian, so the radar cross section needs the
factor 4 pi; without it sigma_b does not reach the Rayleigh limit of the
small particles.

Reference: Kuo et al. (2016), Journal of Applied Meteorology and Climatology,
doi:10.1175/JAMC-D-15-0130.1.
"""

import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .k2w import RATIO_FILE

FILES = {"K": "023.816GHz.h5", "W": "094.065GHz.h5"}

#: Edges of the diameter bins (mm) and the bin centres the curve is given at.
D_BINS = np.logspace(np.log10(0.2), np.log10(25.0), 30)
D_CENTRES = 0.5 * (D_BINS[:-1] + D_BINS[1:])

#: Fraction of the points in the local window of the LOESS, widened where the
#: series is short so that the window holds at least LOESS_MIN_POINTS bins.
LOESS_FRAC = 0.35
LOESS_MIN_POINTS = 5


def aggregates(path):
    """Maximum dimension (mm) and backscattering cross section (m2) of every
    aggregate of one file of the database, one row per particle size."""
    rows = []
    with h5py.File(path, "r") as f:
        for sid, shape in f["shape"].items():
            if not sid.startswith("a-"):            # pristine crystals
                continue
            for size in shape["size"].values():
                q_bk = float(size["orientation/average/compact/Q_bk"][()])
                r = float(size["pblock/EVOL_RADIUS"][()]) * 1e-6
                d = float(size["pblock/MAX_DIM"][()]) * 1e-3
                rows.append((sid, d, 4 * np.pi * q_bk * np.pi * r ** 2))
    return pd.DataFrame(rows, columns=["shape", "D_mm", "sigma_m2"])


def smoothed_median(table):
    """Median cross section per diameter bin, smoothed with the LOESS.

    Returns a Series over the centres of the bins that hold a particle."""
    from statsmodels.nonparametric.smoothers_lowess import lowess

    b = pd.cut(table["D_mm"], D_BINS, labels=False)
    med = table.groupby(b)["sigma_m2"].median()
    d = D_CENTRES[med.index.astype(int)]
    frac = max(LOESS_FRAC, LOESS_MIN_POINTS / len(d))
    smooth = 10 ** lowess(np.log10(med.values), np.log10(d), frac=frac, return_sorted=False)
    return pd.Series(smooth, index=d)


def aggregate_ratio(folder):
    """The ratio R(D) from the two files of the database in `folder`, as the
    table of `data/k2w_aggregate_ratio.csv`."""
    s = {band: smoothed_median(aggregates(Path(folder) / name)) for band, name in FILES.items()}
    d = s["K"].index.intersection(s["W"].index)
    return pd.DataFrame(dict(D_mm=np.asarray(d),
                             ratio_dB=10 * np.log10(s["W"][d].values / s["K"][d].values),
                             sigma_K_m2=s["K"][d].values, sigma_W_m2=s["W"][d].values))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        sys.exit("usage: python -m snowpair.kuo path/to/kuo  (the folder of %s)"
                 % " and ".join(FILES.values()))
    new = aggregate_ratio(argv[0])
    old = pd.read_csv(RATIO_FILE)
    same = len(new) == len(old) and np.allclose(new.D_mm, old.D_mm, rtol=1e-5)
    print(new.to_string(index=False, float_format="%.6g"))
    if same:
        print("\nlargest difference from %s: %.1e dB"
              % (RATIO_FILE.name, np.max(np.abs(new.ratio_dB - old.ratio_dB))))
    else:
        print("\nthe bins differ from those of %s" % RATIO_FILE.name)


if __name__ == "__main__":
    main()
