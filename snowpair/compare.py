"""One overpass from end to end: ground and CPR profiles, and their pairs.

The adopted configuration of the paper: a ground window of 60 min centred on
the overpass for the MRR, the Parsivel 19 min later (the fall time from the
overlap layer), and a CPR segment of 4.14 s of flight (30 km). The window and
the segment come from the coupling of the decorrelation of the two fields
(:mod:`snowpair.scales`), the delay from the fall speed of the snow.
"""

import pandas as pd

from . import average, cpr, ground, io, k2w, scores

TAU = 60.0          # min
DELAY = 19.0        # min
SECONDS = 4.14      # s of flight (30 km)


def ground_profiles(frame, weighting, tau=TAU, delay=DELAY, path=io.GROUND_FILE):
    """Window profiles of the MRR in the K band (``mrr_K``) and converted to
    the W band (``mrr_W``), with Vd positive upward as on the CPR side.

    `weighting` is the range weighting of the CPR
    (:func:`snowpair.ground.range_weighting`).
    """
    mrr, par, t0 = io.open_ground(frame, path)
    half = pd.Timedelta(minutes=tau / 2)
    mrr = ground.tilt(mrr.sel(time=slice(t0 - half, t0 + half)))
    a, b = k2w.moving_fit(par, mrr, delay)
    factor = k2w.factor(mrr["velocity"].values, a, b)
    out = {}
    for band, f in (("K", None), ("W", factor)):
        lev = ground.to_levels(ground.mrr_moments(mrr, band=band, factor=f), weighting)
        lev["Vd"] = -lev["Vd"]
        out["mrr_" + band] = average.profile(lev, "time", average.BLOCK["mrr_" + band])
    return t0, out


def cpr_profiles(files, seconds=SECONDS, products=tuple(cpr.PRODUCTS)):
    """Segment profiles of the CPR products of one overpass."""
    t0, dist, segs = cpr.overpass(files, seconds, products)
    return t0, dist, {name: average.profile(ds, "along_track", average.BLOCK[name])
                      for name, ds in segs.items()}


def overpass_pairs(frame, files, weighting, tau=TAU, seconds=SECONDS, delay=DELAY,
                   products=tuple(cpr.PRODUCTS)):
    """Comparison points of one overpass (:func:`snowpair.scores.pairs`)."""
    t_ground, gnd = ground_profiles(frame, weighting, tau, delay)
    t_cpr, _, sat = cpr_profiles(files, seconds, products)
    if abs(t_cpr - t_ground) > pd.Timedelta("1s"):
        raise RuntimeError("%s: closest approach at %s in the CPR files, %s in the "
                           "ground file" % (frame, t_cpr, t_ground))
    return scores.pairs(frame, gnd, sat)
