"""Ground reference: reflectivity and Doppler velocity of the MRR, and the
size and velocity distribution of the Parsivel.

The MRR moments are recomputed from the Doppler spectrum rather than taken
from the IMProToo files, because the conversion to the W band
(:mod:`snowpair.k2w`) rescales the spectrum bin by bin and the two bands have
to come from the same bins. The whole spectrum enters, after the correction
for the tilt of the beam (Sect. 3.1 of the paper, :func:`tilt`). A bin
enters where IMProToo marks it as part of the peak and its signal-to-noise
ratio is above the threshold.

The moments go from the 35 m gates to the 100 m levels of the comparison
through the range weighting of the CPR, so that each level of the MRR is the
average the CPR would measure there (:func:`to_levels`).

The Parsivel side gives the fall-speed relation the conversion needs. The
counts faster than raindrops of the same diameter are removed first (Atlas
et al., 1973), as spurious readings.
"""

import warnings
from pathlib import Path

import numpy as np
import xarray as xr

#: Equivalent reflectivity constants, Ze = C * sum(eta), with eta as stored
#: by IMProToo. Wavelength of the MRR-2 (24.15 GHz) and of the CPR
#: (94.05 GHz), dielectric factor of liquid water in each band.
C_LIGHT = 299792458.0
BANDS = {"K": dict(freq=24.15e9, K2=0.92), "W": dict(freq=94.05e9, K2=0.75)}
CONST = {b: 1e18 * (C_LIGHT / p["freq"]) ** 4 / (np.pi ** 5 * p["K2"])
         for b, p in BANDS.items()}

#: Spectral bins below this signal-to-noise ratio (dB, from IMProToo) are
#: left out of the moments.
SNR_MIN = -20.0

#: Class of the minutes that the rule of the companion paper calls noise
#: (`snowreach_class` of the ground file: 0 no signal, 1 precipitation,
#: 2 virga, 3 noise). The rule is that of snowreach.classify (Roversi et al.,
#: 2026), applied to the five-minute interval of each minute.
NOISE = 3

#: The common levels of the comparison, m a.s.l.
LEVELS = np.arange(0.0, 1201.0, 100.0)

#: Range weighting of the CPR: the point target response of the prelaunch
#: tests, distributed with the test data of Orbital-Radar (README). Its first
#: column is a factor of the pulse length, which we take as c tau of the
#: 3.3 us pulse, 989 m (Lamer et al., 2020, Table 1). The function is then
#: 530 m wide at 6 dB, the range resolution of the CPR.
WEIGHTING_FILE = Path(__file__).resolve().parents[1] / "data" / "CPR_PointTargetResponse.txt"
PULSE = C_LIGHT * 3.3e-6

#: Heights (m a.s.l.) of the gates of the MRR that measure: 105 to 1050 m of
#: range plus the 20 m of the site. Inside, a gate without echo counts as no
#: reflectivity; below, the weighting is renormalised over the observed
#: gates; above, the profile is held at the value of the top gate.
OBSERVED = (125.0, 1070.0)

#: Collecting area of the Parsivel laser sheet (mm) and sample length (s).
PARSIVEL_SHEET = (180.0, 30.0)
PARSIVEL_DT = 60.0


def tilt(mrr):
    """The spectrum moved along the velocity by the tilt of the beam.

    The ground file gives, at each minute and gate, the projection p of the
    wind on the tilted beam (`tilt`, Eq. 1 of the paper). The Doppler velocity
    grows by p and the spectrum moves with it, eta(v) -> eta(v - p), linearly
    between the bins of 0.19 m/s, or the nearest bin where a neighbour is
    missing. The peak mask of IMProToo moves the same way, as a fraction.
    """
    p = mrr["tilt"].transpose("time", "height").values
    v = mrr["velocity"].values
    dv = float(np.diff(v).mean())
    idx = np.arange(len(v))[None, None, :] - (p / dv)[:, :, None]     # (time, height, velocity)
    i0 = np.floor(idx).astype(int)
    w = idx - i0
    inside = (i0 >= 0) & (i0 + 1 < len(v))
    i0c, i1c = np.clip(i0, 0, len(v) - 1), np.clip(i0 + 1, 0, len(v) - 1)
    mrr = mrr.copy()
    for name in ("eta", "etaMask"):
        x = mrr[name].transpose("time", "height", "velocity").values.astype(float)
        a0, a1 = np.take_along_axis(x, i0c, axis=2), np.take_along_axis(x, i1c, axis=2)
        out = np.where(np.isnan(a0), a1, np.where(np.isnan(a1), a0, (1 - w) * a0 + w * a1))
        mrr[name] = (("time", "height", "velocity"), np.where(inside, out, np.nan))
    return mrr


def mrr_spectrum(mrr):
    """Spectral reflectivity of the bins that enter the moments.

    The bins outside the IMProToo peak are dropped, and so are the ones
    whose quality bits 17-18 report a failed dealiasing (none at Mario
    Zucchelli, kept for other records), and every bin of the minutes of
    class noise. The signal-to-noise threshold is applied by
    :func:`mrr_moments`.
    """
    eta = mrr["eta"]
    if "quality" in mrr:
        bad = (mrr["quality"].fillna(0).astype("int64") & 0x30000) != 0
        eta = eta.where(~bad)
    if "snowreach_class" in mrr:
        eta = eta.where(mrr["snowreach_class"] != NOISE)
    return eta.where(mrr["etaMask"] < 0.5)


def mrr_moments(mrr, band="K", factor=None, snr_min=SNR_MIN):
    """Ze (dBZ) and Vd (m/s, positive downward) at every gate and minute.

    `factor` multiplies the spectrum bin by bin before the moments are taken
    (the K2W conversion factor, over ``velocity``). With ``band="W"`` and a
    factor, the result is the W-band equivalent of the K-band spectrum.
    """
    eta = mrr_spectrum(mrr).where(mrr["SNR"] > snr_min)
    if factor is not None:
        eta = eta * factor
    total = eta.sum("velocity")
    with np.errstate(divide="ignore", invalid="ignore"):
        ze = 10 * np.log10(CONST[band] * total)
        vd = (eta * mrr["velocity"]).sum("velocity") / total
    out = xr.Dataset(dict(Ze=ze, Vd=vd))
    return out.where(np.isfinite(out))


def range_weighting(path=WEIGHTING_FILE):
    """The range weighting of the CPR as a function of height (m), linear.

    Returns a function of dz = height of the target minus height of the
    level. The factor of the file is negated, as Orbital-Radar does
    (`readers/rangewf.py`), so that negative dz lies on the leading edge of
    the pulse, below the level for the CPR looking down. Orbital-Radar scales
    the factor by c tau / 2, which halves the width of the function; here it
    is scaled by c tau.
    """
    if not Path(path).exists():
        raise FileNotFoundError(
            "%s is missing: download CPR_PointTargetResponse.txt from the test data of "
            "Orbital-Radar, doi:10.5281/zenodo.12547896 (README)" % path)
    tab = np.loadtxt(path)
    f, db = -tab[:, 0], tab[:, 1]
    ok = np.isfinite(db)
    order = np.argsort(f[ok])
    f, lin = f[ok][order], 10 ** ((db[ok][order] - np.nanmax(db)) / 10)
    return lambda dz: np.interp(np.asarray(dz, float) / PULSE, f, lin, left=0.0, right=0.0)


def to_levels(gates, weighting, levels=LEVELS):
    """Ze and Vd of the MRR at the common levels, as the CPR would measure them.

    Each level is the average of the gates weighted by the range weighting
    of the CPR centred on it, reflectivity in linear units and velocity
    weighted by the reflectivity as well. A level keeps a value only where
    the gates within 50 m of it have echo. Above the top gate the profile is
    held at the reflectivity and velocity of that gate, up to the reach of
    the weighting, so that the top levels are not averaged with empty air.
    """
    h = gates["height"].values
    order = np.argsort(h)
    h = h[order]
    Z = (10 ** (gates["Ze"] / 10)).transpose("time", "height").values[:, order]
    V = gates["Vd"].transpose("time", "height").values[:, order]

    # echo of the level: any gate within its half width
    edges = np.concatenate(([levels[0] - 50.0], (levels[:-1] + levels[1:]) / 2,
                            [levels[-1] + 50.0]))
    echo = np.zeros((Z.shape[0], len(levels)), bool)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        sel = (h > lo) & (h <= hi)
        echo[:, i] = np.isfinite(Z[:, sel]).any(axis=1)

    # the observed gates, then the top gate held up to the reach of the weighting
    obs = (h >= OBSERVED[0] - 1) & (h <= OBSERVED[1] + 1)
    z, Zo, Vo = h[obs], np.nan_to_num(Z[:, obs], nan=0.0), V[:, obs]
    step = float(np.median(np.diff(z)))
    above = z[-1] + step * np.arange(1, int(np.ceil(PULSE / step)) + 1)
    z = np.concatenate([z, above])
    Zo = np.concatenate([Zo, np.repeat(Zo[:, -1:], above.size, axis=1)], axis=1)
    Vo = np.concatenate([Vo, np.repeat(Vo[:, -1:], above.size, axis=1)], axis=1)

    W = weighting(z[None, :] - np.asarray(levels, float)[:, None])        # (level, gate)
    Zl = (Zo @ W.T) / W.sum(axis=1)[None, :]
    vok = np.isfinite(Vo) & (Zo > 0)
    num = np.where(vok, Zo * np.nan_to_num(Vo), 0.0) @ W.T
    den = np.where(vok, Zo, 0.0) @ W.T
    with np.errstate(divide="ignore", invalid="ignore"):
        Vl = np.where(den > 0, num / den, np.nan)
        out = xr.Dataset(dict(Ze=(("time", "height"), np.where(echo, 10 * np.log10(Zl), np.nan)),
                              Vd=(("time", "height"), np.where(echo, Vl, np.nan))),
                         coords=dict(time=gates["time"], height=levels))
    return out.where(np.isfinite(out))


def rain_speed(D, elevation=20.0):
    """Fall speed of raindrops (m/s) of diameter D (mm) at the elevation of
    the instrument (Atlas et al., 1973), the upper edge of the Parsivel mask."""
    return (9.65 - 10.3 * np.exp(-0.6 * D)) * air_density_factor(elevation)


def parsivel_psvd(par, elevation=20.0):
    """Number density per diameter and velocity class (m-3 mm-1 per m s-1).

    The counts of each minute are divided by the sample time, by the
    effective area of the laser sheet for that diameter, (l - D)(w - D)
    (Angulo-Martinez et al., 2018), and by the widths of the classes. The
    classes faster than raindrops of the same diameter are set to NaN.
    """
    D, V = par["diameter"], par["velocity"]
    length, width = PARSIVEL_SHEET
    area = 1e-6 * (length - D) * (width - D)
    psvd = (par["spectrum"] / PARSIVEL_DT / (area * par["diameter_width"])
            / (V * par["velocity_width"]))
    return psvd.where(V < rain_speed(D, elevation))


def air_density_factor(h):
    """Increase of the fall speed with height for the air density, v ~ rho^-0.4
    (Foote and du Toit, 1969), as the polynomial of the U.S. Standard
    Atmosphere used by Peters et al. (2005). `h` in m."""
    return 1 + 3.68e-5 * h + 1.71e-9 * h ** 2


def size_velocity(psvd, par):
    """Size distribution and mean fall speed per diameter class.

    Returns ``psd`` (m-3 mm-1), ``vd`` (m/s), its standard deviation and the
    standard error of the mean, which the fit uses as uncertainty. A class
    without spread has no usable mean velocity.
    """
    dv = par["velocity_width"]
    V = par["velocity"]
    psd = (psvd * dv).sum("velocity")
    vd = (V * psvd * dv).sum("velocity") / psd
    vd_std = np.sqrt(((V - vd) ** 2 * psvd * dv).sum("velocity") / psd)
    vd_sem = vd_std / np.sqrt(psd)
    vd = vd.where((vd_std > 0) & (vd_sem > 0))
    return xr.Dataset(dict(psd=psd, vd=vd, vd_std=vd_std, vd_sem=vd_sem))
