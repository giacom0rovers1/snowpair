"""The CPR side: products, segment, heights and masks.

Five products of the public baselines are compared with the ground:

* C-FMR, the reflectivity of ``CPR_FMR_2A`` with the Doppler velocity of its
  companion ``CPR_CD__2A`` (ESA);
* CPR_CLP, the cloud profiling product of JAXA (``CPR_CLP_2A``);
* C-CLD (``CPR_CLD_2A``) and ACM-CAP (``ACM_CAP_2B``), whose moments are
  forward-modelled from the retrieved microphysics, and C-CLD+att, the
  forward reflectivity of C-CLD with its hydrometeor attenuation added back.

Each overpass is anchored at the time of closest approach of the ground track
to the station, and the CPR average is taken over a segment of fixed duration
centred on it, with a temporal window for the ground: the co-location
geometry of Martin et al. (2026, doi:10.5194/amt-19-3511-2026). The products give heights above the WGS84 ellipsoid, the
ground instruments above sea level: every profile is referred to the EGM96
geoid by subtracting its own geoid offset (X-JSG product definition), and the
JAXA product, which has none, takes the offset of C-FMR at the same time.
Then each profile is interpolated onto 100 m levels.

The masks keep, for each product, the bins that its own flags call valid.
C-FMR also decides for the others where the surface clutter is: the forward
models are not trusted inside it, and a level enters the comparison only if
at least half of the profiles of the segment see it free of clutter.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from geographiclib.geodesic import Geodesic
from scipy.interpolate import interp1d

#: Mario Zucchelli Station.
SITE = (-74.694, 164.115)

#: Speed of the CPR footprint along the ground track at the station, km/s.
#: A segment defined in seconds of flight is that many times 7.24 km long.
GROUND_SPEED = 7.24

#: Levels of the CPR profiles, m a.s.l.: the comparison uses 0-1200 m, the
#: levels down to -300 m keep the clutter below the surface in view.
LEVELS = np.arange(-300.0, 2201.0, 100.0)

#: A grid level falling between a valid bin and an empty one takes the valid
#: bin within this distance (m), so that the first bin above the clutter is
#: not lost to the interpolation.
EDGE_TOLERANCE = 50.0

#: C-FMR detection_status codes of the surface clutter (0 ground, 9 clutter
#: separated from the echo, 10 not separated).
CLUTTER = (0, 9, 10)

#: Fraction of the profiles of the segment that must see a level free of
#: clutter for the level to enter the comparison.
MIN_OBSERVABLE = 0.5

#: `sign` brings the Doppler velocity of each product to positive downward: the
#: products of ESA already are, that of JAXA is positive upward.
PRODUCTS = {
    "C-FMR": dict(
        Ze="reflectivity_corrected", Vd="doppler_velocity_best_estimate", sign=1,
        mask=("detection_status", (5, 6, 7, 8)),
        qc_Ze=("quality_status_Ze", (0,)), qc_Vd=("quality_status_vD", (0,))),
    "CPR_CLP": dict(
        Ze="cloud_radar_reflectivity_1km", Vd="cloud_doppler_velocity_1km", sign=-1,
        mask=("cloud_mask_cpr_1km", None)),
    "C-CLD": dict(
        Ze="reflectivity_factor_forward", Vd="doppler_velocity_forward", sign=1,
        qc_Ze=("retrieval_status", (0, 1, 2, 3)),
        qc_Vd=("doppler_velocity_quality_status", (0,))),
    "ACM-CAP": dict(
        Ze="CPR_reflectivity_factor_forward", Vd="CPR_doppler_velocity_forward", sign=1,
        qc_Ze=("convergence_status", (0, 1)),
        observed=("CPR_reflectivity_factor", "CPR_doppler_velocity")),
}
PRODUCTS["C-CLD+att"] = PRODUCTS["C-CLD"]

#: Reflectivities, interpolated in linear units.
DB = {"reflectivity_corrected", "cloud_radar_reflectivity_1km",
      "reflectivity_factor_forward", "CPR_reflectivity_factor_forward",
      "CPR_reflectivity_factor"}

#: Flags, interpolated to the nearest bin so that classes are never blended.
FLAGS = {"detection_status", "quality_status_Ze", "quality_status_vD",
         "cloud_mask_cpr_1km", "retrieval_status",
         "doppler_velocity_quality_status", "convergence_status"}

#: Variables read from each file.
VARIABLES = {
    "CPR_FMR_2A": ["reflectivity_corrected", "detection_status", "quality_status"],
    "CPR_CD__2A": ["doppler_velocity_best_estimate", "quality_status"],
    "CPR_CLD_2A": ["reflectivity_factor_forward", "doppler_velocity_forward",
                   "retrieval_status", "doppler_velocity_quality_status", "attenuation"],
    "ACM_CAP_2B": ["CPR_reflectivity_factor_forward", "CPR_doppler_velocity_forward",
                   "convergence_status", "CPR_reflectivity_factor", "CPR_doppler_velocity"],
    "CPR_CLP_2A": ["cloud_radar_reflectivity_1km", "cloud_doppler_velocity_1km",
                   "cloud_mask_cpr_1km"],
}


# -- reading --------------------------------------------------------------

def _read_esa(path, variables):
    """An ESA product on (along_track, bin), with the time as along_track."""
    with xr.open_dataset(path, engine="h5netcdf", group="ScienceData",
                         phony_dims="sort") as src:
        hdim = "CPR_height" if "CPR_height" in src.dims else "JSG_height"
        keep = variables + ["height", "latitude", "longitude", "time"]
        if "geoid_offset" in src:
            keep.append("geoid_offset")
        ds = src[keep]
        if hdim == "CPR_height":
            ds = ds.isel(CPR_height=slice(0, 177))   # the bins below have no height
        ds = ds.load()
    ds = ds.rename({hdim: "bin"}).assign_coords(along_track=ds["time"].values)
    return ds.drop_vars("time")


def _read_jaxa(path, variables):
    """CPR_CLP on (along_track, bin): its height axis is the same for every
    profile, and the fills (-9999) are not decoded."""
    data = xr.open_dataset(path, engine="h5netcdf", group="ScienceData/Data",
                           phony_dims="sort")
    geo = xr.open_dataset(path, engine="h5netcdf", group="ScienceData/Geo",
                          phony_dims="sort")
    with data, geo:
        d = data[variables].load()
        g = geo[["height", "latitude", "longitude", "time"]].load()
    d = d.rename({d[variables[0]].dims[0]: "along_track", d[variables[0]].dims[1]: "bin"})
    g = g.rename({g["height"].dims[0]: "along_track", g["height"].dims[1]: "bin"})
    h = g["height"]
    if not bool((h == h.isel(along_track=0)).all()):
        raise ValueError("%s: the height axis changes along the track" % Path(path).name)
    ds = xr.merge([d, g[["height", "latitude", "longitude"]]])
    ds = ds.assign_coords(along_track=g["time"].values)
    for v in variables:
        if v not in FLAGS:
            ds[v] = ds[v].where(~(ds[v] <= -9990))
    return ds


def read_product(product, files):
    """One product of one overpass, from a dict of paths by file type.

    `files` maps the file types (``CPR_FMR_2A``, ``CPR_CD__2A``,
    ``CPR_CLD_2A``, ``ACM_CAP_2B``, ``CPR_CLP_2A``) to the paths of the
    overpass. C-FMR reads two files, the others one.
    """
    if product == "C-FMR":
        fmr = _read_esa(files["CPR_FMR_2A"], VARIABLES["CPR_FMR_2A"])
        cd = _read_esa(files["CPR_CD__2A"], VARIABLES["CPR_CD__2A"])
        fmr = fmr.rename(quality_status="quality_status_Ze")
        fmr["doppler_velocity_best_estimate"] = cd["doppler_velocity_best_estimate"]
        fmr["quality_status_vD"] = cd["quality_status"]
        return fmr
    if product == "CPR_CLP":
        return _read_jaxa(files["CPR_CLP_2A"], VARIABLES["CPR_CLP_2A"])
    kind = {"C-CLD": "CPR_CLD_2A", "C-CLD+att": "CPR_CLD_2A", "ACM-CAP": "ACM_CAP_2B"}[product]
    return _read_esa(files[kind], VARIABLES[kind])


# -- geometry -------------------------------------------------------------

def closest_approach(ds, site=SITE):
    """Time of closest approach of the ground track to the site, and the
    distance there (km)."""
    geod = Geodesic.WGS84
    d = np.array([geod.Inverse(lat, lon, *site)["s12"] / 1e3
                  for lat, lon in zip(ds["latitude"].values, ds["longitude"].values)])
    i = int(np.argmin(d))
    return pd.Timestamp(ds["along_track"].values[i]), float(d[i])


def segment(ds, t0, seconds):
    """The profiles within `seconds` of flight centred on t0."""
    half = pd.Timedelta(seconds=seconds / 2)
    return ds.sel(along_track=slice(t0 - half, t0 + half))


def geoid_of(ds, reference=None):
    """Geoid offset of each profile: its own where valid, else that of the
    reference product at the nearest time within 1 s."""
    g = None
    if "geoid_offset" in ds:
        g = ds["geoid_offset"].values.astype(float)
        g = np.where(np.abs(g) < 1e3, g, np.nan)
        if not np.isfinite(g).any():
            g = None
    if g is None:
        if reference is None:
            raise ValueError("no geoid offset for this product and no reference")
        g = reference.reindex(along_track=ds["along_track"].values, method="nearest",
                              tolerance=pd.Timedelta("1s")).values.astype(float)
    s = pd.Series(g)
    if s.isna().any() and s.notna().sum() >= 2:
        s = s.interpolate(method="nearest")
    return xr.DataArray(s.ffill().bfill().values, dims="along_track",
                        coords=dict(along_track=ds["along_track"]))


def _interp_edges(z, x, grid, tol):
    """Linear interpolation of x(z) on `grid`, taking the nearest bin within
    `tol` where one of the two neighbours is empty."""
    ok = np.isfinite(z)
    z, x = z[ok], x[ok]
    order = np.argsort(z)
    z, x = z[order], x[order]
    lin = interp1d(z, x, bounds_error=False, fill_value=np.nan, assume_sorted=True)(grid)
    if len(z) < 2:
        return lin
    i = np.clip(np.searchsorted(z, grid), 1, len(z) - 1)
    pick = np.where(np.abs(grid - z[i - 1]) <= np.abs(z[i] - grid), i - 1, i)
    near = np.where(np.abs(z[pick] - grid) <= tol, x[pick], np.nan)
    return np.where(np.isfinite(lin), lin, near)


def to_levels(ds, geoid, levels=LEVELS):
    """Every profile of `ds` on the levels, from its heights above the geoid.

    Reflectivities are interpolated in linear units, flags to the nearest
    bin, the rest linearly.
    """
    z_all = ds["height"].broadcast_like(ds[[v for v in ds.data_vars if "bin" in ds[v].dims][0]])
    z_all = z_all.transpose("along_track", "bin").values - geoid.values[:, None]
    out = xr.Dataset(coords=dict(along_track=ds["along_track"], height=levels))
    for v in ds.data_vars:
        if v == "height":
            continue
        if "bin" not in ds[v].dims:          # one value per profile
            out[v] = ds[v]
            continue
        x_all = ds[v].transpose("along_track", "bin").values.astype(float)
        rows = []
        with np.errstate(divide="ignore", invalid="ignore"):
            for z, x in zip(z_all, x_all):
                if v in FLAGS:
                    ok = np.isfinite(z)
                    rows.append(interp1d(z[ok], x[ok], kind="nearest", bounds_error=False,
                                         fill_value=np.nan)(levels))
                elif v in DB:
                    rows.append(10 * np.log10(_interp_edges(z, 10 ** (x / 10), levels,
                                                            EDGE_TOLERANCE)))
                else:
                    rows.append(_interp_edges(z, x, levels, EDGE_TOLERANCE))
        out[v] = (("along_track", "height"), np.vstack(rows))
    return out


# -- masks ----------------------------------------------------------------

def _isin(da, values):
    return da.round().isin(list(values))


def moments(ds, product):
    """Ze (dBZ) and Vd (m/s, positive downward) of the valid bins of a product
    on the levels."""
    p = PRODUCTS[product]
    ze = ds[p["Ze"]]
    if product == "C-CLD+att":
        ze = ze + ds["attenuation"].fillna(0.0)
    vd = ds[p["Vd"]] * p["sign"]
    if "mask" in p:
        name, ok = p["mask"]
        echo = ds[name] > 0 if ok is None else _isin(ds[name], ok)
        ze = ze.where(echo)
        # the Doppler velocity of a weak echo is not reliable
        vd = vd.where(echo).where(ze > -25)
        vd = vd.where((vd > -1000) & (vd < 1000))
    if "qc_Ze" in p:
        name, ok = p["qc_Ze"]
        ze = ze.where(_isin(ds[name], ok))
    if "qc_Vd" in p:
        name, ok = p["qc_Vd"]
        vd = vd.where(_isin(ds[name], ok))
    if "observed" in p:
        # a forward model is kept only where its own CPR input is there
        z_obs, v_obs = p["observed"]
        ze = ze.where(np.isfinite(ds[z_obs]))
        vd = vd.where(np.isfinite(ds[v_obs]))
    return xr.Dataset(dict(Ze=ze, Vd=vd))


def clutter_rules(segments, fmr):
    """Apply the clutter of C-FMR to every product of an overpass.

    `segments` maps each product to its moments on the levels (from
    :func:`moments`), `fmr` is C-FMR on the levels. ACM-CAP loses everything
    up to the top of the clutter of each profile, C-CLD the bins that C-FMR
    calls clutter, and every product the levels that fewer than half of the
    profiles of the segment see free of clutter.
    """
    status = fmr["detection_status"].round()
    clutter = status.isin(list(CLUTTER))
    top = fmr["height"].where(clutter).max("height")
    out = {}
    for name, ds in segments.items():
        ds = ds.copy()
        if name == "ACM-CAP":
            t = top.interp(along_track=ds["along_track"], method="nearest",
                           kwargs={"fill_value": "extrapolate"}).fillna(-np.inf)
            ds = ds.where(ds["height"] > t)
        if name.startswith("C-CLD"):
            c = clutter.astype(float).interp(along_track=ds["along_track"], method="nearest",
                                             kwargs={"fill_value": "extrapolate"}) > 0.5
            ds = ds.where(~c)
        out[name] = ds
    observable = (status.notnull() & ~clutter).mean("along_track") >= MIN_OBSERVABLE
    return {name: ds.where(observable.reindex(height=ds["height"], fill_value=False))
            for name, ds in out.items()}


def overpass(files, seconds, products=tuple(PRODUCTS)):
    """The CPR moments of every product over the segment of one overpass.

    Returns ``(t0, distance_km, {product: Dataset})``, with ``Ze`` and ``Vd``
    over ``along_track`` and ``height``.
    """
    fmr = read_product("C-FMR", files)
    t0, dist = closest_approach(fmr)
    fmr = segment(fmr, t0, seconds)
    reference = geoid_of(fmr)
    fmr = to_levels(fmr, reference)
    segs = {}
    for name in products:
        if name == "C-FMR":
            lev = fmr
        else:
            ds = segment(read_product(name, files), t0, seconds)
            lev = to_levels(ds, geoid_of(ds, reference))
        segs[name] = moments(lev, name)
    return t0, dist, clutter_rules(segs, fmr)
