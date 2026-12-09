"""Reading the ground file of the package, and finding the files to download.

`data/mzs_ground_overpasses.nc` holds one group per overpass, ``<frame>/mrr``
and ``<frame>/parsivel``, with the 1 min MRR spectra and Parsivel matrices
around the time of closest approach t0: the MRR over t0 +- 60 min, half the
longest window of the coupled family, and the Parsivel over t0 + 19 +- 75 min,
which holds the moving fits of the conversion at that window. The MRR files
are those of IMProToo with the 105 m gate recovered, the whole dealiased
spectrum, and carry the class of each minute by the rule of the companion
paper (`snowreach_class`), the correction for the tilt of the beam at each
minute and gate (`tilt`) and the flag of calm air (`calm`, also on the
Parsivel minutes).

Two lists name the files to download, with their checksums:
`data/earthcare_files.csv`, the EarthCARE files of the overpasses and the
C-FMR frames of the structure function, and `data/mrr_files.csv`, the months
of the 5 min MRR archive (Zenodo, doi:10.5281/zenodo.22923006, version 1.0.2)
that the structure function of the paper reads.
"""

from pathlib import Path

import pandas as pd
import xarray as xr

DATA = Path(__file__).resolve().parents[1] / "data"
GROUND_FILE = DATA / "mzs_ground_overpasses.nc"
EARTHCARE_FILES = DATA / "earthcare_files.csv"
MRR_FILES = DATA / "mrr_files.csv"


def overpasses(path=GROUND_FILE):
    """The overpasses in the ground file, in time order."""
    with xr.open_dataset(path) as root:
        return root.attrs["overpasses"].split()


def open_ground(frame, path=GROUND_FILE):
    """MRR and Parsivel of one overpass, and its time of closest approach.

    Returns ``(mrr, par, t0)``.
    """
    mrr, par = (_load(path, frame + g) for g in ("/mrr", "/parsivel"))
    return mrr, par, pd.Timestamp(mrr.attrs["t0"])


def manifest():
    """The EarthCARE files: one row per overpass and file type, with the
    name, size and SHA-256 of the file the paper used, whether the overpass
    is scored, and whether the file enters the structure function."""
    return pd.read_csv(EARTHCARE_FILES)


def mrr_files(folder, verify=False):
    """Paths of the monthly MRR files of `data/mrr_files.csv` in `folder`,
    and the list of those missing or, with `verify`, different from Zenodo."""
    paths, problems = [], []
    for row in pd.read_csv(MRR_FILES).itertuples():
        path = Path(folder) / row.file
        if not path.exists():
            problems.append("missing: " + row.file)
        elif verify and _checksum(path, "md5") != row.md5:
            problems.append("different from Zenodo: " + row.file)
        else:
            paths.append(path)
    return paths, problems


def earthcare_files(folder, verify=False):
    """Paths of the EarthCARE files of every overpass, found by name anywhere
    under `folder`.

    Returns ``{overpass: {file type: path}}`` and the list of the files of
    the manifest that are missing or, with `verify`, differ from the ones of
    the paper.
    """
    found = {p.name: p for p in Path(folder).rglob("*.h5")}
    files, problems = {}, []
    for row in manifest().itertuples():
        path = found.get(row.file)
        if path is None:
            problems.append("missing: " + row.file)
            continue
        if verify and _checksum(path, "sha256") != row.sha256:
            problems.append("different from the paper: " + row.file)
            continue
        files.setdefault(row.overpass, {})[row.product] = path
    return files, problems


def _checksum(path, algorithm):
    import hashlib
    h = hashlib.new(algorithm)
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load(path, group):
    # read into memory and close, so the file is free to be opened again
    with xr.open_dataset(path, group=group) as ds:
        return ds.load()
