"""The averaging scales of the paper: the coupled family and the window.

    python select_scales.py path/to/earthcare path/to/mrr

`earthcare` holds the EarthCARE files of data/earthcare_files.csv: the C-FMR
frames of the structure function and the files of the four scored
overpasses. `mrr` holds the monthly files of the 5 min MRR archive listed in
data/mrr_files.csv (Zenodo, doi:10.5281/zenodo.22923006, version 1.0.2).

The script prints the coupled family, the segment of each ground window from
20 to 120 min, then the mutual information along it and the window chosen
(Sect. 3.5 and 4.1 of the paper), in about three minutes.
"""

import argparse
import sys
import warnings

import pandas as pd

from snowpair import compare, ground, io, scales


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("earthcare", help="folder with the EarthCARE files")
    ap.add_argument("mrr", help="folder with the monthly files of the MRR archive")
    ap.add_argument("--weighting", default=ground.WEIGHTING_FILE,
                    help="range weighting of the CPR (CPR_PointTargetResponse.txt)")
    ap.add_argument("--verify", action="store_true",
                    help="check the files against their checksums")
    args = ap.parse_args(argv)

    files, problems = io.earthcare_files(args.earthcare, verify=args.verify)
    months, more = io.mrr_files(args.mrr, verify=args.verify)
    m = io.manifest()
    scored = sorted(m.loc[m.scored == 1, "overpass"].unique())
    needed = set(m.loc[m.overpass.isin(scored) | (m.structure == 1), "file"])
    problems = [p for p in problems if p.split(": ", 1)[1] in needed] + more
    if problems:
        print("\n".join(problems))
        sys.exit("%d files are not usable" % len(problems))
    weighting = ground.range_weighting(args.weighting)
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    fmr = [files[f]["CPR_FMR_2A"] for f in sorted(m.loc[m.structure == 1, "overpass"].unique())]
    cpr = scales.cpr_series(fmr)
    interval = scales.profile_interval(fmr)
    r_cpr = scales.autocorrelation(cpr, scales.LAGS_CPR)
    r_mrr = scales.autocorrelation(scales.mrr_series(months), scales.LAGS_MRR)
    fam = scales.family(r_cpr, r_mrr, interval)
    print("Structure functions in %g-%g m a.s.l.: CPR %d frames in %d pieces, a profile every "
          "%.4f s; MRR %d months\n" % (*scales.BAND, len(fmr), len(cpr), interval, len(months)))
    print("Coupled family")
    print(fam.round(3).to_string(index=False))

    rows = []
    for f in fam.itertuples():
        p = pd.concat([compare.overpass_pairs(o, files[o], weighting, tau=f.tau, seconds=f.seconds,
                                              products=scales.PRODUCTS) for o in scored])
        rows.append(dict(tau=f.tau, seconds=f.seconds, **scales.information(p)))
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    print("\nMutual information (nats), with the leave-one-out minimum and maximum")
    print(table.round(3).to_string(index=False))
    lo, hi = scales.span(table)
    best = scales.choose(table)
    print("\nwindows whose I(Ze) does not depend on one overpass: %g-%g min; the highest I(Vd) without any "
          "one overpass among them: %g min, %.2f s (%.0f km)"
          % (lo, hi, best.tau, best.seconds, best.seconds * scales.GROUND_SPEED))


if __name__ == "__main__":
    main()
