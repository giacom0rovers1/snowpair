"""Scores of the CPR products against the ground, Table 3 of the paper.

    python score_overpasses.py path/to/earthcare

The folder holds the EarthCARE files listed in data/earthcare_files.csv, in
any layout. The script pairs the four scored overpasses at the adopted
configuration (60 min, delay of 19 min, 4.14 s), prints the scores with
their leave-one-out ranges and the mean offset of each overpass, and with
--out writes the pairs and the scores as CSV.

The range weighting of the CPR is read from data/CPR_PointTargetResponse.txt
(see the README for where to download it), or from --weighting.
"""

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd

from snowpair import compare, cpr, ground, io, scores


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("earthcare", help="folder with the EarthCARE files")
    ap.add_argument("--weighting", default=ground.WEIGHTING_FILE,
                    help="range weighting of the CPR (CPR_PointTargetResponse.txt)")
    ap.add_argument("--verify", action="store_true",
                    help="check the files against the checksums of the paper")
    ap.add_argument("--out", help="folder for pairs.csv, scores.csv, offsets.csv")
    args = ap.parse_args(argv)

    files, problems = io.earthcare_files(args.earthcare, verify=args.verify)
    m = io.manifest()
    scored = sorted(m.loc[m.scored == 1, "overpass"].unique())
    needed = set(m.loc[m.overpass.isin(scored), "file"])
    problems = [p for p in problems if p.split(": ", 1)[1] in needed]
    if problems:
        print("\n".join(problems))
        sys.exit("%d EarthCARE files of the scored overpasses are not usable" % len(problems))
    weighting = ground.range_weighting(args.weighting)

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    p = pd.concat([compare.overpass_pairs(f, files[f], weighting) for f in scored])
    loo = scores.leave_one_out(p)
    tab = scores.summary(loo)
    off = scores.offsets(p)

    pd.set_option("display.width", 160)
    print("Overlap layer, %d overpasses, tau = %g min, segment = %g s (%.0f km)\n"
          % (len(scored), compare.TAU, compare.SECONDS, compare.SECONDS * cpr.GROUND_SPEED))
    print(tab.round(2).to_string(index=False))
    print("\nOffset CPR minus ground per overpass")
    for var in ("Ze", "Vd"):
        print(off[off["var"] == var].pivot(index="frame", columns="name",
                                           values="offset").round(2).to_string())
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        p.to_csv(out / "pairs.csv", index=False)
        loo.to_csv(out / "scores.csv", index=False)
        off.to_csv(out / "offsets.csv", index=False)


if __name__ == "__main__":
    main()
