# snowpair

How well does the EarthCARE Cloud Profiling Radar see snowfall in the lowest
kilometre? The comparison method of Roversi et al., *Evaluation of EarthCARE
CPR reflectivity and Doppler velocity products over coastal East Antarctica
with ground-based radar and disdrometer observations* (Atmospheric
Measurement Techniques, in preparation), at Mario Zucchelli Station.

From the public EarthCARE baselines and the ground data it carries, the
package reproduces the scores of Table 3 of the paper and the selection of
its averaging scales.

## Run it

```
pip install -r requirements.txt
python score_overpasses.py path/to/earthcare
python select_scales.py path/to/earthcare path/to/mrr
```

Three sets of files are downloaded first.

* The EarthCARE files listed with their checksums in
  `data/earthcare_files.csv`, all distributed through ESA MAAP: for the four
  scored overpasses `CPR_FMR_2A`, `CPR_CD__2A`, `CPR_CLD_2A` and
  `ACM_CAP_2B` of baseline BA from ESA and `CPR_CLP_2A` of baseline CB from
  JAXA, and the `CPR_FMR_2A` frames of the structure function (column
  `structure`). They can sit in any layout under the folder given to the
  scripts.
* The range weighting of the CPR, `CPR_PointTargetResponse.txt` (5313 bytes,
  md5 44feded83d205e3856af4893fb0b2dca), from the test data of Orbital-Radar
  (Pfitzenmaier and Risse, 2024, <https://doi.org/10.5281/zenodo.12547896>,
  CC BY 4.0), into `data/`.
* For the scales only, the 63 monthly files of the 5 min MRR archive listed
  in `data/mrr_files.csv`, November 2018 to May 2025, from version 1.0.2 of
  <https://doi.org/10.5281/zenodo.22923006>.

`score_overpasses.py` prints Table 3 for these baselines, with the
leave-one-out ranges and the offset of each overpass, in about a minute.
`select_scales.py` prints the coupled family of windows and segments, the
mutual information along it and the window chosen, in about three minutes.
Both take `--verify` to check the files against their checksums.

The Doppler velocity is positive downward for the CPR and for the ground
(up to version 1.0.0 it was positive upward).

![Processing chain of the comparison](docs/method_flow.png)

## What is in it

* `snowpair.ground`: the MRR spectrum corrected for the tilt of the beam,
  reflectivity and Doppler velocity from it, the MRR on the levels of the
  comparison through the range weighting of the CPR, and the size and
  velocity distribution of the Parsivel.
* `snowpair.k2w`: the conversion of the MRR spectra to the W band of the CPR
  (Bracci et al., 2023), with a fall-speed relation fitted on the Parsivel
  over moving windows of 25 min in the minutes of precipitation with calm
  air, and a fixed relation of the station elsewhere.
* `snowpair.cpr`: the five CPR products, the segment around the closest
  approach, the heights above the geoid profile by profile, and the masks.
* `snowpair.average`: window averages in linear units, conditional on
  detection, with 95 % intervals from a circular block bootstrap.
* `snowpair.scores`: pairs, scores and leave-one-out ranges.
* `snowpair.scales`: the structure functions of the reflectivity along the
  track and in time, the coupled family, and the mutual information along it
  with the rule that picks the window.
* `snowpair.kuo`: the ratio of the conversion, rebuilt from the database of
  Kuo et al. (2016).
* `data/mzs_ground_overpasses.nc`: the 1 min MRR spectra and Parsivel
  matrices of the 11 overpasses of the paper, the MRR over 120 min around
  each and the Parsivel over 150 min around the overpass plus 19 min, with
  two derived grids: the correction for the tilt of the MRR beam at each
  minute and range gate, and a flag of calm air, the wind of the Eneide
  station below 6 m/s.
* `data/k2w_aggregate_ratio.csv`: the ratio of the W- and K-band
  backscattering cross sections of snow aggregates that the conversion
  uses.

## Reproducing the published numbers

The rows C-FMR (BA) and CPR_CLP of Table 3 come out to every digit, with
their leave-one-out ranges. The C-FMR and C-CD rows of the paper are
baseline BD: the public BA gives the same R², bias, RMSE and slope within
0.01. The scores of the paper for C-CLD and ACM-CAP come from development
baselines that are not public (BB and BD). For the public BA,
`score_overpasses.py` gives

| | N | R² | bias | RMSE | slope |
|---|---|---|---|---|---|
| C-CLD Ze | 22 | 0.92 | −2.38 | 3.36 | 0.77 |
| C-CLD+att Ze | 22 | 0.93 | −1.81 | 2.63 | 0.89 |
| ACM-CAP Ze | 22 | 0.93 | −2.31 | 3.24 | 0.78 |
| C-CLD Vd | 22 | 0.55 | −0.16 | 0.21 | 0.73 |
| ACM-CAP Vd | 22 | 0.58 | −0.18 | 0.22 | 0.76 |

The paper uses the surface clutter of the development C-FMR for the forward
models too, and in 05898G it calls one more bin clutter at 600 m than the
public one does. That changes the scores of C-CLD by at most 0.015.

`select_scales.py` gives the coupled family of the paper to 0.01 s, 4.14 s
(30 km) at 60 min, and the mutual information along it within 0.007 nats
of the paper, which computes it with C-FMR of baseline BD. The information
of Ze does not depend on a single overpass from 60 to 120 min, and the paper
adopts the shortest of these windows.

## The cross sections of the aggregates

The conversion needs the ratio of the W- and K-band backscattering cross
sections of snow aggregates as a function of diameter. It comes from the
database of Kuo et al. (2016, doi:10.1175/JAMC-D-15-0130.1), distributed
through OpenSSP (<https://particlescattering.org/OpenSSP/>): the median cross
section of every aggregate of the database per diameter bin, smoothed with a
LOESS in log-log space, at 23.8 and 94.1 GHz. The 27 rows of the ratio are in
`data/k2w_aggregate_ratio.csv`. The database itself is not redistributed:
with its two files `023.816GHz.h5` and `094.065GHz.h5` downloaded from
OpenSSP,

```
python -m snowpair.kuo path/to/kuo
```

rebuilds the ratio and prints its largest difference from the one of the
package (5e-5 dB, the rounding of the file).

## Observations

The MRR-2 and Parsivel records of Mario Zucchelli Station are openly
available as monthly archives at 5 min:

* <https://doi.org/10.5281/zenodo.22923006> (MRR-2)
* <https://doi.org/10.5281/zenodo.22922844> (Parsivel)

The conversion works on the Doppler spectra, which those archives do not
carry. The ground file holds the 1 min spectra and matrices for the windows
of the overpasses: the MRR processed with IMProToo (Maahn and Kollias, 2012)
with the gate at 105 m recovered, and the class of each minute by the rule
of the companion paper, released as snowreach
(<https://doi.org/10.5281/zenodo.23087597>), whose noise the comparison
leaves out.

The two derived grids come from public archives that the package does not
redistribute. The tilt of the beam follows the model of the technical report
on the MRR record of the station (Roversi et al., in preparation), with the
wind of the auxiliary product AUX_MET_1D of EarthCARE scaled to that of the
Eneide station; the flag of calm air uses the hourly wind of Eneide, from
the Italian Antarctic Meteo-Climatological Observatory
(<https://www.climantartide.it/>).

## Methods that are not ours

The package carries the method of the paper, and several of its parts come
from others. The code names them where they enter:

* the conversion to the W band is the spectral method of Bracci et al.
  (2023), doi:10.1016/j.rse.2023.113630;
* the cross sections come from the database of Kuo et al. (2016);
* the range weighting is applied as Orbital-Radar does (Pfitzenmaier et al.,
  2025, doi:10.5194/gmd-18-101-2025), with the pulse length of Lamer et al.
  (2020, doi:10.5194/amt-13-2363-2020);
* the co-location geometry and the mutual information follow Martin et al.
  (2026, doi:10.5194/amt-19-3511-2026);
* the MRR spectra are those of IMProToo (Maahn and Kollias, 2012,
  doi:10.5194/amt-5-2661-2012), and the effective area of the Parsivel that
  of Angulo-Martinez et al. (2018).

## Citing

`CITATION.cff` gives the paper, which is what to cite for the method, and the
package, which is what to cite for the code, by the DOI of the version used.

## Support

This is research code released alongside a paper. Questions and reports of
things that do not work are welcome through the issue tracker, and are
answered when the author can.

## Licence

BSD 3-Clause. See `LICENSE`.

## Acknowledgements

The package was assembled from the analysis code of the paper with Claude
Opus 5.5 (Anthropic), used through Claude Code: it extracted the method from
a larger working repository, wrote the command-line scripts and the
documentation, and checked the result against the production of the paper.
The methods are those of the paper, and the decisions about what to release
and the verification of the outcome are the author's.
