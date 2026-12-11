"""snowpair: comparison of the EarthCARE CPR with a ground-based radar profiler.

The method of Roversi et al., *Evaluation of EarthCARE CPR reflectivity and
Doppler velocity products over coastal East Antarctica with ground-based
radar and disdrometer observations* (Atmospheric Measurement Techniques, in
preparation), at Mario Zucchelli Station:

* :mod:`snowpair.ground` corrects the MRR spectrum for the tilt of the beam,
  takes reflectivity and Doppler velocity from it and brings them onto the
  levels of the comparison with the range weighting of the CPR, and gives
  the size and velocity distribution of the Parsivel;
* :mod:`snowpair.k2w` converts the MRR spectra to the W band with a
  fall-speed relation measured by the Parsivel (Bracci et al., 2023);
* :mod:`snowpair.cpr` reads the CPR products and takes the segment around
  the closest approach, on the same levels;
* :mod:`snowpair.average` averages each side over its window, conditionally
  on detection, with a circular block bootstrap for the intervals;
* :mod:`snowpair.scores` pairs the two sides and scores them, with the
  leave-one-out ranges;
* :mod:`snowpair.compare` runs one overpass from end to end at the adopted
  configuration;
* :mod:`snowpair.scales` couples the CPR segment with the ground window and
  picks the window from the mutual information along the coupled family;
* :mod:`snowpair.kuo` rebuilds the ratio of the conversion from the database
  of Kuo et al. (2016).

The ground data of the overpasses of the paper are in the ground file of the
package (:mod:`snowpair.io`).
"""

# snowpair.kuo is left out of the imports: it runs as python -m snowpair.kuo
from . import average, compare, cpr, ground, io, k2w, scales, scores  # noqa: F401

__all__ = ["average", "compare", "cpr", "ground", "io", "k2w", "kuo", "scales", "scores"]

__version__ = "1.1.0"
