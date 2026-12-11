# Changes

## 1.1.0

* The Doppler velocity is positive downward, for the CPR products and for the
  MRR, as in the revised manuscript. Up to 1.0.0 it was positive upward: the
  bias of Vd changes sign, and the ends of its leave-one-out range swap. The
  other scores and all those of Ze do not change.
* `snowpair.scales.choose` takes the shortest window whose information of Ze
  does not depend on a single overpass. The information of Vd no longer enters
  the choice. The window is the same, 60 min.
* The flow chart of the method in the README.

## 1.0.0

First release.
