# Releasing

## Where the code lives

The working copy of this package is a folder inside the author's research
repository, where it sits next to the analysis it was extracted from. This
repository receives one commit per release, whose content is that folder as
it stands in the working repository. Nothing is edited here directly.

From the working repository, with `snowpair` a remote pointing at this
repository (`git remote add snowpair https://github.com/giacom0rovers1/snowpair.git`
the first time):

```bash
git fetch snowpair
parent=$(git rev-parse --verify -q snowpair/main)      # empty before the first release
commit=$(git commit-tree HEAD:snowpair ${parent:+-p $parent} -m "snowpair X.Y.Z")
git push snowpair $commit:refs/heads/main
```

The commit carries the tree of the folder at `HEAD` and has the previous
release as its parent, so the history of this repository is the sequence of
the releases.

## Repository metadata

The GitHub *About* field, capped at 350 characters:

> Evaluation of the EarthCARE Cloud Profiling Radar in snowfall against a
> ground-based Micro Rain Radar and Parsivel: K- to W-band conversion of the
> Doppler spectra, window averages with block-bootstrap intervals, scores
> with leave-one-out ranges, and the averaging scales from the structure
> functions of the reflectivity.

Topics: `earthcare`, `radar`, `snowfall`, `antarctica`, `validation`,
`micro-rain-radar`, `disdrometer`, `remote-sensing`, `xarray`.

## Cutting a release

Zenodo archives this repository on every GitHub release and mints a DOI for
it. The metadata come from `.zenodo.json`: the author and the contributors
with their ORCIDs, the licence, the keywords and the related identifiers.
The code has one author. The co-authors of the paper are listed as
contributors and are credited as authors through the paper, which
`CITATION.cff` names as the preferred citation.

1. Bump `__version__` in `snowpair/__init__.py` and `version` in
   `.zenodo.json` and in `CITATION.cff`. The three must agree.
2. Update `CITATION.cff` if the author list or the status of the paper
   changed, and check the sections and appendices the code cites against the
   version of the paper the release goes with.
3. From a clean folder, install the requirements and run both scripts with
   `--verify`: `score_overpasses.py` has to print Table 3 of the paper and
   `select_scales.py` the coupled family and the window.
4. Commit the changes in the working repository and push the folder out as
   above.
5. On GitHub, draft a release with the tag `vX.Y.Z`. Zenodo ingests it and
   publishes a new version of the record, under the same concept DOI.
6. Put the new version DOI wherever it is cited, starting with the code and
   data availability of the paper.

The integration archives the repository as it stands at the tag, so anything
not committed is not in the deposit. That is why the ground file and the two
lists of files to download are tracked files, and why this folder carries a
`.gitattributes` that keeps them out of Git LFS: an LFS pointer would travel
instead of the data. The range weighting of the CPR is not tracked: the user
downloads it (README).

## A record cannot be linked afterwards

Zenodo cannot attach a GitHub repository to a record that already exists. A
manual deposit and a release-born one are two records with two concept DOIs
and no way to merge them, so the package is deposited only through releases.
