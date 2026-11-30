# Initial combined GALFIT catalog audit

Inspected November 2, 2026, read-only, under
`/Users/rfinn/research/WISEsize/galfit_output`.

## Identity and sample coverage

All five combined FITS tables have 28,256 rows, unique OBJIDs, and identical ID
ordering. Their IDs exactly equal, in order, the rows selected by
`galfit_sample_flag` in the 47,772-row local
`/Users/rfinn/research/WISEsize/conger_tables/wisesize_parent_v0.fits`.
This establishes coverage of that catalog's selected sample, not successful
fitting of every object.

For the downloaded field `5010551`, the radius, Sérsic index, axis ratio, and
position angle in the tables match the individual output headers for all nine
available fits (unconvolved r and free/fixed W1/W3, each with two stages).
This is direct evidence linking the tables to that example, not a verification
of every row's provenance.

## Initial census

Use unconvolved columns for the r counts below and convolved (`C`-prefixed)
columns for WISE. Flag counts and zero-row counts are separate categories;
neither accounts for all scientific QC failures.

| File | All fit values zero in adopted stage | Numerical-error flag set in adopted stage |
| --- | ---: | ---: |
| `wisesize_galfit_r.fits` | 1,602 | 650 |
| `wisesize_galfit_W1.fits` | 1,015 | 2,221 |
| `wisesize_galfit_W1-fixBA.fits` | 1,724 | 1,230 |
| `wisesize_galfit_W3.fits` | 1,536 | 10,502 |
| `wisesize_galfit_W3-fixBA.fits` | 2,406 | 8,515 |

Here, an all-zero fit row means every position, magnitude, radius, Sérsic index,
axis ratio, position angle, sky, and reduced chi-square value in that stage is
zero. All such rows have a false numerical-error flag. The cached collector
initializes rows to zero and skips absent output files; consequently a false
error flag is insufficient to establish that a fit exists. Distinguish absence,
execution failure, deliberate omission, and scientific rejection in a rebuilt
status catalog.

Both `CHI2NU` and `CCHI2NU` are zero for every row in all five files. The cached
`origin/wisesize:gather_all_output_params_ws.py` creates these columns but never
assigns the output header's `CHI2NU`. This explains the observed zeros in the
cached implementation; confirm the actual production collector version during
handoff. Recover these values from individual output headers, not from rerunning
GALFIT solely to repair the tables.

The r catalog also has 1,165 positive convolved radii, although the cached page
builder uses only unconvolved r fits and the example has no convolved r output.
Their provenance and intended use remain unverified; do not assume the r table
contains only one fitting stage across the full sample.

The fixed W3 fit of `5010551` is an example of an uncertain result with no
numerical-error flag: `CRE = 1.5781 +/- 3.3033` pixels. Add uncertainty and model
review criteria beyond GALFIT's asterisk-derived flags.

## Webpage catalog dependencies

The cached `origin/wisesize:build_galfit_webpages_ws.py` reads the parameter file
at `~/github/mucho-galfit/paramfile.txt`. Its configured inputs are:

- `main_catalog`: `/mnt/astrophysics/wisesize/wisesize_galfit_parent_v0.fits`.
  The active page code accesses `OBJID`, `RA`, `DEC`, and `OBJNAME`.
- `phot_catalog`: `/mnt/astrophysics/wisesize/wisesize_galfit_phot_v0.fits`.
- `mock_ephot_name`: `/mnt/astrophysics/lsdr9-wisesize/wisesize_ephot_mock.fits`,
  intended as an alternative to the photometry catalog.

There is a loading bug: `create_mock_ephot` is read as a string and tested
directly, so even the configured value `"0"` selects the mock catalog. The loaded
`ephot` array has no subsequent use in the inspected webpage file. That load can
be removed when adapting the page builder, or the boolean parsing corrected if
photometry is intended to be used later.

The local `conger_tables/wisesize_parent_v0.fits` and
`conger_tables/wisesize_phot_v0.fits` both contain all 28,256 fit OBJIDs, but neither
has `OBJNAME`. They cannot be substituted unchanged for the cached page builder's
expected main catalog. An explicit fallback label using OBJID or SGAID would
avoid needing galaxy names for inspection pages.

The combined GALFIT catalogs are not read by the webpage builder; measurements
and displayed models/residuals come directly from each galaxy's output FITS.
The index builder reads the configuration and generated page directories, with
no catalog load. Its cached `OBJID` directory-name filter will need adjustment
for the numeric directory names seen here.
