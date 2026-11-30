# Inspection of GALFIT example 5010551

Inspected November 2, 2026, read-only, at
`/Users/rfinn/research/WISEsize/galfit_output/5010551`.
Source prefix: `SGA2025_15885p0329`. This is one field and does not establish
the quality or completeness of the full sample.

## Contents and consistency checks

The directory contains 32 regular files, totaling 2,558,112 bytes, with no
symbolic links. It includes:

- Prepared r, W1, and W3 images, sigma maps, and PSFs; additional z/FUV/NUV
  images and an image JPEG.
- Optical and WISE masks, and per-band `galsFOV` lists identifying one modeled
  galaxy, `5010551`.
- Nine GALFIT output FITS files: one unconvolved r fit, plus unconvolved and
  convolved fits for each free/fixed-geometry W1/W3 variant.
- `fit.log`, `galfit.input1`, `galfit.input2`, `galfit.01`, and `galfit.02`.

All nine output files open successfully. Their data planes exactly match their
named local input images. The residual planes agree with data minus model to
floating-point precision, and recomputing the reduced chi-square from each
residual/sigma image and stored degrees of freedom reproduces the header value
to its recorded precision. These checks validate internal consistency, not the
scientific adequacy of the model or noise estimates.

The r image is 243 × 243 pixels at 0.262 arcsec/pixel; W1 and W3 are 23 × 23
pixels at 2.75 arcsec/pixel. Both masks are entirely zero, so no pixels are
masked in these fits. All supplied sigma pixels are finite and positive.

## Selected fitted parameters

Numbers below come directly from the model headers; uncertainties are GALFIT's
reported formal errors. Radii are in pixels of the fitted band.

| Fit | Effective radius | Sérsic n | Reduced chi-square |
| --- | --- | --- | --- |
| r, unconvolved | 28.3793 ± 0.0458 | 0.7665 ± 0.0019 | 1.268790 |
| W1, convolved, free geometry | 2.5655 ± 0.0253 | 0.8140 ± 0.0352 | 2.074082 |
| W1, convolved, fixed geometry | 2.4662 ± 0.0237 | 0.7721 ± 0.0369 | 2.444587 |
| W3, convolved, free geometry | 2.5277 ± 0.1190 | 0.008540 ± 0.01408, asterisk-marked | 0.695364 |
| W3, convolved, fixed geometry | 1.5781 ± 3.3033 | 0.0590 ± 6.5017 | 0.693426 |

The fixed-geometry WISE headers hold both axis ratio (`0.4400`) and position
angle (`11.3700` degrees) fixed. These agree with the r-band fit to the precision
used for the constraints. The r fit has no PSF convolution despite an r PSF file
being present; the WISE `out2` files explicitly name their PSFs.

## QC interpretation

- The fixed-geometry W3 radius has a formal uncertainty larger than its fitted
  value, and its Sérsic index is very poorly constrained. The free W3 Sérsic
  index is asterisk-marked in both the FITS header and log. Flag both variants
  for scientific review; a reduced chi-square near 0.69 does not establish a
  reliable size.
- The visual diagnostic shows much weaker source contrast in W3 than in W1,
  as well as structured residuals in r and W1. The all-zero masks leave visible
  surrounding sources unmasked. Review whether contamination or model mismatch
  materially affects the adopted sizes before accepting this field.
- The free and fixed W3 radii differ substantially. Do not use this example's
  W3/W1 ratio as an accepted paper measurement without resolving its QC status.
- PSFs are 31 × 31 pixels in W1/W3; their stored sums are approximately 1.0085
  and 0.8401. Record cropping and normalization conventions during handoff;
  those sums alone do not demonstrate a fitting error.

## Implications for grawp

This example supplies the prepared images, sigma maps, masks, and PSFs needed
for fit-only reproduction without rebuilding the image collection. Use a new
work/output directory with the shared source products exposed read-only, and
separate work areas for concurrently run variants.

The generic input/restart filenames retain only the final free-W1 run. The
multi-run log and per-variant output headers preserve additional results, but
the directory does not contain separate initial input files for every band and
variant. Future runs should archive inputs, restart files, logs, command,
configuration, environment, and code version for each variant.

The run-level parameter file, parent/photometry catalogs, `PrimaryDirs.txt`, and
collected `wisesize_galfit_r.fits` are not in this example directory. They remain
needed to reproduce the catalog-driven pipeline and fixed-geometry stages.
The inspected model headers do not provide a GALFIT executable version.

Retain this field in the migration pilot as a difficult/uncertain W3 case;
add a well-constrained W3 control and a multi-galaxy group field. Matching a
problematic result demonstrates reproduction, not scientific acceptance.
