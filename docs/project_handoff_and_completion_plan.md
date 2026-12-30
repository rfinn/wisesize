# WISEsize handoff and completion plan

Prepared November 2, 2026. Working handoff window: November 2–December 2,
2026; confirm Kim's final working day and bring the sign-off forward if needed.
Owners and dates below are proposed, pending agreement with Kim and collaborators.

**November 30 update:** Rose and Greg chose a new SGAID-based GALFIT selection
rather than reconstructing Kim's historical sample. The
[implemented target selection and grawp workflow](galfit_grawp_workflow.md)
preserves all 48,629 parent rows, selects 28,078 targets, and provides pilot/full
submission bundles. Historical catalog membership remains separate from fit
success and scientific acceptance. The dated schedule below is the original
handoff proposal, not a statement that those milestones were completed.

## Outcomes

By Kim's departure, Rose should be able to explain the fitting choices, assess
the existing models, rerun individual targets or the full sample on grawp, and
regenerate the analysis tables without Kim operating the pipeline.

The full sample has already been run on draco, according to Rose. The immediate
scientific gap is substantial quality control of those models. Building the
grawp workflow is required; deciding whether to execute a full production rerun
depends on QC, reproduction of the existing fits, and any changes to the method.
Do not make a successful handoff contingent on finishing the paper in one month.

Keep source images in place on shared storage. Use a separate run directory for
grawp outputs so the September draco results remain available for comparison.

## Current evidence and remaining unknowns

Repository inspection used local files and cached remote branch references, not
a connection to draco or grawp. These references have not been fetched in this
chat and may lag Kim's working checkout.

| Item | Evidence / status |
| --- | --- |
| Fitting repository | `~/github/mucho-galfit`; local checkout is `main`. |
| Available branch references | `main`, `origin/main`, `origin/develop`, `origin/wisesize`. |
| WISEsize implementation | Cached `origin/wisesize` at `4bbc9e5f3b5129b7620b8f792cc5f2f5d7707aa7`, dated September 23, 2026. Confirm against Kim's actual draco checkout, including uncommitted and untracked code. |
| Virgo HPC implementation | Local `main` at `535ee8ffd991824518a07405fbe5b2b9d5ad4361`; `parallel/mksbatchgroups.py` and `parallel/mksbatchfile.py` provide SLURM array patterns. |
| Existing results | Rose reports `/mnt/astrophysics/wisesize/galfit_20260923` on draco; the cached WISEsize `paramfile.txt` also names `galfit_20260923/`. Contents and completeness have not been audited. |
| Shared image storage | Rose expects grawp to see `/mnt/astrophysics/wisesize`. Verify the exact mount on a compute node, including the targets of any symbolic links. No bulk image relocation is planned. |
| Other source-image path | Cached configuration names `/mnt/astro/sga2025/data/` as `data_root_dir`. Check whether a fit-only rerun can use the prepared September images entirely; verify this additional mount only if setup/rebuilding needs it. |
| Sample and keys | Existing WISEsize scripts use `OBJID`, group primaries, and `PrimaryDirs.txt`. Current `wisesize` table code joins GALFIT results to an SGAID-based parent; freeze the mapping and catalog versions. |
| Scientific measurements | WISEsize branch README describes W3/W1 sizes. The fitting script can constrain WISE axis ratio and position angle using an r-band fit table. Confirm the adopted fit variants and measurement definitions with Kim. |
| Draft | A draft exists, per Rose; location, figure inventory, and remaining analyses are handoff items. |
| QC | Rose reports no significant QC of the full-sample GALFIT models yet. A completed process or present FITS file is not evidence of an acceptable model. |

## Four-week schedule

| Window | Kim's priority | Rose / Codex priority | Deliverable and completion check |
| --- | --- | --- | --- |
| Week 1: Nov 2–8 | Walk through the exact draco commands, sample, fit choices, output layout, exceptions, and draft. Identify the authoritative run. | Inventory files and sample coverage; preserve code/configuration and existing outputs; specify the paper's core measurements and figures. | Run inventory, sample/ID map, command record, draft/figure checklist, and a representative validation set with known examples. |
| Week 2: Nov 9–15 | Review a first set of models with Rose and explain failures and manual interventions. | Port configuration and the array launcher; verify shared storage and environment on grawp; reproduce the pilot. | A grawp pilot with matched inputs, comparison report, failure logs, and a preliminary QC rubric. Investigate differences before scaling. |
| Week 3: Nov 16–22 | Resolve unclear cases and document the choices that matter scientifically. | Complete sample-wide automated QC; inspect the stratified visual sample; test targeted retries and the full-sample run manifest; estimate runtime and storage. | Full-sample grawp rerun command ready, pilot validated, QC census and prioritized repair list. Decide whether the next production action is a full rerun or targeted reruns. |
| Week 4: Nov 23–29 | Review methods text, figure inventory, unresolved issues, and the handoff package. | Run the chosen production work if ready; regenerate tables and one core draft figure; independently repeat the documented workflow. | Rose runs a target and collects its result without Kim operating the pipeline; each remaining task has an owner and completion criterion. |
| Buffer: Nov 30–Dec 2 | Answer final bounded questions before the confirmed departure date. | Archive the agreed baseline, record outstanding decisions, and set the next paper milestone. | Handoff sign-off, even if long compute jobs or scientific analyses remain in progress. |

Use one short weekly review to update this plan, inspect examples together, and
resolve decisions. Reserve Kim's remaining time for undocumented knowledge and
scientific judgment as well as troubleshooting.

An initial [inspection of downloaded field 5010551](galfit_example_5010551.md)
confirms that prepared inputs and all nine expected r/W1/W3 fit outputs are
available for that field. Its W3 fits require QC review; keep it as a difficult
pilot case and add a well-constrained W3 control and a multi-galaxy field.

An [initial combined-catalog audit](galfit_combined_catalog_audit.md) verifies
that the five downloaded tables cover the same 28,256 selected parent-sample
IDs. It identifies zero-filled missing fits and unpopulated chi-square columns;
repair catalog status and extract chi-square values from output headers before
using those columns for QC. It also records webpage catalog dependencies.

## Week 1 handoff package

- [ ] Record Kim's actual draco repository path, branch, commit, local changes,
  auxiliary repositories, notebooks, shell scripts, and the exact commands used
  for the September run. Preserve local changes before updating any checkout.
- [ ] Save the exact parameter file, parent and photometry catalogs, primary/group
  list, OBJID-to-SGAID mapping, input image/mask/PSF identities, and environment
  used for that run. Record file counts, sizes, and checksums for key artifacts;
  keep an image manifest and verify checksums for the pilot inputs.
- [ ] Preserve the September outputs and logs; establish a verified backup or
  snapshot according to available storage. A shared mount is not itself a backup.
- [ ] Count expected targets, independent group fields, and per-band fit variants
  separately. Establish which objects are missing, failed, or only partly fitted.
- [ ] Document optical versus WISE fitting stages, convolution, starting values,
  sky treatment, masks, PSF source/cropping, fixed geometry, Sérsic limits, retries,
  manual edits, and which output columns the paper actually uses.
- [ ] Locate the draft and all figure scripts/data. Label each figure as existing,
  needing a rerun, needing QC, or not yet implemented. Agree the minimum paper scope.
- [ ] List known difficult targets, successful controls, and unresolved scientific
  issues. Preserve rejected fits and exclusion reasons as well as accepted ones.

## Grawp migration specification

Use the WISEsize implementation as the scientific baseline and reuse the Virgo
array pattern. Preserve fitting behavior during the first migration; evaluate
method changes separately with explicit versions and comparisons.

1. **Verify shared storage and permissions.** From a compute job, read real source
   images, noise images, masks, PSFs, and catalogs under the existing paths.
   Resolve symlinks and check their destinations. Verify writes in a new output
   location. If paths differ, configure the mapping rather than duplicating the
   full image collection. Do not run the legacy scripts inside the baseline run:
   the fitter removes intermediate files and writes new results in its work area.
2. **Freeze and configure the code.** Confirm Kim's code version before choosing
   the migration base. Replace hard-coded parameter/import paths with an explicit
   configuration or command-line interface. Make run root, input manifest,
   catalogs, executables, band, and fit variant explicit. Remove the dependence
   on the submission directory. Record each run's code and configuration version.
3. **Prepare the environment once.** Capture the working draco Python and GALFIT
   versions and external dependencies; verify the selected environment on a
   grawp compute node. Audit imports against the old requirements file. Confirm
   actual modules and resource limits on grawp. Remove package installation from
   array tasks; the current launchers install `typing-extensions` inside each job.
4. **Build safe arrays.** One independent field/group per task, with isolated
   scratch/output directories and an immutable input manifest. Cap concurrency,
   request memory/time based on the pilot, and use per-array-task logs. Validate
   nonempty IDs and required inputs before GALFIT; propagate process failures
   as nonzero job exits. Prevent two tasks or fit variants from writing the same
   intermediates. Keep generated scripts reviewable before submission.
5. **Respect fitting dependencies.** Audit which accepted optical fits already
   exist. If rebuilding them, finish and collect the r-band table before running
   WISE variants that use its geometry. The cached WISEsize runner reads
   `wisesize_galfit_r.fits` and uses row selections derived from the photometry
   table: verify ID correspondence and ordering explicitly. Schedule free and
   constrained WISE fits so shared intermediate filenames cannot collide.
6. **Validate a pilot.** Proposed initial set: roughly 20–30 independent fields,
   including isolated objects, groups/blends, small or faint objects, large
   objects, both imaging regions, and known failures. Freeze the same prepared
   inputs and fitting settings for draco–grawp comparisons. Compare output
   availability, numerical flags, fitted parameters, model/residual images,
   runtime, and peak memory. Agree numerical tolerances before evaluating the
   comparison; investigate discrepancies rather than assuming bitwise equality.
7. **Enable the full rerun and retries.** Generate a manifest covering the full
   intended sample and fit variants. Provide documented commands for one field,
   the pilot, the full sample, status collection, and failed/flagged IDs only.
   Classify every expected output as complete, missing, failed, or excluded;
   skip only validated completions. Record attempt provenance and protect
   existing runs. Estimate resources from pilot timings, field complexity, and
   storage measurements before choosing concurrency.

The cached `parallel/mksbatchgroups_ws.py` is a starting point, not a ready
production command: it still names `mg_output_wisesize_testsample`, uses fixed
paths/resources, and runs free then constrained WISE fits. Current cluster
settings and the live run configuration remain unverified.

## GALFIT QC and release criteria

First audit the existing draco fits; this both advances the paper and supplies
controls for the migration. Preserve distinct flags for execution failure,
questionable science, and deliberate exclusion. Do not silently replace missing
or failed measurements with zero values.

- **Automated census of every expected fit:** IDs and group membership; required
  files and FITS readability; finite fitted values and uncertainties; numerical
  warnings and parameter limits; missing inputs; adopted geometry and convolution
  stage; implausible centering or radii; and availability of the expected model
  and residual planes. Treat fit-statistic and parameter outliers as review
  triggers, not automatic proof of a bad fit.
- **Visual review:** consistent data/model/residual panels with masks and input
  PSFs accessible. Inspect every flagged case plus a stratified random sample of
  unflagged fits. Cover S/N, angular size, inclination, imaging region, and
  crowding. Rose and Kim jointly review an initial batch and record examples of
  accept / repair / exclude decisions. Expand inspection if unflagged problems
  are common.
- **Scientific checks:** verify radius units and angular-to-physical conversion,
  the adopted W3/W1 ratio and geometry, sensitivity to PSF/masking/sky choices,
  and treatment of unresolved sources, AGN, and poorly constrained profiles.
  Agree any additional recovery/sensitivity experiment before launching it.
- **Selection effects:** report exclusions and fit failures versus S/N, size,
  mass, and relevant environment measures; do not confuse GALFIT completeness
  with the CIGALE or parent-sample selection. Freeze the paper's actual cuts.
- **Release gate:** all expected objects accounted for, QC flags and reasons
  recorded, reviewed acceptance criteria applied, adopted measurement columns
  documented, and a versioned catalog that can regenerate the core figures.

## Paper completion after the handoff

Dates after departure should follow the measured QC workload and pilot timing,
rather than an assumed full-sample run duration.

| Milestone | Proposed lead | Completion criterion |
| --- | --- | --- |
| Lock scope and figures during Week 1 | Rose, with Kim | Each central claim maps to a measurement, sample cut, figure, and analysis owner; draft location is recorded. |
| Release a QC-qualified size catalog | Rose; Codex for tooling | Required reruns complete; every expected target accounted for; units, fit variants, ID mapping, uncertainties, and exclusions documented. |
| Regenerate core analyses | Rose / assigned collaborator | All core draft figures rebuild from the released size catalog and versioned supporting tables, including the adopted mass/SFR and environment data. |
| Evaluate robustness and interpretation | Rose / coauthors | Agreed sensitivity checks complete; selection/failure effects and uncertain measurements are reflected in conclusions. |
| Complete manuscript | Rose; Kim contributes methods/handoff before departure | Methods describe the actual released workflow; results, figures, tables, and conclusions agree; remaining coauthor comments have owners. |
| Coauthor review and submission | Rose | Circulate the complete draft with a review deadline; resolve comments, archive reproducibility material, and submit after coauthor agreement. |

The `wisesize` repository already contains SGAID-aligned table building/reading
code and CIGALE comparisons. These are useful integration points, but their
current GALFIT inputs under `conger_tables` have not been verified as the
September draco products. Confirm provenance before reusing them for the paper.

## Ownership and next actions

**Rose:** choose paper scope, scientific/QC acceptance criteria, final catalogs,
and collaborators' responsibilities; run or authorize production jobs.
**Kim before departure:** supply the authoritative code/data inventory, explain
method choices and manual fixes, jointly review difficult fits, and transfer
draft/figure knowledge. **Codex:** implement and review the portable configuration,
SLURM generation, inventory/QC tooling, comparison reports, and run documentation.
**Cluster support, if needed:** resolve shared-path access or environment issues
that require administrator action. No messages to collaborators or administrators
have been sent as part of preparing this plan.

Immediate next work is the draco run/code inventory and a compute-node storage
check, followed by a small grawp reproduction run. The handoff is complete when
Rose can execute and explain the workflow independently, the full-sample grawp
rerun is ready, and the remaining scientific work has named owners and explicit
completion criteria.
