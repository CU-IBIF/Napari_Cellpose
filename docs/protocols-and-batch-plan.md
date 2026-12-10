# Plan: Experiment record, protocols and batch runs

Status: **reviewed (2026-12-09)**: all decisions answered. D1–D3 and D5–D10 accepted as
recommended; D4 changed (drawn regions can be chosen per dataset when setting up a batch).
Built so far: **P1** step library (0.43.0), **P2** experiment record (0.44.0), **P3**
protocols and the local runner (0.45.0), **P4** the protocol editor, tests and the batch
dialog with regions per dataset (0.46.0) and **P5** remote batches: GPU steps on a server,
Slurm array jobs and workstations over SSH (0.47.0) and **P6** Cytometry in protocols:
gate and classify steps, made from the session, with a pooled table to cluster once after
the batch (0.48.0). **P7** (real-data acceptance) is ready to run: the user guide covers
remote batches and Cytometry in protocols, and [vv/protocol-acceptance.md](vv/protocol-acceptance.md)
gives the checklist, the `ibif-napari-vv acceptance` comparison and the sign-off template; it
waits for the requester's datasets. Target: 0.43.0 – 0.48.0.

## Decisions (from review, 2026-12-09)

1. **D1 Protocol format**: our own `*.ibif-protocol.json`, built on vtea-core's principles
   and reusing its gate format.
2. **D2 Record**: keeps everything, including trial, failed and cancelled runs and deleted
   layers. Protocols are made from it by following only what led to the chosen results.
3. **D3 Cluster data**: both uploads and paths on the cluster's filesystem, with cluster
   paths first.
4. **D4 Manual steps**, changed in review: **when setting up a batch, drawn regions for
   segmentation can be chosen per dataset in the GUI** (draw one, take one from a layer or a
   saved workspace, or a region file); the **default is the whole image**. Manual label edits
   are skipped and drawn gates are applied as fixed limits, each with a warning in the report;
   *stop for review* stays available per step. See RQ-BAT-09 and §2F.
5. **D5 Channel matching**: name, then emission wavelength (± 15 nm); position only when the
   protocol allows it; a dataset that doesn't match is skipped and reported.
6. **D6 Time points and positions**: a batch runs **every** time point and position by
   default; a protocol can restrict this (e.g. "time points 1–10"). A step recorded on the
   current position only is widened to all when it becomes a protocol step, and the editor
   says so.
7. **D7 Remote workstation**: both the facility server for GPU steps and any workstation
   over SSH for the whole batch.
8. **D8 Editor**: a new **Protocol** section with its own icon, after Cytometry.
9. **D9 Outputs**: TIFF labels, CSV tables, a report, a workspace per dataset (on by
   default) and a pooled table.
10. **D10 Acceptance**: the requester provides the datasets and signs off (P7).

This plan covers one request with three parts:

1. **Experiment record.** IBIF napari should keep a record of every step performed in a
   session (what was done, on what, with which settings, by which version, and when), as a
   lab notebook does for an experiment.
2. **Protocol editor.** A series of those steps, once worked out interactively, should be
   reviewable, editable, assembled into a **protocol** and tested in an editor.
3. **Batch runs.** A protocol should run on **many datasets** without the GUI, on this
   computer, a remote workstation or facility server, or a Slurm cluster, as segmentation
   already can.

The open decisions are in §6. Each has a recommendation, so the review can mostly say
"agreed" or pick another option.

---

## 0. Where things stand (0.42.0)

Every section makes layers, but nothing keeps a history of the steps, and only some
steps record their settings:

| Section | What is recorded today |
|---|---|
| Processing | **Almost a protocol already.** An ordered, schema-driven pipeline (`_processing/`), saved with the workspace, exported and imported as JSON, run locally or on a server or cluster. Each processed layer lists its steps in `metadata["ibif_processing"]`. |
| Segmentation | Threshold + watershed (`ibif_classic`) and StarDist (`ibif_stardist`) store their settings on the labels layer. **Cellpose does not**: the layer only says `ibif_cellpose: True` (and a batch id for a batch). |
| Secondary objects | The method name and the seed layer (`ibif_secondary`, `ibif_seeds`), but **not the settings**, except AND/OR/NOT/XOR (`ibif_logic`). |
| Measurements | **Nothing**: which layers and channels were measured is not recorded. |
| Cytometry | Levels keep a `provenance` dict; gates are saved as data. |
| Manual work | Painted regions and label edits change layers in place and leave no trace. |
| Saved workspace | **A snapshot**: layers, metadata, view, tables and the Processing pipeline. It doesn't record the order of steps or how to repeat them. |
| Batch | **Cellpose only, one dataset**: `_batch.py` runs Cellpose over every time point and position of one series as one cluster job. |

What makes this request tractable: the computation is mostly already separate from the
panels (`_secondary`, `_classic`, `_cellpose`, `_stardist`, `_logic`, `_measure`,
`_processing`). The server already runs Cellpose and Processing pipelines sent as data, and
the cluster code already handles SSH, Slurm scripts, uploads, progress files and resuming.
vtea-core, already a dependency, has a protocol file format (`*.vtea.json`,
`vtea_core.workflow.io`) built on the same principles this plan needs.

---

## 1. User needs → requirements

Requirement IDs follow the existing suite (`src/ibif_napari/vv/requirements.py`). Each
points to the V&V check that tests it (§5).

### 1A. Experiment record

| UN | User need | Requirements |
|---|---|---|
| UN-1 | A record of everything done in a session, as an experimental record. | **RQ-REC-01** Every action that makes, changes or removes a layer or a table shall add an entry to the session's **experiment record**: the step, all its settings, its inputs and outputs, the time, the duration, and whether it finished, failed or was cancelled. This covers opening a file, Processing, every Segmentation tab, every Secondary objects method, Measurements, Cytometry levels and gates, filament tracing, "Extract current time/position", painted regions and manual label edits. **RQ-REC-02** The record shall be append-only. Removing or renaming a layer adds an entry; nothing is rewritten. **RQ-REC-03** Every layer a step makes shall carry a stable id (`ibif_step`, `ibif_output`) that survives renaming, so an entry's inputs and outputs stay linked. **RQ-REC-04** The record shall include what moves the numbers: the IBIF napari version and the versions of its key packages, the Cellpose / StarDist / RLN model name and a fingerprint (sha256) of its file, random seeds, where the step ran (this computer, which server or cluster), and the source file with its size and modification time. |
| UN-1 | Every step's settings, so the step can be repeated. | **RQ-REC-05** Every step shall store its complete settings, enough to repeat it. Cellpose, every Secondary objects method and Measurements shall gain what they lack today (§0). Layers made before this version shall still open; their record says that the settings are unknown. |
| UN-2 | Keep the record with the work and read it. | **RQ-REC-06** The record shall be saved with the workspace and restored when it is opened again. **RQ-REC-07** It shall be shown in the Protocol section (§1B) as a list, newest last, and can be exported as JSON and as readable text: a methods paragraph listing the steps, settings, software and references. |

### 1B. Protocols and the editor

| UN | User need | Requirements |
|---|---|---|
| UN-3 | Turn the steps worked out interactively into a reusable recipe. | **RQ-PROT-01** A **protocol** is an ordered list of steps with their settings, the **inputs** they need from a dataset (channels, matched as in RQ-PROT-05) and the **outputs** to keep. **RQ-PROT-02** *Make protocol from layers*: choosing one or more result layers (e.g. a measurement table, or *nuclei cells*) shall make the shortest protocol that reproduces them, by following the record back from those layers. Steps that made nothing used (trial runs, cancelled runs, layers later deleted) are left out. |
| UN-4 | Review, edit, assemble and test it. | **RQ-PROT-03** A new **Protocol** section shall show the protocol's steps (add from the library, remove, reorder, enable/disable, edit settings in a form built from each step's schema, as Processing does), and the experiment record beside it, from which steps can be copied in. **RQ-PROT-04** *Check* shall validate the protocol without running it: every step known, every setting in range, every input produced by an earlier step or matched in the dataset, and no step that needs manual input without a rule for it (RQ-PROT-07). **RQ-PROT-05** Channel inputs shall be matched by **name**, then **emission wavelength** (within a tolerance), and by **position in the file** only if the protocol allows it. *Check* on a dataset shall list how each input was matched or why it wasn't. **RQ-PROT-06** *Test on this dataset* and *Test on another file* shall run the protocol into the viewer, with the layers marked `[test]` and nothing overwritten, and compare them with the session's own layers where both exist (object counts, mean IoU, table differences). |
| UN-4 | Steps that were done by hand. | **RQ-PROT-07** Steps that can't be repeated automatically shall be marked **manual**: painted regions, manual label edits and hand-drawn gates. For each, the protocol shall say what a batch does: use a rule instead (a drawn gate is kept as fixed limits), skip the step, or stop that dataset for review. A painted segmentation region becomes a **per-dataset region input**, chosen when the batch is set up (RQ-BAT-09). |
| UN-5 | Save, share and version protocols. | **RQ-PROT-08** Protocols shall be saved as plain, versioned JSON (§6, D1). Nothing in them is executed as code: on load, every step key and setting is checked against the step library, and unknown steps, unknown settings and out-of-range values are refused with the step named. A protocol from a newer format version is refused clearly. **RQ-PROT-09** A protocol shall carry its own description, author, date and the software versions it was made with, and shall diff cleanly in version control (stable key order, one step per block). |

### 1C. Batch runs

| UN | User need | Requirements |
|---|---|---|
| UN-6 | Apply a protocol to many datasets. | **RQ-BAT-01** A headless runner shall apply a protocol to a list of datasets (files or folders; ND2, CZI, LIF, TIFF) with no napari window and no Qt: `ibif-napari-run protocol.json data/*.nd2 --out results/`. The same runner is used by the GUI (*Run batch…*) and from the command line. **RQ-BAT-02** Before any work, a **preflight** shall run *Check* (RQ-PROT-04, 05) on every dataset and report, per dataset, whether it can run. Datasets that fail are skipped and listed, unless the user asks to stop. **RQ-BAT-03** Each dataset's results shall go into its own folder: the kept labels (TIFF), tables (CSV), its experiment record, a **run report** (steps, settings, versions, timings, warnings, object counts) and, optionally, a workspace that opens in IBIF napari with the same layers and record. A pooled table shall join every dataset's measurements, with a `dataset` column. |
| UN-7 | Run where the GPU and the data are: this computer, a remote workstation, or a cluster. | **RQ-BAT-04** **This computer**: datasets run one after the other, each step on the CPU or local GPU. **RQ-BAT-05** **Facility server / remote workstation**: GPU steps (Cellpose, StarDist, deconvolution) can be sent to an `ibif-napari-server` while the rest runs locally, as the panels do today. The whole runner can also run on a workstation reached over SSH (a cluster profile without Slurm, §6 D7). **RQ-BAT-06** **Slurm cluster**: one array job with one task per dataset, using the existing cluster profiles. Datasets are either uploaded from this computer or read from paths on the cluster's filesystem (§6 D3). Progress, cancel, resubmit and fetch shall work through the Batch jobs dialog, which then lists protocol batches as well as Cellpose batches. **RQ-BAT-07** Batches shall resume: a re-run or resubmitted batch skips datasets, and steps within a dataset, that already finished with the same protocol and inputs. |
| UN-8 | Segment only the part of each dataset that matters, as with **Region** in Segmentation. | **RQ-BAT-09** When setting up a batch, every dataset shall have a **Region** for its segmentation steps, chosen in the GUI. The default shall be **Whole image**. The other choices are: **Draw…** (the dataset opens in the viewer with a *region* labels layer in paint mode, using the same brush and Z-plane range as Segmentation's **Draw…**; *Use this region* saves it for that dataset); **From a layer** (a region labels or shapes layer in the open viewer or in a saved workspace of that dataset); and **From a file** (a region TIFF, or a shapes CSV, matched to the dataset by name). One region can be applied to several selected datasets when they have the same size and voxel size. The dialog shall show, per dataset, the region chosen and a thumbnail of it over a projection of the image. **RQ-BAT-10** The region shall restrict the segmentation exactly as it does interactively (bounding box read and segmented, objects mostly outside a painted region dropped when that option is on in the step). The region is stored with the batch (and uploaded with it for cluster batches), and the run report shall record, per dataset, the region's source and a fingerprint of it. |
| UN-6 | Trust that a batch does what the editor did. | **RQ-BAT-08** Running a protocol on a dataset in the editor, from the command line, on a server and on the cluster shall give the same layers and tables: exactly for CPU steps, and within GPU round-off for GPU steps (VV-PROT-02). |

### Non-functional requirements

- **RQ-NF-01** The step library, protocol format and runner live in a headless package
  (`ibif_napari/protocol/`, `ibif_napari/steps/`) that imports neither napari nor Qt, so it
  runs on the cluster's server install (which has no napari) and in CI.
- **RQ-NF-02** Recording adds no noticeable time to a step (< 50 ms; model and file
  fingerprints are computed once and cached).
- **RQ-NF-03** Memory: the runner processes one dataset, and within it one time point or
  position, at a time where the step allows it, as the panels do.
- **RQ-NF-04** Workspaces and protocols from older versions keep opening. Old servers keep
  working for segmentation; a server too old to run a protocol's steps is detected in
  preflight.
- **RQ-NF-05** No new heavy dependencies.

---

## 2. Design

### 2A. Step library (`ibif_napari/steps/`)

The foundation. Every action a section performs becomes a **step**: a pure function with
a schema, registered by key, as Processing steps already are (`_processing/base.py`,
`check_params`).

- A step declares its **parameters** (type, default, range, unit, tooltip), its **inputs**
  (a channel, several channels, a labels output of an earlier step, a table) and its
  **outputs** (labels, image, table, with their metadata).
- It runs on one block (2D or 3D, one time point / position) or on a whole series where
  it needs to (registration along T), and reports progress and supports cancel as the
  panels' workers do.
- Each panel's run button calls the step instead of running its own loop. This moves code
  from the widgets into `steps/`; the computation itself stays in the existing modules.
  The panels then behave as before, and the protocol runner calls exactly the same code.
- GPU steps take a **backend** (this computer, a server, a cluster session), as the
  Secondary objects Cellpose / StarDist backends do now.

First steps: `open` (file, scene / position, channels), `processing` (wraps a Processing
pipeline), `segment.cellpose`, `segment.classic`, `segment.stardist`, `secondary.expand`,
`.ring`, `.rim`, `.cells`, `.structures`, `.logic`, `measure`, `extract`. Then
`region` (painted or from a file), `cytometry.gate`, `cytometry.classify`, and later
`filaments`.

### 2B. Experiment record (`ibif_napari/protocol/record.py`)

- One record per viewer, kept like the Processing pipeline and the measurement tables
  (`session.pipeline_of`, `_measure.remember`) and saved through the workspace's
  extension hook (`_workspace.register_extension`).
- An entry is plain JSON: `id`, `step`, `params`, `inputs` (output ids, or channels with
  their name and wavelength), `outputs` (ids and the layer names at the time), `status`,
  `started`, `seconds`, `ran_on`, `versions`, `models`, `message`.
- Each layer a step makes gets `metadata["ibif_output"] = {"id", "step"}`. Renaming
  follows the existing link mechanism (`_util.LINK_KEYS`). Manual edits are recorded
  when the user leaves the paint mode, with a fingerprint of the layer before and after.
- Software versions are recorded once per session, plus with each entry whenever they
  change (a model loaded, a server with another version).
- **Methods text**: each step has a short template ("Nuclei were segmented with Cellpose
  4 (model *cpsam*, diameter 9 µm, 3D, …)") and its references, joined into a paragraph.

### 2C. Protocol format (`*.ibif-protocol.json`)

Plain, versioned JSON, following vtea-core's protocol (`vtea_core.workflow.io`): never
`eval`'d or unpickled, a format version checked on load, environment versions recorded,
gates stored as data (vtea-core's gate format, already used by Cytometry), and results
never stored (they are recomputed).

```json
{
  "format": "ibif-napari-protocol", "version": 1,
  "name": "Nuclei, cells, cytoplasm vesicles", "description": "...",
  "created": "2026-12-09T15:00:00", "author": "...", "made_with": {"ibif-napari": "0.43.0", "...": "..."},
  "inputs": {
    "DAPI":     {"name": "DAPI", "emission_nm": 450, "tolerance_nm": 15},
    "membrane": {"name": "Membrane", "emission_nm": 610}
  },
  "steps": [
    {"id": "s1", "key": "processing", "params": {"pipeline": {"...": "..."}}, "inputs": {"channels": ["DAPI", "membrane"]}},
    {"id": "s2", "key": "segment.cellpose", "params": {"model": "cpsam", "diameter": 9.0, "do_3D": true},
     "inputs": {"image": "s1:DAPI"}, "run_on": "gpu"},
    {"id": "s3", "key": "secondary.cells", "params": {"kind": "membrane", "threshold": "otsu"},
     "inputs": {"seeds": "s2", "channels": ["s1:membrane"]}},
    {"id": "s4", "key": "measure", "params": {}, "inputs": {"objects": ["s2", "s3"], "channels": ["DAPI", "membrane"]}}
  ],
  "keep": ["s2", "s3", "s4"],
  "manual": {}
}
```

Steps refer to each other by id, never by layer name, so renaming a layer or running on
another dataset changes nothing. `"run_on": "gpu"` marks the steps a batch may send to a
server.

### 2D. Protocol section (`_protocol_widget.py`)

A new section in the panel, after Cytometry, with a new icon:

- **Experiment record** (top): the entries, filterable by step and status; *Export
  record…* (JSON, methods text); *Make protocol from layers…* (RQ-PROT-02).
- **Protocol** (middle): the steps, edited as in Processing (library, reorder, enable,
  schema-driven settings pane), plus each step's inputs and, for manual steps, the batch
  rule. *Open…*, *Save…*, *Check*.
- **Test** (bottom): *Test on this dataset*, *Test on another file…*, with the comparison
  (RQ-PROT-06).
- **Run batch…**: a dialog to choose the datasets (files, a folder with a pattern, or paths
  on a cluster), where to run (this computer, this computer with GPU steps on a server, a
  workstation, a cluster), and the output folder. It shows the preflight result, then
  submits. Running batches appear in **Batch jobs**.
- **Regions in the batch dialog** (D4, RQ-BAT-09): the datasets are listed in a table with
  a **Region** column, *Whole image* by default. Selecting one or more rows and choosing
  **Draw…**, **From a layer…**, **From a file…** or **Whole image** sets their region.
  *Draw…* opens the dataset lazily in the viewer (the current time point and position, as
  Configuration does) with a region layer in paint mode, and *Use this region* brings the
  dialog back with the region set. Regions are kept in world units (µm), as `_region.py`
  already maps them, and saved in the batch folder as `regions/<dataset>.tif`, so a
  resubmitted batch uses the same regions. A protocol step records only that it takes a
  region; the region itself belongs to the batch, not to the protocol.

### 2E. Runner (`ibif_napari/protocol/runner.py`, `ibif-napari-run`)

- `run_protocol(protocol, dataset, out, backends)` opens the dataset with the existing
  readers (lazily), matches the inputs, runs the steps in order over every time point and
  position (or the scope the step was recorded with), writes the kept outputs, the record
  and the report, and checkpoints after each step so a dataset can resume (RQ-BAT-07).
  Checkpoints are keyed by the protocol's hash, the step and the dataset's fingerprint.
- **This computer**: a loop over datasets in a background process (the GUI stays
  responsive), with cancel.
- **GPU steps on a server**: the runner uses `_remote.RemoteProcess` for steps marked
  `"run_on": "gpu"`. Only those blocks are uploaded, as the panels do today.
- **Workstation over SSH**: the cluster code without Slurm. Install the headless
  environment, upload or point at the data, start `ibif-napari-run` under `nohup`, and
  poll its progress files.
- **Cluster**: an extension of `_batch.py`. One folder per batch (`protocol.json`,
  `datasets.json`, `out/<dataset>/`, `progress/<n>.json`), and an `sbatch --array` script
  (one task per dataset, `%` limit on concurrent tasks from the profile) running
  `ibif-napari-run --task $SLURM_ARRAY_TASK_ID`. Resubmitting runs only the unfinished
  tasks. The cluster install gains the readers (nd2, bioio-czi, bioio-lif, tifffile) and
  the steps' CPU dependencies; it still has no napari.

### 2F. Manual steps in batches

| Manual step | Batch rule offered | Default |
|---|---|---|
| Painted region (Segmentation region) | Chosen per dataset when the batch is set up: whole image, draw one, from a layer or workspace, or from a file (RQ-BAT-09) | Whole image |
| Manual label edits | Skip (use the automatic result); stop for review | Skip, with a warning |
| Hand-drawn gate | Apply the same gate (its limits are data); stop for review | Apply the same gate |
| Clustering (Cytometry) | Re-run per dataset; pool all datasets after the batch and cluster once | Pool after the batch (§4) |

"Stop for review" leaves that dataset's results so far and marks it *needs review* in
Batch jobs. Opening it in napari shows the step to do; after it's done there, *Continue*
runs the rest.

---

## 3. Milestones and deliverables

| # | Milestone | Deliverables | Exit criteria |
|---|---|---|---|
| **P0** | Plan review | This document, with the decisions in §6 answered | Decisions recorded at the top of this file (**done**) |
| **P1** | Step library (0.43.0) | `steps/` registry with schemas; panels call the steps; Cellpose, Secondary objects and Measurements record their full settings; widget behaviour unchanged | RQ-REC-05 passes; the whole existing test suite and V&V pass unchanged |
| **P2** | Experiment record (0.44.0) | `protocol/record.py`; layer ids; saved and restored with the workspace; the Protocol section's record view; JSON and methods-text export | RQ-REC-01…07 pass; VV-PROT-06 |
| **P3** | Protocols and the local runner (0.45.0) | Protocol format, load checks, *Make protocol from layers*; `ibif-napari-run` on this computer with preflight, outputs, report, pooled table and resume | RQ-PROT-01, 02, 04, 05, 08, 09 and RQ-BAT-01…04, 07 pass; VV-PROT-01, 03, 04, 05, 07 |
| **P4** | Protocol editor (0.46.0) | Protocol section: edit, check, test on this or another dataset, manual-step rules, *Run batch…* (this computer) with per-dataset regions | RQ-PROT-03, 06, 07 and RQ-BAT-09, 10 pass; VV-PROT-08 |
| **P5** | Remote batches (0.47.0) | GPU steps on a server during a batch; workstation over SSH; Slurm array batches with upload or cluster paths; Batch jobs dialog for protocol batches | RQ-BAT-05, 06, 08 pass (regions uploaded with cluster batches); VV-PROT-02 with the in-process server and fake Slurm |
| **P6** | Cytometry in protocols (0.48.0) | `cytometry.gate` and `cytometry.classify` steps; pooled post-batch table ready for Cytometry | Gates and trained classifiers give the same classes in batch as interactively: VV-PROT-09 |
| **P7** | Real-data acceptance | The requester's datasets and sign-off (§5.4); manual chapter with screenshots | §5.4 met; requester signs off |

P1 is the foundation for everything else. P2 and P3 can overlap once P1's step interface
is fixed. P4 needs P3; P5 needs P3 and can run in parallel with P4.

---

## 4. Out of scope for this plan

- Clustering *inside* a batch, dataset by dataset. Clusters found separately in each
  dataset are not comparable, so a batch pools the tables and Cytometry clusters them once
  afterwards.
- A graphical node editor. A protocol is an ordered list, as in Processing and in VTEA's
  protocol builder.
- Scheduling and running batches on systems other than Slurm (PBS, LSF, cloud batch).
  The array-job script is small, so another scheduler can follow if needed.
- Running arbitrary user code as a step. Only steps in the library can run, locally and
  remotely, as the server already enforces for Processing.

---

## 5. Verification & validation

The same approach as the other plans: **verification** compares the tool with an
independent calculation of the same thing; **validation** compares it with synthetic
truth.

### 5.1 Levels

1. **Unit tests**: step schemas and parameter checks, protocol round-trip and refusal of
   unknown steps, input matching, record entries, resume logic.
2. **Widget tests** (pytest-qt, offscreen): every section adds a record entry; the record
   survives save and load; the Protocol section edits, checks and tests.
3. **V&V suite**: the checks below, on synthetic datasets from `vv/synth.py`.
4. **Real-data acceptance** (P7).

### 5.2 New V&V requirements (draft limits)

| ID | Kind | Check | Draft acceptance |
|---|---|---|---|
| VV-PROT-01 | verification | An interactive session (open, process, segment, secondary, logic, measure) is turned into a protocol, which is replayed on the same data | Labels identical and tables equal for CPU steps; Cellpose labels mean IoU ≥ 0.99 |
| VV-PROT-02 | verification | The same protocol on the same datasets: editor, command line, server for GPU steps, fake-Slurm cluster array | Same outputs, as in VV-PROT-01 |
| VV-PROT-03 | verification | Protocol JSON round-trip; unknown step, unknown setting, out-of-range value and newer format version are refused | Exact; every refusal names the step |
| VV-PROT-04 | verification | Input matching on synthetic files with renamed, reordered and missing channels | Every match or mismatch reported correctly; nothing runs on a mismatched dataset |
| VV-PROT-05 | verification | A batch killed mid-dataset and resumed | Same outputs as an uninterrupted run; no step run twice to completion |
| VV-PROT-06 | verification | Record completeness: each section's actions, run in a script | One entry per action, with every setting needed to repeat it |
| VV-PROT-07 | verification | A batch over 5 synthetic datasets equals running each interactively; the pooled table equals the per-dataset tables joined | Exact (CPU steps) |
| VV-PROT-08 | verification | Per-dataset regions: a batch with a drawn region, a region from a layer and a region file each equals segmenting that dataset interactively with the same region; *Whole image* equals no region | Exact (CPU steps) |
| VV-PROT-09 | verification | Gates, a phenotype and a classifier trained on one dataset, in a batch and in the Cytometry workbench on each dataset's table; the pooled table holds every dataset's classified objects | Gate, phenotype, class and confidence columns identical |

### 5.3 Real-data acceptance (P7)

- The requester chooses 3–5 datasets of one experiment, works out a protocol
  interactively on one, tests it in the editor on a second, and runs a batch over all of
  them on this computer and on the cluster.
- The batch results on the dataset used to build the protocol match the interactive
  results (VV-PROT-01 limits). On the others, the requester checks the segmentation of a
  sample of objects by eye.
- Sign-off is recorded in `docs/vv/` with the dataset ids and the report version.
- How: [vv/protocol-acceptance.md](vv/protocol-acceptance.md). `ibif-napari-vv acceptance`
  compares the batch on the first dataset with the saved session (and the Cytometry export)
  at the VV-PROT-01 limits, and samples objects of the others for the check by eye.

### 5.4 Traceability

`vv/requirements.py` gains the RQ and VV ids above. Each PR description lists the ids it
closes.

---

## 6. Decisions (as proposed)

The answers from the review are at the top of this file; D4 was changed, the rest accepted.


| # | Decision | Options | Recommendation |
|---|---|---|---|
| D1 | **Protocol format** | (a) Our own `*.ibif-protocol.json`, built on vtea-core's principles and reusing its gate format; (b) vtea-core's `*.vtea.json` with IBIF steps registered in its step registry | **(a)**. vtea-core's registry holds VTEA's functions, and IBIF's steps (Cellpose on a server, inclusions, painted regions) don't fit it without changes there; the pin to a fixed vtea-core commit would also tie every format change to a vtea-core release. An export to `*.vtea.json` can follow if the projects converge. |
| D2 | **What the record keeps** | (a) Everything, including trial, failed and cancelled runs and deleted layers; (b) only steps whose layers still exist | **(a)**. It is an experimental record. Protocols are made from it by following only what led to the chosen results (RQ-PROT-02). |
| D3 | **Where the data is for cluster batches** | (a) Uploaded from this computer, as Cellpose batches are; (b) read from paths on the cluster's filesystem; (c) both | **(c)**, with (b) first: datasets for a batch are usually large and are often already on the cluster's storage. Upload reuses `_batch.py` and suits small datasets. |
| D4 | **Manual steps in a batch** | Rules in §2F | Proposed: whole image for regions, skip manual edits, apply drawn gates, each with a warning, and *stop for review* per step. **Changed in review**: regions are chosen per dataset in the batch dialog, whole image by default (RQ-BAT-09). |
| D5 | **Matching channels across datasets** | By name; by emission wavelength; by position in the file | Name, then wavelength (± 15 nm), with position only when the protocol explicitly allows it. A dataset that doesn't match is skipped and reported in preflight, never run on a guessed channel. |
| D6 | **Time points and positions** | Each step's recorded scope (all, or the current one); always all in a batch | Proposed: a batch runs **every** time point and position by default; a protocol can restrict this (e.g. "time points 1–10"). A step recorded on "current position only" is widened to all when it becomes a protocol step, and the editor says so. Accepted. |
| D7 | **"Remote workstation"** | (a) The facility server (`ibif-napari-server`) running GPU steps; (b) any workstation over SSH running the whole batch | **Both**: (a) works with today's servers; (b) is the cluster code without Slurm and suits a workstation that has the data on its own disks. |
| D8 | **Where the editor lives** | A new *Protocol* section; a tab in *Save workspace*; a separate window | A new **Protocol** section with its own icon, after Cytometry. |
| D9 | **Batch outputs** | TIFF labels, CSV tables, report; workspace per dataset; pooled table | All of them, with the per-dataset workspace on by default (it can be turned off to save space). |
| D10 | **Acceptance** | Who provides the real datasets and signs off (P7) | The requester, as in the previous plans. |

## References

- Schmied C, Nelson MS, Avilov S, et al. Community-developed checklists for publishing
  images and image analyses. *Nat Methods* 21:170–181 (2024).
- Aaron J, Chew TL. A guide to accurate reporting in digital image processing – can anyone
  reproduce your quantitative analysis? *J Cell Sci* 134:jcs254151 (2021).
- vtea-core protocol files: `vtea_core/workflow/io.py` and `docs/SAVING_AND_ARCHIVING.md`
  in winfrees/vtea-python.
- Slurm job arrays: https://slurm.schedmd.com/job_array.html
