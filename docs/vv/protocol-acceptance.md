# Real-data acceptance of protocols and batches (P7)

The V&V suite checks protocols and batches on synthetic data (VV-PROT-01 to 09). This step
checks them on **real data**, chosen by the person who asked for the feature, who then signs
off. It is §5.3 of the [plan](../protocols-and-batch-plan.md).

You need IBIF napari 0.48 or later, 3–5 datasets of one experiment (the same staining and
acquisition), and access to the cluster (or a workstation) for step 5. Allow half a day.

## Checklist

1. **Work the analysis out on one dataset** (call it *A*). Open it, and do what you would do
   for a paper: Processing if needed, Segmentation, Secondary objects, Measurements, and in
   Cytometry the gates, phenotypes and classifier you need. Then **Save workspace…** as
   `session.ibif`, and in the Cytometry workbench **Export…** the objects as `export.csv`.
2. **Make the protocol.** Select the result layers, click **Edit as a protocol** (Protocol
   section), read the notes, give it a name and **Save…** it. Note how hand edits, painted
   regions and drawn gates are handled (the *[manual: …]* steps) and whether that is what you
   want for this experiment.
3. **Test it on a second dataset** (*B*): **Test on another file…**. Look at the [test] layers:
   are the objects right? Adjust settings and test again if not (then save the protocol again).
4. **Batch here**: **Run batch…**, *This computer*, add all datasets (A included), give regions
   if the protocol has a region step, **Run**. Keep the results folder (*results-here*).
5. **Batch on the cluster**: the same protocol and datasets, *Run on* your cluster (or
   workstation), **Submit batch job**; when it is done, **Batch jobs… → Fetch results**
   (*results-cluster*).
6. **Compare with the session**, for each results folder:

   ```bash
   ibif-napari-vv acceptance session.ibif results-here --built-on A --cytometry export.csv
   ibif-napari-vv acceptance session.ibif results-cluster --built-on A --cytometry export.csv
   ```

   Each writes `acceptance/acceptance.md` in the results folder: every label layer, table and
   Cytometry column of dataset A in the batch against your session, with the limits of
   VV-PROT-01 (labels made on the CPU identical and their tables equal; Cellpose or StarDist
   labels a mean IoU of at least 0.99; gate, phenotype and class columns identical). It must
   say **PASS**. If it fails, the table says which result differs; keep the folder and report it.
7. **Check the other datasets by eye.** `acceptance/sample.csv` lists 20 random objects of each
   result of every other dataset. Open each dataset's workspace (`<dataset>/<dataset>.ibif`),
   go to each object and fill in *correct (y/n)*, with a note when not. As a guide, at least
   90% should be correct, as on dataset A; what matters is whether the errors would change
   your conclusions.
8. **Sign off**: copy the template below to `docs/vv/acceptance/<date> <experiment>.md`, fill
   it in, and add the two `acceptance.md` files and the filled-in `sample.csv` next to it (or
   say where they are kept). Open a pull request, or send it to the facility.

## Sign-off template

```markdown
# Protocol acceptance: <experiment>

- Date: <YYYY-MM-DD>
- Signed off by: <name, lab>
- IBIF napari version: <e.g. 0.48.0> (Help > About, or the batch's report.json)
- Protocol: <file name>, fingerprint <protocol hash in report.json>
- Datasets (A first): <file names or ids, with where they are kept>
- Cluster or workstation: <name>; GPU steps on: <server / cluster / none>

| Check | Here | Cluster |
|---|---|---|
| Every dataset finished (batch.json) | yes / no | yes / no |
| Dataset A matches the session (acceptance.md) | PASS / FAIL | PASS / FAIL |
| Objects checked by eye, correct | n / N | (same sample) |

Differences, warnings or datasets that needed review:

<free text: anything in the reports' warnings, datasets stopped for review, objects wrong>

Decision: **accepted** / **accepted with notes** / **not accepted**

<signature or approval in the pull request>
```
