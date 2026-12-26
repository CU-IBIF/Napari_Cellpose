# GPU clusters (Slurm, e.g. NSF ACCESS)

IBIF napari can start a GPU job on a Slurm cluster and run Cellpose there, while you keep
viewing and drawing regions in napari on your own computer. You click **Connect**, the job
waits in the cluster's queue, and once it runs, **Run Cellpose** works exactly as it does
locally. Only the selected region is sent. **Disconnect** ends the job.

Everything goes over one SSH login: your key, then two-factor if the cluster asks. That
one connection submits the job, follows it in the queue, and carries a tunnel from your
computer to the job's compute node. Nothing else needs installing on your computer; this
works the same on Windows, macOS and Linux.

## 1. Get an account on a GPU cluster

For Creighton users the free route is an **NSF ACCESS** allocation:

1. The PI requests an *Explore* allocation at allocations.access-ci.org (a short
   description and CVs) and exchanges the credits for time on a system with GPUs.
2. The PI adds users to the allocation. Each user then gets an account on that system.
3. Each user sets up SSH login as that system's user guide describes. Many systems want
   your **public SSH key** uploaded through their web portal, and some also require
   two-factor authentication.

To create an SSH key (Windows PowerShell, macOS or Linux terminal):

```bash
ssh-keygen -t ed25519
```

Upload the `.pub` file it creates (e.g. `~/.ssh/id_ed25519.pub`), never the private key.

## 2. Add the cluster in napari

In the Cellpose panel click **Clusters…** and fill in:

| Field | What to enter |
| --- | --- |
| Name | Any name, e.g. *Anvil GPU* |
| Login host | The system's SSH login address, from its user guide |
| Username | Your username on that system (often different from your Creighton one) |
| SSH key file | Leave empty to use your SSH agent or `~/.ssh/id_*` keys |
| Setup lines | Commands needed first, e.g. `module load python/3.11` if the default Python is older than 3.10 |
| Work folder | Where the server and its logs live on the cluster (default `~/.ibif-napari-cluster`) |
| Activate environment | Leave empty to use the environment **Install** creates |
| Partition | The GPU partition (queue) name, from the system's user guide |
| Account (allocation) | Your allocation's account name on that system |
| GPUs (`--gpus=`) | Usually `1`; some systems want a type, e.g. `a100:1`, as their guide shows |
| Time limit | Longest a session can last, e.g. `04:00:00`. The job ends earlier when unused |
| CPUs, Memory | Defaults (8 CPUs, 32G) suit Cellpose |
| Extra #SBATCH lines | Anything else the system requires, e.g. `#SBATCH --qos=...` |
| Stop after idle (min) | The job ends after this many minutes without use (default 15) |
| Extra server options | Rarely needed, e.g. `--models-dir /shared/cellpose-models` |
| Kind | *Slurm cluster*, or *Workstation over SSH (no scheduler)* for a lab or facility GPU computer you log in to; a workstation runs protocol batches only |
| Protocol tasks at once | Datasets of a protocol batch that run at the same time (the `%N` of the Slurm array; default 4) |

Then:

1. **Test login** logs in and lists the system's partitions and GPU types. It also says
   whether IBIF napari is installed there yet.
2. **Install / update on cluster** creates a Python environment in the work folder,
   installs the Cellpose server (without napari), and downloads the Cellpose weights. It
   runs on the login node, because compute nodes often have no internet. The log shows
   each step; the last lines report the PyTorch version and its CUDA build. Cellpose 3's models
   (`cyto3`, `nuclei`…) are downloaded too. The models of the **Cellpose 3 restoration** step in Processing are
   not: if you will use it on the cluster, run `ibif-napari --download-models --restoration` once on
   the login node, in that Python environment.
3. **Job script** shows exactly what will be submitted.

## 3. Use it

1. Under **Run on**, choose *<name> (cluster)* and click **Connect**.
2. Answer the two-factor prompt if the cluster asks. The first time, napari shows the
   cluster's host-key fingerprint; compare it with the one the system documents.
3. The status line shows the job waiting in the queue, then starting the server, then
   *Connected … job 12345*.
4. Run Cellpose as usual. Regions, Z planes, every time point and Cancel all work.
5. Click **Disconnect** when you are done. The job also ends by itself after the idle
   time, at its time limit, or when napari closes.

Allocation credits are charged while the job runs, including the idle minutes, so
disconnect when you are finished and keep the idle time short.

**Processing** pipelines and the training of deconvolution models (*Train a model for your
microscope…* in the RLN step) use the same connected job: choose the cluster under **Run on** there.

A training can also be a batch job of its own. Save the recipe in the training window (**Save
recipe…**), copy it to the cluster, and submit a script like this one (use your account, partition
and environment):

```bash
#!/bin/bash
#SBATCH --job-name=train-rln
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
ibif-napari-train-restoration recipe.json --out "$HOME/rln-models"
```

Copy the `.npz` file it saves to `~/.ibif-napari/restoration-models` on your computer; it is then
listed under **Model** in the RLN step.

## Batch jobs: a whole series, napari closed

For long time lapses or many positions, send the whole series as one **batch job** instead
of segmenting interactively:

1. Under **Run on**, choose the cluster (no need to Connect). Set the image, model,
   region and Z planes as usual.
2. Click **Submit batch job**. Every time point / position (cropped to the region) is
   uploaded over SSH, with a progress bar, and a GPU job is submitted with the profile's
   **Batch job time limit** (default 12 hours). **Cancel upload** stops and removes
   everything uploaded so far.
3. You can close napari. The job may wait in the queue and run overnight. Each
   position's labels are saved on the cluster as soon as they are done.
4. Later, from any napari session, click **Batch jobs…**. It lists your batches with
   their status (*queued*, *running 40/120*, *done*, *failed*, or *stopped*). Select one and:
   - **Fetch results**: downloads the labels, adds them as a layer in the right place,
     and saves a compressed TIFF next to the image (or in `~/ibif-napari-results` if that
     folder cannot be written). Positions without a result yet are left empty and counted.
   - **Cancel job**: ends the job; results so far are kept.
   - **Resubmit**: runs the batch again, skipping positions already done. Use it after a
     job hit its time limit.
   - **Remove**: deletes the batch's files on the cluster and forgets it.

The same from a terminal: `ibif-napari-cluster batches`, `fetch <id>`, `cancel <id>` and
`resubmit <id>`.

Uploaded images and results stay in `batch-<id>` folders in your work folder on the
cluster until you remove them; check your cluster's storage quota for large series.

## Protocol batches: many datasets on a cluster or workstation

A protocol (see the Protocol section) can run on many datasets without napari open:

1. In the **Protocol** tab, mark the steps that need a GPU with **Send to the GPU** (Cellpose
   steps are marked when added) and click **Run batch…**.
2. Under **Run on** choose:
   - *This computer*: everything runs here.
   - *This computer, GPU steps on the server …*: the marked steps run on a saved facility
     server (see [facility-server.md](facility-server.md)), the rest here. The run report
     and record say where each step ran.
   - *<profile> (Slurm cluster): a batch job*: one Slurm array job, one task per dataset,
     at most *Protocol tasks at once* running together.
   - *<profile> (workstation over SSH): a batch job*: the datasets run one after the
     other on that computer, in the background, after you log out.
3. For a cluster or workstation choose the data:
   - *Upload the files from this computer* (the default), or
   - *Files already on the cluster*: type their paths there (files or folders, separated
     by `;`) and a pattern, then **Check on the cluster**. The check runs there, so the
     table shows each dataset's channels as the cluster sees them.
4. Give regions as for a batch here (*From a file…* or *From a layer*; *Draw…* needs the
   file on this computer). Regions are uploaded with the batch.
5. **Submit batch job**. Then follow it under **Batch jobs…** (in the batch dialog or the
   Cellpose panel), which lists protocol batches beside Cellpose batches:
   **Fetch results** downloads each dataset's outputs, report and workspace (which then
   opens the images from this computer's copies), the regions and the pooled tables to the
   *Fetch results to* folder (default `~/ibif-napari-results/<protocol> <id>`);
   **Resubmit** skips finished datasets and resumes stopped ones; **Cancel job** and
   **Remove** work as for Cellpose batches.

A protocol that classifies objects (a `cytometry.classify` step) takes its trained model
with it: **Submit batch job** uploads the model folder to `pbatch-<id>/models`, and the
tasks look there first. The model must be on this computer (where the protocol says, or
in the model library) with the fingerprint the protocol records.

**Install / update on cluster** also installs what the runner needs there, vtea-core for
Cytometry steps included (it does not install napari). Batch folders are `pbatch-<id>` in the work folder.

It does not install the optional methods. For a protocol with an InstanSeg step, log in to the
cluster and install it in the same environment (here the default one, in your work folder), then
fetch its models, as compute nodes often have no internet:

```bash
source <work folder>/venv/bin/activate
pip install instanseg-torch "torch<2.16"    # its models cannot be read by PyTorch 2.16 or later
ibif-napari --download-models
```

For StarDist steps, install `stardist "tensorflow[and-cuda]"` there in the same way.

From a terminal, `ibif-napari-run my.ibif-protocol.json data --server <saved server or URL>`
sends the marked steps to a server (with a URL, put the token in
`IBIF_NAPARI_SERVER_TOKEN`), and `--check --json` prints the check as JSON.

## Security

- Everything travels over your SSH login. Nothing is opened to the internet.
- Each session's server accepts only a one-off token, stored in your work folder with
  permissions only you can read.
- Images are held in memory only while they are segmented; results are deleted once
  fetched.
- National clusters are generally not approved for HIPAA-regulated or other restricted
  data. Use the facility workstation for such projects, subject to Creighton's policies.

## Command line

The same steps work from a terminal, which is useful for troubleshooting:

```bash
ibif-napari-cluster add "Anvil GPU" --host <login host> --user <username> \
    --partition <gpu partition> --account <allocation account>
ibif-napari-cluster test "Anvil GPU"
ibif-napari-cluster install "Anvil GPU"
ibif-napari-cluster script "Anvil GPU"     # print the job script
ibif-napari-cluster connect "Anvil GPU"    # start a job and keep a tunnel open until Ctrl+C
```

## Troubleshooting

- **"login … failed: no accepted key":** the public key is not on the cluster yet, or the
  profile points at the wrong key file.
- **"the host key … has CHANGED":** do not continue. Check with the cluster's support; if
  the change is expected, remove its line from `~/.ibif-napari/known_hosts`.
- **"refused the SSH tunnel":** the system does not allow SSH port forwarding to compute
  nodes. Ask its support; not every system permits it.
- **"job … ended before starting the server":** the message includes the end of the job
  log (`job-<id>.log` in the work folder). Typical causes are a wrong partition or
  account name, or a missing Setup line (module load).
- **Status says CPU instead of GPU:** the job did not get a GPU (check the partition and
  GPUs fields), or PyTorch was installed without CUDA. The Install log shows the CUDA
  build; some systems need `module load cuda` in Setup lines.
- **Long queue waits:** try a shorter time limit or another GPU partition, if the system
  has one.
