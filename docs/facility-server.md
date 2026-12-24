# Facility GPU server (ibif-napari-server)

One GPU workstation in the facility runs Cellpose for every IBIF napari user on the
campus network. Users keep napari on their own computers. When they click
**Run Cellpose**, only the selected region is sent to the workstation; the labels come
back as a layer. Jobs from all users share one queue and run one at a time.

## 1. Hardware

- An NVIDIA GPU with 16 GB of memory or more (24 GB is better for large 3D regions).
- 64 GB of system RAM, an SSD, and a wired campus network connection.
- Windows 10/11 or Ubuntu Linux.
- A fixed address or host name.

## 2. Install

```bash
conda create -n ibif-napari python=3.11 -y
conda activate ibif-napari
conda install -y git                   # pip needs git to install from GitHub
# CUDA build of PyTorch: pick the command for your system at https://pytorch.org/get-started/locally/
pip install "git+https://github.com/CU-IBIF/Napari_Cellpose"
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
ibif-napari --download-models --restoration   # fetch the Cellpose weights once
```

This fetches Cellpose 4's default model, Cellpose 3's models (`cyto3`, `nuclei`, `cyto2`, `cyto`), which IBIF
napari runs next to Cellpose 4, and with `--restoration` the models of the **Cellpose 3
restoration** step in Processing. A model that is missing downloads when a user first asks for it.

The Python check must print `True` and the GPU's name. If it prints `False`, PyTorch was
installed without CUDA support: reinstall it with the command from pytorch.org.

## 3. Add users

Each person gets their own access token. The server stores only a hash of each token,
so a lost token cannot be shown again; just issue a new one.

```bash
ibif-napari-server add-user alice      # prints alice's token once: send it privately
ibif-napari-server list-users
ibif-napari-server remove-user alice   # takes effect within a minute
```

Run these as the same account that runs the server: the users file is
`~/.ibif-napari-server/users.json` in that account's home folder. Use `--config-dir`
to keep it somewhere else.

## 4. Try it

```bash
ibif-napari-server run --allow 10.0.0.0/8
```

Use VPN address ranges for `--allow` (ask DoIT); the option can be
repeated. Connections from other addresses are refused. The log shows each job with the
user's name, never their token.

On a user's computer, in the napari Cellpose panel:

1. Click **Servers…**, enter a name (e.g. *Facility GPU*), the address
   (`http://<workstation>:8765`) and the user's token.
2. Click **Test connection**. It should report the GPU, the Cellpose version and the
   user's name.
3. Choose the server under **Run on** and run Cellpose as usual. **Cancel** stops the
   run on the server immediately.

Users do not need Cellpose or a GPU on their own computers to use the server.

The same server also runs **Processing** pipelines (from version 0.37; each step needs a
server at least as new as the version that added it, so keep the server up to date): users choose it under **Run on** in the Processing section. Only the steps in the
server's own library can run: the server checks every step and setting before queueing
the job, and refuses anything else. Pipeline jobs share the queue with Cellpose jobs and
are cancelled the same way. Images are sent one position at a time, each within the
`--max-mb` upload limit. Three steps have something to know there:

- **Illumination correction** always runs on the user's computer before the images are sent,
  because it needs every position and the server gets one at a time.
- **Noise2Void** trains on the server, on its GPU, once for each channel of each position.
  That can hold the queue for minutes per image. Networks are neither saved on the server nor read
  from it: users who want to reuse one run the step on their own computer.
- **Deconvolution** with a PSF measured from beads sends the averaged PSF along with the settings
  (some tens of kilobytes), so the server needs no bead image.

From version 0.52 the server also **trains deconvolution models** (RLN) for users who choose it
under **Run on** in *Train a model for your microscope…*. A training is one job in the queue: the
default 2,400 steps can hold a GPU for several minutes, and a CPU-only server for half an hour or
more. The trained model is sent back and saved on the user's computer; the server keeps nothing. It
needs PyTorch, which Cellpose already installs.

Protocol batches use it too (from version 0.47): in **Run batch…**, *Run on: This
computer, GPU steps on the server …* sends the protocol's steps marked **Send to the GPU**
(Cellpose and Processing) to the server while everything else runs on the user's computer;
`ibif-napari-run … --server <name>` does the same from a terminal. See
[cluster.md](cluster.md#protocol-batches-many-datasets-on-a-cluster-or-workstation).

## 5. Security

- **Network:** limit access with `--allow` and with the operating system firewall.
  Install scripts below open the port for the allowed networks only.
- **Encryption:** plain HTTP is acceptable only on a trusted network. For HTTPS, ask DoIT
  for a certificate for the workstation's host name and start the server with
  `--certfile cert.pem --keyfile key.pem`; users then enter `https://…`. With a
  self-signed certificate, users also pick the certificate file under **Certificate** in
  the Servers dialog.
- **Data:** uploads are held in memory only while a job runs. Results are deleted when the
  user fetches them, or after one hour. Nothing is written to disk.
- **Models:** users can choose built-in Cellpose models, or custom models the admin places
  in a folder given with `--models-dir`. Other file paths are refused.
- **Restricted data:** whether HIPAA-regulated or other restricted data may be processed
  on this workstation is a decision for DoIT and compliance office.

## 6. Run at start-up

**Windows:** in an administrator PowerShell, from the `deploy` folder of this repository:

```powershell
.\install-windows-task.ps1 -EnvPath C:\Users\ibif\miniconda3\envs\ibif-napari -Allow 10.0.0.0/8
```

This starts the server at boot under the Windows account you enter, restarts it if it
stops, and opens the firewall port for the allowed networks. The log is
`C:\ProgramData\ibif-napari-server.log`. Remove it with `-Uninstall`.

**Linux:** edit `deploy/ibif-napari-server.service` (user, environment path, `--allow`),
then:

```bash
sudo cp deploy/ibif-napari-server.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now ibif-napari-server
journalctl -u ibif-napari-server -f
```

## 7. Update

```bash
conda activate ibif-napari
pip install --upgrade "git+https://github.com/CU-IBIF/Napari_Cellpose"
```

Then restart the scheduled task or the systemd service. Ask users to update too, so
both sides use the same Cellpose version. Cellpose 3's models and the **Cellpose 3 restoration**
step need version 0.52.0 or later on the server.

## Server options

| Option | Meaning |
| --- | --- |
| `--allow CIDR` | Only accept these networks (repeatable) |
| `--port N` | Port to listen on (default 8765) |
| `--certfile`, `--keyfile` | Serve HTTPS with this certificate and key |
| `--device auto/gpu/cpu` | Use the GPU if present (default), always, or never |
| `--preload MODEL` | Model to load at start (default: newest built-in) |
| `--models-dir DIR` | Folder of custom Cellpose models users may choose by file name |
| `--max-mb N` | Largest upload in MB (default 2048) |
| `--log-file FILE` | Also write the log to this file |

## Troubleshooting

- **"cannot reach …"** on the user's side: check the address and port, that the server is
  running, and that the user's network is within `--allow` and the firewall rule.
- **"access token was not accepted":** the token was mistyped or the user was removed.
  Issue a new one with `add-user`.
- **Status says CPU instead of GPU:** PyTorch cannot see the GPU; see section 2.
- **"stopped unexpectedly … out of memory":** the region was too large for the GPU. Use a
  smaller region, or the stitched 2D mode.
