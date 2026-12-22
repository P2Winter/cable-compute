# Cable Compute operator guide

[Start here](README.md) · [Training](#training) · [Media and files](#media-and-files) · [Recovery](#recovery)

Run these examples from the extracted folder. Replace `python` with `py` on Windows or `python3` on macOS. Python 3.11 or later is required. The launcher keeps dependencies in a local `.venv`. If you manage Python yourself, install `requirements.txt` in an isolated environment and use `python cable.py` with the same arguments.

## Platform setup

Windows, macOS and Linux use the same Python sources and session format. Install a 64-bit Python 3.11 or newer with TLS 1.3 support. Run setup separately on each machine. Copying an existing virtual environment across systems can break dependencies.

| System | Start in the source folder | Optional features |
| --- | --- | --- |
| Windows | `py start.py` or `start.cmd` | CUDA with a supported PyTorch build |
| macOS | `python3 start.py` or `sh start.command` | Native arm64 Python and MPS on supported Apple silicon |
| Linux | `python3 start.py` or `sh start.command` | CPU, optional CUDA, terminal dashboard over a local shell |

On Windows, if the Python launcher cannot find your installation, use `.\start.cmd` with the same arguments. The launcher also checks Python on PATH.

On Linux, install the distribution's venv support if Python cannot create the environment. On Debian or Ubuntu this is typically `python3-venv`. Tk is optional. On systems with no graphical display use `python3 start.py status --watch`. Laptops must stay awake and plugged in. This portable worker leaves OS sleep preferences alone. Media work requires FFmpeg on the participating computers.

## Connections

Pick one controller. Plug laptops into power. Use machines you control on a trusted private network. An Ethernet cable, a switch or a home Wi-Fi router can carry the same jobs. Wired and wireless machines can mix if they can reach each other. An isolated guest network usually prevents that.

| Where | Run | What to look for |
| --- | --- | --- |
| Each machine | `python start.py demo` | A score and four completed local trials |
| Helper | `python start.py worker` | Pick the private adapter. Leave the terminal open. |
| Controller | `python start.py pair blue` | Paste the single private invite into the hidden prompt. |
| Controller | `python start.py status --watch` | The alias becomes ready. Press Ctrl+C to end the watch. |
| Controller | `python start.py demo --cluster --trials 8` | Fresh jobs on both main and blue |
| Controller | `python start.py demo --remote-only --trials 1` | A strict check with no local task fallback |

Use another alias per helper, up to 16. Use short lowercase aliases beginning with a letter. Each helper listens on one selected private IPv4 interface. With a direct cable, wait for both ends to acquire a link-local address and select that adapter. For a direct link alongside Wi-Fi, choose the interface reachable from the controller. No router port forwarding or public listener is needed. If asked by the OS, restrict access to your trusted private network. The default TCP port is 49761. To resolve a local port conflict, start the helper with `--port 49762` and pair again.

A worker started with `--loopback` accepts a local test on the same machine. This tests the protocol only. It cannot demonstrate a multi-computer speedup.

### Optional discovery

On a trusted private subnet, choose announcements in menu 2 or use `python start.py worker --announce`. The selected adapter broadcasts a temporary session label every two seconds on UDP port 49762. Network observers can see the source address. The beacon contains no invite, job data or computer name. It stops with the worker.

Choose menu 9 or `python start.py discover` on the controller. It listens for five seconds, lists distinct labels and marks matches to saved sessions. Labels can be imitated. Compare with the intended helper in person and pair with the private invite. If broadcasts are blocked, manual pairing still works. No broadcast is needed for normal jobs.

### Trust and privacy

- Copy the invite directly between your own devices using a private channel. It contains the endpoint, certificate fingerprint and a random session secret. Anyone with it and network access can submit supported jobs to the helper. Keep it out of chats, logs and screenshots.
- Each worker creates a fresh identity on launch. The controller pins that certificate before sending the secret over TLS 1.3. Both parties must be trusted. A trusted helper can see the data it receives and could return misleading results. These checks do not sandbox a malicious peer or media decoder.
- The controller stores invites in `~/.cable-compute/peers.json` under the current user profile. The file is sensitive and unencrypted. Use a private account and avoid shared or synced folders. Stop the helper with Ctrl+C to revoke its invite. Run `python start.py forget blue` to remove the saved entry. Forgetting alone leaves the worker running.
- Keep inputs, outputs, private configuration and the worker terminal on your own devices. Share only a fresh source download. Setup downloads dependencies. Built-in jobs use the selected machines and have no cloud service dependency.
- Worker operations are fixed. The network carries numeric data or file bytes, never an executable job script. The controller runs comparison and verification locally, including when using `--remote-only`. Use trusted inputs, particularly for optional FFmpeg jobs.

## Resources and scheduling

The status line shows logical CPU count, sampled system load, available and total system RAM, and enabled accelerators. CUDA reports free VRAM. MPS shares system memory. A dash means the GPU backend is disabled or unavailable. Use `status --gpu` to probe the controller. A remote worker reports only the backend it enabled when launched. Use `status --watch` in another terminal for repeated readings. No sensor history is uploaded.

Menu 8 opens the live dashboard. `python start.py status --dashboard` opens the same view and falls back to a terminal monitor if Tk is absent. Each row shows a local alias, operating system, sampled CPU, free and total RAM, GPU backend and current worker operations. The controller row tracks work started from the dashboard. Work launched in other processes affects system load. The dashboard never displays an invite.

Start one training run and one file or media run in this window. **Try sample** and **Train CSV** both combine updates into one model. **Join PNGs** uses sorted RGB PNGs at 30 fps in batches of eight. For other frame rates, batch sizes or independent trials, use the commands below. Each job creates its own new run directory under the destination you select. Keep the window open until it finishes. The dashboard reports fresh job counts and stores details in each run's summary.json.

Jobs use the controller alone unless **Include paired helpers** is checked. Confirm the list of trusted helpers for each job. Any eligible helper on that list may receive the input. Choose which job type may use a GPU before starting work. The other type uses CPU. In the menu, option 8 enables GPU detection. To enable it from the command line, add `--gpu` to `status --dashboard`.

The default is one active job per helper. After the initial assignments, the next available machine takes another job. A fast helper can do more work. Hardware and network overhead vary. One small file stays on one machine. Try multiple independent jobs.

| Control | Effect |
| --- | --- |
| No cluster flag | Local work only. No saved workers are contacted by a job. |
| `--cluster` | Includes main and every eligible paired machine. A rejected remote task can move elsewhere. |
| `--remote-only` | Helpers only for task execution. Failure is visible if no eligible helper remains. |
| `--reserve 4096` | Leave a 4096 MiB admission margin on this machine instead of the default 1024. |
| `--threads 4` | Set local math-library thread hints. FFmpeg uses its own small thread settings. |
| `worker --idle` | Decline new work if sampled CPU load exceeds 35%. |
| `pause` and `resume` | Pause or enable new tasks on this machine. Current work can finish. |

Use `worker --overlap --media` to allow a training task alongside a compression, frame or video task on one worker. Launch two controller jobs with different output folders to use both slots. A second training task, a second file task and simultaneous GPU requests are declined. Split inference has exclusive use of a worker. Completed work frees capacity even when the controller retains many old receipts. Older worker versions stay single-job.

For example, start `python start.py demo --remote-only --trials 16` in one terminal and `python start.py check clip.mp4 --remote-only` in another. Both commands can use every eligible paired helper. Compare the activity column while they run. These are short examples, so one may finish before the next starts.

Keep a single controller queue for predictable limits unless you deliberately enable overlap. Workers check power and available RAM again before each job. A detected battery-only state blocks new jobs. Unknown power readings do not guarantee AC power. Memory estimates and thread hints are soft limits. The controller still needs room for its input, network transfers, validation and outputs. Pause workers before competing production work. Neither an idle CPU nor free VRAM proves a GPU is idle.

## Split inference

[Split a Llama decoder across computers](SPLIT.md) to keep different layers on different machines. Run inference with explicit, ordered helper aliases. The classifier training commands below use a separate data-parallel workflow.

## Training

The included trainer fits a small two-layer neural network for binary classification. Try a generated dataset with no external files.

```sh
python start.py demo --cluster --trials 8
python start.py demo --cluster --shards 2
```

Menu 5 uses `--shards auto` with one block per configured machine and a minimum of two blocks. Menu 7 compares eight trials. Both use generated data and prefer enabled GPUs.

**Trials** use different starting weights. Each job receives the full normalized training split. The controller compares the returned models on held-out rows and keeps the one with the lowest validation log loss.

**Shards** train one shared model. Each of eight rounds starts with the same weights on each shard, runs 50 local mini-batch steps and averages returned weights in proportion to row counts. This is model averaging. Each participating machine needs space for a full model and its assigned block. A helper may process more than one block over time. The controller reads the whole input and holds back validation rows. Data sent to helpers remains sensitive even after normalization.

### Your CSV

Use UTF-8, comma-separated numeric features, no header, and a final label of 0 or 1. Include at least five examples of each label. Use 1–64 features, up to 100,000 rows and 32 MiB. No blank or missing fields. Keep feature order consistent. The deterministic stratified split holds out roughly one fifth of each class. Centering and scaling use training rows only. For ordered, time-dependent or grouped data, assess leakage before using this random split.

```sh
python start.py train samples.csv --cluster --shards 3 --out experiment
python start.py predict experiment/model.json unseen.csv
```

For predictions, omit the label column. The output contains a probability and a binary decision at 0.5. The validation score guides selection. Keep a separate test set for estimating performance on future data. The tool does not deploy a model.

### GPU opt-in

The default math backend is NumPy on CPU. For an eligible NVIDIA GPU or Apple silicon Mac, use the [official PyTorch installer](https://pytorch.org/get-started/locally/) for your operating system and hardware. Install into this kit's environment after the first launch. In the supplied install command replace the leading pip executable with `.\.venv\Scripts\python.exe -m pip` on Windows or `.venv/bin/python -m pip` on macOS or Linux. Keep the correct package index for your hardware. Restart the worker and pair its fresh session.

```sh
python start.py worker --gpu
python start.py status --gpu
python start.py demo --cluster --device auto
python start.py demo --remote-only --device gpu --trials 1
```

Run the first line on the helper and the rest on the controller after pairing. Auto mode can mix CPU, CUDA and Metal (MPS) lanes. GPU mode requires an enabled accelerator on each executing machine. Check the device field per job. Small networks may finish faster on CPU. A single model cannot address the sum of all GPU memory. General-purpose LLM training and arbitrary Python programs are outside the built-in job types.

## Media and files

```sh
python start.py pack notes.txt data.csv --cluster
python start.py check clip.mp4 second.mov --cluster
python start.py encode clip.mp4 --cluster --device auto
python start.py frames stills --fps 24 --chunk 4 --cluster
```

**Pack** writes one gzip per input. The controller decompresses each result and compares every byte. Files are numbered in input order. The source names stay on the controller.

**Check, encode and frames** use a current [FFmpeg](https://ffmpeg.org/download.html) executable on PATH. Enable them on trusted helpers with `worker --media`. Add `--gpu` to opt into available hardware encoders via the enabled PyTorch backend. Install FFmpeg on the controller too. Use ordinary SDR footage and check local disk space. Limit each source or PNG batch to 64 MiB and each response to 72 MiB. Larger projects need smaller independent files or frame chunks.

- Check decodes the first video and optional first audio in an MP4, MOV or M4V container. Success records a receipt. It cannot tell whether the intended content is present.
- Encode creates an H.264/AAC copy using the first video and optional first audio. Extra streams and metadata are omitted. CPU uses libx264. Auto can try NVENC or VideoToolbox and retry on CPU. The controller decodes the result. Review duration, quality and sound before using it.
- Frames encodes a sequence of already-rendered, opaque, 8-bit RGB PNG files into a silent lossless H.264 RGB picture. Use matching dimensions up to 4096 per side, zero-padded names in lexical order and 1–60 fps. The controller compares decoded RGB hashes against every input frame and checks the joined sequence again. This requires an FFmpeg build with libx264rgb. The output is a working intermediate. Player compatibility varies.

## Recovery

Each invocation creates a new folder under `runs` unless you choose a fresh `--out` destination. Keep it private. A plan records input digests. Individual receipts identify assignment, elapsed time and outputs. The final `summary.json` separates fresh work, reused jobs and rejected workers. Model weights and scores stay in the run folder.

- **Rechecking** means a probe failed. No stale sample can authorize work. The watch view counts consecutive misses across refreshes. A one-time status check retries twice with short delays. One fresh success clears the count. An authentication failure asks for pairing immediately.
- **Busy** means an active task occupies capacity. Live status stays available during work. Conflicting requests can be reassigned to eligible machines. Runs with several rounds can reuse a recovered helper on a later round. Check any rejected result before starting a new run.
- **Offline or changed identity** — Verify the helper is still open, plugged in and reachable on the chosen private interface. Restarting changes its invite. Pair again with the same alias.
- **No eligible machines** — Check pause state, available memory, battery, CPU threshold, media enablement and the requested device. Omit `--cluster` for a local baseline.
- **Interrupted run** — Wait for work in flight to finish. Repeat the original command with `--continue-run experiment` in place of `--out experiment`. Keep inputs and job settings unchanged. The runner validates stored receipts and reuses completed jobs. A lost reply may lead to recomputation. A changed or corrupt result calls for a fresh directory.
- **A slow cluster** — Time fresh local and cluster runs with identical inputs and settings. Include startup, transfer, verification and joining. Compare multiple runs. The demo is a connectivity test. Keep workloads local when splitting them costs more than it saves.
- **Stopping** — Close the worker with Ctrl+C. Forget stale aliases on the controller. To stop accepting new work temporarily, run `python start.py pause` on that worker. Use `python start.py resume` when ready.

For a regression check, run `python -m unittest -v` in the prepared environment. Tests use generated inputs, temporary configuration and loopback connections. The media test is skipped if FFmpeg is unavailable.
