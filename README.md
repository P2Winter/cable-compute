![Cable Compute · One queue for the computers you own](banner.svg)

**Put a spare laptop or desktop to work.** Connect Windows, macOS and Linux machines over Wi-Fi or Ethernet, split a job between them, and see what each one finished. Start with a small training run. You can try it without a GPU, a cloud account or a dataset.

[Use with an AI assistant](ASSISTANT.txt) · [Operator guide](GUIDE.md) · [Agent skill](SKILL.md) · [MIT license](LICENSE)

## Your first two computers

Choose a **controller** to collect results and a **worker** to help. Plug both into power and connect them to the same trusted private network.

1. On each machine, choose **Code → Download ZIP** on GitHub. Extract into a private local folder. Install [Python 3.11 or later](https://www.python.org/downloads/) if needed.
2. Open a terminal in the folder that contains `start.py`. Run the command for that computer. Confirm the first-run setup to install the dependencies in a local environment.

   | Windows | macOS | Linux |
   | --- | --- | --- |
   | `.\start.cmd` | `python3 start.py` | `python3 start.py` |

3. On the spare computer, choose **2 · Offer this computer**. Leave optional features off at first. Pick the Ethernet or Wi-Fi adapter and keep the window open.
4. On the controller, choose **3 · Pair**. Give the worker a short alias like `blue`. Transfer the private invite directly between your devices and paste it at the hidden prompt. **Never put the invite into a chat or a screenshot.**
5. Choose **5 · Train one model together**. Check the last line for fresh work on both computers. On a healthy two-computer run, expect counts like these.

```text
Fresh jobs {'blue': 8, 'main': 8}  |  reused 0
```

The two machines each train on part of a generated dataset. The controller combines their updates for eight rounds, checks the model against held-out examples, and saves it in the run folder. Choose **4** to inspect resources or **7** to compare independent models. Stop the helper with **Ctrl+C** to revoke its invite. Pair again each time it starts.

**Only have one computer handy?** Choose **1** for a local demo.

## See what the cluster is doing

Open **8** on the controller to monitor CPU, free RAM, accelerators and worker activity. Start a sample or CSV training run and a file or video job in the same window. Choose an output location for each. Jobs start locally by default. Select **Include paired helpers** and check the list before sharing any inputs.

The terminal monitor works on headless machines. A missed reading switches to **Rechecking** and stops new assignments until a fresh reading arrives. Three consecutive misses show **Offline**.

To find nearby helpers, enable announcements when you choose **2** on a worker. Choose **9** on the controller to see temporary labels. Pair with **3** using the private invite. A label alone cannot authorize a job.

A single helper window can run a training job alongside a file or video job. Opt into overlap on the worker and enable media if needed. The [operator guide](GUIDE.md#resources-and-scheduling) covers memory checks and GPU limits.

## Bring your assistant

**ChatGPT, Claude or Gemini** — Open [ASSISTANT.txt](ASSISTANT.txt), download the raw file or copy its text into a conversation, and ask for a walkthrough. The assistant guides you while the software runs on your own computers. Keep your project data, invites and configuration out of the chat.

> I have a Windows PC and a Mac on Wi-Fi. Walk me through the sample job one step at a time. Help me check which computer did what.

**Codex and other skill-aware agents** — The whole repository is one skill. Copy a clean extracted folder named `cable-compute` into `~/.agents/skills/` for Codex, or your agent's skill directory. Keep [SKILL.md](SKILL.md), the guide and Python files together. Ask `$cable-compute` to plan a test. Use a private project folder for real jobs.

## What can I run?

| Job | How it splits | What comes back |
| --- | --- | --- |
| [Split a language model](SPLIT.md) | Each machine runs consecutive decoder layers | Next-token predictions from the final stage |
| [Train one model](GUIDE.md#training) | Each worker trains on a block of numeric rows | A weighted model update each round |
| [Compare experiments](GUIDE.md#training) | Different starting weights per trial | Ranked scores and a selected model |
| [Compress files](GUIDE.md#media-and-files) | One file per job | Gzip files checked byte for byte |
| [Check or encode video](GUIDE.md#media-and-files) | One clip per job | Decode receipts or H.264 copies |
| [Assemble a picture](GUIDE.md#media-and-files) | Batches of ordered RGB PNG frames | A silent lossless video verified frame by frame |

CPU works out of the box after setup. PyTorch adds optional CUDA and Apple Metal training. FFmpeg adds media work. Each computer uses its own RAM and VRAM. The training jobs replicate a small model. Experimental split inference lets each computer hold just its own layers of a compatible Llama decoder. Short tasks can spend more time moving data than computing. Compare a fresh local run with a fresh cluster run before counting on a speedup.

## What stays private?

Jobs default to the local computer. Choosing a cluster job lets every eligible paired helper receive work. Use only machines you trust. The controller keeps the validation split, result files and per-job history locally. The worker accepts a fixed set of operations over a pinned TLS connection. It has no remote command prompt. See [trust and privacy](GUIDE.md#trust-and-privacy) before using personal files.

## Compatibility and verification

Use the same release on all computers. Windows users can double-click `start.cmd`. It tries the Python launcher, then Python on PATH. The `start.command` launcher also works with `sh start.command` on macOS and Linux. Linux installations may need the distribution's Python virtual environment package. Tk is optional for the desktop monitor.

An earlier macOS integration ran successfully on hardware, with limited speedup for some jobs. Benchmark your own workload before assigning a large run. This release adds automated Windows, macOS and Linux checks. Physical mixed-network performance and accelerated backends need separate hardware tests.

Run `python -m unittest -v` in the prepared environment. Tests use generated examples and loopback connections. The video test needs FFmpeg.

[Diagnose a connection or resume a run](GUIDE.md#recovery)
