![Cable Compute · One queue for the computers you own](banner.svg)

**Put a spare laptop or desktop to work.** Connect PCs and Macs over Wi-Fi or Ethernet, split a job between them, and see what each one finished. Start with a small training run. You can try it without a GPU, a cloud account or a dataset.

[Use with an AI assistant](ASSISTANT.txt) · [Operator guide](GUIDE.md) · [Agent skill](SKILL.md) · [MIT license](LICENSE)

## Your first two computers

Choose a **controller** to collect results and a **worker** to help. Plug both into power and connect them to the same trusted private network.

1. On each machine, choose **Code → Download ZIP** on GitHub. Extract into a private local folder. Install [Python 3.11 or later](https://www.python.org/downloads/) if needed.
2. Open a terminal in the folder that contains `start.py`. Run the command for that computer. Confirm the first-run setup to install the dependencies in a local environment.

   | Windows PowerShell | macOS Terminal |
   | --- | --- |
   | `py start.py` | `python3 start.py` |

3. On the spare computer, choose **2 · Offer this computer**. Leave optional features off at first. Pick the Ethernet or Wi-Fi adapter and keep the window open.
4. On the controller, choose **3 · Pair**. Give the worker a short alias like `blue`. Transfer the private invite directly between your devices and paste it at the hidden prompt. **Never put the invite into a chat or a screenshot.**
5. Choose **5 · Train one model together**. Check the last line for fresh work on both computers. On a healthy two-computer run, expect counts like these.

```text
Fresh jobs {'blue': 8, 'main': 8}  |  reused 0
```

The two machines each train on part of a generated dataset. The controller combines their updates for eight rounds, checks the model against held-out examples, and saves it in the run folder. Choose **4** to inspect resources or **7** to compare independent models. Stop the helper with **Ctrl+C** to revoke its invite. Pair again each time it starts.

**Only have one computer handy?** Choose **1** for a local demo.

## Bring your assistant

**ChatGPT, Claude or Gemini** — Open [ASSISTANT.txt](ASSISTANT.txt), download the raw file or copy its text into a conversation, and ask for a walkthrough. The assistant guides you while the software runs on your own computers. Keep your project data, invites and configuration out of the chat.

> I have a Windows PC and a Mac on Wi-Fi. Walk me through the sample job one step at a time. Help me check which computer did what.

**Codex and other skill-aware agents** — The whole repository is one skill. Copy a clean extracted folder named `cable-compute` into `~/.agents/skills/` for Codex, or your agent's skill directory. Keep [SKILL.md](SKILL.md), the guide and Python files together. Ask `$cable-compute` to plan a test. Use a private project folder for real jobs.

## What can I run?

| Job | How it splits | What comes back |
| --- | --- | --- |
| [Train one model](GUIDE.md#training) | Each worker trains on a block of numeric rows | A weighted model update each round |
| [Compare experiments](GUIDE.md#training) | Different starting weights per trial | Ranked scores and a selected model |
| [Compress files](GUIDE.md#media-and-files) | One file per job | Gzip files checked byte for byte |
| [Check or encode video](GUIDE.md#media-and-files) | One clip per job | Decode receipts or H.264 copies |
| [Assemble a picture](GUIDE.md#media-and-files) | Batches of ordered RGB PNG frames | A silent lossless video verified frame by frame |

CPU works out of the box after setup. PyTorch adds optional CUDA and Apple Metal training. FFmpeg adds media work. Each computer uses its own RAM and VRAM. A model still has to fit on each participating machine. Short tasks can spend more time moving data than computing. Compare a fresh local run with a fresh cluster run before counting on a speedup.

## What stays private?

Jobs default to the local computer. Choosing a cluster job lets every eligible paired helper receive work. Use only machines you trust. The controller keeps the validation split, result files and per-job history locally. The worker accepts a fixed set of operations over a pinned TLS connection. It has no remote command prompt. See [trust and privacy](GUIDE.md#trust-and-privacy) before using personal files.

## About this release

This portable edition grew out of a private rendering and model-training setup. It keeps the job queue, resource checks, segmented picture workflow, automatic result collection and restartable work. It uses a new pairing format and its own built-in workloads. Older private workers require a separate session.

The release was exercised on Windows with CPU and CUDA training, local FFmpeg, and multiple workers over loopback. Physical Ethernet and Wi-Fi links, native macOS and Metal still need testing with this edition. To repeat the automated checks, run `python -m unittest -v` in the prepared environment. The media test needs FFmpeg.

[Diagnose a connection or resume a run →](GUIDE.md#recovery)
