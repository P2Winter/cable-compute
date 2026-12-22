---
name: cable-compute
description: "Set up Cable Compute on trusted Windows, macOS and Linux machines over Ethernet or Wi-Fi. Pair helpers, check CPU, RAM and GPU readiness, distribute training, file or media jobs, split supported language models for inference, and verify which machines contributed."
---

# Cable Compute

Use this folder's `start.py` and [operator guide](GUIDE.md). The desktop tool runs on the user's machines. A chat without local execution can guide the operator one step at a time. Never claim to have seen hardware, connected a worker or completed a job without evidence.

## First connection

1. Identify the controller, workers, operating systems, connection type and intended workload. Use generic aliases such as `blue`. Never request an address, invite, certificate, local config, full terminal capture or dataset in chat.
2. Use `py start.py` on Windows or `python3 start.py` on macOS or Linux from this folder. Use a writable, private working folder for runs. The launcher offers to create a local virtual environment. For a prepared environment, run its interpreter with the absolute path to `cable.py` directly. Run `demo` locally before using real files.
3. For authorized computers on a trusted private link, use menu 2 on each helper. Have the operator choose the adapter and transfer the session invite privately, directly into menu 3 on the controller. These are interactive steps for the operator. Never capture the worker's invite in tool logs. Leave firewall and router settings unchanged.
4. Check menu 4 and run menu 5. A fresh `summary.json` must show a nonzero count under the helper alias in `used`. Distinguish loopback, real helpers, local fallback and cached jobs. If no helper contributed, diagnose before moving real data.

Use menu 8 for the dashboard or menu 9 for opt-in discovery. A temporary label only identifies an announcement. Pair through the trusted invite flow. Keep discovery off shared networks.

## Choose a job

- Keep data local unless the user wants to share that specific input with the paired machines. Confirm the eligible machines match the intended recipients. The cluster flags include every ready paired worker. Use `--remote-only` to keep task execution off the controller. Aggregation and verification still run there.
- For independent experiments choose `train DATA.csv --trials 8`. For one small binary classifier choose `train DATA.csv --shards 2`. Add `--cluster` only for authorized sharing. Each machine holds its own model copy. Combined RAM or VRAM cannot fit a larger single model. Use the [training section](GUIDE.md#training) for schema, limits and GPU setup.
- For [split inference](SPLIT.md), keep each stage on its designated computer and choose ordered aliases explicitly. Test generated weights before using a supported local checkpoint. Never upload weights or prompts to a chat.
- For file or picture work, see [media and files](GUIDE.md#media-and-files). Preserve inputs. Compare an unchanged workload locally and across machines, including transfer and validation, before recommending a faster route. Keep production jobs ahead of experiments.
- Stop if data eligibility, available power, or hardware compatibility is uncertain. A failed remote job may move to another eligible machine. Inspect receipts before restarting. Reuse a run only with identical inputs and settings. Never publish inputs, run folders or trained weights as part of installing or sharing this skill.

## Report

Give the fresh job count and backend per machine, failures, reused work, elapsed time and output location. Report validation loss or accuracy for training and verification results for files. Do not claim a speedup without comparable measurements. Explain how to pause or close workers and forget pairings.
