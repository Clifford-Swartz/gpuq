# gpuq

One-machine orchestrator for the graphics card and system memory. A small daemon hands out room on the card; any project joins by
prefixing its command with `gpu run --`. One file (`gpu.py`), standard library only, works natively on Linux (`amdgpu` sysfs + `/proc/meminfo`), Windows, and WSL.

## Use it

```
gpu daemon                                        # once per machine (Windows side)
gpu run -- python train.py                        # wait for room, run, give the room back
gpu run --name sweep --vram 6 --ram 10 -- ...     # declare a size instead of letting it be learned
gpu run --priority 5 -- ...                       # jump ahead of lower priorities
gpu run --retries 3 --watch run.log --stall 25 -- ...   # rerun on failure; treat 25 silent minutes in run.log as a hang
gpu ps                                            # who holds what, who waits and why, what is on the card outside the queue
gpu learned                                       # sizes learned per job name
```

From Linux or WSL: `python3 /path/to/gpuq/gpu.py run -- <command>` (an alias or `pip install -e .` helps).

In Python, per unit of work:

```python
import gpu                                        # put this folder on sys.path, or `pip install -e` it
with gpu.lease("comfy-image", service="comfyui"):
    ...                                           # one job on the card
```

## Rules it follows

- **A lease is an open socket.** The holder exits, crashes or is killed: the lease is gone. `gpu run` also ties the command's life to
  its own, so a killed wrapper cannot leave the job running without a lease.
- **Sizes.** Declared with `--vram/--ram` (GB), else learned from earlier runs of the same `--name` (peak use, plus 10%), else unknown.
- **Heavy jobs take turns.** Unknown size, or 4 GB of card memory and up, is heavy: one heavy job on the card at a time
  (`compute_slots`). Small jobs run alongside. `--heavy` / `--light` override.
- **Admission is by measurement.** Free room = what Windows reports free, minus what running leases were promised and have not
  allocated yet, minus a reserve. Programs outside the queue are counted because they are measured.
- **Order.** Higher `--priority` first, then first come. A small job may overtake a big one that does not fit yet, until the big one
  has waited `max_bypass_min`.
- **Idle model servers give memory back.** A server listed in `gpu.toml` with an `unload_url` is asked to unload when a waiting job
  needs card memory and nobody is leasing that server.
- **Elastic servers take turns.** A server marked `elastic` in `gpu.toml` (ComfyUI) fills whatever card memory is free, so a learned
  peak says nothing about what its jobs need. Its jobs are heavy, and start once `min_vram_gb` is free, counting what the server holds.
- **It never blocks work.** No daemon: `gpu run` warns and runs anyway (`--strict` to refuse). A lone job that still does not fit
  after `alone_grace_s` starts anyway, with a note, because nothing in the queue can free that room.

## Known limits

- WSL jobs are measured as one group (the whole WSL VM), so sizes learned for WSL jobs include anything else running in WSL at the time.
- It does not pause or evict a running job. A long job holds its lease until it ends; long pipelines should lease per step.
- Model servers are measured and asked to unload; the daemon does not start or stop them.
- Card memory per process comes from Windows' counters, which can lag by a few seconds and do not always sum to the adapter total.
  Admission uses the adapter total.

## Files

`gpu.py` everything · `gpu.toml` settings and model servers · `gpu.cmd` Windows launcher · `test_gpu.py` tests (`python test_gpu.py`) ·
`state/` daemon log, lease history (`history.jsonl`), learned sizes.

Start at login: `gpu autostart` (writes one launcher into the Startup folder; `gpu autostart --remove` undoes it).
