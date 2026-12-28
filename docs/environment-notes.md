# Environment notes from the GPU runs

Things that cost hours and were not trimtab bugs. Each is now handled in
bench/pod_run.sh or bench/launch_runpod.sh, recorded here so the next person
recognises the symptom.

## vllm/vllm-openai has an ENTRYPOINT

The official image sets `ENTRYPOINT ["vllm", "serve"]`. Anything you pass as
the container command becomes arguments to `vllm serve`, so an sshd bootstrap
never runs and the container crash-loops with no runtime. Symptom on RunPod,
the pod shows RUNNING for ever with no port mappings. The RunPod vLLM lane uses
a plain PyTorch image and installs vLLM on the pod. On Modal, the image works
once `.entrypoint([])` is set.

## vLLM wheels need a host driver of 575 or newer

PyPI vLLM 0.28 pulls torch built for CUDA 13. On a host with driver 570
(CUDA 12.8) the engine core dies with `The NVIDIA driver on your system is too
old (found version 12080)`. RunPod secure cloud mixes hosts with 570 and 580
drivers. The launcher reads the driver after SSH comes up and exits with code
3 on a too-old host so the pod is released and the run retried elsewhere.

## FlashInfer in the vLLM wheel does not know SM120

On RTX PRO 6000 (compute capability 12.0) the engine dies with `FlashInfer
requires GPUs with sm75 or higher`, which is a misleading message from a
capability table that stops before 12.x. `--attention-backend TRITON_ATTN`
plus `VLLM_USE_FLASHINFER_SAMPLER=0` boots and serves. pod_run.sh applies both
when compute capability starts with 12.

## Hybrid models and vLLM's default max_num_seqs

Qwen3.8-27B mixes attention and Mamba layers. vLLM sizes Mamba state per
sequence, and the default `max_num_seqs=1024` exceeds the blocks it can fit
(`max_num_seqs (1024) exceeds available Mamba cache blocks (978)`). pod_run.sh
passes `--max-num-seqs 256`. The same class of issue exists in SGLang as
`--max-mamba-cache-size`, where a value tuned for a 96 GB card starves the KV
pool on an 80 GB card.

## vLLM asserts running <= max_num_running_reqs every step

Lowering the cap below current occupancy through a plain attribute write kills
the engine core with an AssertionError on the next step. The trimtab patch
therefore applies a lowering as "stop admitting now" and tightens the enforced
cap in `schedule()` as requests finish. `/trimtab/knobs` reports both the
target (`max_num_seqs`) and the enforced value (`max_num_seqs_effective`).
SGLang has no such assertion and applies a lowering immediately.

## Killing an engine does not free its GPU memory at once

vLLM's EngineCore runs as separate processes that outlive the API server.
Relaunching five seconds after `pkill` can OOM against memory the old core
still holds. pod_run.sh kills the core children by name and waits for
`nvidia-smi` memory to drop below 2 GB before booting again.

## pkill -f matches the shell that runs it

A pattern like `pkill -f "vllm serve"` matches the command line of the shell
that contains the pkill, and kills it. Every pattern in these scripts uses the
bracket idiom (`vllm [s]erve`) so it cannot match its own invocation.

## vLLM warm reinit, and the four things that made it work

The warm path works on vLLM 0.28.0. Three reinits in a row are measured on
H100, in bench/results/h100-vllm-warm.json and in the `warm_reinit` section
of h100-vllm.json. The worker side is engine/vllm/reinit_worker_body.py
(`trimtab_release_kv`) and the core side is engine/vllm/reinit_core_body.py
(`trimtab_reinit`). Four findings, each a real dead end before the fix.

Dropping references does not free the KV pool. torch.cuda.empty_cache()
errors on a pluggable allocator (pytorch/pytorch#145168), so the pages stay
mapped. Releasing the free blocks by hand, the way the exit of vLLM's
use_memory_pool does, races the MemPool destructor and double-frees. What
works is destroying the kv_cache MemPool object itself.

discard() is the wrong primitive. CuMemAllocator.discard unmaps a tag's pages
but leaves the blocks is_asleep in the pool, and the later MemPool destructor
or an allocator eviction unmaps them again, an MMU fault. The worker instead
clears the captured CUDA graphs, drops the model runner's KV references, pops
the `kv_cache` entry out of CuMemAllocator.allocator_and_pools, and destroys
it in two phases: the MemPool first while its allocator is still held, a gc
pass, then the allocator. Each block is released once through the free
callback.

Do not refresh the memory snapshot. The profiler measures non_kv_cache_memory
as consumption relative to init_snapshot, which is captured at boot before the
weights load. Refreshing it after the weights are resident drops the weights
from that accounting, so the profiler oversizes the new pool and the rebuild
runs out of memory. The worker leaves the boot snapshot alone.

Lift the per-process memory fraction. vLLM caps the process at
gpu_memory_utilization through set_per_process_memory_fraction. The worker
sets it to 1.0 before the rebuild, since the profiler sizes the new pool
against device free memory, not that guard.

After the release, EngineCore writes the new gpu_memory_utilization,
max_num_seqs and max_num_batched_tokens into its configs, calls
_initialize_kv_caches, and replaces the scheduler with a new one of the same
class. If the rebuild raises, it releases again and rebuilds with the previous
values. The route refuses without --enable-sleep-mode and while the scheduler
has requests.

What the two H100 files record. The release took 0.204 to 0.334 s and the
rebuild 7.924 to 9.864 s over the six reinits, and a generation was served
after each. Both boots of that run took 70 and 75 s, which is the relaunch
this path avoids. docs/results.md has every row.

What they do not record. `freed_gib` is null in both files, so the amount of
memory the release returned is not in the repo. Earlier versions of this note
gave 35.7 GiB freed, about 30 GiB of weights, a pool oversized to 825k tokens
against 452k at boot, and a relaunch of 86 s warm and 391 s cold. Those came
from the debugging session and no file under bench/results holds them. The
block count read 746 at boot and 742 or 743 after each reinit, so the files
do not show the pool size following gpu_memory_utilization either.
bench/results/b200-vllm.log ends with the warm reinit bench raising on an
HTTP 500 from the engine, so the path is unproven on B200.
