# trimtab

Change SGLang and vLLM scheduler settings while the server runs. No restart,
weights never leave the GPU.

<!-- bench:headline start -->
- The concurrency cap, queue limit, prefill size, schedule policy and log level change on a
  running server. The median time for the engine to acknowledge a cap change was 15.95 to 24.36 ms
  across the 6 runs below.
- The KV pool is torn down and rebuilt with the weights still on the GPU. From the control
  call to the first token served afterwards it took 2.01 to 2.41 s on SGLang with
  prefill CUDA graphs off (`rtx6000-sglang-warm-noprefillgraph.json`),
  31.13 to 32.15 s with them on (`rtx6000-sglang-warm.json`, `rtx6000-sglang.json`),
  and 8.42 to 10.44 s on vLLM (`h100-vllm-warm.json`, `h100-vllm.json`).
- The same engines took 55 to 569 s to boot on the same machines, which is what a
  restart costs before image pull and pod scheduling.
- 0 of 3,340 generation requests failed while the cap was being changed under load,
  across 6 runs on H100, RTX PRO 6000 and B200 with both engines.
- The hot-knob patch is 125 inserted lines on SGLang and 100 on vLLM
  (`docs/upstream/*.patch`). With warm reinit it is 339 and 252
  (`engine/*/patches/*.patch`).
<!-- bench:headline end -->

Upstream PRs are open on both engines
([sglang #37661](https://github.com/sgl-project/sglang/pull/37661),
[vllm #55018](https://github.com/vllm-project/vllm/pull/55018)).

The bullets above and the tables under [Measured](#measured) are written by
`bench/summarize.py` from the files in `bench/results`. Each row names its
file, and the test suite fails if this page and those files disagree.

A trim tab is the small surface on a ship's rudder that steers the rudder
that steers the ship. trimtab is a small patch and a control plane that steer
inference engines without restarting them.

## The problem

Inference engines read their flags once at startup. To change a concurrency
cap, a queue limit, or a prefill chunk size you kill the process and reload
the weights. The [boot table](#what-a-restart-costs) has what that cost on
the machines in this repo. Tuning becomes an offline chore and every
experiment pays a reboot.

Most of those settings are plain scheduler state. Nothing on the GPU is
allocated when they change. They are startup flags because nobody wired a
setter.

## How it works

When SGLang or vLLM starts, it copies a few flags into variables on the
scheduler object. From then on the flag is dead. The scheduler reads the
variable many times a second to decide what to run next. trimtab changes that
variable on the running server.

Each engine already has a way to send a command into the scheduler. SGLang has
a `POST /set_internal_state` route that fans out to every scheduler rank,
guarded by an allowlist of five niche keys. vLLM dispatches utility RPCs to
`EngineCore` by method name. The patch adds a handler on each side that takes
the new value, checks it against the ceiling the engine sized memory for at
boot, and writes it. The scheduler picks it up on its next step. The vLLM
routes need the server to run with `VLLM_SERVER_DEV_MODE=1`, the same gate
vLLM puts on its own dev routes.

The patches are scheduler-level Python with no kernels and no
architecture-specific code, so trimtab runs on any GPU the engine runs on.

## What you can change

trimtab supports the knobs in the manifests and nothing else. Every other flag
is set at launch as before. Knobs come in three classes. Hot changes live.
Warm rebuilds the KV pool in place with weights resident. Cold relaunches.
The manifests under `engine/<engine>/manifests` give the class of every knob.

### Hot knobs, changed live

A knob is hot only after the line where the scheduler reads it on every step
has been checked in the engine source. That line is the last column.

| engine | knob | allowed values | per-step read |
|---|---|---|---|
| sglang 0.5.18 | max_running_requests | 1 to boot value | scheduler.py 2274, 2302, 3626 |
| sglang 0.5.18 | max_queued_requests | 0 or more | scheduler.py 3077 |
| sglang 0.5.18 | chunked_prefill_size | 1 or more | scheduler.py 3600 |
| sglang 0.5.18 | max_prefill_tokens | 1 to KV pool size | scheduler.py 3621 |
| sglang 0.5.18 | schedule_policy | fcfs, lpm, dfs-weight, lof, random, priority | schedule_policy.py 257, 294, 297 |
| sglang 0.5.18 | schedule_conservativeness | above 0, rebuilds the new-token-ratio watermarks | scheduler.py 3620, 3890 to 3948 |
| sglang 0.5.18 | log_level | DEBUG, INFO, WARNING, ERROR | every log call |
| vllm 0.28.0 | max_num_seqs | 1 to boot value | v1/core/sched/scheduler.py 792 |
| vllm 0.28.0 | max_num_batched_tokens | 1 to boot value | v1/core/sched/scheduler.py 440, 529 |
| vllm 0.28.0 | long_prefill_token_threshold | 0 or more | v1/core/sched/scheduler.py 441, 598, 992 |
| vllm 0.28.0 | log_level | DEBUG, INFO, WARNING, ERROR | every log call |

The knob sweep set each of these on a live engine and read it back. It ran
for every SGLang knob on RTX PRO 6000 (`rtx6000-sglang.json`) and for every
vLLM knob on H100 and B200 (`h100-vllm.json`, `b200-vllm.json`). The other
three runs exercised the concurrency cap alone. The sweep put a knob back
where the engine reported a boot value for it. `docs/results.md` has the row
for each knob.

SGLang's five upstream keys (pp_max_micro_batch_size, two speculative accept
thresholds, two dspark controls) still work through the same route.

Knobs that look hot and are not, with the reason recorded in the manifest so
nobody re-investigates. Speculative depth on both engines, the draft CUDA
graphs are captured for a fixed depth at boot. SGLang's watchdog timeout, it
is passed by value into a thread at boot. vLLM's scheduling policy, the
waiting queue object is built for one policy at init and switching needs a
queue rebuild. Neither engine has a scheduler-level request deadline knob,
deadlines are per-request parameters.

### Warm knobs, rebuilt in place with weights resident

A warm reinit tears down the KV pool and the captured CUDA graphs and builds
them again inside the running engine process. The weights stay on the GPU.
Both engines refuse the call while requests are in flight. The adapter
retries a busy engine 20 times, half a second apart (`trimtab/adapters.py`),
and nothing drains traffic for you.

On SGLang the call rides the hot-knob route, `POST /set_internal_state` with
`reinit.` in front of each key, and reaches every rank. The engine accepts
`mem_fraction_static`, `max_total_tokens`, `kv_cache_dtype` and
`max_running_requests`. It pauses the memory saver's `kv_cache` and
`cuda_graph` regions, which unmaps their physical pages, runs the engine's
own pool, attention backend and CUDA graph initialisers at the new size, and
points every scheduler component at the new objects. If the rebuild raises,
it rebuilds at the previous size and reports the error. It refuses unless the
server was launched with `--enable-memory-saver`. The code is
`engine/sglang/reinit_body.py`.

On vLLM the call is `POST /trimtab/reinit`, on the dev router that serves the
hot knobs. The engine accepts `gpu_memory_utilization`, `max_num_seqs` and
`max_num_batched_tokens`, and refuses unless the server was launched with
`--enable-sleep-mode`. It works in two steps.

1. Every worker releases the KV cache (`engine/vllm/reinit_worker_body.py`).
   The worker clears the captured CUDA graphs and the dispatcher's graph
   keys, drops the model runner's KV references, then takes the `kv_cache`
   pool out of vLLM's `CuMemAllocator` and destroys the pool before its
   allocator. It lifts the per-process memory cap to 1.0 and keeps the memory
   snapshot taken at boot, so the next sizing still counts the weights.
2. `EngineCore` rebuilds (`engine/vllm/reinit_core_body.py`). It writes the
   new values into the cache and scheduler configs, calls vLLM's own
   `_initialize_kv_caches`, and replaces the scheduler with a new one of the
   same class built on the new KV cache config. If that raises, it releases
   again, rebuilds with the previous values, and reports the error.

There are two ways to reach a warm reinit. The supervisor tries one when a
version changes only fields the adapter can reinit and the engine is alive,
and relaunches if the engine refuses. Through a version that covers
`mem_fraction_static`, `max_total_num_tokens` and `kv_cache_dtype` on SGLang
and `gpu_memory_utilization` on vLLM. (`kv_cache_dtype` is cold in the SGLang
manifest, and SGLang's reinit accepts it, so the supervisor tries it in place
before relaunching.) The caps (`max_running_requests`,
`max_num_seqs`, `max_num_batched_tokens`) are hot in the manifests, so a
version sends them down the hot path, where the engine holds them under the
ceiling. Raising a ceiling in the same rebuild takes the second way, a direct
`reinit_warm` call on the adapter from Python. `bench/warm_reinit_bench.py`
does that. The supervisor and `bench/pod_run.sh` add `--enable-memory-saver`
and `--enable-sleep-mode` to the launch command themselves.

The [warm reinit table](#warm-reinit) has the timings.

### Cold knobs, changed by relaunch

These are existing engine flags baked into GPU memory or graph capture at
boot. trimtab does not make them hot. When a desired version changes one, the
supervisor waits `--drain` seconds (0 unless you set it), stops the engine,
relaunches with the new flag, waits for health, and re-applies the hot knobs.

| engine | cold knobs the supervisor relaunches with |
|---|---|
| sglang | tp_size, ep_size, quantization, kv_cache_dtype, cuda_graph_max_bs, attention_backend, page_size, speculative_algorithm, speculative_draft_model_path, speculative_num_steps, speculative_num_draft_tokens, watchdog_timeout |
| vllm | tensor_parallel_size, quantization, kv_cache_dtype, max_model_len, cuda_graph_sizes, speculative_config, num_speculative_tokens |

Each knob maps to one launch flag in `COLD_FLAGS` in `trimtab/supervisor.py`,
checked against the argument definitions of the pinned engine commit. The
warm knobs are in
that table too, since a refused warm reinit and a crashed engine both end in
a relaunch. A version with a knob the table does not cover is refused before
the engine is touched. The engine keeps serving the last applied version and
the replica reports `failed`.

A redeploy is image pull, weight download, pod scheduling, and engine boot.
The supervisor's relaunch skips the first three and pays the boot against
weights already on local disk. These knobs change the weights' own layout
(parallelism, quantization) or the model itself, so the pool-only warm path
cannot cover them.

## Measured

Each run is one GPU, one engine and Qwen/Qwen3.8-27B-FP8, driven by
`bench/pod_run.sh`. Every file named in this section is in `bench/results`.
`docs/results.md` is generated from the same files and adds the row for each
knob and each reinit.

### Hot swap under load

`bench/hot_swap_bench.py` starts 32 threads that keep generation requests in
flight, then sets the concurrency cap to 8 and back to its boot value, twenty
changes two seconds apart. For each change it records the time until the
engine acknowledges the command (API) and the time until the scheduler
reports the new cap as in force (effect). p50 is the median of the twenty
changes and p95 is the nineteenth of them in sorted order. A generation
request that raises during the run counts as failed.

<!-- bench:hot-swap start -->
| source | GPU | engine | boot cap | changes ok | API p50 ms | API p95 ms | effect p50 ms | effect p95 ms | requests completed | failed |
|---|---|---|---|---|---|---|---|---|---|---|
| `b200-sglang.json` | NVIDIA B200 | sglang 0.5.18 | 80 | 20/20 | 16.64 | 47.96 | 78.39 | 123.82 | 806 | 0 |
| `b200-vllm.json` | NVIDIA B200 | vllm 0.28.0 | 256 | 20/20 | 24.36 | 82.08 | 140.41 | 1114.59 | 661 | 0 |
| `h100-sglang.json` | NVIDIA H100 80GB HBM3 | sglang 0.5.18 | 24 | 20/20 | 15.95 | 49.99 | 87.28 | 126.38 | 489 | 0 |
| `h100-vllm.json` | NVIDIA H100 80GB HBM3 | vllm 0.28.0 | 256 | 20/20 | 18.81 | 62.11 | 325.39 | 1152.01 | 516 | 0 |
| `rtx6000-sglang.json` | NVIDIA RTX PRO 6000 Blackwell Server Edition | sglang 0.5.18 | 33 | 20/20 | 16.78 | 29.73 | 66.99 | 100.01 | 424 | 0 |
| `rtx6000-vllm.json` | NVIDIA RTX PRO 6000 Blackwell Server Edition | vllm 0.28.0 | 256 | 20/20 | 20.21 | 40.47 | 1304.39 | 2663.86 | 444 | 0 |

Split by direction, from the per-change rows in the same files. Lowering the cap was in force after
50 to 139 ms on SGLang and 178 to 3872 ms on vLLM.
Raising it back took 43 to 127 ms on SGLang and 55 to 133 ms on vLLM.
<!-- bench:hot-swap end -->

vLLM takes longer to lower the cap because it asserts on every step that no
more requests are running than the cap allows. A lower cap cannot fully apply
until enough in-flight requests finish. trimtab stops new admissions at once
and tightens the enforced cap as requests complete. The bench measures the
enforced value, so the drain is in the number. SGLang applies a lower cap
immediately and lets in-flight requests finish above it.

### What a restart costs

`bench/pod_run.sh` boots the engine twice before the bench and times each
boot from process start to a 200 from `/health`. It applies the patch between
the two. Weight download is how long the fetch took at the start of the run,
and a value near zero means the weights were already on the pod's disk. The
second boot is what the supervisor pays to change a cold knob.

<!-- bench:boot start -->
| source | GPU | engine | weight download s | first boot s | second boot s |
|---|---|---|---|---|---|
| `b200-sglang.json` | NVIDIA B200 | sglang 0.5.18 | 106 | 428 | 281 |
| `b200-vllm.json` | NVIDIA B200 | vllm 0.28.0 | 2 | 569 | 213 |
| `h100-sglang.json` | NVIDIA H100 80GB HBM3 | sglang 0.5.18 | 1 | 147 | 146 |
| `h100-vllm.json` | NVIDIA H100 80GB HBM3 | vllm 0.28.0 | 1 | 75 | 70 |
| `rtx6000-sglang.json` | NVIDIA RTX PRO 6000 Blackwell Server Edition | sglang 0.5.18 | 0 | 56 | 56 |
| `rtx6000-vllm.json` | NVIDIA RTX PRO 6000 Blackwell Server Edition | vllm 0.28.0 | 0 | 60 | 55 |
<!-- bench:boot end -->

### Warm reinit

`bench/warm_reinit_bench.py` does three reinits in a row on a live server and
serves a generation after each. Pool is `max_total_num_tokens` on SGLang and
`num_gpu_blocks` on vLLM. Call to first token runs from the control call to
the end of that 16-token generation. Free and rebuild are the engine's own
timers.

<!-- bench:warm start -->
| source | engine | reinits ok | pool at boot | pool after each reinit | cap after each reinit | call to first token s | engine free s | engine rebuild s |
|---|---|---|---|---|---|---|---|---|
| `h100-vllm-warm.json` | vllm | 3/3 | 746 blocks | 742, 743, 742 | 256, 128, 256 | 10.4, 8.57, 9.85 | 0.204, 0.234, 0.219 | 9.864, 8.07, 9.368 |
| `h100-vllm.json` `warm_reinit` | vllm | 3/3 | 746 blocks | 742, 743, 742 | 256, 128, 256 | 10.44, 8.42, 9.54 | 0.334, 0.233, 0.21 | 9.841, 7.924, 9.065 |
| `rtx6000-sglang-warm-noprefillgraph.json` | sglang | 3/3 | 445546 tokens | 263594, 111386, 111386 | 33, 16, 16 | 2.01, 2.4, 2.41 | 0.083, 0.506, 0.512 | 1.552, 1.522, 1.52 |
| `rtx6000-sglang-warm.json` | sglang | 3/3 | 445546 tokens | 220234, 111386, 111386 | 33, 16, 16 | 31.75, 31.81, 32.02 | 0.083, 0.533, 0.568 | 31.311, 30.923, 31.096 |
| `rtx6000-sglang.json` `warm_reinit` | sglang | 3/3 | 445546 tokens | 220234, 111386, 111386 | 33, 16, 16 | 31.13, 32.12, 32.15 | 0.089, 0.532, 0.561 | 30.683, 31.236, 31.234 |
<!-- bench:warm end -->

What these files do and do not show.

- SGLang warm reinit ran on RTX PRO 6000 and vLLM warm reinit ran on H100.
  The two `rtx6000-sglang-warm*.json` files and `h100-vllm-warm.json` hold
  the reinit rows alone. The GPU, and whether prefill CUDA graphs were on,
  are in the file name and nowhere inside the file.
- On vLLM the block count stayed within a few blocks of its boot value while
  `gpu_memory_utilization` went from 0.85 to 0.7, 0.6 and back. The files
  show the pool torn down and rebuilt, a generation served after each
  rebuild, and `max_num_seqs` changed in the same call. They do not show the
  pool size following the setting.
- `b200-vllm.log` is from a later run than `b200-vllm.json`. It ends with the
  warm reinit bench raising on an HTTP 500 from the engine, and no vLLM warm
  reinit result exists for B200.

`docs/results.md` lists the rest. `docs/environment-notes.md` records the
environment problems the runs hit (image entrypoints, driver floors, SM120
attention, hybrid model caps) and how the scripts handle each.

## Quickstart

The patches are not upstream yet, so you apply them to the engine installed in
your container. The patcher edits the installed tree in place, verifies every
anchor, writes a `.trimtab-orig` backup, and refuses if the version differs.

SGLang, end to end.

```
pip install -e /path/to/trimtab
python3 engine/sglang/apply_patch.py                      # --check first to dry-run
python3 -m sglang.launch_server --model-path <model> --port 30000 --enable-memory-saver
python3 -m trimtab.cli set --engine sglang --url http://localhost:30000 max_running_requests=64
```

vLLM, end to end. `VLLM_SERVER_DEV_MODE=1` enables the routes,
`--enable-sleep-mode` enables warm reinit.

```
pip install -e /path/to/trimtab
python3 engine/vllm/apply_patch.py
VLLM_SERVER_DEV_MODE=1 vllm serve <model> --served-model-name default --port 8000 --enable-sleep-mode
python3 -m trimtab.cli set --engine vllm --url http://localhost:8000 max_num_seqs=64
```

`--enable-memory-saver` (SGLang) and `--enable-sleep-mode` (vLLM) are only
needed for warm reinit, hot knobs work without them. **docs/running.md** has
version-drift handling, reverting, the SM120 and hybrid-model flags, and how
to verify the warm path.

Version the change and let a daemon apply it. Every version is kept, and
rollback points the group at an older one. `--db` takes a SQLite path, a
`postgresql://` dsn, or the `http://` address of a trimtab.server.

```
python3 -m trimtab.cli propose  --db t.db --group prod --reason "lower cap" max_running_requests=64
python3 -m trimtab.cli promote  --db t.db --group prod 1
python3 -m trimtab.cli daemon   --db t.db --group prod --engine sglang --url http://localhost:30000 --replica r0
python3 -m trimtab.cli rollback --db t.db --group prod 1
```

Canary a candidate on one replica. Gates are data. Pass promotes to the group,
fail reverts the canary replica. The Prometheus scraper in
`trimtab/metrics.py` supplies `throughput`, `running`, `queued`, and the p50,
p95 and p99 of time to first token and end-to-end latency. A gate on a metric
the scraper does not supply fails the canary.

```
python3 -m trimtab.cli canary start --db t.db --group prod --engine sglang --replicas r0,r1,r2 \
    --metrics r0=http://a:30000/metrics r1=http://b:30000/metrics r2=http://c:30000/metrics \
    2 --scope r0 --window 300 \
    --gates '[{"metric":"p99_ttft_ms","max_ratio":1.25},{"metric":"throughput","min_ratio":0.9}]'
python3 -m trimtab.cli canary observe --db t.db --group prod --engine sglang --replicas r0,r1,r2 --metrics ... 1
```

Run the engine under the supervisor. Hot knobs apply live, warm knobs are
rebuilt in place, cold knobs relaunch.

```
python3 -m trimtab.cli supervise --db t.db --group prod --engine sglang \
    --model Qwen/Qwen3.8-27B-FP8 --port 30000 --replica r0
```

Run the store as a service so daemons on other machines can reach it.

```
python3 -m trimtab.server --db postgresql://user:pw@host/trimtab --port 7070 --token secret
python3 -m trimtab.cli daemon --db http://plane:7070 --token secret --group prod --engine sglang --url http://localhost:30000 --replica r0
```

On Kubernetes, an InferenceConfig object is the front door. The operator turns
it into a version (or a canary) in the store and writes the store's view back
into its status.

```
kubectl apply -f deploy/k8s/crd.yaml
kubectl apply -f deploy/k8s/controlplane.yaml
kubectl apply -f deploy/k8s/example-inferenceconfig.yaml
kubectl get inferenceconfigs
```

Measure a live server under load.

```
python3 bench/hot_swap_bench.py --engine sglang --base http://localhost:30000 --iters 20
```

Try all of it without a GPU. The mock engine speaks both control surfaces.

```
python3 -m trimtab.mock_engine --engine sglang --port 30000 &
python3 -m pytest tests/
DRY=1 ENGINE=sglang OUT=/tmp/r bash bench/pod_run.sh
```

Reproduce a measured cell, then regenerate this page's tables and
`docs/results.md` from what landed in `bench/results`.

```
bench/launch_runpod.sh h100 sglang
bench/launch_runpod.sh rtx6000 vllm
modal run bench/launch_modal_b200.py
modal run bench/launch_modal_b200_vllm.py
python3 bench/summarize.py
```

## What is in the repo

```
engine/<engine>/apply_patch.py   patcher for installed trees, refuses when anchors do not match
engine/<engine>/reinit*_body.py  the warm reinit methods the patcher inserts
engine/<engine>/patches/         patch files derived from the patcher against pinned upstream commits
engine/<engine>/manifests/       hot, warm, cold, deferred classification per engine version
trimtab/adapters.py              one call shape for both engines, hot set and warm reinit
trimtab/manifest.py              loads manifests, validates values at the boundary
trimtab/store.py                 append-only versions on SQLite or Postgres, the table is the history
trimtab/reconciler.py            converges one replica on its desired version, no-op when there
trimtab/canary.py                candidate on a subset, gates as data, promote or revert
trimtab/metrics.py               Prometheus text to counter rates and histogram quantiles
trimtab/supervisor.py            owns the engine process, hot live, warm in place, cold by relaunch
trimtab/server.py                the store over HTTP, and RemoteStore with the Store interface
trimtab/operator.py              Kubernetes operator, InferenceConfig to store, stdlib api client
trimtab/cli.py                   set, get, propose, promote, rollback, canary, daemon, supervise
trimtab/mock_engine.py           both control surfaces without a GPU
tests/                           run on CPU, plus Postgres and kind-cluster tests that run when those exist
bench/                           bench, knob sweep, warm reinit bench, on-pod runner, launchers, results, summarize.py
deploy/k8s/                      CRD, control plane and operator manifests, example object
docs/upstream/                   the hot-knob patch for each engine as one commit, and the state of both upstream PRs
docs/                            spec, results, running guide, environment notes
```

Tests cover the adapters, manifest validation, the store on SQLite and on a
real Postgres, the network API and RemoteStore over the wire, the reconciler,
canary over a three-replica mock fleet, metrics parsing, the supervisor
against a real subprocess including warm reinit, cold relaunch, crash
recovery and refusing a version it cannot launch, the operator against a real
kind cluster, the CLI end to end, and this page against `bench/results`. The
mock was corrected twice from the GPU runs. SGLang returns one bool per rank,
and vLLM reports a target and an enforced cap separately. The mock now does
both.

## License

Everything in this repository is Apache 2.0. Engine patches, adapters,
manifests, store, reconciler, canary, supervisor, CLI, mock engine, bench, and
the measured results.

## Not in this repo

Some things we build on top of trimtab are closed.

### Fleet management

Many clusters and replica groups under one desired-state view, with tenancy,
RBAC, SSO, and audit export.

### Hosted control plane

The store and reconciler as a service with a Postgres backend. An agent on
each pod talks to it. You do not run the plane.

### Configuration recipes

Measured serving configurations per model and per GPU with the evidence
attached, from our inference pricing work.

### Canary policy library

Gate sets per traffic shape that the open canary consumes as data.

### Support and engineering

Work on the open code under contract, including new engine versions and new
engines.

If you run inference at a scale where any of that matters, or need the hot
path in an engine or version we do not cover, write to
hello@numinous.technology.
