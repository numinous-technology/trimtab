"""trimtabd. Owns one engine process and converges it on the desired version.

Hot fields go through the adapter while the engine runs.

Warm fields (the adapter's WARM tuple) are tried in place first. The adapter
calls the engine's reinit route, which rebuilds the KV pool with the weights
still on the GPU. If the engine refuses, the supervisor relaunches instead.

Cold fields change the launch command, so the supervisor waits drain_s, stops
the engine, relaunches with the new flags, waits for health, and records how
long that took. Weights stay on local disk and warm in the page cache between
launches, which is the part of a redeploy this path removes (no image pull,
no weight download).

Cold and warm fields map to launch flags through one table per engine,
COLD_FLAGS. Warm fields are in it too, because a refused warm reinit and a
crashed engine both end in a relaunch. A version with a field the table does
not cover is refused before the engine is touched. The engine keeps serving
the last applied version and the replica reports failed.

Flag spellings are the pinned engines' own. SGLang 3315356 derives each flag
from the ServerArgs field name in python/sglang/srt/server_args.py. vLLM
c0adee9 declares them in vllm/engine/arg_utils.py.
"""
import json
import subprocess
import sys
import time
import urllib.request

from .adapters import make_adapter
from .manifest import COLD, WARM, Manifest
from .store import Store

COLD_FLAGS = {
    "sglang": {
        "tp_size": "--tp-size", "ep_size": "--ep-size", "quantization": "--quantization",
        "kv_cache_dtype": "--kv-cache-dtype", "mem_fraction_static": "--mem-fraction-static",
        "max_total_num_tokens": "--max-total-tokens", "cuda_graph_max_bs": "--cuda-graph-max-bs",
        "attention_backend": "--attention-backend", "page_size": "--page-size",
        "speculative_algorithm": "--speculative-algorithm",
        "speculative_draft_model_path": "--speculative-draft-model-path",
        "speculative_num_steps": "--speculative-num-steps",
        "speculative_num_draft_tokens": "--speculative-num-draft-tokens",
        "watchdog_timeout": "--watchdog-timeout",
    },
    "vllm": {
        "tensor_parallel_size": "--tensor-parallel-size", "quantization": "--quantization",
        "kv_cache_dtype": "--kv-cache-dtype", "max_model_len": "--max-model-len",
        "gpu_memory_utilization": "--gpu-memory-utilization",
        "cuda_graph_sizes": "--cudagraph-capture-sizes", "speculative_config": "--speculative-config",
        "num_speculative_tokens": "--spec-tokens",
    },
    "mock": {"max_total_num_tokens": "--tokens", "tp_size": "--tp"},
}


def base_command(engine, model, port, mock_engine="sglang"):
    if engine == "sglang":
        return ["python3", "-m", "sglang.launch_server", "--model-path", model, "--host", "0.0.0.0", "--port", str(port),
                "--enable-memory-saver"]  # lets warm reinit unmap the old pools
    if engine == "vllm":
        return ["vllm", "serve", model, "--served-model-name", "default", "--host", "0.0.0.0", "--port", str(port),
                "--enable-sleep-mode"]  # lets warm reinit unmap the old KV pool
    if engine == "mock":
        return [sys.executable, "-m", "trimtab.mock_engine", "--engine", mock_engine, "--port", str(port)]
    raise ValueError(engine)


def unmapped(engine, cold_fields):
    """Cold fields the launcher has no flag for, sorted."""
    return sorted(k for k in cold_fields if k not in COLD_FLAGS[engine])


def flag_args(flag, value):
    """One launch flag and its value as argv. A list is one flag followed by
    each item (vLLM's --cudagraph-capture-sizes). A mapping is one JSON
    argument (vLLM's --speculative-config), since str() of a dict is not JSON."""
    if isinstance(value, (list, tuple)):
        return [flag] + [str(x) for x in value]
    if isinstance(value, dict):
        return [flag, json.dumps(value, sort_keys=True)]
    return [flag, str(value)]


def build_command(engine, model, port, cold_fields, extra_flags=(), mock_engine="sglang"):
    unknown = unmapped(engine, cold_fields)
    if unknown:
        raise ValueError(f"no launch flag for cold fields {unknown} on {engine}")
    cmd = base_command(engine, model, port, mock_engine) + list(extra_flags)
    for k, v in sorted(cold_fields.items()):
        cmd += flag_args(COLD_FLAGS[engine][k], v)
    return cmd


class Supervisor:
    def __init__(self, store: Store, manifest: Manifest, *, launcher, adapter_engine, model, port,
                 replica_id, group, extra_flags=(), health_timeout=1800, drain_s=0, env=None, log_path=None):
        self.store, self.manifest = store, manifest
        self.launcher, self.adapter_engine, self.model, self.port = launcher, adapter_engine, model, port
        self.replica_id, self.group, self.extra, self.env = replica_id, group, list(extra_flags), env
        self.health_timeout, self.drain_s, self.log_path = health_timeout, drain_s, log_path
        self.adapter = make_adapter(adapter_engine, f"http://127.0.0.1:{port}")
        self.proc, self.cold_applied, self.applied_version_id = None, None, None
        self.last_reinit_s = None
        self.last_reinit_kind = None

    def split(self, fields):
        hot, cold = {}, {}
        for k, v in fields.items():
            (cold if self.manifest.knobs.get(k) and self.manifest.knobs[k].klass in (COLD, WARM) else hot)[k] = v
        return hot, cold

    def healthy(self):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=3) as r:
                return r.status == 200
        except Exception:
            return False

    def launch(self, cold_fields):
        cmd = build_command(self.launcher, self.model, self.port, cold_fields, self.extra,
                            mock_engine=self.adapter_engine)
        out = open(self.log_path, "ab") if self.log_path else subprocess.DEVNULL
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=self.env)
        while not self.healthy():
            if self.proc.poll() is not None:
                raise RuntimeError(f"engine exited with {self.proc.returncode} during boot, cmd={cmd}")
            if time.perf_counter() - t0 > self.health_timeout:
                self.stop(); raise RuntimeError("engine did not become healthy in time")
            time.sleep(0.05 if self.launcher == "mock" else 2)
        self.cold_applied = dict(cold_fields)
        return time.perf_counter() - t0

    def stop(self):
        if self.proc and self.proc.poll() is None:
            if self.drain_s:
                time.sleep(self.drain_s)
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill(); self.proc.wait()
        self.proc = None

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def tick(self):
        desired = self.store.desired_for(self.replica_id, self.group)
        if desired is None:
            if not self.alive():
                self.launch(self.cold_applied or {})
            self.store.record_status(self.replica_id, self.group, None, "healthy")
            return "healthy"
        if desired.id == self.applied_version_id and self.alive():
            self.store.record_status(self.replica_id, self.group, desired.id, "healthy")
            return "healthy"

        hot, cold = self.split(desired.fields)
        unknown = unmapped(self.launcher, cold)
        if unknown:
            return self.refuse(f"no launch flag for cold fields {unknown} on {self.launcher}, version {desired.id} refused")
        if not self.alive() or cold != (self.cold_applied or {}):
            changed = {k: v for k, v in cold.items() if (self.cold_applied or {}).get(k) != v}
            removed = set(self.cold_applied or {}) - set(cold)
            warm = getattr(self.adapter, "WARM", ())
            engine_names = {("max_total_tokens" if k == "max_total_num_tokens" else k): v for k, v in changed.items()}
            if self.alive() and changed and not removed and set(engine_names) <= set(warm):
                self.store.record_status(self.replica_id, self.group, self.applied_version_id, "reinit", f"warm reinit {sorted(changed)}")
                t0 = time.perf_counter()
                r = self.adapter.reinit_warm(engine_names)
                if r.ok:
                    self.cold_applied = dict(cold)
                    self.last_reinit_s = time.perf_counter() - t0
                    self.last_reinit_kind = "warm"
                else:
                    self.store.record_status(self.replica_id, self.group, self.applied_version_id, "reinit", f"warm refused {r.rejected}, relaunching")
            if cold != (self.cold_applied or {}) or not self.alive():
                self.store.record_status(self.replica_id, self.group, self.applied_version_id, "reinit", f"relaunch for {sorted(cold)}")
                self.stop()
                self.last_reinit_s = self.launch(cold)
                self.last_reinit_kind = "relaunch"
        if hot:
            accepted, rejected = self.manifest.validate(hot)
            if rejected:
                self.store.record_status(self.replica_id, self.group, self.applied_version_id, "failed", f"manifest rejected {rejected}")
                return "failed"
            r = self.adapter.set_hot(accepted)
            if not r.ok:
                self.store.record_status(self.replica_id, self.group, self.applied_version_id, "failed", f"engine rejected {r.rejected}")
                return "failed"
        self.applied_version_id = desired.id
        detail = f"reinit_s={self.last_reinit_s:.3f} kind={self.last_reinit_kind}" if self.last_reinit_s is not None else ""
        self.store.record_status(self.replica_id, self.group, desired.id, "healthy", detail)
        return "healthy"

    def refuse(self, detail):
        """Refuse the desired version without touching a running engine. Checked
        before stop(), so a version the launcher cannot express never takes the
        engine down. A dead engine comes back on the launch fields that last
        worked, with the last applied version's hot fields put back."""
        if not self.alive():
            self.launch(self.cold_applied or {})
            if self.applied_version_id is not None:
                hot, _ = self.split(self.store.version(self.applied_version_id).fields)
                accepted, _ = self.manifest.validate(hot)
                if accepted:
                    self.adapter.set_hot(accepted)
        self.store.record_status(self.replica_id, self.group, self.applied_version_id, "failed", detail)
        return "failed"

    def run(self, interval_s=1.0, stop=None):
        try:
            while stop is None or not stop.is_set():
                self.tick()
                time.sleep(interval_s)
        finally:
            self.stop()
