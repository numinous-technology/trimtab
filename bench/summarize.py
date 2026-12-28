"""Build docs/results.md and the measured blocks of README.md from
bench/results/*.json. Numbers come from the artifacts, never from a person.
Run after every GPU run.

    python3 bench/summarize.py            write both files
    python3 bench/summarize.py --check    exit 1 if either file is out of date

README.md holds four generated blocks, each between a pair of HTML comments
(`<!-- bench:NAME start -->` and `<!-- bench:NAME end -->`). Everything
outside those comments is hand-written and is left alone. tests/test_docs.py
runs the check, so a result file that changes without a regenerated README
fails the suite.
"""
import json
import math
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = HERE / "results"
README = ROOT / "README.md"
RESULTS_DOC = ROOT / "docs" / "results.md"

PATCHES = {
    "sglang_hot": "docs/upstream/0001-Feature-Extend-set_internal_state-to-hot-scheduler-k.patch",
    "vllm_hot": "docs/upstream/0001-Core-Hot-scheduler-knobs-through-an-EngineCore-utili.patch",
    "sglang_full": "engine/sglang/patches/0001-hot-scheduler-knobs-3315356.patch",
    "vllm_full": "engine/vllm/patches/0001-hot-scheduler-knobs-c0adee9.patch",
}


def cells():
    """One entry per full run of bench/pod_run.sh, in file name order."""
    out = []
    for f in sorted(RESULTS.glob("*.json")):
        if "-warm" in f.name:
            continue
        r = json.loads(f.read_text())
        r["file"] = f.name
        out.append(r)
    return out


def warm_runs():
    """Every warm reinit run on disk: the standalone *-warm*.json files and
    the warm_reinit section of a full run. -> [(file name, engine, run)].
    The engine is read from the rows, since the standalone files do not name
    it. vLLM reports num_gpu_blocks, SGLang reports max_total_num_tokens."""
    out = []
    for f in sorted(RESULTS.glob("*.json")):
        r = json.loads(f.read_text())
        run = r if "-warm" in f.name else r.get("warm_reinit")
        if run and run.get("rows"):
            engine = "vllm" if "num_gpu_blocks" in run["rows"][0]["engine"] else "sglang"
            out.append((f.name, engine, run))
    return out


def src(name):
    """How a table names a warm run. A full run keeps it under warm_reinit."""
    return f"`{name}`" if "-warm" in name else f"`{name}` `warm_reinit`"


def insertions(path):
    """Added lines in a patch file, the number `git apply --stat` reports."""
    n, in_hunk = 0, False
    for line in (ROOT / path).read_text().splitlines():
        if line.startswith("@@"):
            in_hunk = True
        elif line.startswith("diff --git"):
            in_hunk = False
        elif in_hunk and line.startswith("+"):
            n += 1
    return n


def span(values):
    """Smallest and largest value exactly as the file stores them, so either
    end can be found in the JSON by searching for it."""
    lo, hi = min(values), max(values)
    return f"{lo}" if lo == hi else f"{lo} to {hi}"


def span_ms(values):
    """Range of raw per-change timings in whole ms, rounded outward."""
    return f"{math.floor(min(values))} to {math.ceil(max(values))}"


def listed(values):
    return ", ".join(str(v) for v in values)


def first_token(runs, engine, pick=lambda label: True):
    return [x["call_to_first_token_s"] for label, e, run in runs if e == engine and pick(label) for x in run["rows"]]


def files(runs, engine, pick=lambda label: True):
    return ", ".join(f"`{label}`" for label, e, _ in runs if e == engine and pick(label))


def gpu(r):
    return r["gpu"].split(",")[0]


def headline(rs, runs):
    api = [r["hot_swap"]["api_ms_median"] for r in rs]
    done = sum(r["hot_swap"]["background_completed"] for r in rs)
    failed = sum(r["hot_swap"]["background_failed"] for r in rs)
    boots = [r[k] for r in rs for k in ("boot_stock_s", "boot_patched_s")]
    off = lambda label: "noprefillgraph" in label
    on = lambda label: "noprefillgraph" not in label
    p = {k: insertions(v) for k, v in PATCHES.items()}
    return "\n".join([
        "- The concurrency cap, queue limit, prefill size, schedule policy and log level change on a",
        f"  running server. The median time for the engine to acknowledge a cap change was {span(api)} ms",
        f"  across the {len(rs)} runs below.",
        "- The KV pool is torn down and rebuilt with the weights still on the GPU. From the control",
        f"  call to the first token served afterwards it took {span(first_token(runs, 'sglang', off))} s on SGLang with",
        f"  prefill CUDA graphs off ({files(runs, 'sglang', off)}),",
        f"  {span(first_token(runs, 'sglang', on))} s with them on ({files(runs, 'sglang', on)}),",
        f"  and {span(first_token(runs, 'vllm'))} s on vLLM ({files(runs, 'vllm')}).",
        f"- The same engines took {min(boots)} to {max(boots)} s to boot on the same machines, which is what a",
        "  restart costs before image pull and pod scheduling.",
        f"- {failed} of {done:,} generation requests failed while the cap was being changed under load,",
        f"  across {len(rs)} runs on H100, RTX PRO 6000 and B200 with both engines.",
        f"- The hot-knob patch is {p['sglang_hot']} inserted lines on SGLang and {p['vllm_hot']} on vLLM",
        f"  (`docs/upstream/*.patch`). With warm reinit it is {p['sglang_full']} and {p['vllm_full']}",
        "  (`engine/*/patches/*.patch`).",
    ])


def hot_swap_block(rs):
    lines = ["| source | GPU | engine | boot cap | changes ok | API p50 ms | API p95 ms | effect p50 ms | effect p95 ms | requests completed | failed |",
             "|" + "---|" * 11]
    for r in rs:
        h = r["hot_swap"]
        lines.append(f'| `{r["file"]}` | {gpu(r)} | {r["engine"]} {r["engine_version"]} | {h["boot_value"]} '
                     f'| {sum(x["ok"] for x in h["rows"])}/{h["iters"]} | {h["api_ms_median"]} | {h["api_ms_p95"]} '
                     f'| {h["effect_ms_median"]} | {h["effect_ms_p95"]} | {h["background_completed"]} | {h["background_failed"]} |')
    by = lambda engine, lower: [x["effect_ms"] for r in rs if r["engine"] == engine for x in r["hot_swap"]["rows"]
                                if (x["target"] != r["hot_swap"]["boot_value"]) == lower]
    lines += ["",
              f"Split by direction, from the per-change rows in the same files. Lowering the cap was in force after",
              f"{span_ms(by('sglang', True))} ms on SGLang and {span_ms(by('vllm', True))} ms on vLLM.",
              f"Raising it back took {span_ms(by('sglang', False))} ms on SGLang and {span_ms(by('vllm', False))} ms on vLLM."]
    return "\n".join(lines)


def boot_block(rs):
    lines = ["| source | GPU | engine | weight download s | first boot s | second boot s |", "|" + "---|" * 6]
    for r in rs:
        lines.append(f'| `{r["file"]}` | {gpu(r)} | {r["engine"]} {r["engine_version"]} | {r["download_s"]} | {r["boot_stock_s"]} | {r["boot_patched_s"]} |')
    return "\n".join(lines)


def warm_block(runs):
    lines = ["| source | engine | reinits ok | pool at boot | pool after each reinit | cap after each reinit | call to first token s | engine free s | engine rebuild s |",
             "|" + "---|" * 9]
    for label, engine, run in runs:
        rows, unit = run["rows"], ("blocks" if engine == "vllm" else "tokens")
        lines.append(f'| {src(label)} | {engine} | {sum(x["ok"] and x["generate_ok"] for x in rows)}/{len(rows)} '
                     f'| {run["boot_max_total_num_tokens"]} {unit} | {listed(x["max_total_num_tokens_after"] for x in rows)} '
                     f'| {listed(x["max_running_requests_after"] for x in rows)} | {listed(x["call_to_first_token_s"] for x in rows)} '
                     f'| {listed(x["engine"]["free_s"] for x in rows)} | {listed(x["engine"]["rebuild_s"] for x in rows)} |')
    return "\n".join(lines)


def warm_detail(runs):
    lines = ["| source | # | requested | pool after | cap after | call s | call to first token s | engine free s | engine rebuild s | freed GiB | served after |",
             "|" + "---|" * 11]
    for label, engine, run in runs:
        for i, x in enumerate(run["rows"], 1):
            want = ", ".join(f"{k}={v}" for k, v in x["fields"].items())
            freed = x["engine"]["freed_gib"]
            freed = "not recorded" if freed in (None, [None]) else freed
            lines.append(f'| {src(label)} | {i} | {want} | {x["max_total_num_tokens_after"]} | {x["max_running_requests_after"]} '
                         f'| {x["call_s"]} | {x["call_to_first_token_s"]} | {x["engine"]["free_s"]} | {x["engine"]["rebuild_s"]} | {freed} | {"yes" if x["generate_ok"] else "no"} |')
    return "\n".join(lines)


def results_doc(rs, runs):
    hdr = ("| run | GPU | engine | boot cap | swaps ok | API p50 ms | API p95 ms | effect p50 ms | effect p95 ms "
           "| requests under load | failed | hot knobs proven | warm reinit | download s | first boot s | second boot s |")
    lines = [hdr, "|" + "---|" * 16]
    for r in rs:
        h = r["hot_swap"]
        sweep = f'{r["knob_sweep"]["knobs_ok"]}/{r["knob_sweep"]["knobs_total"]}' if "knob_sweep" in r else "cap only"
        warm = ("%.1f s" % max(x["call_to_first_token_s"] for x in r["warm_reinit"]["rows"])) if r.get("warm_reinit", {}).get("rows") else "not run"
        lines.append(f'| {pathlib.Path(r["file"]).stem} | {gpu(r)} | {r["engine"]} {r["engine_version"]} | {h["boot_value"]} '
                     f'| {sum(x["ok"] for x in h["rows"])}/{h["iters"]} | {h["api_ms_median"]} | {h["api_ms_p95"]} | {h["effect_ms_median"]} | {h["effect_ms_p95"]} '
                     f'| {h["background_completed"]} | {h["background_failed"]} | {sweep} | {warm} | {r["download_s"]} | {r["boot_stock_s"]} | {r["boot_patched_s"]} |')
    sweeps = []
    for r in rs:
        for x in r.get("knob_sweep", {}).get("rows", []):
            sweeps.append(f'| {pathlib.Path(r["file"]).stem} | {x["knob"]} | {x["boot"]} | {x["target"]} | {x["read_back"]} | {x["http"]} | {"yes" if x["ok"] else "no"} | {"yes" if x["restored"] else "no"} |')
    free = [x["engine"]["free_s"] for _, _, run in runs for x in run["rows"]]
    vllm_blocks = sorted({x["max_total_num_tokens_after"] for _, e, run in runs if e == "vllm" for x in run["rows"]})
    vllm_boot = sorted({run["boot_max_total_num_tokens"] for _, e, run in runs if e == "vllm"})
    return f"""# Measured results

Generated by `python3 bench/summarize.py` from bench/results/*.json. Do not
edit by hand. Model Qwen/Qwen3.8-27B-FP8 on one GPU. Each row of the first
table is one run of bench/pod_run.sh. The JSON behind each row is in
bench/results with per-swap rows and the HTTP status of every control call.

## Hot swap under load

The bench runs 32 concurrent generation threads, then flips the
running-request cap between 8 and its boot value twenty times. API is the
control call round trip including the engine confirming on every rank. Effect
is from the call until the value read back from the scheduler equals the
target, which includes the read-back polling itself, so the true in-engine
latency is below it. p50 is the median of the twenty changes and p95 is the
nineteenth of them in sorted order. Failed counts background requests that
raised during the run.

Hot knobs proven is the knob sweep, which sets every hot knob in the manifest
on the live engine and reads it back. "cap only" means that file has no
`knob_sweep` section, so only the concurrency cap was exercised in that run.

Warm reinit is the slowest of three in-place KV pool rebuilds in that run,
from the control call to the first token served afterwards. "not run" means
that file has no `warm_reinit` section.

Download is `download_s`, the time the weight fetch took at the start of the
run. A value near zero means the weights were already on the pod's disk.
First boot is `boot_stock_s` and second boot is `boot_patched_s`, the two
engine boots pod_run.sh times before the bench, each from process start to a
200 from /health. pod_run.sh applies the patch between them. The second boot
is what the supervisor's relaunch path pays.

{chr(10).join(lines)}

Effect latency differs by engine for a reason. SGLang applies a lowered cap
immediately and lets in-flight requests finish above it. vLLM asserts
running <= cap on every step, so trimtab stops admissions at once and
tightens the enforced cap as requests finish. The bench measures the enforced
value, so vLLM's effect number includes that drain.

## Knob sweep

One row per hot knob per run. Restored is "no" where the engine reported no
boot value to go back to, so the knob was left at the target.

| run | knob | boot | target | read back | http | ok | restored |
|---|---|---|---|---|---|---|---|
{chr(10).join(sweeps)}

## Warm reinit

One row per reinit. Each run does three in a row on a live server with the
weights resident, and serves a generation after each. Pool is
`max_total_num_tokens` on SGLang and `num_gpu_blocks` on vLLM. Call is the
control call alone. Engine free and rebuild are the engine's own timers.

{warm_detail(runs)}

Freeing the old pool took {span(free)} s across every reinit above.

What these files do and do not show.

- The standalone `*-warm*.json` files carry no GPU, engine version or launch
  flags. The GPU and the prefill-graph setting are in the file name only.
- On SGLang the third reinit asks for `mem_fraction_static=0.85`, the boot
  value, and the pool reads back at the size the second reinit set.
- On vLLM the block count read {listed(vllm_boot)} at boot and {listed(vllm_blocks)} after
  the reinits, while `gpu_memory_utilization` went from 0.85 to 0.7, 0.6 and
  back. The files show the pool torn down and rebuilt and `max_num_seqs`
  changed in the same call. They do not show the block count moving with the
  setting.
- `freed_gib` is null in both vLLM files, so the amount freed is not recorded.
- `b200-vllm.log` is from a later run than `b200-vllm.json` and its numbers
  differ from the table. That log ends with the warm reinit bench raising on
  an HTTP 500 from the engine, and no vLLM warm reinit result exists for B200.
- In `h100-sglang.log` and `h100-vllm.log` the patcher reports the tree as
  already patched, so both boots in those two runs are of the patched engine.

Not claimed. Anything on models or GPUs not in these tables.
"""


def readme_blocks(rs, runs):
    return {"headline": headline(rs, runs), "hot-swap": hot_swap_block(rs), "boot": boot_block(rs), "warm": warm_block(runs)}


def fill(text, blocks):
    for name, body in blocks.items():
        pat = re.compile(rf"(<!-- bench:{re.escape(name)} start -->\n).*?(<!-- bench:{re.escape(name)} end -->)", re.S)
        if not pat.search(text):
            raise SystemExit(f"README.md has no bench:{name} block")
        text = pat.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)
    return text


def render():
    """-> {path: text that should be on disk}."""
    rs, runs = cells(), warm_runs()
    return {RESULTS_DOC: results_doc(rs, runs), README: fill(README.read_text(), readme_blocks(rs, runs))}


def main():
    stale = [p for p, text in render().items() if not p.exists() or p.read_text() != text]
    if "--check" in sys.argv:
        for p in stale:
            print(f"out of date: {p.relative_to(ROOT)}, run python3 bench/summarize.py")
        sys.exit(1 if stale else 0)
    for p, text in render().items():
        p.write_text(text)
    print("\n".join(f"wrote {p.relative_to(ROOT)}" for p in stale) or "already up to date")


if __name__ == "__main__":
    main()
