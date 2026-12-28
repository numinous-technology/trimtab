# Upstream pull requests

Ready-to-push patches for both engines, generated from the same patchers the
repo ships. Each is one commit against the pinned upstream SHA in the file
name of engine/<engine>/patches, with the measured numbers in the message.

To open them.

```
cd /path/to/sglang && git am /path/to/trimtab/docs/upstream/0001-Feature-Extend-set_internal_state-*.patch
cd /path/to/vllm   && git am /path/to/trimtab/docs/upstream/0001-Core-Hot-scheduler-knobs-*.patch
```

Then push to a fork and open the PR. The commit message is the PR body.
Expect upstream to ask for the trimtab prefix to be dropped from names,
which is fine, the adapters read the manifest and can follow a rename.

## State, 28 December 2026

| | sglang #37661 | vllm #55018 |
|---|---|---|
| contents | `max_queued_requests` and `max_prefill_tokens` live, strict value types on `/set_internal_state` | `max_num_seqs`, `max_num_batched_tokens`, `long_prefill_token_threshold` and `log_level` live through `/trimtab/set_knobs` |
| commits | 2 | 6 |
| last pushed | 27 December 2026, rebased onto sglang main `34cf0c4` | 28 December 2026, rebased onto vllm main `de413a3` |
| tests | `test/registered/unit/managers/scheduler_components/test_internal_state_queue_and_prefill_limits.py`, 22 cases | `tests/v1/engine/test_trimtab_knobs.py`, 24 cases |
| mergeable | yes | yes |
| blocked on | a maintainer commenting `/tag-and-rerun-ci`, then a review | the `ready` label from a maintainer, then a review |

### sglang #37661

The PR no longer matches `0001-Feature-Extend-set_internal_state-*.patch` in
this folder. That file is still the patch trimtab applies to the pinned commit
`3315356`. Upstream moved the endpoint onto a handler table in sglang #41950,
and on 15 December 2026 the PR was rewritten on top of it and cut to two knobs.
The rest of the original list went elsewhere.

| knob | where it is now |
|---|---|
| `max_queued_requests`, `max_prefill_tokens` | sglang #37661 |
| `schedule_conservativeness` | sglang #52036, open, another author |
| `schedule_policy` | sglang #52037, open, another author |
| `chunked_prefill_size` | sglang #55043, open, another author |
| `max_running_requests` | already live upstream as `max_running_requests_cap`, sglang #57834, merged 14 December 2026 |
| `log_level` | already live upstream through `/configure_logging` |

The PR also changes the request type so JSON `true` is no longer applied as
`1` and `"8"` is no longer applied as `8`.

On 27 December 2026 the rebase onto main turned up one conflict in behavior
that git did not flag. Since sglang #58572 a tokenizer with a `/dev/shm`
feature budget holds waiting multimodal requests to `max_queued_requests` from
its own config, which a scheduler-side update never reached. The second commit
makes the tokenizer record the accepted limit, and refuses the update when
more than one tokenizer worker holds a copy.

No maintainer has reviewed it. 14 reviewers are requested. The one failing
check, `pr-test-finish`, fails because the test jobs were skipped, and they
stay skipped until a maintainer comments `/tag-and-rerun-ci`.

The SGLang KV pool reinit was split out of #37661 on 25 September 2026 and is
kept in `sglang-followup-reinit.py.txt` for a follow-up PR once the knobs land.

### vllm #55018

The PR no longer matches `0001-Core-Hot-scheduler-knobs-*.patch` in this
folder. That file is still the patch trimtab applies to the pinned commit
`c0adee9`. On 28 December 2026 the PR was rebased over 6,648 commits onto vllm
main `de413a3` and cut to the live knobs.

The rebase had two textual conflicts, both in `vllm/v1/engine/core.py`. Main
replaced `_reject_add_in_shutdown` with `_reject_add` where the PR had inserted
its methods, and the PR's formatting commit had rewrapped two Ray URLs in
comments that main had since edited. Both took main's text.

It turned up four conflicts in behavior that git did not flag.

| what main changed | effect on the PR | what the PR does now |
|---|---|---|
| vllm #56758, 17 September 2026, admits requests against `max_num_active_reqs`. `max_num_running_reqs` is only the runner's slot count | the `max_num_seqs` knob wrote the slot count, admission ignored it, and the next step failed `assert len(self.running) <= self.max_num_running_reqs` | the knob writes `max_num_active_reqs`. The hook in `Scheduler.schedule()` is gone |
| without chunked prefill, frontends cap prompt length from the boot token budget. Speculative decoding, the DP prefill hold and `disable_chunked_mm_input` each derive a limit from it too | a lower live budget could strand a prompt the frontend had accepted | the token budget knob is refused in those four configurations, and floored at `max_num_seqs` plus any prefill chunk alignment |
| Model Runner V1 was removed, `allocator_and_pools` holds lists, `EngineCore.log_stats` became `collect_stats` | the warm reinit calls methods that no longer exist | the reinit is split out, see below |
| `vllm serve` picks the Rust frontend when its binary is present | the Python dev routes return 404 there | documented as Python frontend only. Launch with `VLLM_USE_RUST_FRONTEND=0` |

The PR's old test file never ran. It read `EngineCore.trimtab_set_knobs` while
the methods sat on `EngineCoreProc`, so pytest stopped at collection, and its
fake scheduler had no admission path. The 24 cases now build a real
`Scheduler`. The knob code moved out of `core.py` into
`vllm/v1/engine/live_knobs.py`, which leaves 7 added lines in `core.py` and
none in `scheduler.py`.

This revision has not run on a GPU. It has the unit tests and one run against
a CPU server (SmolLM2-135M, `max_num_seqs` 8 to 2 to 5 to 8 with 24
completions in flight, 24 of 24 returned). The numbers in `bench/results` were
measured with the patch on `c0adee9`, which predates vllm #56758.

vllm #54816, a maintainer's draft from 1 September 2026, prototypes the same
live sequence cap behind `PATCH /v1/runtime_config`. The PR description says so.

No maintainer has reviewed it.

The vLLM KV pool reinit was split out of #55018 on 28 December 2026 and is
kept in `vllm-followup-reinit.py.txt`. It needs a port to Model Runner V2 and a
GPU run before it can be opened as a follow-up.
