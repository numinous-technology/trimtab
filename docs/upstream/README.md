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

## State, 27 December 2026

| | sglang #37661 | vllm #55018 |
|---|---|---|
| contents | `max_queued_requests` and `max_prefill_tokens` live, strict value types on `/set_internal_state` | knobs plus warm reinit |
| commits | 2 | 4 |
| last pushed | 27 December 2026, rebased onto sglang main `34cf0c4` | 25 September 2026 |
| tests | `test/registered/unit/managers/scheduler_components/test_internal_state_queue_and_prefill_limits.py`, 22 cases | `tests/v1/engine/test_trimtab_knobs.py` |
| mergeable | yes | no, it has conflicted with vllm main since 14 November 2026 |
| blocked on | a maintainer commenting `/tag-and-rerun-ci`, then a review | a rebase over 6,647 commits, then the `ready` label |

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

Nothing has been pushed since 25 September 2026. The three review findings
were addressed then: validation before release, shutting down the replaced
scheduler, and handling a cache that is not in a CuMem pool. The bot marked it
`needs-rebase` on 22 September and again on 14 November 2026, and the branch
is now 6,647 commits behind vllm main. It needs a rebase before anyone can
review or merge it.
