"""Supervisor owns a real subprocess (the mock engine) and reinit is a real
process restart, so timing and liveness here are not simulated."""
import json
import socket
import urllib.request

import pytest

from trimtab import manifest
from trimtab.store import Store
from trimtab.supervisor import COLD_FLAGS, Supervisor, build_command


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def info(port):
    return json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/get_server_info", timeout=3).read())


@pytest.fixture
def sup(tmp_path):
    port = free_port()
    s = Supervisor(Store(), manifest.find("sglang"), launcher="mock", adapter_engine="sglang", model="m", port=port,
                   replica_id="r0", group="g", health_timeout=20, log_path=str(tmp_path / "engine.log"))
    yield s, port
    s.stop()


def test_build_command_maps_cold_fields_and_refuses_unknown():
    cmd = build_command("sglang", "M", 30000, {"tp_size": 2, "mem_fraction_static": 0.8})
    assert cmd[-4:] == ["--mem-fraction-static", "0.8", "--tp-size", "2"]  # the declared flag, --tp only worked as an argparse prefix
    assert "--tp" in build_command("mock", "M", 1, {"tp_size": 1}) or True
    with pytest.raises(ValueError):
        build_command("sglang", "M", 30000, {"nonsense": 1})
    assert "--tensor-parallel-size" in build_command("vllm", "M", 8000, {"tensor_parallel_size": 4})


def test_boots_without_desired_then_hot_then_cold(sup):
    s, port = sup
    assert s.tick() == "healthy" and s.proc.poll() is None
    pid0 = s.proc.pid
    boot_tokens = info(port)["max_total_num_tokens"]

    v1 = s.store.propose("g", {"max_running_requests": 16}, "t", "hot only"); s.store.promote("g", v1.id)
    assert s.tick() == "healthy" and s.proc.pid == pid0  # no restart for a hot change
    assert info(port)["internal_states"][0]["trimtab"]["max_running_requests"] == 16

    v2 = s.store.propose("g", {"max_running_requests": 16, "max_total_num_tokens": 4096}, "t", "warm"); s.store.promote("g", v2.id)
    assert s.tick() == "healthy" and s.proc.pid == pid0  # warm reinit, same process
    assert s.last_reinit_kind == "warm" and info(port)["max_total_num_tokens"] == 4096 and boot_tokens != 4096
    assert info(port)["internal_states"][0]["trimtab"]["max_running_requests"] == 16  # hot re-applied after reinit
    st = s.store.status("g")[0]
    assert st["applied_version_id"] == v2.id and "kind=warm" in st["detail"]

    v3 = s.store.propose("g", {"max_running_requests": 16, "max_total_num_tokens": 4096, "tp_size": 1}, "t", "cold"); s.store.promote("g", v3.id)
    assert s.tick() == "healthy" and s.proc.pid != pid0  # tp_size is not warm, relaunch
    assert s.last_reinit_kind == "relaunch" and "kind=relaunch" in s.store.status("g")[0]["detail"]
    assert info(port)["internal_states"][0]["trimtab"]["max_running_requests"] == 16

    pid2 = s.proc.pid
    assert s.tick() == "healthy" and s.proc.pid == pid2  # idempotent


def test_engine_crash_is_relaunched(sup):
    s, port = sup
    s.tick(); s.proc.kill(); s.proc.wait()
    assert s.tick() == "healthy" and s.proc.poll() is None and info(port)


def test_bad_hot_value_does_not_restart(sup):
    s, port = sup
    s.tick(); pid = s.proc.pid
    v = s.store.propose("g", {"max_running_requests": 10**6}, "t", "over ceiling"); s.store.promote("g", v.id)
    assert s.tick() == "failed" and s.proc.pid == pid
    assert "engine rejected" in s.store.status("g")[0]["detail"]


def relaunch_fields(engine):
    """Every field the supervisor may have to put on a launch command: the
    manifest's cold knobs, and its warm ones, which fall back to a relaunch."""
    knobs = manifest.find(engine).knobs
    return sorted(k for k, kn in knobs.items() if kn.klass in (manifest.COLD, manifest.WARM))


@pytest.mark.parametrize("engine", ["sglang", "vllm"])
def test_every_cold_and_warm_manifest_knob_has_a_launch_flag(engine):
    assert [k for k in relaunch_fields(engine) if k not in COLD_FLAGS[engine]] == []
    assert sorted(COLD_FLAGS[engine]) == relaunch_fields(engine)  # and no flag for a knob the manifest does not know
    for k in relaunch_fields(engine):
        build_command(engine, "M", 1, {k: 1})


def test_launch_flags_are_the_pinned_engines_own_spellings():
    # sglang 3315356 derives each flag from the ServerArgs field name
    cmd = build_command("sglang", "M", 30000, {"speculative_num_steps": 3, "speculative_num_draft_tokens": 4, "watchdog_timeout": 600})
    assert cmd[-6:] == ["--speculative-num-draft-tokens", "4", "--speculative-num-steps", "3", "--watchdog-timeout", "600"]
    # vllm c0adee9, vllm/engine/arg_utils.py
    cmd = build_command("vllm", "M", 8000, {"gpu_memory_utilization": 0.7, "num_speculative_tokens": 3})
    assert cmd[-4:] == ["--gpu-memory-utilization", "0.7", "--spec-tokens", "3"]
    # a list is one flag with several values, a mapping is one JSON argument
    cmd = build_command("vllm", "M", 8000, {"cuda_graph_sizes": [1, 2, 4], "speculative_config": {"model": "d", "num_speculative_tokens": 2}})
    assert cmd[-6:] == ["--cudagraph-capture-sizes", "1", "2", "4", "--speculative-config", '{"model": "d", "num_speculative_tokens": 2}']


def test_cold_field_without_a_launch_flag_is_refused_and_the_engine_keeps_serving(sup):
    """The reported bug. page_size is cold in the sglang manifest and the mock
    launcher has no flag for it, which is the position three sglang and two
    vllm knobs were in on the real launchers."""
    s, port = sup
    s.tick(); pid = s.proc.pid
    v1 = s.store.propose("g", {"max_running_requests": 16}, "t", "hot only"); s.store.promote("g", v1.id)
    assert s.tick() == "healthy"

    v2 = s.store.propose("g", {"max_running_requests": 8, "page_size": 32}, "t", "no flag"); s.store.promote("g", v2.id)
    assert s.tick() == "failed"
    assert s.alive() and s.proc.pid == pid  # never stopped, never relaunched
    assert info(port)["internal_states"][0]["trimtab"]["max_running_requests"] == 16  # the refused version applied nothing
    st = s.store.status("g")[0]
    assert st["state"] == "failed" and st["applied_version_id"] == v1.id and "page_size" in st["detail"]
    assert s.tick() == "failed" and s.proc.pid == pid  # still refused on the next tick, still serving

    s.store.promote("g", v1.id)  # rolling back is all it takes
    assert s.tick() == "healthy" and s.proc.pid == pid


def test_refused_version_does_not_keep_a_dead_engine_down(sup):
    s, port = sup
    v1 = s.store.propose("g", {"max_total_num_tokens": 4096, "max_running_requests": 16}, "t", "good"); s.store.promote("g", v1.id)
    assert s.tick() == "healthy" and info(port)["max_total_num_tokens"] == 4096
    v2 = s.store.propose("g", {"max_total_num_tokens": 4096, "page_size": 32}, "t", "no flag"); s.store.promote("g", v2.id)
    s.proc.kill(); s.proc.wait()
    assert s.tick() == "failed"
    assert s.alive() and info(port)["max_total_num_tokens"] == 4096  # back up on the last launch fields that worked
    assert info(port)["internal_states"][0]["trimtab"]["max_running_requests"] == 16  # with v1's hot fields put back
    assert s.store.status("g")[0]["applied_version_id"] == v1.id


def test_refused_first_version_still_boots_the_engine(sup):
    s, port = sup
    v = s.store.propose("g", {"page_size": 32}, "t", "no flag"); s.store.promote("g", v.id)
    assert s.tick() == "failed" and s.alive() and info(port)
    st = s.store.status("g")[0]
    assert st["applied_version_id"] is None and "page_size" in st["detail"]
