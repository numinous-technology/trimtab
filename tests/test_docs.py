"""The README is held to the repo's own evidence. Its measured tables must be
what bench/summarize.py generates from bench/results/*.json, its cold knob
table must be what the supervisor can launch, and no section may appear twice."""
import importlib.util
import re
from pathlib import Path

import pytest

from trimtab import manifest
from trimtab.supervisor import COLD_FLAGS

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text()


def summarize():
    spec = importlib.util.spec_from_file_location("summarize", ROOT / "bench" / "summarize.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_readme_and_results_doc_are_generated_from_bench_results():
    for path, text in summarize().render().items():
        assert path.read_text() == text, f"{path.name} is out of date, run python3 bench/summarize.py"


def test_every_measured_row_in_the_readme_names_a_result_file_that_exists():
    blocks = re.findall(r"<!-- bench:(?:hot-swap|boot|warm) start -->\n(.*?)<!-- bench:", README, re.S)
    assert len(blocks) == 3
    rows = [line for b in blocks for line in b.splitlines() if line.startswith("| `")]
    assert len(rows) >= 6 * 2 + 1
    for row in rows:
        name = re.match(r"\| `([^`]+\.json)`", row).group(1)
        assert (ROOT / "bench" / "results" / name).is_file(), row


def test_readme_has_no_duplicate_sections():
    prose = re.sub(r"```.*?```", "", README, flags=re.S)
    heads = re.findall(r"^#{1,6} .+$", prose, re.M)
    assert sorted(h for h in set(heads) if heads.count(h) > 1) == []


@pytest.mark.parametrize("engine", ["sglang", "vllm"])
def test_readme_cold_table_is_what_the_supervisor_relaunches_with(engine):
    row = re.search(rf"^\| {engine} \| ([a-z_, ]+) \|$", README, re.M)
    knobs = manifest.find(engine).knobs
    cold = {k for k in COLD_FLAGS[engine] if knobs[k].klass == manifest.COLD}
    assert set(row.group(1).split(", ")) == cold
