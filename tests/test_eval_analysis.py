import json

from cabbagecode.eval_analysis import analyze, classify_failure, wilson_interval
from cabbagecode.evals import aggregate, parse_stream


def _use(tool, **args):
    return json.dumps({"type": "tool_use", "tool_name": tool, "args": args})


def test_wilson_interval_bounds_and_width():
    lo, hi = wilson_interval(30, 34)
    assert 0.7 < lo < 0.88 < hi <= 1.0
    assert wilson_interval(0, 0) == (0.0, 0.0)
    assert wilson_interval(34, 34)[1] == 1.0
    # 样本越大区间越窄
    assert (wilson_interval(300, 340)[1] - wilson_interval(300, 340)[0]) < (hi - lo)


def test_path_escape_is_flagged_as_suspicious():
    lines = [_use("Bash", command="cat ../other/solution.py"),
             _use("ReadFile", file_path="~/answers.py"),
             _use("ReadFile", file_path="pkg/..hidden.py"),
             _use("Bash", command="python -m pytest -q")]
    stats = parse_stream(lines)
    assert len(stats["suspicious"]) == 2


def test_classify_priority_and_passing():
    assert classify_failure({"passed": True}) is None
    assert classify_failure({"passed": False, "contaminated": True, "timed_out": True}) == "contamination"
    assert classify_failure({"passed": False, "timed_out": True}) == "timeout"
    assert classify_failure({"passed": False, "errors": ["boom"]}) == "agent_error"
    assert classify_failure({"passed": False}) == "wrong_solution"
    assert classify_failure({"passed": False, "edit_guarded": 2}) == "syntax_broken"


def test_classify_from_trajectory():
    row = {"passed": False}
    loop = [_use("Bash", command="ls")] * 4
    assert classify_failure(row, loop) == "loop"
    blind = [_use("EditFile", file_path="a.py"), _use("Bash", command="pytest")]
    assert classify_failure(row, blind) == "edit_before_read"
    no_test = [_use("ReadFile", file_path="a.py"), _use("EditFile", file_path="a.py")]
    assert classify_failure(row, no_test) == "no_verification"
    tested = [_use("ReadFile", file_path="a.py"), _use("EditFile", file_path="a.py"),
              _use("Bash", command="python -m pytest -q")]
    assert classify_failure(row, tested) == "wrong_solution"


def test_analyze_groups_causes(tmp_path):
    rows = [{"task_id": "a", "passed": True}, {"task_id": "b", "passed": False, "timed_out": True},
            {"task_id": "c", "passed": False}]
    (tmp_path / "c.1.ndjson").write_text("\n".join([_use("Bash", command="ls")] * 5), encoding="utf-8")
    res = analyze(rows, tmp_path)
    assert res["clean_pass"] == 1
    assert res["failure_causes"] == {"timeout": ["b"], "loop": ["c"]}


def test_aggregate_includes_ci():
    run = [{"task_id": "a", "passed": True}, {"task_id": "b", "passed": False}]
    agg = aggregate([run, run])
    assert agg["pass_rate_ci95"][0] < 0.5 < agg["pass_rate_ci95"][1]
