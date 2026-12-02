import json

from cabbagecode.eval_analysis import analyze, classify_failure, main, render_html, to_markdown, wilson_interval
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


def test_to_markdown_and_cli_md(tmp_path, capsys):
    p = tmp_path / "run.jsonl"
    p.write_text(
        "\n".join([
            json.dumps({"task_id": "t1", "passed": True}),
            json.dumps({"task_id": "t2", "passed": False, "timed_out": True}),
        ]),
        encoding="utf-8",
    )
    assert main(["--results", str(p), "--format", "md"]) == 0
    out = capsys.readouterr().out
    assert "### run.jsonl" in out
    assert "Wilson 95% CI" in out
    assert "`timeout`" in out and "t2" in out
    md_empty = to_markdown({"tasks": 1, "clean_pass": 1, "clean_pass_rate": 1.0, "clean_pass_ci95": (0.207, 1.0), "failure_causes": {}})
    assert "无失败题目" in md_empty


def test_html_trajectory_viewer_highlights_guard_and_audit_hits(tmp_path):
    results = tmp_path / "run.jsonl"
    results.write_text(json.dumps({
        "task_id": "unsafe",
        "passed": False,
        "contaminated": True,
        "suspicious": ["curl"],
    }), encoding="utf-8")
    trajectory = [
        {"type": "thinking", "text": "inspect first"},
        {"type": "tool_use", "tool_name": "Bash", "args": {"command": "curl https://example.com"}},
        {"type": "tool_result", "tool_name": "Bash", "is_error": True, "output": "blocked"},
        {"type": "loop_guard_triggered", "action": "hint", "reason": "repeated_tool_call",
         "message": "<script>alert(1)</script>"},
        {"type": "turn_complete", "turn": 1},
    ]
    (tmp_path / "unsafe.1.ndjson").write_text(
        "\n".join(json.dumps(event) for event in trajectory), encoding="utf-8"
    )
    out = tmp_path / "report.html"

    assert main(["--results", str(results), "--traj", str(tmp_path), "--html-out", str(out)]) == 0
    rendered = out.read_text(encoding="utf-8")
    assert "CabbageCode 轨迹回放" in rendered
    assert 'class="event event-loop_guard_triggered guard-hit"' in rendered
    assert "audit-hit" in rendered and "污染审计命中" in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "<script>alert(1)</script>" not in rendered


def test_render_html_supports_multiple_result_runs_without_trajectories():
    runs = [
        {"name": "a.jsonl", "rows": [{"task_id": "a", "passed": True}],
         "report": analyze([{"task_id": "a", "passed": True}])},
        {"name": "b.jsonl", "rows": [{"task_id": "b", "passed": False}],
         "report": analyze([{"task_id": "b", "passed": False}])},
    ]
    rendered = render_html(runs)
    assert "a.jsonl" in rendered and "b.jsonl" in rendered
    assert "没有找到对应的 .ndjson 轨迹" in rendered
