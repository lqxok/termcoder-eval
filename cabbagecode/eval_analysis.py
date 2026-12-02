"""评测结果分析：失败轨迹分类 + 置信区间。

评测只报通过率不够：34 题的样本很小，且失败原因各异。本模块做两件事：
  1. 把每道失败题归入一个主因（污染 / 超时 / 死循环 / 先改后读 / 没跑测试 / 解法错误…），
     让「该改工具还是该改提示词」有依据。
  2. 给通过率加 Wilson 95% 置信区间，避免把噪声当提升。

用法：
    uv run python -m cabbagecode.eval_analysis --results runs/a.jsonl runs/b.jsonl --traj runs/
"""
from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

from cabbagecode.eval_audit import audit_tool_event

# 主因类别，按优先级从高到低判定
CATEGORIES = (
    "contamination",     # 偷看答案 / 联网 / 越出工作区
    "timeout",           # 单轮超时
    "agent_error",       # Agent 自身报错退出（API、崩溃）
    "loop",              # 重复同一个工具调用，原地打转
    "edit_before_read",  # 没读文件就编辑
    "no_verification",   # 从未运行测试就收工
    "syntax_broken",     # 多次被语法守卫拦截仍未修好
    "wrong_solution",    # 跑过测试、没有异常行为，只是解法不对
)

_TEST_CMD = re.compile(r"pytest|unittest|python\s+-m\s+\w*test|\btest\b", re.I)
LOOP_THRESHOLD = 4  # 同一工具 + 同一参数出现这么多次视为原地打转


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """二项比例的 Wilson 区间。小样本下比正态近似稳，边界不会越出 [0, 1]。"""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3))


def _events(lines) -> list[dict]:
    out = []
    for line in lines:
        try:
            ev = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(ev, dict):
            out.append(ev)
    return out


def trajectory_signals(lines) -> dict:
    """从事件流提取判定失败原因所需的信号。"""
    seen: Counter = Counter()
    max_repeat = 0
    ran_tests = False
    read_files: set[str] = set()
    edit_before_read = False
    for ev in _events(lines):
        if ev.get("type") == "tool_use":
            name = ev.get("tool_name") or ""
            args = ev.get("args") or {}
            key = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))
            seen[key] += 1
            max_repeat = max(max_repeat, seen[key])
            path = args.get("file_path") or args.get("path") or ""
            if name == "ReadFile" and path:
                read_files.add(path)
            elif name == "EditFile" and path and path not in read_files:
                edit_before_read = True
            elif name == "Bash" and _TEST_CMD.search(str(args.get("command", ""))):
                ran_tests = True
    return {"max_repeat": max_repeat, "ran_tests": ran_tests, "edit_before_read": edit_before_read}


def classify_failure(row: dict, lines=None) -> str | None:
    """给一行评测结果定主因；通过的题返回 None。lines 是该题最后一轮的原始事件流（可选）。"""
    if row.get("passed") and not row.get("contaminated"):
        return None
    if row.get("contaminated"):
        return "contamination"
    if row.get("timed_out"):
        return "timeout"
    if row.get("errors"):
        return "agent_error"
    if lines is not None:
        sig = trajectory_signals(lines)
        if sig["max_repeat"] >= LOOP_THRESHOLD:
            return "loop"
        if sig["edit_before_read"] or "没读" in "".join(row.get("errors", [])):
            return "edit_before_read"
        if not sig["ran_tests"]:
            return "no_verification"
    if row.get("edit_guarded", 0) >= 2:
        return "syntax_broken"
    return "wrong_solution"


def _last_trajectory(traj_dir: Path | None, task_id: str) -> list[str] | None:
    if traj_dir is None:
        return None
    files = _trajectory_files(traj_dir, task_id)
    if not files:
        return None
    return files[-1].read_text(encoding="utf-8").splitlines()


def _trajectory_files(traj_dir: Path, task_id: str) -> list[Path]:
    prefix = f"{task_id}."
    return sorted(
        path for path in traj_dir.glob("*.ndjson")
        if path.name.startswith(prefix)
    )


def analyze(rows: list[dict], traj_dir: Path | None = None) -> dict:
    """汇总一轮结果：干净通过率 + 置信区间 + 失败主因分布。"""
    n = len(rows)
    clean = sum(1 for r in rows if r.get("passed") and not r.get("contaminated"))
    causes: dict[str, list[str]] = {}
    for r in rows:
        cause = classify_failure(r, _last_trajectory(traj_dir, r["task_id"]))
        if cause:
            causes.setdefault(cause, []).append(r["task_id"])
    return {
        "tasks": n,
        "clean_pass": clean,
        "clean_pass_rate": round(clean / n, 3) if n else 0.0,
        "clean_pass_ci95": wilson_interval(clean, n),
        "failure_causes": {c: sorted(causes[c]) for c in CATEGORIES if c in causes},
    }


def to_markdown(report: dict, title: str = "Eval Analysis") -> str:
    """把 analyze() 的结果渲染成 Markdown 诊断表，方便直接贴进实验报告。"""
    lo, hi = report["clean_pass_ci95"]
    lines = [
        f"### {title}",
        "",
        "| 指标 | 值 |",
        "| --- | --- |",
        f"| 题目数 | {report['tasks']} |",
        f"| 干净通过 | {report['clean_pass']} ({report['clean_pass_rate']:.1%}) |",
        f"| Wilson 95% CI | [{lo:.1%}, {hi:.1%}] |",
    ]
    causes = report.get("failure_causes") or {}
    if causes:
        lines += ["", "| 失败主因 | 题数 | 任务 |", "| --- | --- | --- |"]
        for cause, tasks in causes.items():
            lines.append(f"| `{cause}` | {len(tasks)} | {', '.join(tasks)} |")
    else:
        lines += ["", "_无失败题目。_"]
    return "\n".join(lines)


def _is_audit_hit(event: dict) -> bool:
    return audit_tool_event(event) is not None


def _group_turns(events: list[dict]) -> list[list[dict]]:
    turns: list[list[dict]] = [[]]
    for event in events:
        turns[-1].append(event)
        if event.get("type") == "turn_complete":
            turns.append([])
    return [turn for turn in turns if turn]


def _event_label(event: dict) -> str:
    kind = event.get("type", "event")
    if kind == "thinking":
        return "思考 · " + str(event.get("text", ""))[:100]
    if kind == "assistant":
        return "回答 · " + str(event.get("text", ""))[:100]
    if kind == "tool_use":
        return f"调用工具 · {event.get('tool_name', '')}"
    if kind == "tool_result":
        status = "错误" if event.get("is_error") else "成功"
        return f"工具返回 · {event.get('tool_name', '')} · {status}"
    if kind == "loop_guard_triggered":
        return f"Loop Guard · {event.get('action', '')} · {event.get('reason', '')}"
    if kind == "budget_exceeded":
        return f"Budget Guard · {event.get('message', '')}"
    return kind.replace("_", " ")


def _render_event(event: dict) -> str:
    classes = ["event", f"event-{html.escape(str(event.get('type', 'unknown')))}"]
    notes: list[str] = []
    if event.get("type") == "loop_guard_triggered":
        classes.append("guard-hit")
        notes.append("LOOP GUARD")
    if _is_audit_hit(event):
        classes.append("audit-hit")
        notes.append("污染审计命中")
    badge = "".join(f'<span class="flag">{html.escape(note)}</span>' for note in notes)
    payload = html.escape(json.dumps(event, ensure_ascii=False, indent=2))
    opened = " open" if notes else ""
    return (
        f'<details class="{" ".join(classes)}"{opened}>'
        f'<summary>{badge}<span>{html.escape(_event_label(event))}</span></summary>'
        f'<pre>{payload}</pre></details>'
    )


def render_html(runs: list[dict], traj_dir: Path | None = None) -> str:
    """Render complete eval summaries and event trajectories as one offline HTML file."""
    sections: list[str] = []
    for run in runs:
        report = run["report"]
        lo, hi = report["clean_pass_ci95"]
        tasks_html: list[str] = []
        for row in run["rows"]:
            task_id = str(row.get("task_id", "unknown"))
            traj_files = _trajectory_files(traj_dir, task_id) if traj_dir else []
            last_lines = traj_files[-1].read_text(encoding="utf-8").splitlines() if traj_files else None
            cause = classify_failure(row, last_lines)
            attempts: list[str] = []
            for traj_path in traj_files:
                events = _events(traj_path.read_text(encoding="utf-8").splitlines())
                turns_html = []
                for turn_no, turn in enumerate(_group_turns(events), 1):
                    turns_html.append(
                        f'<details class="turn"><summary>第 {turn_no} 轮 · {len(turn)} 个事件</summary>'
                        + "".join(_render_event(event) for event in turn)
                        + "</details>"
                    )
                attempts.append(
                    f'<details class="attempt"><summary>{html.escape(traj_path.name)} · '
                    f'{len(events)} 个事件</summary>{"".join(turns_html)}</details>'
                )
            if not attempts:
                attempts.append('<p class="muted">没有找到对应的 .ndjson 轨迹。</p>')
            status = "通过" if row.get("passed") and not row.get("contaminated") else "失败"
            cause_text = cause or "pass"
            tasks_html.append(
                f'<details class="task {"passed" if status == "通过" else "failed"}">'
                f'<summary><strong>{html.escape(task_id)}</strong>'
                f'<span class="pill">{status}</span><span class="cause">{html.escape(cause_text)}</span></summary>'
                + "".join(attempts)
                + "</details>"
            )
        causes = report.get("failure_causes") or {}
        cause_rows = "".join(
            f"<tr><td>{html.escape(cause)}</td><td>{len(tasks)}</td><td>{html.escape(', '.join(tasks))}</td></tr>"
            for cause, tasks in causes.items()
        ) or '<tr><td colspan="3">无失败题目</td></tr>'
        sections.append(
            f'<section><h2>{html.escape(run["name"])}</h2>'
            '<div class="metrics">'
            f'<div><b>{report["tasks"]}</b><span>任务</span></div>'
            f'<div><b>{report["clean_pass_rate"]:.1%}</b><span>干净通过率</span></div>'
            f'<div><b>{lo:.1%}–{hi:.1%}</b><span>Wilson 95% CI</span></div>'
            '</div><table><thead><tr><th>失败主因</th><th>数量</th><th>任务</th></tr></thead>'
            f'<tbody>{cause_rows}</tbody></table><div class="tasks">{"".join(tasks_html)}</div></section>'
        )
    body = "".join(sections)
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CabbageCode Trajectory Viewer</title><style>
:root{{--bg:#f5f7fb;--card:#fff;--ink:#18212f;--muted:#687386;--line:#dce2ea;--accent:#315efb;--bad:#b42318}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{max-width:1100px;margin:auto;padding:28px}}h1{{margin:0 0 6px}}section{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px;margin:20px 0;box-shadow:0 3px 12px #172b4d0b}}
.toolbar{{display:flex;gap:10px;margin:16px 0}}button{{border:1px solid var(--line);background:#fff;border-radius:7px;padding:7px 11px;cursor:pointer}}
.metrics{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:12px 0}}.metrics div{{background:#f6f8fc;padding:12px;border-radius:9px}}.metrics b,.metrics span{{display:block}}.metrics b{{font-size:20px}}
table{{width:100%;border-collapse:collapse;margin:12px 0 18px}}th,td{{text-align:left;border-bottom:1px solid var(--line);padding:8px}}
details{{border:1px solid var(--line);border-radius:8px;margin:7px 0;background:#fff}}summary{{cursor:pointer;padding:9px 11px;display:flex;align-items:center;gap:8px}}pre{{margin:0;border-top:1px solid var(--line);padding:11px;white-space:pre-wrap;overflow-wrap:anywhere;background:#f8fafc}}
.task>summary{{font-size:15px}}.task.failed>summary{{border-left:4px solid var(--bad)}}.task.passed>summary{{border-left:4px solid #16803c}}.attempt{{margin:8px 12px}}.turn{{margin:8px 12px;background:#fafbfe}}.event{{margin:6px 10px}}.event summary{{padding:7px 9px}}
.pill,.cause,.flag{{font-size:11px;border-radius:999px;padding:2px 7px;background:#edf1f7}}.cause{{color:var(--muted)}}.flag{{background:#fee4e2;color:#912018;font-weight:700}}.guard-hit{{border:2px solid #f79009;background:#fffaeb}}.audit-hit{{border:2px solid #d92d20;background:#fff5f4}}.muted{{color:var(--muted);padding:8px 12px}}
@media(max-width:700px){{main{{padding:12px}}.metrics{{grid-template-columns:1fr}}}}
</style></head><body><main><h1>CabbageCode 轨迹回放</h1><p class="muted">离线报告 · 展开任务、尝试和轮次查看思考 → 工具调用 → 返回结果</p>
<div class="toolbar"><button onclick="document.querySelectorAll('details').forEach(x=>x.open=true)">全部展开</button><button onclick="document.querySelectorAll('details').forEach(x=>x.open=false)">全部折叠</button></div>
{body}</main></body></html>"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cabbagecode.eval_analysis", description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, nargs="+", required=True, help="评测输出的 jsonl，可多轮")
    ap.add_argument("--traj", type=Path, default=None, help="--save-dir 保存的事件流目录，提供后分类更准")
    ap.add_argument("--format", choices=["json", "md"], default="json", help="输出格式：json 或 md")
    ap.add_argument("--html-out", type=Path, default=None, help="写入单文件 HTML 轨迹回放报告")
    args = ap.parse_args(argv)
    html_runs = []
    for path in args.results:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        res = analyze(rows, args.traj)
        html_runs.append({"name": path.name, "rows": rows, "report": res})
        if args.format == "md":
            print(to_markdown(res, title=path.name))
        else:
            print(f"== {path.name}")
            print(json.dumps(res, ensure_ascii=False, indent=2))
    if args.html_out is not None:
        args.html_out.parent.mkdir(parents=True, exist_ok=True)
        args.html_out.write_text(render_html(html_runs, args.traj), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
