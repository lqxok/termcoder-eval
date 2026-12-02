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
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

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
    files = sorted(traj_dir.glob(f"{task_id}.*.ndjson"))
    if not files:
        return None
    return files[-1].read_text(encoding="utf-8").splitlines()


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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cabbagecode.eval_analysis", description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, nargs="+", required=True, help="评测输出的 jsonl，可多轮")
    ap.add_argument("--traj", type=Path, default=None, help="--save-dir 保存的事件流目录，提供后分类更准")
    ap.add_argument("--format", choices=["json", "md"], default="json", help="输出格式：json 或 md")
    args = ap.parse_args(argv)
    for path in args.results:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        res = analyze(rows, args.traj)
        if args.format == "md":
            print(to_markdown(res, title=path.name))
        else:
            print(f"== {path.name}")
            print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
