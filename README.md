# CabbageCode

终端里的 AI 编程助手（Coding Agent），用 Python 实现，支持 Anthropic 协议和 OpenAI 兼容接口（含 DeepSeek）。

## 能力

- **Agent 循环**：ReAct 与计划模式；子 Agent、长期协作的 Agent 团队、Git worktree 隔离。
- **工具**：文件读写与编辑、Bash（Windows 上走 Git Bash）、Glob、Grep、MCP、Skill，工具定义按需加载。
- **上下文管理**：三层。单批工具结果超预算时溢写到磁盘；上下文过半时把旧工具结果换成占位符，攒够一批才清，减少打断 Prompt Cache；接近窗口上限时全量摘要。另有跨会话记忆。
- **运行护栏**：连续 3 次重复同一工具调用或反复编辑同一文件失败时，Loop Guard 会阻止调用、提示换思路；再次陷入循环则熔断退出。Token / 费用预算会在每轮 usage 返回后实时检查。
- **编辑**：精确匹配失败时逐级放宽（行尾空白、首尾空白与缩进、Unicode 标点），唯一命中才写；失败时返回文件里最相似的几行；改 `.py` 后检查语法，把原本合法的文件改坏就撤销。
- **安全**：五层权限拦截；无交互模式下需审批的调用默认拒绝；远程模式默认只听本机并要求访问令牌；Linux 与 macOS 上可用系统沙箱。
- **检查点**：影子 git 仓库给每轮结束时的整个工作树拍快照，`/rewind` 连 Bash 造成的改动也能回退，不碰项目自己的 `.git`。
- **评测**：内置任务级评测，按 Aider polyglot 的两次尝试协议跑，统计通过率、Token、缓存命中率、成本、编辑失败率。

## 快速开始

```powershell
uv sync --dev
```

在 `~/.cabbagecode/config.yaml` 配置模型服务商，例如 DeepSeek：

```yaml
providers:
  - name: deepseek
    protocol: openai-compat
    base_url: https://api.deepseek.com
    api_key: "<你的 key>"
    model: deepseek-flash
    context_window: 128000
    max_output_tokens: 32768

# 可选：仅用于无交互模式。价格单位是美元 / 百万 Token。
budget:
  max_tokens: 200000
  max_cost: 1.00
  prices:
    input: 0.28
    output: 0.42
    cache_read: 0.028
    cache_creation: 0
```

```powershell
uv run cabbagecode                      # 交互界面
uv run cabbagecode -p "解释这个仓库的结构" --output-format stream-json --max-turns 20
uv run cabbagecode -p "完成任务" --max-tokens 100000
uv run cabbagecode -p "完成任务" --max-cost 0.50 --price "input=3,output=15,cache_read=0.3,cache_creation=3.75"
```

`-p` 是无交互模式：输出 NDJSON 事件流，撞到 `--max-turns`、Loop Guard 熔断或普通错误时退出码为 1；触发 `--max-tokens` / `--max-cost` 时输出 `budget_exceeded` 事件并以退出码 2 结束。`--max-cost` 必须同时通过配置中的 `budget.prices` 或命令行 `--price` 提供实际模型价格。CLI 的预算值覆盖配置。需要放开写文件或执行命令时，显式加 `--mode acceptEdits` 或 `--mode bypassPermissions`。

启用预算后，主 Agent、前后台子 Agent、进程内队友和上下文压缩共用一份用量统计。NDJSON 的 `usage` 和最终 `result.usage` 都报告全局累计值。模型请求逐个发送，工具在当前响应返回 usage 后执行。触线后停止发出新请求，最后一个已发送的请求仍可能让实际用量超过阈值。费用按服务商返回的 usage 和配置中的单价估算。混用不同模型时，这份单价会用于所有模型，可按各类 Token 的最高单价设置保守预算。

Loop Guard 首次命中会在 `stream-json` 中记录 `loop_guard_triggered`（`action=hint`），阻止该次重复调用并向模型注入温和的换思路提示；同一任务再次命中时记录 `action=break` 并熔断。默认同时识别“完全相同的工具名 + 参数连续出现 3 次”和“同一文件连续编辑失败 3 次”。

## 评测

```powershell
git clone --depth 1 https://github.com/Aider-AI/polyglot-benchmark .bench/polyglot-benchmark
uv run python -m cabbagecode.evals --suite polyglot `
  --tasks .bench/polyglot-benchmark/python/exercises/practice `
  --agent-args "--mode bypassPermissions --max-turns 30" `
  --save-dir runs/ --out runs/results.jsonl --price "input=<输入单价>,output=<输出单价>,cache_read=<缓存命中单价>"
```

每题复制到临时目录，跑题时藏起测试文件；第 1 次失败就把测试输出交给第 2 次。多轮结果用 `uv run python -m cabbagecode.evals --aggregate runs/a.jsonl runs/b.jsonl runs/c.jsonl` 汇总，输出平均通过率、pass^k、不稳定题和成本。`--price` 的单位是美元 / 百万 Token，按所用模型的实际价格填写。

做对照实验时用环境变量关掉单项能力：

| 环境变量 | 作用 |
| --- | --- |
| `CABBAGECODE_EDIT_TOLERANCE=0` | 编辑只做精确匹配 |
| `CABBAGECODE_EDIT_GUARD=0` | 关闭编辑后的语法检查 |
| `CABBAGECODE_CONTEXT_MASKING=0` | 关闭旧工具结果清理 |

## 评测结果（2026-10-20）

基准是 Aider polyglot 的 Python 34 题：每题两次尝试，跑题时藏起测试，第 1 次失败才把测试输出交给第 2 次。模型是 `deepseek-flash`（DeepSeek-V4.1-Flash，默认思考模式），每次尝试最多 30 轮，4 路并发，独立跑三轮。

| 指标 | 三轮平均 | 每轮 |
| --- | --- | --- |
| 两次内通过（pass@2） | 88.2% | 85.3% / 94.1% / 85.3% |
| 第 1 次通过（pass@1） | 51.0% | 47.1% / 47.1% / 58.8% |
| 三轮都通过（pass^3） | 79.4%（27/34） | |
| 任一轮通过 | 97.1%（33/34） | |
| 平均轮数 / 耗时 | 10.2 轮 / 72 秒每题 | |
| Prompt 缓存命中率 | 95.9% | |
| 成本（按 DeepSeek 高峰价） | 0.015 美元每题 | |
| 审计标记的尝试 | 0 | 0 / 0 / 0 |

单轮通过率在 85% 到 94% 之间波动，所以报三轮平均和 pass^3，不报单轮最好成绩。时过时不过的有 6 题：dot-dsl、forth、go-counting、grade-school、paasio、react；三轮都没做出来的是 tree-building。

三轮共 226 次编辑调用，唯一一次失败是没先读文件就编辑。容错匹配和编辑后语法检查在这批题上没有被触发，它们的作用要在更大、更乱的代码库上才测得出来。

**测试被藏起来时，Agent 会去找答案。** 最早一轮没有禁止联网和外部搜索，34 题里有 7 题的 Agent 去下载官方测试和标准用例，或在整个磁盘上搜索题库。原始通过率 94.1%，把这些题算作失败后只有 76.5%。之后在提示词里禁止联网和外部搜索，并由评测脚本审计每次尝试的工具调用（联网命令、题库关键词、全盘搜索），命中即记为可疑、不计通过；上表的三轮都没有尝试被标记。

## 开发

```powershell
uv run pytest -q
```

## 评测分析（fork 新增）

在原有评测基础上，本 fork 增加了：

- **失败轨迹分类**：`python -m cabbagecode.eval_analysis --results runs/a.jsonl --traj runs/`，把每道失败题归入主因（污染、超时、Agent 报错、原地打转、先改后读、没跑测试、语法被拦、解法错误），便于判断该改工具还是改提示词。
- **置信区间**：通过率附 Wilson 95% 区间；`--aggregate` 输出新增 `pass_rate_ci95`。34 题的样本很小，提升必须超出区间才算数。
- **越界审计**：评测污染审计新增对 `../` 与 `~/` 路径的检测（绝对路径不查，因为 Windows 上工作区本身就在用户目录下）。
- **单文件轨迹回放**：加 `--html-out report.html`，把一轮或多轮结果及 `.ndjson` 轨迹写成无需服务器的静态 HTML。页面按结果文件 → 任务 → 尝试 → Agent 轮次折叠展示“思考 → 工具调用 → 返回结果”，Loop Guard 与污染审计命中的事件会高亮。

新增测试见 `tests/test_eval_analysis.py`。上游项目：https://github.com/4sa1ary9/CabbageCode

### Markdown 诊断输出示例（模拟数据）

```powershell
uv run python -m cabbagecode.eval_analysis --results runs/a.jsonl --traj runs/ --format md
uv run python -m cabbagecode.eval_analysis --results runs/a.jsonl runs/b.jsonl --traj runs/ --html-out runs/report.html
```

```markdown
### a.jsonl

| 指标 | 值 |
| --- | --- |
| 题目数 | 3 |
| 干净通过 | 1 (33.3%) |
| Wilson 95% CI | [6.1%, 79.2%] |

| 失败主因 | 题数 | 任务 |
| --- | --- | --- |
| `timeout` | 1 | b |
| `loop` | 1 | c |
```
