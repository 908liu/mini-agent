# Mini Agent

从零实现的最小工具调用 Agent。核心 Runtime、模型输出解析、工具注册与执行、session 管理和基础 context 压缩均由项目自行实现，不依赖 LangGraph、OpenHands、OpenClaw 或 PI 等 Agent 框架。

## 功能概览

- Agent loop：接收用户输入，调用模型；模型请求工具时执行工具并把结果交回模型，直到模型生成最终答复或达到最大调用次数。
- 工具注册：工具包含名称、描述、JSON 参数 Schema 和处理函数；调用前会校验参数。
- 内置工具：`calculator`、`search`、`weather`、`todo`、`read_docs`。`search` 和 `weather` 是本地模拟实现，不连接外部搜索或天气服务。
- 模型输出解析：支持原生 tool calls、JSON 动作、ReAct 风格文本和普通文本答复。
- 多 session：每个窗口独立保存对话、摘要和待办，可切换、恢复，不共享会话状态。
- Context 管理：组合系统指令、工具 Schema、未完成待办快照、较早对话摘要和近期消息；对过长工具结果进行截断，并压缩较早对话。
- 执行日志：记录模型请求、解析、工具调用与结果、摘要压缩和运行结束事件。
- 幂等账本：工具可声明 `idempotent` 和 `side_effect`。对标记为幂等的工具，相同 session、工具调用 ID 和规范化参数会复用已成功结果，避免重复执行；账本随 session 持久化。

## 架构

```text
CLI
	-> AgentRuntime：输入校验、登记用户消息、trace 和 session 保存
			-> AgentLoop：请求模型、解析输出、执行工具、判断继续或结束
					-> ContextBuilder / MemoryManager：组装与压缩上下文
					-> ToolRegistry：参数校验、幂等账本查询、工具分发
```

主要代码位置：

| 路径 | 职责 |
| --- | --- |
| `app/agent/runtime.py` | 单次运行的应用层编排 |
| `app/agent/agent_loop.py` | Agent 核心循环 |
| `app/agent/parser.py` | 规范化模型输出 |
| `app/tools/registry.py` | 工具注册、参数校验、幂等账本和执行 |
| `app/tools/` | 内置工具实现 |
| `app/context/builder.py` | 构造每轮模型调用的 context |
| `app/memory/` | 判断压缩时机、生成摘要和失败回退 |
| `app/session/`、`app/storage/` | session 生命周期与本地持久化 |
| `app/tracing/logger.py` | JSONL trace 记录 |
| `tests/` | 离线自动化测试 |

## 幂等设计范围

`Session.tool_results` 保存工具调用账本。幂等键由 session ID、工具名、工具调用 ID 和规范化参数指纹组成。重复执行相同调用时，Registry 返回已保存的成功结果；若参数不同，则视为不同账本项。`todo` 是有副作用但声明可幂等的工具；其他内置工具为无副作用、可重放操作。

此设计用于本项目的 session 级工具重放保护，不代表外部副作用具备 exactly-once 保证。当前没有通用 LLM 网络重试机制，也没有与外部服务事务性提交的能力；接入真实支付、发信等下游时，还需要把同一幂等键传给下游，并处理“下游已成功但本地未记录”的不确定状态。

## 环境要求

- Python 3.11 或更高版本
- 运行真实对话需要 OpenAI Chat Completions 兼容服务的 API key
- 自动化测试使用模拟 LLM，不需要 API key

## 安装

Windows PowerShell：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

macOS / Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

## 配置与启动

复制 `.env.example` 为项目根目录的 `.env`，并在 `.env` 中填写自己的 API key。默认使用 DeepSeek：

```dotenv
OPENAI_API_KEY=填入你自己的密钥
OPENAI_BASE_URL=https://api.deepseek.com/v1
MINI_AGENT_MODEL=deepseek-chat
```

使用其他 OpenAI 兼容服务时，按服务商文档修改 base URL 和模型名。不要提交 `.env` 或在 `.env.example` 中填写真实密钥。

启动交互式 CLI：

```powershell
python -m app
```

安装项目后也可以运行：

```powershell
mini-agent
```

不带 `/` 的输入会发送给 Agent。CLI 命令如下：

| 命令 | 作用 |
| --- | --- |
| `/new [标题]` | 新建独立会话 |
| `/list` | 列出会话 |
| `/switch <序号或 ID>` | 切换会话 |
| `/history [n]` | 查看最近消息 |
| `/trace [n]` | 查看最近 trace |
| `/rename <标题>` | 重命名会话 |
| `/delete <序号或 ID>` | 删除会话，需要输入 `yes` 确认 |
| `/help` | 显示帮助 |
| `/quit` | 退出 CLI |

## 运行测试

```powershell
python -m pytest -q
```

测试通过 `ScriptedLLM` 提供确定的模型响应，离线覆盖 Agent loop、解析、工具与参数校验、session 隔离和持久化、context 追问与压缩、错误处理、trace 及幂等账本。测试验证 Agent 如何处理预设模型响应；真实模型是否正确选择工具仍需在配置 API 后集成验证。

## 本地数据

- session 默认保存在 `data/sessions/`。
- `read_docs` 默认只访问 `data/docs/` 中的 Markdown 和文本文件。
- `search` 只搜索代码中内置的小型模拟语料；`weather` 返回确定性的模拟数据。
- `.pytest_cache/` 是 pytest 生成的临时缓存，可随时删除；它与 session 中持久化的 `tool_results` 幂等账本不同。
