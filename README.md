# Agents’ Memory Ledger

**English** | [简体中文](README.zh-CN.md)

**Keep project rules across chats. Share corrections across agents.** Ledger stores the facts you choose to keep in a local, versioned SQLite database. Its adapters look up relevant facts before the model answers, rather than putting your entire notebook into every prompt.

[Install on Windows](#install-on-windows) · [Find your client](#client-support) · [Try it in a fresh chat](#try-it-in-a-fresh-chat) · [Fine-tuned reranker](models/recall-lora/) · [Download ZIP](https://github.com/liwangcc/agents-memory-ledger/archive/refs/heads/main.zip)

| If you work with… | What changes |
|---|---|
| **One agent, many chats** | Tell Claude Code that regression tests need a separate database. When you open a fresh chat about testing, Ledger can bring that rule back before the first answer. If the rule changes, edit the fact instead of adding a competing note. |
| **Several agents or windows** | Codex has already recalled a Friday deadline. Change that fact to Thursday in Hermes, and Codex can receive the correction when its next tool returns. If it tries to write back the Friday version, Ledger rejects the stale write. |

**Recall quality:** in a predecessor experiment on synthetic data, the fine-tuned configuration found a target in the top five for **276/300** answerable queries, versus **244/300** for the keyword-matched Holographic baseline. It also showed fewer non-target facts: **365 vs. 1,004**. These are historical retrieval results, not the accuracy of the default install or of a model’s final answer. [Evidence and limits](#retrieval-results)

## Install on Windows

You need **Python 3.11+**. Default keyword lookup needs neither a GPU nor a model download. In PowerShell:

```powershell
git clone https://github.com/liwangcc/agents-memory-ledger.git
cd agents-memory-ledger
powershell -ExecutionPolicy Bypass -File installers/windows/install.ps1
```

Alternatively, extract the source ZIP, open its root directory and run the last command. **Open a new terminal** so the per-user CLI is on your PATH. Initialize Ledger, then install the adapter for the client you use. For Codex:

```powershell
agents-memory-ledger setup --no-agents
agents-memory-ledger agents install codex
```

Restart Codex, open `/hooks` and trust the Ledger hooks. For another client, replace `codex` with its install name below. Omit the name to install for all detected hosts. Follow any remaining steps printed under `next`. If you already run a different memory bridge, back up its settings and disable duplicate hooks before testing.

**Turn off each client's own memory.** With a client's built-in memory on beside Ledger, the model splits facts between the two. Hermes: save what `MEMORY.md` and `USER.md` hold into Ledger, then run `hermes config set memory.memory_enabled false` and `hermes config set memory.user_profile_enabled false` for the same profile. Codex: `memories = false` under `[features]` in `config.toml`. Claude Code: turn off auto memory in `/memory`, or set `"autoMemoryEnabled": false` in `settings.json`. Any other client with a built-in memory: turn it off too. While Codex's or Hermes' is on, `agents install` says so under `own_memory`, and so does `doctor`. [Details (中文)](docs/USER-GUIDE.md#只留一套记忆)

## Client support

These are the tested **Windows** integrations. Automatic recall triggers a lookup, not a guaranteed match. An in-turn correction concerns a fact the session already read; it does not interrupt an in-flight model request. Registering an MCP server alone enables on-demand tools, not automatic recall or corrections.

| Client / install name | Finish connecting | Automatic recall / in-turn corrections | Rewrite and delete approvals |
|---|---|---|---|
| Codex / `codex` | Restart and trust the hooks under `/hooks`. | Both tested | Native accept/decline; full access can skip the prompt with the trusted `PreToolUse` hook. |
| Hermes / `hermes` | Merge the generated `agents_memory_ledger` entry into `mcp_servers` in the profile’s `config.yaml`. In that profile run `hermes config set memory.provider agents-memory-ledger`, then restart. | Both tested | Native yes/no; the provider can skip the prompt in supported automatic mode. |
| OpenCode 2.4.3 terminal / `opencode` | Restart after installation. The plugin registers MCP without editing `opencode.json`. | Both tested in terminal | Native permission prompt without a diff; `--auto` can skip it, but explicit deny rules still apply. |
| DeepSeek Harness 0.2.2-rc.5 Web / `dsh` | Copy the generated `dsh-cordis-patch.yml` entries into the profile’s `cordis.patch.yml`; restart. | Both tested in Web; subagents not tested | Native approval card with a preview; full permission can skip the prompt. |
| ZCode CLI / `zcode` | Install the hooks, then run `/reload` or start a new task. For tools, add a stdio MCP server using Ledger’s Python with arguments `-m agents_memory_ledger.adapters.mcp --agent zcode`. | Both tested in CLI | Select **Yes** and submit in ordinary mode. With the trusted `PreToolUse` hook, Autonomous and Full access allow fact edits and deletions directly. |
| Claude Code 2.1.322 / `claude-code` | Restart after installing the hooks. To **save or look up facts on demand**, also run the `claude mcp add` command printed under `next` in the same Claude profile. | Both tested; hooks now ship with the installer | Auto mode passed the read, edit, read-back, and delete checks. Ledger honored Claude’s approval for each edit and deletion. |
| WorkBuddy 5.11.3 desktop / MCP only | Connect a stdio MCP server manually; there is no dedicated adapter. | Neither; call `recall` explicitly | Local Windows confirmation dialog, including in full-access mode. |

OpenCode Desktop shares the terminal backend; its UI has not been tested. For custom profiles and older Hermes Python environments, see [adapter notes (中文)](docs/AGENT-ADAPTERS.md) and [compatibility notes (中文)](docs/INTERACTION-COMPATIBILITY.md).

## Try it in a fresh chat

1. In a connected client with Ledger tools enabled, say: **“Save this in Ledger: the Grey Birch study group uses blue sticky notes for vocabulary.”** Wait for the tool to confirm the save.
2. Open a **new chat** in the same client. Ask: **“What color sticky notes does the Grey Birch study group use?”** Do not mention the color or ask it to search. With recall enabled, it can answer **blue** without seeing the first chat.
3. To try sharing, ask the same question in another client connected to the same data directory. With an MCP-only client, explicitly ask it to call `recall` instead.

No result? Check registration with `agents-memory-ledger agents list`, run `agents-memory-ledger doctor` for diagnostics, or open the local dashboard with `agents-memory-ledger ui`.

![Local Ledger dashboard connected to an isolated test store](docs/images/ledger-ui.png)

## What happens to my data?

- **One machine, one user.** Clients share a loopback service. The database and optional retrieval models are local; recalled text is passed to the chat model you use. Do not expose the service port publicly. Cross-device hosting is a roadmap item, not a current feature.
- **Versioned facts, not last-write-wins.** A rewrite must name the version it read. Ledger checks it again after approval, so an old window cannot silently overwrite a correction. Automatic approval does not bypass the version check.
- **Selective recall.** Ledger can skip greetings, recognized background events and repeated input in the same turn. Explicit lookup is also available. Hosts that cannot identify the source of a message can use the default unverified-input policy or opt for stricter filtering.

## Retrieval results

Start with keyword lookup. For queries phrased differently from the stored fact, add **BGE-M3** to find candidates by meaning. An optional **Qwen3-Reranker-0.6B** then scores relevance. The [trained LoRA weights and English setup guide](models/recall-lora/) are included; download the base separately.

**Historical comparison:** the same 618 inputs, 300 with a target. Hit@5 counts queries where a target appeared in the first five full-text results. Non-target counts are facts shown across all inputs, not failed queries.

| Predecessor configuration | Hit@5 | Facts shown | Non-target facts | Noise rows | Confusion rows |
|---|---:|---:|---:|---:|---:|
| Holographic v0.31.4, no keywords | 206/300 | 1,139 | 915 | 142 | 45 |
| Holographic v0.31.4, same keywords (baseline) | 244/300 | 1,273 | 1,004 | 155 | 52 |
| Predecessor with stock Qwen reranker | 273/300 | 822 | 524 | 129 | 31 |
| Fine-tuned reranker + refitted coefficients | **276/300** | **673** | **365** | **122** | **31** |

The LoRA was trained on 27 synthetic stores (23,328 pairs) and evaluated on three held-out stores (2,592 pairs); held-out AUC went from 0.9919 to 0.9976. Three coefficients were also refitted for the last row. Changing only the weights gave **272/300**, and the refitted configuration still missed one previously recovered target. The stock baseline can be recounted from public rows; the predecessor results are frozen experimental outputs, not a fresh benchmark of Ledger. [Original results](https://github.com/liwangcc/hermes-optimization/blob/9305d5112f2b461d1a4704db269a670638a56924/memory/recall-race/finetune/receipts/subset-618.txt)

**Ledger itself** has a separate [model-free service smoke test](benchmarks/results/windows-lexical.json) on eight synthetic facts and twelve queries. It checks the installation and retrieval path, not production recall quality. [Full measurements and reproduction notes (中文)](benchmarks/README.md)

## Further reading

[Installation (中文)](docs/INSTALL.md) · [User guide (中文)](docs/USER-GUIDE.md) · [Troubleshooting (中文)](docs/TROUBLESHOOTING.md) · [Weekly memory audit (中文)](docs/MEMORY-AUDIT.md) · [Migration and rollback (中文)](docs/MIGRATION.md) · [Architecture (中文)](docs/ARCHITECTURE.md) · [Roadmap (中文)](docs/ROADMAP.md)

There is no PyPI release. To install from a checkout in an existing virtual environment, use `python -m pip install ".[mcp]"`. For development, use `python -m pip install -e ".[dev]"`, then `python -m pytest -q`. Tests use temporary stores rather than personal memory or account credentials.

[MIT license](LICENSE) · [Third-party notices](NOTICE)
