# memoryweb-plugin

A [Hermes Agent](https://github.com/NousResearch/hermes-agent) plugin that connects the
agent to a local memoryweb memory-graph server over the
Model Context Protocol (stdio).

The package is a **portable Agent Plugins v1** integration: `plugin.json` + `mcp.json`,
pure configuration, no code. Once installed and enabled, every tool the memoryweb server
exposes (domains, orient, search, recall, remember, connect, audit, … — 18 tools on
memoryweb v1.65.0) is available in the session under the same `mcp__memoryweb__<tool>`
names a hand-written `mcp_servers.memoryweb` config block produces.

## Requirements

- Hermes Agent **≥ 0.21.6** (first release line supporting portable Agent Plugins packages).
- The `memoryweb` binary on `PATH` for the user Hermes runs as (stdio server commands must
  be a bare executable token, so an absolute path cannot be declared in `mcp.json`).

## Getting the memoryweb binary

This package wraps an existing `memoryweb` MCP server; it ships no server code.
Build or download one from the upstream project — **v1.65.0 or later**: earlier
binaries ignore `OLLAMA_HOST` for the embedding endpoint (fixed upstream in
v1.65.0), and remote-Ollama deployments need that fix.

```bash
git clone https://github.com/corbym/memoryweb.git
cd memoryweb && git checkout v1.65.0        # version floor; newer tags fine
go build -o memoryweb .
install -Dm755 memoryweb ~/.local/bin/memoryweb   # any dir on PATH works
```

Prebuilt binaries may also be attached to upstream releases. Verify with
`memoryweb --version` (must report ≥ v1.65.0) before enabling the plugin.

## Install

```bash
hermes plugins install https://github.com/xuanyuezone/memoryweb-plugin.git --no-enable
hermes plugins list          # shows memoryweb, disabled
hermes plugins enable memoryweb
```

Portable packages stay **disabled after install** until explicitly enabled — installing
alone never changes session behavior. Tools appear in the next session (or after
`/reload-plugins` where available).

## Environment

The server environment is pure passthrough; the package hard-codes no paths:

| Variable | Unset fallback (memoryweb default) |
|---|---|
| `MEMORYWEB_DB` | `~/.memoryweb.db` |
| `OLLAMA_HOST` | `http://localhost:11434` (semantic search degrades to lexical when unreachable) |
| `MEMORYWEB_EMBED_MODEL` | server default model |
| `OLLAMA_API_KEY` | none — Bearer token for gateway-fronted Ollama (memoryweb ≥ v1.65.1) |
| `MEMORYWEB_OLLAMA_API_KEY` | none — explicit override over `OLLAMA_API_KEY`; set to an empty string to opt out of the fallback |

Credentials belong in the profile `.env` (or an exported shell variable), never
written literally into `mcp.json`. Note the portable `${VAR}` mechanism drops
**empty** variables, so the `MEMORYWEB_OLLAMA_API_KEY=""` opt-out is only
expressible through the provider module (which forwards presence, not truthiness).

Each entry is declared as `"${VAR}"` in `mcp.json`: the value is interpolated from the
user's shell environment or the profile `.env`, and an unset variable is dropped entirely
(the server never sees a literal `${VAR}`). To pin values for a Hermes home, put them in
`~/.hermes/.env`:

```
MEMORYWEB_DB=/home/you/.hermes/memoryweb.db
OLLAMA_HOST=http://localhost:11434
MEMORYWEB_EMBED_MODEL=bge-m3-8k
```

### Embedding model

`bge-m3-8k` is a local alias for the public [bge-m3](https://ollama.com/library/bge-m3)
embedding model with its 8k context window baked in, so embedding calls need no runtime
options. Build it from the public model:

```bash
ollama pull bge-m3
printf 'FROM bge-m3\nPARAMETER num_ctx 8192\n' > Modelfile
ollama create bge-m3-8k -f Modelfile
```

Any other Ollama embedding model works too — point `MEMORYWEB_EMBED_MODEL` at it; a
database must keep using the model it was built with (dimensions must match).

## Memory provider module (bundled in the same install)

The same install ships a native **MemoryProvider** implementation (the root
`__init__.py`, loaded from the installed plugin directory): activate it with
`memory.provider: memoryweb` to make the graph the agent's memory backend —
live `memoryweb_*` tools through the provider tool surface, a domain snapshot
in the system prompt, background semantic recall between turns, built-in
memory-tool writes mirrored into the graph via `on_memory_write`, transient
session traces via `sync_turn`, and fail-closed pre-compression checkpoints
(`compression.checkpoint_required: true` supported). The mirror is
bidirectional: forgetting a `builtin-mirror` graph node through the provider's
own `memoryweb_forget` / `memoryweb_forget_all` tools also removes the
MEMORY.md / USER.md entry it documented — through the native store's own
remove semantics (resolve + typography-fold compare first, so a stale mirror
is refused rather than deleting a diverged entry; primary contexts only,
plain graph nodes never touch the files). Both modules install and
update together — `hermes plugins update memoryweb` refreshes the provider
code in place, because it lives at the repository root next to the portable
manifest.

`memory.provider: memoryweb` is set independently of the portable package's
enable state (a memory provider activates through `memory.provider` alone).

Provider environment (all optional):

| Variable | Default when unset |
|---|---|
| `MEMORYWEB_BIN` | PATH, then `~/.local/bin/`, `/usr/local/bin/` |
| `MEMORYWEB_DB` | `<hermes_home>/.memoryweb.db` |
| `OLLAMA_HOST` | server default (`http://localhost:11434`) |
| `MEMORYWEB_EMBED_MODEL` | server default model |
| `OLLAMA_API_KEY` | none — forwarded to the server for gateway-fronted Ollama (Bearer) |
| `MEMORYWEB_OLLAMA_API_KEY` | none — explicit override; an explicitly empty value forwards as empty and suppresses the `OLLAMA_API_KEY` fallback (presence-based forwarding) |
| `MEMORYWEB_DOMAIN_MEMORY` | `hermes/memory` (mirror domain for built-in `target='memory'` writes) |
| `MEMORYWEB_DOMAIN_USER` | `user-profile` (mirror domain for `target='user'` writes) |
| `MEMORYWEB_DOMAIN_SESSIONS` | `hermes/sessions` (transient session-trace domain) |

The domain overrides are read per provider instance at `initialize`; the
environment is process-wide, so a multiplexed gateway serving several profiles
shares one mapping.

> **Migrating a hand-copied provider** (layouts before the root merge kept the
> provider in `provider/`): remove the manually flattened files first —
> `rm ~/.hermes/plugins/memoryweb/{__init__.py,plugin.yaml,static_tools.json}`
> and clear `__pycache__` — then `hermes plugins update memoryweb` (or remove
> and reinstall). An untracked hand-copied `__init__.py` blocks the update and
> keeps the old code running.

## Background-review prompt override

When the memory face is active (`memory.provider: memoryweb`, or a registered
`mcp_servers.memoryweb` entry), the plugin's `register()` hook also swaps the
three background-review prompts (`_MEMORY_REVIEW_PROMPT`, `_SKILLS_REVIEW_PROMPT`,
`_COMBINED_REVIEW_PROMPT`) on the `AIAgent` class — the override surface
`agent/background_review.py` documents for them. The review fork is then told to
file findings through the memoryweb tools (`memoryweb_search` / `recall` /
`orient` to read, `remember` / `revise` / `connect` to write) instead of writing
USER.md/MEMORY.md. Without the memory face — or if any runtime symbol moves —
the official prompts stay in place (guarded, lazy, fail-silent).

One operator step is required for the fork to actually *call* those tools:
review-fork dispatch is whitelisted, so list the tool names under
`auxiliary.background_review.extra_tools`:

```yaml
auxiliary:
  background_review:
    extra_tools:
      - memoryweb_search
      - memoryweb_recall
      - memoryweb_orient
      - memoryweb_remember
      - memoryweb_revise
      - memoryweb_connect
      - memoryweb_suggest_connections
```

The prompt states only the imperative; the reasoning behind it:

- `suggest_connections` returns **candidates and hints, not directives** — the
  review agent is the sole judge in this automated pass and evaluates each
  candidate before connecting: semantic substance (not lexical or tag
  overlap), genuine relatedness to the entry's subject, correct direction.
- **Zero connections is a legal and common outcome.** The default posture is
  skeptical scrutiny — never connect merely because it was proposed; an edge
  that says nothing waters the graph down; when unsure, leave it unconnected.
- The accept/reject **reason is written into the connect `narrative`**, so the
  judgment stays traceable after the fact.

Reproduce the verification with `python3 tests/review_prompt_probe.py on|off`
inside the acceptance container (see Testing below).

### Configurable prompt files (`auxiliary.background_review.prompt_files`)

The three built-in review prompts can be replaced by files, without touching the
plugin, and the replacement is re-read for every review fork (hot reload — edit
the file, the next fork picks it up; no restart):

```yaml
auxiliary:
  background_review:
    prompt_files:
      memory: /etc/hermes/review-memory.md
      skills: /etc/hermes/review-skills.md
      combined: /etc/hermes/review-combined.md
```

Fallback rules: a configured file replaces the built-in text only when it exists
and is non-empty — the whole built-in prompt is swapped, never merged. If the
key is unset, the dimension is unknown, the file is missing or empty, or reading
the config fails, that dimension falls back to the built-in plugin text (never
to the host's official prompts). Only the attributes whose text actually
changed are re-set. Sample prompt files are not shipped; write your own.

## Takeover mode (graph as the only memory backend)

`memory.provider: memoryweb` alone is *augmentation*: the built-in memory tool
keeps MEMORY.md/USER.md as its store — the provider ABC has no storage-backend
seam (`on_memory_write` is a mirror notification fired after the file write,
and provider tools may never be named `memory`; both are host invariants).
Takeover — the graph as the only memory backend, zero built-in memory-file
writes — is a config recipe:

```yaml
memory:
  provider: memoryweb
  memory_enabled: false
  user_profile_enabled: false
```

With both flags off, the built-in store stops mutating MEMORY.md/USER.md, the
memory tool and its character budgets (2200/1375) disappear from the surface,
and memory becomes exactly the provider's surfaces: the system-prompt block
(domain snapshot), prefetch recall, the `memoryweb_*` tools for deliberate
writes, and transient session traces from `sync_turn`. Files still written by
the host: the session transcript store (not memory) and the graph's own SQLite
database plus its pre-compress checkpoints — that is the backend itself.

Keeping the built-in tool name while swapping its backend to the graph is not
reachable plugin-side; it needs an upstream seam (optional store methods on the
MemoryProvider ABC, with `memory_tool_store` routing to the active provider
when it advertises them). See issue #1 for the boundary analysis and sketch.

## Migrating from a native config block

On a host that already runs memoryweb via `mcp_servers.memoryweb` in `config.yaml`, native
config wins over a portable package with the same server name, so enabling this plugin
changes nothing until the native block is removed:

1. Install and enable the plugin (still shadowed by the native entry).
2. Move the three environment values from the native block into `.env` as above.
3. Delete the `mcp_servers.memoryweb` block and restart the gateway.

## Testing / acceptance reproduction

The acceptance checks for this package run against a self-made demo database — no
production data — and are reproducible with any CPython 3.9+ and the memoryweb binary:

```bash
python3 tests/make_demo_db.py --db /tmp/demo.db      # build the fixture
python3 tests/mcp_min_client.py memoryweb domains '{"action":"list"}'
```

The provider surfaces have dedicated probes (run inside a Hermes environment,
the runtime's python, with the `memoryweb` binary available — both build their
own throwaway home/database and touch no production data):

```bash
PYTHONPATH=<hermes runtime checkout> python3 tests/provider_probe.py        # every ABC surface
PYTHONPATH=<hermes runtime checkout> python3 tests/forget_mirror_probe.py   # forget->file sync (iss #15)
```

Inside a stock `nousresearch/hermes-agent` container with `memoryweb` on `PATH`:

1. **Config UI presence** — after `hermes plugins install <this-repo> --no-enable`,
   `hermes plugins list` (the payload the desktop/TUI plugins hub renders) shows the
   `memoryweb` entry.
2. **Tool parity with a direct connection** — run once with a native
   `mcp_servers.memoryweb` block and once with the plugin enabled, against the same demo
   database; the session tool list and read-tool outputs (domains/search/recall) match.
3. **No disturbance while disabled** — a home with the plugin installed but not enabled
   exposes no `mcp__memoryweb__*` tools and reports no load errors, identical to a home
   without the plugin.

## License

MIT — see [LICENSE](LICENSE).
