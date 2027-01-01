"""memoryweb memory provider — bridges the local memoryweb graph server into
Hermes as a native ``MemoryProvider`` (``memory.provider: memoryweb``).

Layout: directory provider (``$HERMES_HOME/plugins/memoryweb/``). All state is
bound per instance at ``initialize()`` from the caller's ``hermes_home`` — no
module-level mutable state (multiplexing contract, #140058).

What each surface does:

- tools: the server's full tool set (fetched live at initialize via MCP
  ``tools/list``) is exposed as ``memoryweb_<tool>`` OpenAI schemas and
  dispatched verbatim through a long-lived stdio JSON-RPC connection;
- system_prompt_block: a static pointer block plus the live domain snapshot
  captured once at initialize (recalled context rides prefetch, not here);
- prefetch/queue_prefetch: background semantic search after each turn,
  cached and returned as recall context for the next turn;
- sync_turn: one transient session-trace node per session (upsert, never
  per-turn writes) so the graph sees session activity without transcript spam;
- on_pre_compress: checkpoint API v2 — a durable single-file ``memoryweb
  backup`` snapshot is committed under ``memoryweb-checkpoints/`` next to the
  database BEFORE returning; any failure raises (fail-closed) so a required
  checkpoint blocks the lossy rewrite instead of silently skipping.
- handle_tool_call: ``forget``/``forget_all`` interception — forgetting a
  ``builtin-mirror`` node also removes the MEMORY.md/USER.md entry it
  documented, through the native store's own remove semantics (best-effort,
  primary contexts only). This closes the delete direction of the mirror:
  on_memory_write mirrors built-in writes into the graph, this mirrors
  graph-side forgets back into the files (iss #15).
"""

from __future__ import annotations

import functools
import json
import logging
import os
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from contextlib import suppress
from pathlib import Path
from typing import Any, Optional

from agent.memory_provider import (
    PRE_COMPRESS_CHECKPOINT_API_VERSION,
    MemoryProvider,
    RecallStatus,
    is_trivial_prompt,
    spawn_context_thread,
)

TOOL_PREFIX = "memoryweb_"
PROTOCOL_VERSION = "2025-06-18"
DEFAULT_TRACE_DOMAIN = "hermes/sessions"
DEFAULT_MIRROR_DOMAINS = {"memory": "hermes/memory", "user": "user-profile"}
_CHECKPOINT_DIRNAME = "memoryweb-checkpoints"
_CHECKPOINT_STAGING_PREFIX = ".memoryweb-checkpoint-"
# Retention (iss #11, ruled feature-level): on_pre_compress snapshots need a
# lifecycle or the directory grows without bound. Two conditions form the
# defense: keep the newest _CHECKPOINT_KEEP snapshots (recovery-point floor —
# they survive even if every one of them is past the age window), and delete
# anything past _CHECKPOINT_MAX_AGE_DAYS that the floor does not protect.
# With (5, 14d) the count cap is the tighter bound under any mtime ordering,
# so the age condition is defense-in-depth — it stays operative if the keep
# count is ever raised past what a 14-day window accumulates.
_CHECKPOINT_KEEP = 5
_CHECKPOINT_MAX_AGE_DAYS = 14
# Staging leftovers: the two-stage commit stages a snapshot in the db dir and
# atomically moves it; a crash between create and move leaves a stray. Anything
# matching the staging pattern older than this grace is swept (in-flight moves
# finish in well under the 120s backup timeout; an hour-old staging file is
# definitively abandoned). The os.replace-fallback case (a snapshot deliberately
# left at the staging name) is swept with it — acceptable under the same
# retention intent: old recovery points go.
_CHECKPOINT_STAGING_GRACE_SECONDS = 3600

# Graph-domain overrides (unset = defaults above). Env-based so any deployment
# can fold mirrors into existing domains or isolate multi-instance hosts; note
# the environment is process-wide, so a multiplexed gateway serving several
# profiles shares one mapping — per-profile splits need separate processes (#8).
_DOMAIN_ENV = {
    "memory": "MEMORYWEB_DOMAIN_MEMORY",
    "user": "MEMORYWEB_DOMAIN_USER",
    "sessions": "MEMORYWEB_DOMAIN_SESSIONS",
}

# Forget-mirror sync (iss #15): the write direction mirrors built-in memory
# writes into the graph (on_memory_write); this closes the delete direction —
# forgetting a graph-side mirror node removes the MEMORY.md/USER.md entry it
# documented. Mirror nodes are identified by BOTH the tag token _mirror_write
# stamps and the label prefix; the file removal itself runs through the native
# MemoryStore (resolve + fold-compare, then lock + re-read + unique-match), so
# it is exactly as precise as an in-agent `memory` remove and can never splice
# an entry the mirror did not document.
_FORGET_TOOLS = ("forget", "forget_all")
_MIRROR_TAG_TOKEN = "builtin-mirror"
_MIRROR_TARGETS = tuple(DEFAULT_MIRROR_DOMAINS)  # ("memory", "user")
# forget_all above this size skips the file sync: each id costs a recall round
# trip, and a deletion batch that large is an audit/purge operation, not a
# mirror bookkeeping event.
_MIRROR_SYNC_BATCH_CAP = 50

# Typography folding for the mirror-vs-file comparison, mirroring the native
# store's old_text matching: quotes/backticks -> ', dashes -> '-', whitespace
# runs -> one space, a literal "\n" -> space. Content round-tripped through a
# mirror node still compares equal after a model re-typed it.
_MATCH_FOLD_TABLE = str.maketrans({
    **dict.fromkeys("\"`\u2018\u2019\u201a\u201b\u201c\u201d\u201e\u201f", "'"),
    **dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-")})


def _fold_for_match(text: str) -> str:
    return " ".join(str(text).replace("\\n", " ").translate(_MATCH_FOLD_TABLE).split())

# Frozen tool table (name/description/inputSchema from memoryweb v1.65.0's
# tools/list, see static_tools.json). MemoryManager builds its dispatch routing
# from get_tool_schemas() ONCE, at provider registration — which happens before
# any session initialize() could start the stdio server. Returning this table
# until the live tool list arrives keeps registration-time routing complete
# ("registered (0 tools)" + later "Unknown tool" otherwise, #3). Live schemas
# replace it after initialize; a server tool absent here cannot be routed until
# the provider is re-registered — regenerate the table when bumping the pinned
# memoryweb version.
_STATIC_TOOLS_PATH = Path(__file__).resolve().parent / "static_tools.json"


def _load_static_tools() -> list[dict[str, Any]]:
    try:
        data = json.loads(_STATIC_TOOLS_PATH.read_text(encoding="utf-8"))
        return [t for t in data.get("tools", []) if isinstance(t, dict) and t.get("name")]
    except (OSError, ValueError):
        return []


def _package_version() -> str:
    """Single version source: plugin.json in this plugin directory (#7).

    Every surface that needs a version string (MCP clientInfo, logs, probes)
    reads it from here; release = bump plugin.json + tag, no other edits.
    """
    try:
        data = json.loads((Path(__file__).resolve().parent / "plugin.json").read_text(encoding="utf-8"))
        return str(data.get("version") or "0")
    except (OSError, ValueError):
        return "0"


PROVIDER_VERSION = _package_version()

# Environment variables forwarded to the server process when set in the
# provider's own environment (never required; the server has its own defaults).
# Presence-based: an explicitly-empty MEMORYWEB_OLLAMA_API_KEY forwards as "",
# preserving the server's opt-out (suppress the OLLAMA_API_KEY fallback).
_PASSTHROUGH_ENV = (
    "OLLAMA_HOST",
    "MEMORYWEB_EMBED_MODEL",
    "OLLAMA_API_KEY",
    "MEMORYWEB_OLLAMA_API_KEY",
)

# Resolution order for the server binary: explicit override, PATH, then
# well-known install locations. Gateway cold start can run the first agent
# init before the boot-time PATH augmentation reaches this process (#4), so
# PATH alone is not a stable contract at that moment; the fallbacks make
# availability independent of when the provider is first asked.
_COMMAND_CANDIDATES = (
    "~/.local/bin/memoryweb",
    "/usr/local/bin/memoryweb",
)


def _resolve_command() -> str:
    override = os.environ.get("MEMORYWEB_BIN", "").strip()
    if override:
        expanded = os.path.expanduser(override)
        if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
            return expanded
        return ""
    found = shutil.which("memoryweb")
    if found:
        return found
    for candidate in _COMMAND_CANDIDATES:
        expanded = os.path.expanduser(candidate)
        if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
            return expanded
    return ""


class _StdioServer:
    """One long-lived, thread-safe JSON-RPC conversation with the memoryweb
    stdio server (one message per line — same transport as tests/mcp_min_client.py,
    vendored here so the provider stays a single self-contained file)."""

    def __init__(self, command: str, env: dict[str, str], timeout: float = 60.0):
        self._argv = [command]
        self._env = env
        self._timeout = timeout
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._next_id = 0

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        self._proc = subprocess.Popen(
            self._argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, env=self._env, text=True, encoding="utf-8",
            bufsize=1,
        )
        self._request("initialize", {
            "protocolVersion": PROTOCOL_VERSION, "capabilities": {},
            "clientInfo": {"name": "hermes-memoryweb-provider", "version": PROVIDER_VERSION},
        })
        self._notify("notifications/initialized")

    def close(self) -> None:
        with self._lock:
            proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    # -- transport ---------------------------------------------------------

    def _send(self, payload: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()

    def _read_response(self, request_id: int) -> Any:
        import selectors
        assert self._proc is not None and self._proc.stdout is not None
        selector = selectors.DefaultSelector()
        selector.register(self._proc.stdout, selectors.EVENT_READ)
        try:
            while True:
                if not selector.select(self._timeout):
                    raise TimeoutError(f"memoryweb server: no response to request {request_id}")
                line = self._proc.stdout.readline()
                if not line:
                    raise RuntimeError("memoryweb server closed stdout")
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if message.get("id") == request_id and ("result" in message or "error" in message):
                    if "error" in message:
                        raise RuntimeError(f"memoryweb server error: {message['error']}")
                    return message["result"]
        finally:
            selector.unregister(self._proc.stdout)
            selector.close()

    def _request(self, method: str, params: dict[str, Any]) -> Any:
        with self._lock:
            self._next_id += 1
            request_id = self._next_id
            self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
            return self._read_response(request_id)

    def _notify(self, method: str) -> None:
        self._send({"jsonrpc": "2.0", "method": method})

    # -- MCP surface -------------------------------------------------------

    def list_tools(self) -> list[dict[str, Any]]:
        return (self._request("tools/list", {}) or {}).get("tools", [])

    def call(self, tool: str, arguments: Optional[dict[str, Any]] = None) -> Any:
        result = self._request("tools/call", {"name": tool, "arguments": arguments or {}})
        if isinstance(result, dict) and result.get("isError"):
            texts = [c.get("text", "") for c in result.get("content", []) if isinstance(c, dict)]
            raise RuntimeError(f"memoryweb tool '{tool}' failed: {' '.join(texts)}")
        return result

    @staticmethod
    def result_text(result: Any) -> str:
        if isinstance(result, dict) and isinstance(result.get("content"), list):
            return "".join(c.get("text", "") for c in result["content"] if isinstance(c, dict))
        return json.dumps(result, ensure_ascii=False)


def _prune_checkpoint_artifacts(db_dir: Path) -> dict[str, int]:
    """Enforce the checkpoint retention policy (iss #11) under ``db_dir``.

    Snapshots in ``memoryweb-checkpoints/``: keep the newest
    ``_CHECKPOINT_KEEP`` unconditionally (recovery-point floor), delete
    everything the floor does not protect once it is past
    ``_CHECKPOINT_MAX_AGE_DAYS``. With (5, 14d) the floor is the tighter
    bound, so the age condition is defense-in-depth for a future larger
    keep-count; both predicates are enforced explicitly so the intent is
    auditable.

    Staging leftovers: ``.memoryweb-checkpoint-*`` files in ``db_dir`` older
    than ``_CHECKPOINT_STAGING_GRACE_SECONDS`` are swept — an in-flight
    two-stage move finishes in well under the 120s backup timeout, so an
    hour-old staging file is definitively abandoned (the rare
    os.replace-fallback snapshot left at the staging name is swept with it,
    under the same retention intent).

    Returns ``{"snapshots_removed": n, "strays_removed": m}`` (diagnostics;
    failures raise to the caller, which treats pruning as fail-open).
    """
    now = time.time()
    removed = {"snapshots_removed": 0, "strays_removed": 0}

    checkpoint_dir = db_dir / _CHECKPOINT_DIRNAME
    snapshots: list[Path] = []
    if checkpoint_dir.is_dir():
        snapshots = sorted(
            (p for p in checkpoint_dir.iterdir() if p.is_file()),
            key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)  # newest first
    max_age_s = _CHECKPOINT_MAX_AGE_DAYS * 86400
    # A snapshot is a deletion candidate when it is beyond the keep-floor OR
    # past the age window; the floor then rescues the newest candidates so
    # the total never drops below min(_CHECKPOINT_KEEP, len(snapshots)).
    candidates = [
        p for rank, p in enumerate(snapshots)
        if rank >= _CHECKPOINT_KEEP or (now - p.stat().st_mtime) > max_age_s
    ]
    floor = min(_CHECKPOINT_KEEP, len(snapshots))
    rescued = max(0, floor - (len(snapshots) - len(candidates)))
    # candidates are newest-first: skip the newest `rescued` of them so the
    # total stays at the floor, delete the rest.
    for p in candidates[rescued:]:
        with suppress(OSError):
            p.unlink()
            removed["snapshots_removed"] += 1

    for stray in db_dir.glob(_CHECKPOINT_STAGING_PREFIX + "*"):
        with suppress(OSError):
            if stray.is_file() and (now - stray.stat().st_mtime) > _CHECKPOINT_STAGING_GRACE_SECONDS:
                stray.unlink()
                removed["strays_removed"] += 1
    return removed


class MemorywebMemoryProvider(MemoryProvider):
    """MemoryProvider backed by a local memoryweb stdio server."""

    # Every successful on_pre_compress() return means a durable checkpoint is
    # committed on disk (raise on any failure — never partial success).
    pre_compress_checkpoint_api_version = PRE_COMPRESS_CHECKPOINT_API_VERSION

    def __init__(self) -> None:
        self._server: Optional[_StdioServer] = None
        self._command = ""
        self._db_path = ""
        self._session_id = ""
        self._platform = ""
        self._agent_context = "primary"
        self._hermes_home = ""
        self._prompt_block = ""
        self._tools: list[dict[str, Any]] = []
        self._trace_label = ""
        self._trace_domain = DEFAULT_TRACE_DOMAIN
        self._domains = dict(DEFAULT_MIRROR_DOMAINS)
        self._turn_count = 0
        self._prefetch_cache: dict[str, str] = {}
        self._last_recall_count = 0

    # -- core lifecycle ------------------------------------------------------

    @property
    def name(self) -> str:
        return "memoryweb"

    def is_available(self) -> bool:
        """Binary resolvable (override/PATH/known locations); no network, no DB touch."""
        return bool(_resolve_command())

    def unavailable_reason(self) -> str:
        return ("memoryweb binary not found — set MEMORYWEB_BIN, put it on PATH, or "
                "install it under ~/.local/bin or /usr/local/bin "
                "to activate this provider.")

    def initialize(self, session_id: str, **kwargs) -> None:
        hermes_home = str(kwargs.get("hermes_home") or "")
        if not hermes_home:
            raise RuntimeError("memoryweb provider: initialize() requires hermes_home")
        command = _resolve_command()
        if not command:
            raise RuntimeError(self.unavailable_reason())
        self._command = command
        self._hermes_home = hermes_home
        self._session_id = session_id
        self._platform = str(kwargs.get("platform") or "")
        self._agent_context = str(kwargs.get("agent_context") or "primary")
        self._db_path = os.environ.get("MEMORYWEB_DB") or str(Path(hermes_home) / ".memoryweb.db")
        self._trace_label = f"session-trace:{session_id[:16]}"

        child_env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", "/tmp"),
            "LANG": "C.UTF-8",
            "MEMORYWEB_DB": self._db_path,
        }
        for var in _PASSTHROUGH_ENV:
            if var in os.environ:  # presence-based: explicit "" forwards as ""
                child_env[var] = os.environ[var]

        # graph-domain overrides, resolved per instance at initialize (#8)
        self._domains = dict(DEFAULT_MIRROR_DOMAINS)
        for target, env_name in _DOMAIN_ENV.items():
            value = os.environ.get(env_name, "").strip()
            if value:
                if target == "sessions":
                    self._trace_domain = value
                else:
                    self._domains[target] = value

        self._server = _StdioServer(command, child_env)
        self._server.start()
        self._tools = self._server.list_tools()
        if not self._tools:
            raise RuntimeError("memoryweb provider: server exposed no tools")
        self._prompt_block = self._build_prompt_block()

    def shutdown(self) -> None:
        server, self._server = self._server, None
        if server is not None:
            server.close()

    # -- MCP dispatch helper ---------------------------------------------------

    def _call(self, tool: str, arguments: Optional[dict[str, Any]] = None) -> Any:
        server = self._server
        if server is None:
            raise RuntimeError("memoryweb provider is not initialized (server closed)")
        return server.call(tool, arguments)

    # -- prompt + recall -----------------------------------------------------

    def _build_prompt_block(self) -> str:
        domains: list[str] = []
        try:
            payload = json.loads(_StdioServer.result_text(self._call("domains", {"action": "list"})))
            domains = [str(d) for d in (payload.get("domains") or [])]
        except Exception:
            pass
        snapshot = ", ".join(domains[:12]) if domains else "empty graph"
        more = f" (+{len(domains) - 12} more)" if len(domains) > 12 else ""
        return (
            "## memoryweb memory graph\n\n"
            "Long-term memory lives in a local memoryweb graph (SQLite with semantic search), "
            "not in this prompt. Live domains at session start: "
            f"{snapshot}{more}.\n\n"
            "Use the memoryweb_* tools as the memory surface: search before filing anything, "
            "file with remember only what is durable, connect related nodes, and let transient "
            "session state stay transient. Recalled context arrives with your turns; do not "
            "re-read the whole graph."
        )

    def system_prompt_block(self) -> str:
        return self._prompt_block

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        if is_trivial_prompt(query):
            return
        spawn_context_thread(
            lambda: self._run_prefetch(query), name="memoryweb-prefetch").start()

    def _run_prefetch(self, query: str) -> None:
        try:
            text = _StdioServer.result_text(
                self._call("search", {"query": query, "limit": 5, "digest": True}))
            self._prefetch_cache[query] = self._format_recall(text)
        except Exception:
            self._prefetch_cache.pop(query, None)

    @staticmethod
    def _format_recall(digest_text: str) -> str:
        return f"[memoryweb recall]\n{digest_text}" if digest_text.strip() else ""

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        return self._prefetch_cache.pop(query, "")

    def recall_status(self) -> Optional[RecallStatus]:
        return RecallStatus(provider_label="memoryweb", count=self._last_recall_count)

    # -- write path ----------------------------------------------------------

    def sync_turn(
        self, user_content: str, assistant_content: str, *,
        session_id: str = "", messages: Optional[list[dict[str, Any]]] = None,
        turn_author: Optional[dict[str, Any]] = None,
    ) -> None:
        if self._agent_context != "primary":
            return  # subagents, cron and flush contexts skip writes
        if session_id and session_id != self._session_id:
            self._session_id = session_id
            self._trace_label = f"session-trace:{session_id[:16]}"
            self._turn_count = 0
        self._turn_count += 1
        count, label = self._turn_count, self._trace_label
        spawn_context_thread(
            lambda: self._upsert_trace(label, count), name="memoryweb-sync-turn").start()

    def _upsert_trace(self, label: str, turn_count: int) -> None:
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        description = (
            f"Automatic provider trace: {self._platform or 'hermes'} session "
            f"{self._session_id}, turn {turn_count}, last activity {stamp}. "
            "Written by the memoryweb memory provider's sync_turn."
        )
        try:
            found = json.loads(_StdioServer.result_text(
                self._call("search", {"query": label, "exact": True, "limit": 1})))
            nodes = found.get("nodes") if isinstance(found, dict) else None
            if nodes:
                self._call("revise", {
                    "id": nodes[0]["id"], "description": description})
            else:
                self._call("remember", {
                    "domain": self._trace_domain, "label": label,
                    "description": description,
                    "why_matters": "Session activity visibility for history/dream cycles.",
                    "node_kind": "transient", "tags": "session-trace auto"})
        except Exception:
            pass  # trace writes are best-effort; memory ops ride the tools

    def on_session_switch(
        self, new_session_id: str, *, parent_session_id: str = "",
        reset: bool = False, rewound: bool = False, **kwargs,
    ) -> None:
        self._session_id = new_session_id
        self._trace_label = f"session-trace:{new_session_id[:16]}"
        self._turn_count = 0
        self._prefetch_cache.clear()

    # -- compression checkpoint (fail-closed v2) ------------------------------

    def on_pre_compress(self, messages: list[dict[str, Any]], *, require_checkpoint: bool = False) -> str:
        # memoryweb's `backup` requires the destination to sit in the same
        # directory as the source database, so stage the snapshot there and
        # atomically move it into the checkpoint directory afterwards (the
        # completed snapshot is standalone — safe to move; the live pair is not).
        db_dir = Path(self._db_path).expanduser().resolve().parent
        checkpoint_dir = db_dir / _CHECKPOINT_DIRNAME
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        staging = db_dir / f".memoryweb-checkpoint-{stamp}-{int(time.time())}.db"
        destination = checkpoint_dir / f"pre-compress-{stamp}-{int(time.time())}.db"
        # Durable single-file snapshot via the server binary's own backup
        # subcommand (consistent copy, safe while the server is running).
        completed = subprocess.run(
            [self._command, "backup", "-db", self._db_path, str(staging)],
            capture_output=True, text=True, timeout=120)
        if completed.returncode != 0 or not staging.is_file():
            raise RuntimeError(
                f"memoryweb checkpoint failed (rc={completed.returncode}): "
                f"{(completed.stderr or completed.stdout or '')[-400:]}")
        try:
            os.replace(staging, destination)  # same directory -> same filesystem
        except OSError:
            destination = staging  # durable where it is; never claim a lost path
        # Lifecycle: prune after the commit — fail-open on purpose, the exact
        # opposite of the fail-closed commit above (a retention hiccup must
        # never cost the checkpoint that was just promised).
        with suppress(Exception):
            _prune_checkpoint_artifacts(db_dir)
        return (
            f"memoryweb checkpoint committed before compression: session "
            f"{self._session_id}, {len(messages)} messages archived-context at "
            f"{destination.name}. Graph memory is unaffected by the rewrite."
        )

    # -- built-in write mirroring (on_memory_write) ----------------------------

    @staticmethod
    def _mirror_label(target: str, content: str) -> str:
        first_line = next((ln.strip() for ln in (content or "").splitlines() if ln.strip()), "")
        return f"hermes-{target}: {first_line[:60] or '(empty)'}"

    def _find_mirror(self, label: str) -> Optional[dict[str, Any]]:
        found = json.loads(_StdioServer.result_text(
            self._call("search", {"query": label, "exact": True, "limit": 1})))
        nodes = found.get("nodes") if isinstance(found, dict) else None
        return nodes[0] if nodes else None

    def on_memory_write(
        self, action: str, target: str, content: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        """Mirror a built-in memory-tool write into the graph (best-effort).

        The built-in file store stays the source of truth (the ABC defines this
        hook as a mirror notification, fired after the file write succeeded);
        this keeps the graph in step so graph-side search/recall see curated
        facts too. remove resolves the prior entry via
        ``metadata["previous_content"]``.
        """
        if self._agent_context != "primary":
            return
        meta = dict(metadata or {})
        act, tgt, body = action, target, content or ""
        spawn_context_thread(
            lambda: self._mirror_write(act, tgt, body, meta),
            name="memoryweb-mirror-write").start()

    def _mirror_write(self, action: str, target: str, content: str, metadata: dict[str, Any]) -> None:
        domain = self._domains.get(target, DEFAULT_MIRROR_DOMAINS["memory"])
        try:
            if action == "remove":
                previous = metadata.get("previous_content") or ""
                node = self._find_mirror(self._mirror_label(target, previous or content))
                if node:
                    self._call("forget", {
                        "id": node["id"],
                        "reason": f"mirrored built-in '{target}' entry removed via on_memory_write",
                    })
                return
            label = self._mirror_label(target, content)
            previous = metadata.get("previous_content") or ""
            prior = (self._find_mirror(self._mirror_label(target, previous))
                     if previous else None) or self._find_mirror(label)
            if prior:
                # same curated fact, new wording: revise in place, label included,
                # so a replace never orphans the earlier mirror
                self._call("revise", {"id": prior["id"], "label": label,
                                      "description": content})
            else:
                self._call("remember", {
                    "domain": domain, "label": label, "description": content,
                    "why_matters": "Mirrored from the built-in memory tool "
                                   "(on_memory_write); the file store remains authoritative.",
                    "node_kind": "reference", "tags": f"builtin-mirror {target}",
                })
        except Exception:
            pass  # mirror is best-effort; a failed mirror never blocks the file write

    # -- forget-mirror sync (handle_tool_call interception, iss #15) -----------

    @staticmethod
    def _classify_mirror_node(node: Any) -> Optional[str]:
        """``"memory"``/``"user"`` when the node is a builtin-mirror node this
        provider wrote (tag token AND label prefix must agree), else None.
        Only nodes passing this double check may drive a file-store removal —
        a plain graph node's forget never touches MEMORY.md/USER.md."""
        if not isinstance(node, dict):
            return None
        tokens = str(node.get("tags") or "").split()
        label = str(node.get("label") or "")
        for target in _MIRROR_TARGETS:
            if (_MIRROR_TAG_TOKEN in tokens and target in tokens
                    and label.startswith(f"hermes-{target}:")):
                return target
        return None

    def _plan_forget_sync(self, server_tool: str, args: dict[str, Any]) -> list[tuple[str, str]]:
        """Recall the nodes a forget/forget_all is about to archive and keep the
        builtin-mirror ones as ``(target, description)`` plans. Must run BEFORE
        the server call: recall reaches live nodes only, and a successful forget
        archives them. ``restore=true`` is an un-archive and never plans a
        deletion. Best-effort: any failure returns [] and the forget stays
        sync-free — planning must never alter the forget's own outcome."""
        try:
            if server_tool == "forget":
                if args.get("restore"):
                    return []
                ids = [str(args.get("id") or "")]
            elif server_tool == "forget_all":
                items = args.get("items")
                if (not isinstance(items, list) or not items
                        or len(items) > _MIRROR_SYNC_BATCH_CAP):
                    return []
                ids = [str((item or {}).get("id") or "") for item in items]
            else:
                return []
            plans: list[tuple[str, str]] = []
            for node_id in ids:
                if not node_id:
                    continue
                raw = _StdioServer.result_text(self._call("recall", {"id": node_id}))
                node = (json.loads(raw) or {}).get("node") if raw else None
                target = self._classify_mirror_node(node)
                if target and node is not None:
                    plans.append((target, str(node.get("description") or "")))
            return plans
        except Exception:
            return []

    def _apply_forget_sync(self, plans: list[tuple[str, str]],
                           hermes_home: str) -> list[dict[str, Any]]:
        """Carry out the planned file-side removals. Per-plan containment: a
        failed removal is reported as a note, never raised into the tool result,
        and never blocks the (already committed) forget."""
        notes: list[dict[str, Any]] = []
        for target, description in plans:
            note: dict[str, Any] = {"target": target, "status": "failed", "detail": ""}
            try:
                note = self._remove_file_entry(target, description, hermes_home)
            except Exception as exc:
                note["detail"] = f"{type(exc).__name__}: {exc}"[:200]
            notes.append(note)
        return notes

    def _remove_file_entry(self, target: str, description: str,
                           hermes_home: str) -> dict[str, Any]:
        """One mirror's file-side half, in three guarded steps: resolve the
        entry the mirror content selects; REFUSE unless it still folds-equal to
        the mirror's description (stale mirror / edited entry = no deletion);
        then remove it with the native store's lock + re-read + unique-match
        semantics. The HERMES_HOME override pins the profile's memories dir on
        multiplexed hosts (the dispatch thread carries no profile context)."""
        if not description.strip():
            return {"target": target, "status": "failed",
                    "detail": "mirror node carries no content to match"}
        from hermes_constants import (reset_hermes_home_override,
                                      set_hermes_home_override)
        token = set_hermes_home_override(hermes_home)
        try:
            from tools.memory_tool import load_on_disk_store
            store = load_on_disk_store()
            if not store.target_enabled(target):
                return {"target": target, "status": "skipped",
                        "detail": "store disabled in memory config"}
            resolved = store.resolve_entry(target, description, "remove")
            if not isinstance(resolved, dict) or not resolved.get("success"):
                detail = str((resolved or {}).get("error") or "")[:200] \
                    if isinstance(resolved, dict) else "resolve_entry failed"
                return {"target": target, "status": "refused", "detail": detail}
            entry = str(resolved.get("matched_entry") or "")
            if not entry or _fold_for_match(entry) != _fold_for_match(description):
                return {"target": target, "status": "refused",
                        "detail": "file entry diverged from the mirror content; nothing removed"}
            outcome = store.remove(target, description)
            if isinstance(outcome, dict) and outcome.get("success"):
                return {"target": target, "status": "removed",
                        "file": "USER.md" if target == "user" else "MEMORY.md"}
            return {"target": target, "status": "failed",
                    "detail": str((outcome or {}).get("error") or "")[:200]}
        finally:
            reset_hermes_home_override(token)

    # -- tools -----------------------------------------------------------------

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        source = self._tools if self._tools else _load_static_tools()
        schemas = []
        for tool in source:
            name = str(tool.get("name") or "").strip()
            if not name:
                continue
            schemas.append({
                "name": f"{TOOL_PREFIX}{name}",
                "description": str(tool.get("description") or name)[:1024],
                "parameters": tool.get("inputSchema") or {"type": "object", "properties": {}},
            })
        return schemas

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs) -> str:
        if not tool_name.startswith(TOOL_PREFIX):
            return json.dumps({"error": f"unknown tool {tool_name}"})
        server_tool = tool_name[len(TOOL_PREFIX):]
        # Plan the forget-mirror sync BEFORE the dispatch (iss #15): recall
        # only reaches live nodes, and the forget about to run archives them.
        sync_plans = (self._plan_forget_sync(server_tool, args)
                      if server_tool in _FORGET_TOOLS else [])
        try:
            result = self._call(server_tool, args)
        except Exception as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)
        text = _StdioServer.result_text(result)
        reply: dict[str, Any] = {}
        try:
            reply["result"] = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            reply["result"] = text
        if sync_plans:
            if self._agent_context == "primary":
                reply["mirror_sync"] = self._apply_forget_sync(
                    sync_plans, str(kwargs.get("hermes_home") or self._hermes_home))
            else:
                # Unattended contexts (review forks, cron) must not delete
                # file-store memory — the same posture as the host's own
                # background delete gate. The graph forget stands; the file
                # entry stays and the note says so.
                reply["mirror_sync"] = [
                    {"target": target, "status": "skipped",
                     "detail": f"non-primary context ({self._agent_context})"}
                    for target, _ in sync_plans]
        return json.dumps(reply, ensure_ascii=False)


# ── Background-review prompt override ────────────────────────────────────────
#
# agent/background_review.py picks each review fork's prompt with
# ``getattr(agent, name, globals()[name])`` on the SESSION agent: instance dict
# first, then the AIAgent class attribute (run_agent.py imports the three
# module constants into the class body), then the module fallback. The class
# attribute is the surface a plugin can reach — no plugin seam receives the
# session agent instance itself — and setattr on it is picked up by every
# agent's getattr, while a per-instance setattr can still shadow it.
#
# Swapped only when the plugin's memory face is active (memory.provider names
# this plugin, or a memoryweb MCP server is registered); otherwise the official
# prompts stay untouched. All imports are lazy and every step fails silent back
# to the official prompts — the review loop must never die on this hook.
#
# Note for operators: the review fork dispatches behind
# ``auxiliary.background_review.extra_tools`` — list the memoryweb tool names
# there so the fork may actually call what these prompts direct it to use.
# Prompt texts are configurable without code changes:
# ``auxiliary.background_review.prompt_files: {memory|skills|combined: <path>}``
# — see ``_configured_review_prompts``.

_MEMORYWEB_MEMORY_REVIEW_PROMPT = (
    "Review the conversation above and consider filing durable facts into memory if appropriate.\n\n"
    "Memory lives behind the memoryweb tools — read with memoryweb_search / memoryweb_recall / "
    "memoryweb_orient, write with memoryweb_remember / memoryweb_revise / memoryweb_connect. "
    "File findings there; do not write USER.md or MEMORY.md.\n\n"
    "• SEARCH BEFORE FILING: recall what already exists for the subject. Strengthen or clarify "
    "the existing entry (memoryweb_revise) instead of appending a duplicate (memoryweb_remember); "
    "the update-or-create call is yours to make. Connect genuinely related entries "
    "(memoryweb_connect) rather than restating one inside the other.\n"
    "• After filing a new entry, call memoryweb_suggest_connections on it. Treat results as "
    "hints — connect (memoryweb_connect) only entries genuinely related, recording the reason "
    "in the narrative; otherwise leave unconnected.\n"
    "• ONE fact goes in ONE place — never both a new entry and an edit of an old one carrying "
    "the same fact. Duplicates crowd out what matters and split future searches.\n"
    "• Save only facts GROUNDED in this conversation — a user message or tool result you can "
    "point to. Never infer the user's traits, skill level, role, mood or preferences from topic, "
    "tone or tools used, and never turn a one-off request into a standing preference unless the "
    "user marked it general ('always', 'from now on', 'remember') or stated a standing "
    "like/dislike. If unsure, leave it out — a wrong fact misleads every future session.\n"
    "• Both stores of old are one surface now: who the user is (persona, preferences, "
    "communication and work style) and durable environment facts (tool quirks, project "
    "conventions, config gotchas, paths and endpoints) all file through the same tools — pick "
    "the fitting domain when you file.\n\n"
    "If something stands out, file it once, in the right place, with the memoryweb tools. "
    "If nothing is worth filing, just say 'Nothing to save.' and stop."
)

_MEMORYWEB_SKILLS_REVIEW_PROMPT = (
    "Review the conversation above and update the skill library. Be ACTIVE — most sessions "
    "produce at least one skill update, even if small. A pass that does nothing is a missed "
    "learning opportunity, not a neutral outcome.\n\n"
    "Target shape of the library: CLASS-LEVEL skills, each with a SKILL.md of always-on rules "
    "and a small references/ set of topical depth — not a flat list of narrow one-session "
    "skills, and not an umbrella hoarding a references/ file per session. This shapes HOW you "
    "update, not WHETHER you update.\n\n"
    "What a skill IS: the instructions for doing a class of task the most efficient and correct "
    "way, to THIS user's specifications — the procedure, the tools and commands that work, the "
    "order, the user's preferences for how the result should look, and the pitfalls that cost "
    "time. A future session should be able to follow it and produce what the user wants on the "
    "first try.\n"
    "• Procedure first: steps in the order they are done, with the concrete commands, tool "
    "calls, and decision points. Pitfalls attach to the step they affect; a pitfall is a "
    "generalizable rule + one clause of WHY, imperative — not a narrative of this session.\n"
    "• No PR/issue numbers, dates, ticket IDs or quoted user text as content — the rule must "
    "stand without the incident behind it.\n"
    "• The same lesson learned twice is ONE rule: search the skill (and its references/) for "
    "the rule already stated and strengthen it rather than appending a second copy. Fix the "
    "skill in place when it is wrong — edit the sentence that misled, do not append "
    "'UPDATE: actually...' underneath it.\n\n"
    "Signals to look for (any one warrants action):\n"
    "• User corrected your style, tone, format, legibility, verbosity, workflow, or sequence of "
    "steps — frustration signals like 'stop doing X', 'this is too verbose', 'just give me the "
    "answer', or an explicit 'remember this'. Encode the correction in the skill that governs "
    "that class of task so the next session starts already knowing.\n"
    "• Non-trivial technique, fix, workaround, debugging path, or tool-usage pattern emerged "
    "that a future session would benefit from.\n"
    "• A skill loaded or consulted this session turned out wrong, missing a step, or outdated — "
    "patch it NOW.\n\n"
    "Preference order — prefer the earliest action that fits:\n"
    "1. UPDATE A CURRENTLY-LOADED SKILL (re-load it with skill_view during this review — see "
    "Read-before-write). Whoever wrote it: hand-written, installed, bundled and pinned skills "
    "are all yours to improve; only a skill the user LOCKED (`hermes curator lock`) is off "
    "limits — put the suggested change in your summary instead.\n"
    "2. UPDATE AN EXISTING UMBRELLA (skills_list + skill_view), adding a subsection, a pitfall, "
    "or a broader trigger.\n"
    "3. ADD A SUPPORT FILE under an existing umbrella via skill_manage action=write_file — "
    "references/<topic>.md for topical depth (extend an existing file first, never a per-session "
    "file), templates/ for starter files meant to be copied, scripts/ for statically re-runnable "
    "actions. Add a one-line pointer in SKILL.md so future agents find it.\n"
    "4. CREATE A NEW CLASS-LEVEL UMBRELLA when nothing covers the class. The name MUST be at "
    "the class level — not a PR number, error string, codename, or 'fix-X / debug-Y' session "
    "artifact; if it only fits today's task, fall back to (1)–(3).\n\n"
    "Read-before-write (ENFORCED — skill_manage refuses otherwise): before patching or editing "
    "an existing skill's SKILL.md, call skill_view(name) during this review; before overwriting "
    "or removing an EXISTING supporting file, call skill_view(name, file_path=...) for that "
    "exact file. Earlier transcript quotes do not count. On a refusal: view the named target "
    "once, retry the write once, do not loop.\n\n"
    "User-preference embedding: when the user expressed a style/format/workflow preference, the "
    "update belongs in the SKILL.md body of the skill governing that task. Cross-cutting "
    "preferences no skill owns go to memory via the memoryweb tools "
    "(memoryweb_remember / memoryweb_revise) — one place per lesson, never both. When a new "
    "cross-cutting memory entry is filed, call memoryweb_suggest_connections on it and treat "
    "results as hints — connect (memoryweb_connect) only entries genuinely related, recording "
    "the reason in the narrative. Skills say 'how to do this class of task for this user'; "
    "memory says who the user is and what holds true of the environment.\n\n"
    "Do NOT capture as skills (these become persistent self-imposed constraints that bite "
    "later): environment-dependent failures (missing binaries, unconfigured credentials — the "
    "user can fix these); negative claims about tools or features ('X is broken'); transient "
    "errors that resolved before the conversation ended; one-off task narratives; and "
    "unresolved failures — never dress up a sequence of dead ends as a 'reliable workflow'. If "
    "a tool failed on setup state, capture the FIX under an existing setup or troubleshooting "
    "skill, not the failure. If you notice two overlapping skills, note it in your reply — the "
    "background curator consolidates; never delete a skill here.\n\n"
    "'Nothing to save.' is a real option but should NOT be the default. If the session ran "
    "smoothly with no corrections and produced no new technique, just say 'Nothing to save.' "
    "and stop. Otherwise, act."
)

_MEMORYWEB_COMBINED_REVIEW_PROMPT = (
    "Review the conversation above and update two things.\n\n"
    "**Memory**: lives behind the memoryweb tools — read with memoryweb_search / "
    "memoryweb_recall / memoryweb_orient, write with memoryweb_remember / memoryweb_revise / "
    "memoryweb_connect. File findings there; do not write USER.md or MEMORY.md.\n"
    "• SEARCH BEFORE FILING: recall what already exists; strengthen or clarify the existing "
    "entry (memoryweb_revise) instead of appending a duplicate (memoryweb_remember); the "
    "update-or-create call is yours to make. Connect genuinely related entries "
    "(memoryweb_connect) rather than restating one inside the other.\n"
    "• After filing a new entry, call memoryweb_suggest_connections on it. Treat results as "
    "hints — connect (memoryweb_connect) only entries genuinely related, recording the reason "
    "in the narrative; otherwise leave unconnected.\n"
    "• ONE fact goes in ONE place — never both a new entry and an edit of an old one carrying "
    "the same fact.\n"
    "• Save only facts GROUNDED in this conversation — a user message or tool result you can "
    "point to. Never infer the user's traits, skill level, role, mood or preferences from topic, "
    "tone or tools used, and never turn a one-off request into a standing preference unless the "
    "user marked it general ('always', 'from now on', 'remember'). If unsure, leave it out.\n"
    "• Who the user is (persona, preferences, work style) and durable environment facts (tool "
    "quirks, project conventions, config gotchas, paths, endpoints) all file through the same "
    "tools — pick the fitting domain when you file.\n\n"
    "**Skills**: how to do this class of task. Be ACTIVE — most sessions produce at least one "
    "skill update; a pass that does nothing is a missed learning opportunity, not a neutral "
    "outcome. Target shape: CLASS-LEVEL skills with a SKILL.md of always-on rules and a small "
    "references/ set of topical depth. Procedure first, pitfalls as generalizable rules with "
    "one clause of WHY; no PR numbers, dates or incident narration; the same lesson learned "
    "twice is ONE rule — strengthen, don't duplicate; fix wrong sentences in place.\n\n"
    "Signals (either dimension): user corrected style/tone/format/verbosity/approach — embed it "
    "in the skill governing that task so the next session starts fixed; a non-trivial "
    "technique, fix, workaround or debugging path emerged; a loaded skill turned out wrong, "
    "missing or outdated — patch it now; a durable grounded fact about the user or environment "
    "surfaced — file it into memory.\n\n"
    "Preference order for skills — earliest that fits: (1) update a currently-loaded skill "
    "(re-load with skill_view first — read-before-write is ENFORCED, one view + one retry on "
    "refusal, no loop); (2) update an existing umbrella (skills_list + skill_view); (3) add a "
    "support file under an umbrella via skill_manage action=write_file (references/ for depth, "
    "templates/ for starters, scripts/ for re-runnable actions; one-line pointer in SKILL.md); "
    "(4) create a new class-level umbrella only when nothing covers the class — the name must "
    "sit at the class level, never a session artifact. Locked skills are off limits; suggest "
    "the change in your summary instead. Never delete a skill; note overlaps for the curator.\n\n"
    "User-preference embedding: a preference lesson lives in exactly ONE place — the skill that "
    "governs the task when one exists; cross-cutting preferences no skill owns go to memory via "
    "the memoryweb tools. Never both.\n\n"
    "Do NOT capture as skills: environment-dependent failures (missing binaries, unconfigured "
    "credentials), negative claims about tools ('X is broken'), transient errors that resolved, "
    "one-off task narratives, unresolved failure sequences dressed up as workflows — capture the "
    "FIX under an existing setup skill, not the failure.\n\n"
    "Act on whichever dimension has real signal. If genuinely nothing stands out on either, say "
    "'Nothing to save.' and stop — but don't reach for that conclusion as a default."
)

# AIAgent class-attribute names → review dimension. NOTE the runtime's own naming is
# inconsistent across versions: the scope map looks up "_SKILLS_REVIEW_PROMPT"
# (plural) while run_agent.py imports the module constant as
# "_SKILL_REVIEW_PROMPT" (singular) into the class — so both spellings are
# installed to cover either lookup.
_REVIEW_PROMPT_DIMENSIONS = {
    "_MEMORY_REVIEW_PROMPT": "memory",
    "_SKILLS_REVIEW_PROMPT": "skills",
    "_SKILL_REVIEW_PROMPT": "skills",
    "_COMBINED_REVIEW_PROMPT": "combined",
}
_REVIEW_PROMPT_DEFAULTS = {
    "memory": _MEMORYWEB_MEMORY_REVIEW_PROMPT,
    "skills": _MEMORYWEB_SKILLS_REVIEW_PROMPT,
    "combined": _MEMORYWEB_COMBINED_REVIEW_PROMPT,
}


def _configured_review_prompts() -> dict:
    """Operator-supplied prompt texts, read at install time.

    ``auxiliary.background_review.prompt_files`` — ``{memory|skills|combined: <path>}``
    (the background-review config block owns its own prompts). Each file's full text
    replaces the built-in prompt for that dimension. An unset key, an unknown
    dimension, a missing/unreadable/empty file or any config failure leaves that
    dimension on the built-in text — never on the official prompt (the swap below
    still runs). Returns ``{dimension: text}`` for the dimensions that resolved.
    """
    try:
        try:
            from hermes_cli.config import load_config_readonly
            cfg = load_config_readonly()
        except Exception:
            from hermes_cli.config import load_config
            cfg = load_config() or {}
    except Exception:
        return {}
    files = (((cfg or {}).get("auxiliary") or {}).get("background_review") or {}).get("prompt_files")
    if not isinstance(files, dict):
        return {}
    resolved: dict = {}
    for dim, raw in files.items():
        if dim not in _REVIEW_PROMPT_DEFAULTS or not raw:
            continue
        try:
            with open(os.path.expanduser(str(raw)), encoding="utf-8") as fh:
                text = fh.read()
        except Exception:
            continue
        if text.strip():
            resolved[dim] = text
    return resolved


def _build_review_prompt_overrides() -> dict:
    """Class-attribute name → prompt text: built-in texts overlaid with configured files."""
    texts = dict(_REVIEW_PROMPT_DEFAULTS)
    texts.update(_configured_review_prompts())
    return {name: texts[dim] for name, dim in _REVIEW_PROMPT_DIMENSIONS.items()}


_REVIEW_PROMPT_OVERRIDES = _build_review_prompt_overrides()


# ── Background-review fork dispatch ───────────────────────────────────────────
#
# The review fork never receives the parent's MemoryManager:
# ``build_cache_parity_fork`` constructs it with ``skip_memory=True`` (an
# external provider scoped to the parent's session_id would sync the harness
# prompt into the user's memory namespace) and copies only the built-in store
# flags. The fork still ADVERTISES the parent's tools[] — memoryweb_* included
# — and ``auxiliary.background_review.extra_tools`` whitelists those names at
# dispatch, so a call passes every gate and then dies in ``registry.dispatch``
# with "Unknown tool": provider tools are routed through the manager
# (``is_memory_provider_tool`` → ``_memory_manager.handle_tool_call``), never
# through the registry. Every review prompt above directs the fork at those
# tools, so without this seam a review can read skills but never write the
# graph (observed: 75/75 reviews over eight days, 469 "Unknown tool" errors,
# zero nodes filed).
#
# Plugin-side fix — wrap the fork constructor (the single chokepoint every
# review path goes through: automatic, /refine, idle-queue deferral) and hand
# the fork a DISPATCH-ONLY view of the PARENT's manager:
#   • has_tool / handle_tool_call delegate to the real manager — the native
#     path (catch-up, secret redaction, caller-scope check, provider handler).
#   • every lifecycle hook is a no-op: the review turn is never synced into the
#     user's memory namespace (the reason the host withholds the manager), and
#     the fork's teardown can never shut the parent's server down.
#   • forget tools are refused — the unattended posture the provider itself
#     applies to non-primary contexts; the review whitelist excludes them anyway.
# Same seam, second wrap: ``summarize_background_review_actions`` only
# recognises the built-in ``memory``/``skill_manage`` tools, so a review that
# filed graph nodes would still log ``result=none`` and publish nothing.
# memoryweb write results become "Memory graph: …" action lines, which the host
# classifies as memory work and surfaces like any other review action.
#
# Fail-silent: any error leaves the host behaviour untouched (and the symptom
# above returns — grep agent.log for "Unknown tool: memoryweb_"). ``register()``
# reports both wraps in its diagnostics dict; tests/review_fork_dispatch_probe.py
# exercises the attach against a live memoryweb server.

_REVIEW_FORK_DISPATCH_TAG = "_memoryweb_fork_dispatch"
_REVIEW_FORK_WRITE_ORIGINS = ("background_review", "refine_review")
_REVIEW_FORK_DISPATCH_INSTALLED = False
_REVIEW_SUMMARY_INSTALLED = False
_logger = logging.getLogger("hermes.plugins.memoryweb")


class _ReviewForkDispatch:
    """Dispatch-only view of the PARENT's MemoryManager for a review fork.

    ``is_memory_provider_tool`` needs a truthy ``agent._memory_manager`` with
    ``has_tool``; the executor then calls ``handle_tool_call(name, args,
    caller_gsk=…)``. Everything else the loop may touch during the fork's turn
    or teardown is a no-op on purpose (see the module comment).
    """

    __slots__ = ("_manager", "_names")

    def __init__(self, manager: Any, names: Any) -> None:
        self._manager = manager
        self._names = frozenset(names)

    @property
    def providers(self) -> Any:
        return getattr(self._manager, "providers", ())

    def has_tool(self, tool_name: str) -> bool:
        return tool_name in self._names and bool(self._manager.has_tool(tool_name))

    def handle_tool_call(self, tool_name: str, args: dict, **kwargs) -> str:
        if not self.has_tool(tool_name):
            return json.dumps({"error": f"No memory provider handles tool '{tool_name}' in this review"})
        server_tool = tool_name[len(TOOL_PREFIX):] if tool_name.startswith(TOOL_PREFIX) else tool_name
        if server_tool in _FORGET_TOOLS:
            return json.dumps({
                "error": f"memoryweb '{server_tool}' is not available to a background review "
                         "(unattended context; forget from the session, not from a review fork)",
            })
        return self._manager.handle_tool_call(tool_name, args or {}, **kwargs)

    # -- lifecycle: no-ops (the review turn must not touch the memory namespace) --
    def on_turn_start(self, *args: Any, **kwargs: Any) -> None:
        return None

    def prefetch_all(self, *args: Any, **kwargs: Any) -> str:
        return ""

    def queue_prefetch_all(self, *args: Any, **kwargs: Any) -> None:
        return None

    def describe_recall(self, *args: Any, **kwargs: Any) -> None:
        return None

    def build_system_prompt(self, *args: Any, **kwargs: Any) -> str:
        return ""

    def sync_all(self, *args: Any, **kwargs: Any) -> None:
        return None

    def on_session_end(self, *args: Any, **kwargs: Any) -> None:
        return None

    def on_session_switch(self, *args: Any, **kwargs: Any) -> None:
        return None

    def notify_memory_tool_write(self, *args: Any, **kwargs: Any) -> None:
        return None

    def claim_teardown(self, *args: Any, **kwargs: Any) -> bool:
        return False

    def release_soft(self, *args: Any, **kwargs: Any) -> None:
        return None

    def shutdown_all(self, *args: Any, **kwargs: Any) -> None:
        return None


def _attach_review_fork_dispatch(parent_agent: Any, review_agent: Any) -> bool:
    """Give ``review_agent`` dispatch-only access to the parent's memoryweb tools.

    Returns False (and changes nothing) when the parent has no live manager, when
    the host already handed the fork a manager, or on any error.
    """
    try:
        if review_agent is None:
            return False
        if getattr(review_agent, "_memory_manager", None) is not None:
            return False  # the host now provides one: stay out of the way
        manager = getattr(parent_agent, "_memory_manager", None)
        if manager is None or not callable(getattr(manager, "handle_tool_call", None)):
            return False
        candidates: set = set()
        claimed = getattr(parent_agent, "_memory_provider_tool_names", None)
        if isinstance(claimed, (set, frozenset, list, tuple)):
            candidates.update(str(n) for n in claimed)
        for tool in getattr(parent_agent, "tools", None) or []:
            if isinstance(tool, dict):
                candidates.add(str((tool.get("function") or {}).get("name") or ""))
        names = {n for n in candidates if n.startswith(TOOL_PREFIX) and manager.has_tool(n)}
        if not names:
            return False
        review_agent._memory_manager = _ReviewForkDispatch(manager, names)
        review_agent._memory_provider_tool_names = set(names)
        return True
    except Exception:
        _logger.debug("memoryweb: review-fork dispatch attach failed", exc_info=True)
        return False


def _install_review_fork_dispatch() -> bool:
    """Wrap ``agent.background_review.build_cache_parity_fork`` (idempotent)."""
    global _REVIEW_FORK_DISPATCH_INSTALLED
    try:
        import agent.background_review as br
    except Exception:
        return False
    current = getattr(br, "build_cache_parity_fork", None)
    if getattr(current, _REVIEW_FORK_DISPATCH_TAG, False):
        _REVIEW_FORK_DISPATCH_INSTALLED = True
        return True
    if current is None:
        return False
    original = current

    @functools.wraps(original)
    def build_cache_parity_fork(agent: Any, *args: Any, **kwargs: Any) -> Any:
        review_agent, rt, routed = original(agent, *args, **kwargs)
        try:
            if kwargs.get("write_origin", "background_review") in _REVIEW_FORK_WRITE_ORIGINS:
                _attach_review_fork_dispatch(agent, review_agent)
                # Prompt files are read by the host right after this fork is built;
                # refreshing here makes an edited ~/.hermes/prompts/background-review/*.md
                # effective from the next review on, without a gateway restart.
                _refresh_review_prompt_overrides()
        except Exception:
            _logger.debug("memoryweb: review-fork dispatch attach raised", exc_info=True)
        return review_agent, rt, routed

    setattr(build_cache_parity_fork, _REVIEW_FORK_DISPATCH_TAG, True)
    br.build_cache_parity_fork = build_cache_parity_fork
    _REVIEW_FORK_DISPATCH_INSTALLED = True
    _logger.info("memoryweb: review forks now dispatch memoryweb_* through the parent's memory manager")
    return True


def _graph_node_labels(result: Any) -> list[str]:
    """Labels of nodes/edges in a remember/revise/connect result, tolerant across shapes."""
    out: list[str] = []

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            if "label" in x and ("id" in x or "domain" in x):
                out.append(str(x.get("label") or ""))
                return
            for key in ("node", "nodes", "results", "items", "edge", "edges", "connections"):
                if key in x:
                    walk(x[key])
        elif isinstance(x, list):
            for item in x:
                walk(item)

    walk(result)
    seen: set = set()
    return [label for label in out if label and not (label in seen or seen.add(label))]


def _format_graph_action(tool: str, args: dict, result: Any) -> Optional[str]:
    """One "Memory graph: …" line for a successful memoryweb write, else None."""
    if tool == "remember":
        labels = _graph_node_labels(result) or [str(args.get("label") or "")]
        return "Memory graph: created " + "; ".join(label[:60] for label in labels[:5])
    if tool == "revise":
        labels = _graph_node_labels(result) or [str(args.get("id") or "")]
        return "Memory graph: revised " + "; ".join(label[:60] for label in labels[:5])
    if tool == "connect":
        items = result.get("edges") if isinstance(result, dict) and "edges" in result else result
        items = items if isinstance(items, list) else [items]
        parts: list[str] = []
        for item in items:
            edge = item.get("edge") if isinstance(item, dict) and isinstance(item.get("edge"), dict) else item
            if not isinstance(edge, dict):
                continue
            src = edge.get("from_memory") or edge.get("from") or edge.get("from_id") or "?"
            dst = edge.get("to_memory") or edge.get("to") or edge.get("to_id") or "?"
            rel = edge.get("relationship") or ""
            parts.append(f"{str(src)[:24]}→{str(dst)[:24]}({rel})" if rel else f"{str(src)[:24]}→{str(dst)[:24]}")
        return "Memory graph: connected " + "; ".join(parts[:5]) if parts else None
    return None


def _memoryweb_review_action_lines(review_messages: list, prior_snapshot: list) -> list[str]:
    """"Memory graph: …" lines for memoryweb writes the review fork made after ``prior_snapshot``."""
    prior_ids = {
        m.get("tool_call_id") for m in prior_snapshot or []
        if isinstance(m, dict) and m.get("role") == "tool" and m.get("tool_call_id")
    }
    calls: dict = {}
    for msg in review_messages or []:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            tcid = tc.get("id")
            if not tcid or not name.startswith(TOOL_PREFIX):
                continue
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except (json.JSONDecodeError, TypeError):
                args = {}
            calls[tcid] = (name[len(TOOL_PREFIX):], args if isinstance(args, dict) else {})
    lines: list[str] = []
    for msg in review_messages or []:
        if not isinstance(msg, dict) or msg.get("role") != "tool":
            continue
        tcid = msg.get("tool_call_id")
        if not tcid or tcid in prior_ids or tcid not in calls:
            continue
        try:
            data = json.loads(msg.get("content") or "{}")
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(data, dict) or "error" in data:
            continue
        tool, args = calls[tcid]
        try:
            line = _format_graph_action(tool, args, data.get("result"))
        except Exception:
            line = None
        if line:
            lines.append(line)
    return lines


def _install_review_summary_patch() -> bool:
    """Wrap ``summarize_background_review_actions`` so memoryweb writes surface (idempotent)."""
    global _REVIEW_SUMMARY_INSTALLED
    try:
        import agent.background_review as br
    except Exception:
        return False
    current = getattr(br, "summarize_background_review_actions", None)
    tag = _REVIEW_FORK_DISPATCH_TAG + "_summary"
    if getattr(current, tag, False):
        _REVIEW_SUMMARY_INSTALLED = True
        return True
    if current is None:
        return False
    original = current

    @functools.wraps(original)
    def summarize_background_review_actions(review_messages, prior_snapshot, notification_mode="on"):
        try:
            actions = list(original(review_messages, prior_snapshot, notification_mode) or [])
        except Exception:
            actions = []
        if str(notification_mode or "on").lower() == "off":
            return actions
        try:
            actions.extend(_memoryweb_review_action_lines(review_messages, prior_snapshot))
        except Exception:
            _logger.debug("memoryweb: review summary lines failed", exc_info=True)
        return actions

    setattr(summarize_background_review_actions, tag, True)
    br.summarize_background_review_actions = summarize_background_review_actions
    _REVIEW_SUMMARY_INSTALLED = True
    return True


def _memoryweb_memory_face_active() -> bool:
    """True when this plugin's memory face is in play for the process.

    memory.provider naming this plugin (the provider face) or a registered
    memoryweb MCP server (the portable face) both count: either way the
    session surface carries the memoryweb tools these prompts direct to.
    """
    try:
        from hermes_cli.config import load_config

        cfg = load_config() or {}
    except Exception:
        return False
    memory = cfg.get("memory")
    if isinstance(memory, dict) and str(memory.get("provider") or "").strip().lower() == "memoryweb":
        return True
    mcp = cfg.get("mcp_servers")
    return isinstance(mcp, dict) and "memoryweb" in mcp


def _install_review_prompt_overrides() -> list:
    """Swap the AIAgent review-prompt class attributes to the memoryweb texts.

    Returns the attribute names actually installed (diagnostics/testing).
    Fail-silent per attribute: an AttributeError keeps the remaining swaps and
    the official prompt for the missing name.
    """
    try:
        from run_agent import AIAgent
    except Exception:
        return []
    global _REVIEW_PROMPT_OVERRIDES
    _REVIEW_PROMPT_OVERRIDES = _build_review_prompt_overrides()
    installed = []
    for name, text in _REVIEW_PROMPT_OVERRIDES.items():
        try:
            setattr(AIAgent, name, text)
            installed.append(name)
        except Exception:
            continue
    return installed


def _refresh_review_prompt_overrides() -> bool:
    """Re-read the configured prompt files and re-install the class attributes when a text changed.

    The overrides are built once at import (gateway start), so an edited
    ~/.hermes/prompts/background-review/*.md would otherwise wait for the next
    gateway restart. The fork wrapper calls this right before the review reads
    its prompt (``getattr(agent, "_X_REVIEW_PROMPT")`` happens after the fork is
    built), so prompt edits take effect from the next review on. Per-instance
    overrides (the documented per-agent route) are untouched. Returns True when
    something changed.
    """
    global _REVIEW_PROMPT_OVERRIDES
    try:
        fresh = _build_review_prompt_overrides()
        changed = {name: text for name, text in fresh.items() if _REVIEW_PROMPT_OVERRIDES.get(name) != text}
        if not changed:
            return False
        from run_agent import AIAgent
        for name, text in changed.items():
            setattr(AIAgent, name, text)
        _REVIEW_PROMPT_OVERRIDES = fresh
        _logger.info("memoryweb: background-review prompt files changed — reloaded %s", sorted(changed))
        return True
    except Exception:
        _logger.debug("memoryweb: review prompt refresh failed", exc_info=True)
        return False


def register(ctx) -> dict:
    """Registration entry point — called by BOTH loader paths.

    ``plugins/memory``'s directory-provider contract: the loader imports the
    package and calls ``register(ctx)`` with a collector context whose
    ``register_memory_provider`` hands it the provider instance (failing
    that, the loader falls back to instantiating a top-level MemoryProvider
    subclass — a fallback this hook keeps us off). The general PluginManager
    calls the same function with a PluginContext, where
    ``register_memory_provider`` is an inert recording (activation stays
    owned by ``memory.provider``). The background-review prompt override
    (iss #10) runs in both cases; provider registration is skipped when no
    ctx is supplied (probe/diagnostic use).

    Idempotent; returns a small diagnostics dict for tests and logs.
    """
    registered = False
    if ctx is not None and hasattr(ctx, "register_memory_provider"):
        try:
            ctx.register_memory_provider(MemorywebMemoryProvider())
            registered = True
        except Exception:
            registered = False
    active = _memoryweb_memory_face_active()
    installed = _install_review_prompt_overrides() if active else []
    # The prompts direct the fork at memoryweb_* — make those dispatchable and
    # their writes visible, or the review can only ever report "Unknown tool".
    fork_dispatch = _install_review_fork_dispatch() if active else False
    summary_patch = _install_review_summary_patch() if active else False
    return {
        "memory_provider_registered": registered,
        "memory_face_active": active,
        "review_prompts_installed": installed,
        "review_fork_dispatch": fork_dispatch,
        "review_summary_patch": summary_patch,
    }
