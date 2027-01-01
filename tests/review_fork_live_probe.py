#!/usr/bin/env python3
"""Live check (heavier than review_fork_dispatch_probe.py — builds a REAL AIAgent,
so it loads plugins, skills and a memoryweb server the way a session does; no
model call, nothing written to the graph): the HOST's own fork constructor hands
the review fork the plugin's dispatch view, and a memoryweb_search through that
fork reaches the server. Run after every host update — if the host stops routing
forks through build_cache_parity_fork, this is the probe that says so.

    HERMES_HOME=~/.hermes python3 review_fork_live_probe.py
"""
import json
import os
import sys

HERMES_HOME = os.environ.get("HERMES_HOME", os.path.expanduser("~/.hermes"))
sys.path.insert(0, os.path.join(HERMES_HOME, "plugins"))
# (hermes launcher already puts hermes-agent on sys.path)

import memoryweb as mw  # noqa: E402

from hermes_cli.config import load_config  # noqa: E402

_cfg = load_config() or {}
_mem = _cfg.get("memory")
print("memory.provider:", _mem.get("provider") if isinstance(_mem, dict) else _mem,
      "| HERMES_HOME:", os.environ.get("HERMES_HOME"))
diag = mw.register(None)
print("register diag:", diag)
assert diag.get("review_fork_dispatch") is True, "fork dispatch not installed"

import agent.background_review as br  # noqa: E402
from agent.inline_tool_executors import is_memory_provider_tool  # noqa: E402
from run_agent import AIAgent  # noqa: E402

agent = AIAgent(quiet_mode=True, platform="local")
try:
    print("parent manager:", type(getattr(agent, "_memory_manager", None)).__name__,
          "claimed:", len(getattr(agent, "_memory_provider_tool_names", ()) or ()))
    fork, rt, routed = br.build_cache_parity_fork(agent, None, max_iterations=1)
    try:
        print("fork manager view:", type(getattr(fork, "_memory_manager", None)).__name__)
        print("is_memory_provider_tool(fork, memoryweb_search):", is_memory_provider_tool(fork, "memoryweb_search"))
        print("fork advertises memoryweb_search:", "memoryweb_search" in getattr(fork, "valid_tool_names", ()))
        reply = fork._memory_manager.handle_tool_call("memoryweb_search", {"query": "memory", "limit": 1}, caller_gsk="")
        data = json.loads(reply)
        print("fork memoryweb_search ->", "OK" if "result" in data and "error" not in data else data)
        print("fork forget ->", json.loads(fork._memory_manager.handle_tool_call("memoryweb_forget", {"id": "x"})))
        print("parent forget kept:", agent._memory_manager.has_tool("memoryweb_forget"))
    finally:
        br.release_cache_parity_fork(agent, fork, task="live-probe")
finally:
    try:
        agent.release_clients()
    except Exception as exc:  # noqa: BLE001
        print("release_clients:", exc)
    mm = getattr(agent, "_memory_manager", None)
    if mm is not None:
        try:
            mm.shutdown_all()
        except Exception as exc:  # noqa: BLE001
            print("shutdown_all:", exc)
print("LIVE PROBE DONE")
