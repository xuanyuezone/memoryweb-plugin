#!/usr/bin/env python3
"""End-to-end probe: background-review forks can dispatch memoryweb_* tools.

    HERMES_HOME=~/.hermes python3 tests/review_fork_dispatch_probe.py

Run inside the official image with the plugin installed under
$HERMES_HOME/plugins/memoryweb and a profile whose config selects the memory
face (memory.provider=memoryweb). Starts ONE real memoryweb stdio server through
the plugin's own provider — no model call, nothing written to the graph.

Proves, against the real runtime:
  1. register(ctx) installs both wraps (fork dispatch + review summary) when
     the memory face is active, and reports them in its diagnostics dict
  2. a fork that went through the attach is routed the way the executor routes
     memory-provider tools (is_memory_provider_tool → manager.handle_tool_call)
  3. a real memoryweb_search through the fork returns a result, not
     "Unknown tool"
  4. forget tools are refused on the fork; the parent keeps them
  5. every lifecycle hook on the fork's view is a no-op (the review turn never
     reaches the memory namespace; teardown cannot shut the parent's server)
  6. the summary wrap turns memoryweb write results into "Memory graph: …"
     lines the host classifies as memory work
"""
import json
import os
import sys

FAILURES = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def main() -> int:
    sys.path.insert(0, os.path.join(os.environ.get("HERMES_HOME", os.path.expanduser("~/.hermes")), "plugins"))
    import memoryweb as mw

    # 1. registration installs the wraps.
    diag = mw.register(None)
    check("memory face detected as active", diag.get("memory_face_active") is True, f"diag={diag}")
    check("review prompts installed", bool(diag.get("review_prompts_installed")))
    check("review_fork_dispatch reported installed", diag.get("review_fork_dispatch") is True)
    check("review_summary_patch reported installed", diag.get("review_summary_patch") is True)

    import agent.background_review as br
    from run_agent import AIAgent
    from agent.memory_manager import MemoryManager
    from agent.inline_tool_executors import is_memory_provider_tool

    check("build_cache_parity_fork is wrapped",
          getattr(br.build_cache_parity_fork, mw._REVIEW_FORK_DISPATCH_TAG, False) is True
          and getattr(br.build_cache_parity_fork, "__wrapped__", None) is not None)
    check("summarize_background_review_actions is wrapped",
          getattr(br.summarize_background_review_actions, mw._REVIEW_FORK_DISPATCH_TAG + "_summary", False) is True)
    again = mw.register(None)
    check("register() is idempotent (second call keeps the same wrap)",
          again.get("review_fork_dispatch") is True
          and getattr(br.build_cache_parity_fork, "__wrapped__", None) is not None)

    # 2c. hot reload of edited prompt files (no gateway restart).
    real_overrides = dict(mw._REVIEW_PROMPT_OVERRIDES)
    check("refresh with unchanged files is a no-op", mw._refresh_review_prompt_overrides() is False)
    stale = dict(real_overrides)
    stale["_SKILL_REVIEW_PROMPT"] = "stale text from before an edit"
    mw._REVIEW_PROMPT_OVERRIDES = stale
    try:
        from run_agent import AIAgent as _AIClass
        _AIClass._SKILL_REVIEW_PROMPT = "stale text from before an edit"
        changed = mw._refresh_review_prompt_overrides()
        check("refresh after an edit re-installs the changed attribute",
              changed is True and _AIClass._SKILL_REVIEW_PROMPT == real_overrides["_SKILL_REVIEW_PROMPT"]
              and mw._REVIEW_PROMPT_OVERRIDES == real_overrides)
    finally:
        mw._REVIEW_PROMPT_OVERRIDES = real_overrides

    # 2b. the wrapper's own flow: original first, then attach for review origins only.
    real_wrapped = br.build_cache_parity_fork
    try:
        def fake_original(agent, task_cfg=None, *, max_iterations, write_origin="background_review"):
            fork = object.__new__(AIAgent)
            fork._fake_parent = agent
            return fork, {}, False

        br.build_cache_parity_fork = fake_original
        check("installer re-wraps when the host function object changed (host update shape)",
              mw._install_review_fork_dispatch() is True
              and getattr(br.build_cache_parity_fork, "__wrapped__", None) is fake_original)

        class _FakeManager:
            providers = ()

            def has_tool(self, name):
                return name.startswith("memoryweb_")

            def handle_tool_call(self, name, args, **kwargs):
                return json.dumps({"result": {}})

        live_parent = object.__new__(AIAgent)
        live_parent._memory_manager = _FakeManager()
        live_parent._memory_provider_tool_names = {"memoryweb_search", "memoryweb_remember"}
        f1, _, _ = br.build_cache_parity_fork(live_parent, {}, max_iterations=1)
        check("wrapper: automatic review fork gets the dispatch view",
              isinstance(getattr(f1, "_memory_manager", None), mw._ReviewForkDispatch))
        f2, _, _ = br.build_cache_parity_fork(live_parent, {}, max_iterations=1, write_origin="refine_review")
        check("wrapper: /refine fork gets the dispatch view too",
              isinstance(getattr(f2, "_memory_manager", None), mw._ReviewForkDispatch))
        f3, _, _ = br.build_cache_parity_fork(live_parent, {}, max_iterations=1, write_origin="btw")
        check("wrapper: non-review forks (/btw, plugin forks) are left alone",
              getattr(f3, "_memory_manager", None) is None)
        f4, _, _ = br.build_cache_parity_fork(object.__new__(AIAgent), {}, max_iterations=1)
        check("wrapper: a parent without a memory manager yields an untouched fork",
              getattr(f4, "_memory_manager", None) is None)
    finally:
        br.build_cache_parity_fork = real_wrapped
    check("real wrap restored", getattr(br.build_cache_parity_fork, "__wrapped__", None) is not fake_original)

    # Real server through the plugin's provider, owned by a real MemoryManager
    # the way the host owns it (add_provider → initialize_all).
    hermes_home = os.environ.get("HERMES_HOME", os.path.expanduser("~/.hermes"))
    provider = mw.MemorywebMemoryProvider()
    manager = MemoryManager()
    manager.add_provider(provider)
    manager.initialize_all("probe-fork-dispatch", hermes_home=hermes_home, platform="local")
    try:
        parent = object.__new__(AIAgent)
        parent._memory_manager = manager
        parent._memory_provider_tool_names = set(manager.get_all_tool_names())
        parent.tools = [{"type": "function", "function": {"name": n}} for n in manager.get_all_tool_names()]

        # Without the attach, the fork is where the host leaves it: no manager.
        bare = object.__new__(AIAgent)
        bare.tools = list(parent.tools)
        bare.valid_tool_names = set(parent._memory_provider_tool_names)
        check("host default: a fork without the attach is NOT routed to the provider",
              is_memory_provider_tool(bare, "memoryweb_search") is False)

        fork = object.__new__(AIAgent)
        check("attach succeeds on a fork of a live parent",
              mw._attach_review_fork_dispatch(parent, fork) is True)
        check("fork is routed to the provider (is_memory_provider_tool)",
              is_memory_provider_tool(fork, "memoryweb_search") is True)
        check("fork view is the dispatch-only shim, not the parent's manager",
              isinstance(fork._memory_manager, mw._ReviewForkDispatch)
              and fork._memory_manager._manager is manager)
        check("re-attach is a no-op once the fork has a manager",
              mw._attach_review_fork_dispatch(parent, fork) is False)

        # 3. real call through the fork → the native manager path → the server.
        reply = fork._memory_manager.handle_tool_call(
            "memoryweb_search", {"query": "memory", "limit": 1}, caller_gsk="")
        data = json.loads(reply)
        check("memoryweb_search through the fork returns a result (no 'Unknown tool')",
              isinstance(data, dict) and "error" not in data and "result" in data,
              f"keys={sorted(data)[:4]}")

        # 4. forget: refused on the fork, kept on the parent.
        refused = json.loads(fork._memory_manager.handle_tool_call("memoryweb_forget", {"id": "x"}))
        check("forget is refused on the fork", "error" in refused and "not available" in refused["error"])
        check("parent still has forget", manager.has_tool("memoryweb_forget") is True)
        unknown = json.loads(fork._memory_manager.handle_tool_call("memoryweb_not_a_tool", {}))
        check("unknown name is refused on the fork", "error" in unknown)

        # 5. lifecycle no-ops.
        view = fork._memory_manager
        check("on_turn_start is a no-op", view.on_turn_start(1, "review", model="m") is None)
        check("prefetch_all returns ''", view.prefetch_all("q", session_id="s") == "")
        check("build_system_prompt returns ''", view.build_system_prompt() == "")
        check("claim_teardown returns False", view.claim_teardown(session_end=True) is False)
        view.shutdown_all()
        check("shutdown_all on the fork leaves the parent's server alive",
              json.loads(fork._memory_manager.handle_tool_call("memoryweb_domains", {})).get("result") is not None)
        check("parent manager untouched", parent._memory_manager is manager)

        # 6. summary lines.
        msgs = [
            {"role": "assistant", "tool_calls": [
                {"id": "c1", "function": {"name": "memoryweb_search", "arguments": "{\"query\": \"x\"}"}},
                {"id": "c2", "function": {"name": "memoryweb_remember", "arguments": json.dumps(
                    {"label": "probe node", "description": "d", "domain": "skills"})}},
                {"id": "c3", "function": {"name": "memoryweb_connect", "arguments": "{\"from_memory\": \"a\", \"to_memory\": \"b\"}"}},
                {"id": "c4", "function": {"name": "memoryweb_forget", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"result": {"nodes": []}})},
            {"role": "tool", "tool_call_id": "c2", "content": json.dumps({"result": {"node": {"id": "n1", "label": "probe node", "domain": "skills"}}})},
            {"role": "tool", "tool_call_id": "c3", "content": json.dumps({"result": {"edge": {"id": "e1", "from_memory": "a", "to_memory": "b", "relationship": "connects_to"}}})},
            {"role": "tool", "tool_call_id": "c4", "content": json.dumps({"error": "refused"})},
        ]
        prior = [{"role": "tool", "tool_call_id": "c1", "content": msgs[1]["content"]}]
        lines = mw._memoryweb_review_action_lines(msgs, prior)
        check("reads and errors produce no line; prior-snapshot results are skipped",
              lines == ["Memory graph: created probe node",
                        "Memory graph: connected a→b(connects_to)"], f"lines={lines}")
        via_wrap = br.summarize_background_review_actions(msgs, [], "on")
        check("installed summary wrap appends the graph lines", via_wrap == [
            "Memory graph: created probe node", "Memory graph: connected a→b(connects_to)"], f"via_wrap={via_wrap}")
        check("host classifier maps the lines to memory work",
              br._classify_review_result(lines) == "memory")
        check("notification_mode=off still yields nothing",
              br.summarize_background_review_actions(msgs, [], "off") == [])
    finally:
        provider.shutdown()

    print("REVIEW-FORK DISPATCH PROBE " + ("GREEN" if not FAILURES else f"RED ({len(FAILURES)} failed)"))
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
