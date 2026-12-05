#!/usr/bin/env python3
"""Republish the WAN run's archived tools into a live jurisdiction (by
default ethglobal2026 on Hedera testnet) from one household.

The archive (scripts/s2/archive_tools.py) holds each tool's signed manifest
and its code by digest. The author is part of a manifest, so a tool
republished by another household is a new manifest with a new digest: each
tool is registered again from its code, description, input schema, declared
capabilities and novelty claim, dependencies first, and every old digest in
a composite's code, dependency list and prior art is re-pointed to the new
digest of the same tool name (the latest archived version of each name is
the one republished).

  build    pick the tool set, smoke-run every tool (composites through a
           local stand-in for the daemon's line-framed call protocol), and
           write <work>/toolset.json
  publish  register and publish each tool of toolset.json through a running
           daemon's agent API (an external agent session, staked in the
           given index token), resuming from <work>/republish.json

    python scripts/ethglobal_republish.py build
    python scripts/ethglobal_republish.py publish --api http://127.0.0.1:7953 \\
        --token-address 0x5e16... --out D:/autonet_s3/ethglobal_republish.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

LIBRARY = Path(os.environ.get("WAN_LIBRARY", "D:/autonet_s3/library"))
WORK = Path(os.environ.get("REPUBLISH_WORK", Path(__file__).resolve().parent.parent
                           / "build" / "ethglobal_tools"))

# Same tool under two names: keep the first, drop the second (why).
DUPLICATES = {
    "cron_next_runs": ("cron_next_fires", "same next-N cron expansion; cron_next_fires "
                       "also takes @hourly-style macros"),
    "convert_xml_json": ("xml_to_json", "xml_to_json is a dependency of schedule_xml_plan"),
    "json_structural_diff": ("json_diff_patch", "json_diff_patch is a dependency of "
                             "config_change_gate"),
    "csv_profile": ("profile_csv", "profile_csv builds on convert_csv_json and "
                    "describe_numbers instead of repeating them"),
}

# Declared access corrected to what the code does (the declaration is part
# of what reviewers check): schema_registry keeps its registry in a JSON file
# in the working directory but declared fs: false.
CAPABILITY_FIXES = {
    "schema_registry": {"env": [], "fs": True, "net": False, "spawn": False},
}

SAMPLE_TEXT = ("Dr. Smith met Ms. Jones on 2026-12-04 at 10:30. Email: a@b.com. "
               "The quick brown fox jumps over the lazy dog.")


def load_index() -> list:
    return [json.loads(line) for line in (LIBRARY / "index.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]


def manifest(digest: str) -> dict:
    return json.loads((LIBRARY / "blobs" / digest).read_text(encoding="utf-8"))


def code_of(row: dict) -> str:
    return (LIBRARY / "blobs" / row["code_digest"]).read_text(encoding="utf-8")


# Real inputs for the tools whose schema alone gives no meaningful one
# (composites above all, so their dependency calls run).
SAMPLES = {
    "cashflow_math": {"op": "npv", "rate": 0.08, "cash_flows": [-1000, 300, 400, 500]},
    "chunk_markdown_for_rag": {"markdown": "# Title\n\nSome text here.\n\n## Part\n\nMore text."},
    "json_schema_check": {"schema": {"type": "object", "required": ["a"]}, "instance": {"a": 1}},
    "schema_compat_check": {"old": {"type": "object", "properties": {"a": {"type": "string"}}},
                            "new": {"type": "object", "properties": {"a": {"type": "string"}}}},
    "schema_registry": {"op": "list"},
    "config_change_gate": {"before": {"a": 1}, "after": {"a": 2}},
    "validate_csv_rows": {"text": "a,b\n1,2\n", "schema": {"type": "object"}},
    "review_yaml_config_change": {"before": "a: 1\n", "after": "a: 2\n"},
    "schedule_xml_plan": {"xml": "<plan><task id='a' duration='2'/>"
                                 "<task id='b' duration='1' deps='a'/></plan>"},
    "profile_csv": {"text": "name,age\nann,31\nbob,40\n"},
    "convert_markdown_table": {"markdown": "| a | b |\n|---|---|\n| 1 | 2 |\n"},
    "join_records": {"left": [{"id": 1, "x": "a"}], "right": [{"id": 1, "y": "b"}], "on": "id"},
    "markdown_digest": {"markdown": "# Doc\n\nThe first section has two sentences. It ends here."},
    "compare_groups": {"groups": ["a", "a", "a", "b", "b", "b"], "values": [1, 2, 3, 4, 5, 6]},
    "ticket_resolution_stats": {"items": [{"id": 1, "opened": "2026-12-01", "closed": "2026-12-03"}]},
    "conventional_commits_release": {"commits": ["feat(api): add search", "fix: typo"],
                                     "current_version": "1.0.0"},
    "cron_schedule": {"cron": "0 9 * * 1-5", "after": "2026-12-04T00:00:00Z"},
    "sla_deadlines": {"tickets": [{"id": 1, "opened": "2026-12-04T10:00:00", "sla_hours": 8}]},
    "text_digest": {"text": SAMPLE_TEXT},
    "pii_redact": {"text": SAMPLE_TEXT},
}


def sample_args(schema: dict, name: str = "") -> dict:
    """A trivial input from the schema: required properties only."""
    if name in SAMPLES:
        return SAMPLES[name]
    def value(prop: dict, name: str):
        if "default" in prop:
            return prop["default"]
        if prop.get("enum"):
            return prop["enum"][0]
        t = prop.get("type")
        if isinstance(t, list):
            t = next((x for x in t if x != "null"), "string")
        if t == "integer":
            return 1
        if t == "number":
            return 1.0
        if t == "boolean":
            return False
        if t == "array":
            return []
        if t == "object":
            return {}
        return SAMPLE_TEXT if "text" in name or name in ("input", "content", "document") else "x"
    props = schema.get("properties") or {}
    return {k: value(props.get(k) or {}, k) for k in schema.get("required") or []}


def run_tool(name: str, args: dict, tools: dict, depth: int = 0) -> dict:
    """Run a tool the way the daemon does: args on stdin; a composite asks
    for dependency calls with {"call": digest, "args": ...} lines and gets
    each result back on a line, then ends with {"return": ...}. Old digests
    resolve by name to the republished version."""
    if depth > 6:
        return {"error": "call depth"}
    spec = tools[name]
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(spec["code"])
        path = f.name
    try:
        p = subprocess.Popen([sys.executable, "-I", path], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             encoding="utf-8")
        p.stdin.write(json.dumps(args) + "\n")
        p.stdin.flush()
        if "readline" not in spec["code"]:
            # A plain tool reads its arguments to the end of stdin.
            p.stdin.close()
        out = None
        deadline = time.time() + 30
        while time.time() < deadline:
            line = p.stdout.readline()
            if not line:
                break
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(msg, dict) and "call" in msg:
                dep = spec["dep_by_digest"].get(msg["call"])
                res = (run_tool(dep, msg.get("args") or {}, tools, depth + 1)
                       if dep else {"error": f"unknown dependency {msg['call'][:12]}"})
                # The daemon answers a dependency call as {"result": ...}
                # (or {"error": ...}), as tool_store's composition sandbox.
                if "crash" in res:
                    res = {"error": res["crash"][-300:]}
                elif not (set(res) == {"error"}):
                    res = {"result": res}
                p.stdin.write(json.dumps(res) + "\n")
                p.stdin.flush()
                continue
            out = msg.get("return", msg) if isinstance(msg, dict) else {"value": msg}
            break
        try:
            if not p.stdin.closed:
                p.stdin.close()
        except OSError:
            pass
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
        if out is None:
            return {"crash": (p.stderr.read() or "no output")[-600:]}
        return out if isinstance(out, dict) else {"value": out}
    finally:
        os.unlink(path)


def build() -> int:
    rows = load_index()
    by_digest = {r["digest"]: r for r in rows}
    latest: dict = {}
    for r in rows:
        if r["name"] not in latest or r["block"] > latest[r["name"]]["block"]:
            latest[r["name"]] = r
    dropped = []
    for name, (kept, why) in DUPLICATES.items():
        if name in latest:
            dropped.append({"name": name, "old_digest": latest[name]["digest"],
                            "reason": f"duplicate of {kept}: {why}"})
            del latest[name]

    def name_of(d: str) -> str:
        r = by_digest.get(d)
        if r is None:
            return ""
        n = r["name"]
        return DUPLICATES.get(n, (n,))[0] if n in DUPLICATES else n

    tools = {}
    for name, r in latest.items():
        m = manifest(r["digest"])
        deps = [name_of(d) for d in (m.get("dependencies") or [])]
        if any(not d for d in deps):
            dropped.append({"name": name, "old_digest": r["digest"],
                            "reason": "a dependency is not in the archive"})
            continue
        code = code_of(r)
        # Every archived digest the code names, mapped to its tool name.
        dep_by_digest = {d: name_of(d) for d in by_digest if d in code and name_of(d)}
        novelty = m.get("novelty") or {}
        tools[name] = {
            "name": name, "old_digest": r["digest"], "old_author": r["author"],
            "description": m["description"], "input_schema": m["input_schema"],
            "capabilities": CAPABILITY_FIXES.get(name, m.get("capabilities")), "code": code,
            "deps": deps, "dep_by_digest": dep_by_digest,
            "novelty_statement": novelty.get("statement") or "",
            "prior_art": [name_of(d) for d in novelty.get("prior_art") or [] if name_of(d)],
        }
    # Smoke: every tool on a trivial input; a crash drops it (and what
    # builds on it).
    for name in sorted(tools):
        res = run_tool(name, sample_args(tools[name]["input_schema"], name), tools)
        tools[name]["smoke"] = {k: (str(v)[:200]) for k, v in list(res.items())[:4]}
        print(f"{name:30s} {json.dumps(tools[name]['smoke'])[:150]}")
    broken = {n for n, t in tools.items() if "crash" in t["smoke"]}
    changed = True
    while changed:
        changed = False
        for n, t in tools.items():
            if n not in broken and any(d in broken for d in t["deps"]):
                broken.add(n)
                changed = True
    for n in sorted(broken):
        t = tools.pop(n)
        dropped.append({"name": n, "old_digest": t["old_digest"],
                        "reason": "smoke run crashed: " + t["smoke"].get("crash", "")[-200:]
                        if "crash" in t["smoke"] else "depends on a dropped tool"})
    # Dependencies first.
    order, seen = [], set()

    def visit(n: str) -> None:
        if n in seen:
            return
        seen.add(n)
        for d in tools[n]["deps"]:
            visit(d)
        order.append(n)
    for n in sorted(tools):
        visit(n)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "toolset.json").write_text(json.dumps(
        {"order": order, "tools": tools, "dropped": dropped}, indent=1), encoding="utf-8")
    print(f"\n{len(order)} tools to publish, {len(dropped)} dropped -> {WORK / 'toolset.json'}")
    for d in dropped:
        print(f"  dropped {d['name']}: {d['reason'][:160]}")
    return 0


def _api(method: str, url: str, body=None, token: str = "", timeout: float = 600):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status, raw = r.status, r.read()
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read()
    try:
        return status, json.loads(raw.decode("utf-8", "replace"))
    except json.JSONDecodeError:
        return status, raw.decode("utf-8", "replace")


def publish(api: str, agent_id: str, token_address: str, out: Path) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from nodes.common.library.tool_manifest import (NOVELTY_MAX_STATEMENT,
                                                    states_nothing_comparable)
    spec = json.loads((WORK / "toolset.json").read_text(encoding="utf-8"))
    state_path = WORK / "republish.json"
    state = (json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists()
             else {"agent": None, "tools": {}})
    if not state.get("agent"):
        status, body = _api("POST", f"{api}/agents",
                            {"id": agent_id, "name": agent_id, "harness": "republish-script"})
        if status != 200 or not isinstance(body, dict) or not body.get("token"):
            raise SystemExit(f"POST /agents failed: {status} {body}")
        state["agent"] = {"id": agent_id, "token": body["token"],
                          "address": (body.get("agent") or {}).get("address")}
        state_path.write_text(json.dumps(state, indent=1), encoding="utf-8")
    agent = state["agent"]

    def call(cmd: str, body: dict):
        return _api("POST", f"{api}/agents/{agent['id']}/{cmd}", body, agent["token"])

    tools = spec["tools"]
    new = {n: v["new_digest"] for n, v in state["tools"].items() if v.get("published")}
    for name in spec["order"]:
        if name in new:
            continue
        t = tools[name]
        code = t["code"]
        for old, dep in t["dep_by_digest"].items():
            if dep in new:
                code = code.replace(old, new[dep])
        missing = [d for d in t["deps"] if d not in new]
        if missing:
            print(f"{name}: skipped, dependencies not published: {missing}")
            continue
        prior = [new[p] for p in t["prior_art"] if p in new and p != name]
        statement = t["novelty_statement"] or "Republished from the WAN run's tool library."
        if not prior and not states_nothing_comparable(statement):
            # Its prior art was its own earlier versions or tools this
            # jurisdiction does not hold: the claim must then say so.
            statement = (statement.rstrip() + " In this jurisdiction no comparable "
                         "tool is published yet.")[:NOVELTY_MAX_STATEMENT]
        body = {"name": name, "description": t["description"],
                "input_schema": t["input_schema"], "code": code,
                "dependencies": [new[d] for d in t["deps"]] or None,
                "novelty": {"statement": statement, "prior_art": prior}}
        if t.get("capabilities"):
            body["capabilities"] = t["capabilities"]
        rec = state["tools"].setdefault(name, {"old_digest": t["old_digest"]})
        if not rec.get("digest"):
            status, r = call("register_tool", body)
            digest = (r.get("digest") if isinstance(r, dict) else "") or ""
            if status != 200 or not digest:
                rec["error"] = f"register_tool: {status} {str(r)[:300]}"
                print(f"{name}: {rec['error']}")
                state_path.write_text(json.dumps(state, indent=1), encoding="utf-8")
                continue
            rec["digest"] = digest
            state_path.write_text(json.dumps(state, indent=1), encoding="utf-8")
        status, p = call("publish_tool", {"digest": rec["digest"], "token": token_address})
        if status != 200 or not isinstance(p, dict) or p.get("error"):
            rec["error"] = f"publish_tool: {status} {str(p)[:300]}"
            print(f"{name}: {rec['error']}")
            state_path.write_text(json.dumps(state, indent=1), encoding="utf-8")
            continue
        rec.update(published=True, new_digest=p.get("digest") or rec["digest"],
                   stake=p.get("stake"), error=None)
        new[name] = rec["new_digest"]
        state_path.write_text(json.dumps(state, indent=1), encoding="utf-8")
        print(f"{name}: published {rec['new_digest'][:16]} stake {str(p.get('stake'))[:160]}")
    result = {
        "jurisdiction": "ethglobal2026 (Hedera testnet 296)",
        "publisher": agent.get("address"),
        "published": [{"name": n, "old_digest": v["old_digest"], "new_digest": v["new_digest"],
                       "stake": v.get("stake")}
                      for n, v in state["tools"].items() if v.get("published")],
        "failed": [{"name": n, "old_digest": v["old_digest"], "error": v.get("error")}
                   for n, v in state["tools"].items() if not v.get("published")],
        "dropped": spec["dropped"],
    }
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"{len(result['published'])} published, {len(result['failed'])} failed -> {out}")
    return 0 if not result["failed"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    p = sub.add_parser("publish")
    p.add_argument("--api", required=True, help="the daemon's agent API, e.g. http://127.0.0.1:7953")
    p.add_argument("--agent-id", default="republisher")
    p.add_argument("--token-address", required=True, help="the index token to stake in")
    p.add_argument("--out", default="D:/autonet_s3/ethglobal_republish.json")
    a = ap.parse_args()
    if a.cmd == "build":
        return build()
    return publish(a.api, a.agent_id, a.token_address, Path(a.out))


if __name__ == "__main__":
    sys.exit(main())
