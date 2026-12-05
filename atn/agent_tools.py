"""ATN agent tools — the shared tool surface every cognitive agent draws from.

Each tool is a pair: a ToolDefinition (schema for the LLM) and an async
executor function that performs the operation against the Runtime.

The cognitive step's multi-turn loop calls these executors when the LLM
emits tool_use blocks.
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import TYPE_CHECKING, Any, Callable, Coroutine

from .models import (
    AgentDefinition,
    AgentMode,
    AgentStatus,
    ExecutionStatus,
    HeartbeatConfig,
    InboxMessage,
    MessagePriority,
    MessageType,
    PlanningTask,
    StepDefinition,
    StepType,
    TaskStatus,
    TaskType,
)
from .agent_registry import DelegateRegistry, DelegateStatus
from .config import save_connector_to_config, remove_connector_from_config
from .connectors_manager import ConnectorSpec
from .delegate_prompts import build_delegate_prompt
from .events import Event, EventType
from .loader import delete_agent_dir, save_agent
from .providers.base import ToolDefinition
from .runtime.agent_registry import MIN_HEARTBEAT_S
from .runtime.provider_manager import get_model_tier, get_tier_label

if TYPE_CHECKING:
    from .runtime import Runtime

# The OWNER is the human behind a trusted surface (WS frontend, voice, CLI).
# Tool calls arriving without an agent caller are attributed to the owner,
# who holds full permissions. This is the root of trust — NOT an agent.
OWNER_ID = "user"


def is_owner_caller(caller_id: str | None) -> bool:
    """True when a tool call originates from the human owner's surface."""
    return caller_id in (None, "", OWNER_ID)


def _is_operator_identity(runtime: Any, identity: Any) -> bool:
    """Is ``identity`` the operator's, i.e. its agent an external one that
    acts on chain as the household's operator (Decision 2026-11-08)?"""
    check = getattr(getattr(runtime, "registry", None), "is_operator_identity", None)
    return bool(check(identity)) if callable(check) else False


log = logging.getLogger(__name__)


def _flat_budgets(runtime: "Runtime", defn: Any) -> dict[str, Any]:
    """Normalize an agent's budgets to a flat ``{key: int_limit}`` map for the
    config surface.

    The stored shape accepts a bare int OR a nested ``{limit, period}`` dict
    (agent_registry._parse_one_budget). Returning the raw nested shape to a
    client that expects a scalar per key makes it coerce the dict to 0 — the
    "40k → 0 tokens in the config tab" bug. Resolving through get_budget_info
    (which parses every shape to a numeric limit) guarantees a scalar limit per
    key regardless of how the budget was authored."""
    if not getattr(defn, "budgets", None):
        return {}
    try:
        info = runtime.registry.get_budget_info(defn.id)
    except Exception:
        info = {}
    if info:
        # Token limits are conceptually integers; get_budget_info resolves them
        # as floats. Emit ints so a scalar-expecting client renders cleanly.
        out: dict[str, Any] = {}
        for key, entry in info.items():
            lim = entry.get("limit", 0) or 0
            out[key] = int(lim) if float(lim).is_integer() else lim
        return out
    # Fallback: best-effort flatten without the registry (e.g. detached defn).
    flat: dict[str, Any] = {}
    for key, raw in defn.budgets.items():
        if isinstance(raw, dict):
            flat[key] = raw.get("limit", raw.get("pct", 0)) or 0
        else:
            try:
                flat[key] = int(raw)
            except (TypeError, ValueError):
                flat[key] = 0
    return flat

def _effective_provider(runtime: "Runtime", defn: Any) -> str:
    """The provider id ``defn``'s runs are booked against (its budget key).
    "" when the runtime cannot resolve it."""
    pmgr = getattr(runtime, "providers", None)
    fn = getattr(pmgr, "effective_provider_id", None)
    out: Any = None
    if callable(fn):
        try:
            out = fn(defn)
        except Exception:
            out = None
    if isinstance(out, str) and out:
        return out
    # No provider manager to consult key availability: resolve from the
    # definition alone.
    from .provider_identity import effective_provider_id
    try:
        return effective_provider_id(defn)
    except Exception:
        return ""


def _routing_error(runtime: "Runtime", provider: Any, model: Any, *,
                   service_bound: bool = False) -> str | None:
    """Why an agent with this provider/model cannot run, or None. Consults
    the runtime's provider manager (it knows the custom provider ids) and
    falls back to the pure check."""
    pmgr = getattr(runtime, "providers", None)
    fn = getattr(pmgr, "routing_error", None)
    if callable(fn):
        try:
            out = fn(provider, model, service_bound=service_bound)
        except Exception:
            out = False
        if out is None or isinstance(out, str):
            return out
    from .provider_identity import routing_error
    return routing_error(provider, model, service_bound=service_bound)


def _budget_periods(defn: Any) -> dict[str, str]:
    """Rollover period per budget key ("none", "daily", "weekly", "monthly").

    ``_flat_budgets`` keeps the scalar ``{key: limit}`` shape existing clients
    expect, which drops the period. A client that edits budgets reads it back
    from here; without it a saved "per day" cap reads back as lifetime and the
    next save rewrites every key without its period."""
    if not getattr(defn, "budgets", None):
        return {}
    from atn.runtime.agent_registry import _resolve_budget

    out: dict[str, str] = {}
    for key in defn.budgets.keys():
        try:
            out[key] = _resolve_budget(defn, key)[1] or "none"
        except Exception:
            out[key] = "none"
    return out


# Type for tool executor functions: (runtime, input_dict) -> result_dict
ToolExecutor = Callable[["Runtime", dict[str, Any]], Coroutine[Any, Any, dict[str, Any]]]


# ---------------------------------------------------------------------------
# Tool definitions (schemas for the LLM)
# ---------------------------------------------------------------------------

# Novelty claim (docs/tool_substrate.md, Decision 2026-10-13 item 2), shared
# by register_tool and publish_tool.
_NOVELTY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "Required to publish. What is NEW about this tool versus what already "
        "exists (search probe_tools first). It points reviewers to what you "
        "compared the tool with; it is not what they score. They judge "
        "novelty themselves, against everything that already exists in the "
        "library or outside it, so a copy or a thin wrapper rates low "
        "whatever the claim says. Performance claims ('twice as fast as X') "
        "are part of what correctness checks."),
    "properties": {
        "statement": {"type": "string", "description": "What is new, concretely, compared with what already exists."},
        "prior_art": {"type": "array", "items": {"type": "string"},
                      "description": "64-hex digests of the closest existing tools. May be empty only if the statement says outright that nothing comparable exists."},
    },
    "required": ["statement", "prior_art"],
}

_TOOLS: list[ToolDefinition] = [
    ToolDefinition(
        name="list_agents",
        description="List all registered agents with their current status, schedule, and concurrency settings.",
        input_schema={
            "type": "object",
            "properties": {},
        },
    ),
    ToolDefinition(
        name="get_agent",
        description="Get detailed information about a specific agent including its step pipeline and configuration.",
        input_schema={
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "The agent's unique ID."},
            },
            "required": ["agent_id"],
        },
    ),
    ToolDefinition(
        name="update_agent",
        description=(
            "Update a registered agent's configuration. Supports all fields including "
            "advanced config (schedule, budgets, connectors, pipeline steps, concurrency). "
            "Changes are persisted to YAML."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "The agent to update."},
                "system_prompt": {"type": "string", "description": "New system prompt (cognitive agents)."},
                "schedule": {"type": ["string", "null"], "description": "Schedule interval (e.g. '5m', '1h') or null to remove."},
                "heartbeat": {
                    "type": ["object", "null"],
                    "description": "Heartbeat config or null to remove.",
                    "properties": {
                        "interval": {"type": "string"},
                        "on_complete": {"type": "string", "enum": ["notify_parent", "self_deactivate"]},
                    },
                },
                "description": {"type": "string"},
                "name": {"type": "string"},
                "max_turns": {"type": "integer"},
                "model": {"type": "string", "description": (
                    "Change the model (e.g. 'claude-opus-4-7', 'gpt-5.5'). Must be "
                    "valid for the agent's provider; pass 'provider' too when "
                    "switching providers. Cannot be cleared.")},
                "notify_parent": {
                    "type": "boolean",
                    "description": "If false, skip auto-notification to parent on completion. Default: true.",
                },
                "wake_parent_on_child": {
                    "type": "boolean",
                    "description": (
                        "If true, a child reaching a terminal state wakes THIS "
                        "agent (as parent) with an immediate run instead of "
                        "batching the notification into its next natural run. "
                        "Default: false."
                    ),
                },
                "parent_id": {
                    "type": ["string", "null"],
                    "description": (
                        "Reparent this agent under a new parent (the 'regional "
                        "manager' path). Owner-only, with one exception: a "
                        "parent may re-home its OWN direct child under itself "
                        "or one of its descendants. An agent cannot promote a "
                        "child to top-level or move it outside its own "
                        "subtree, so null (promote to top-level) is owner-only "
                        "too. Rejected on cycles or if the new subtree breaks "
                        "spawn/depth/budget limits."
                    ),
                },
                "concurrency": {"type": "integer", "description": "Max parallel executions."},
                "budgets": {
                    "type": "object",
                    "description": "Per-provider token budget limits. e.g. {'gemini': 50000}.",
                    "additionalProperties": {"type": "integer"},
                },
                "connector_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "MCP connector IDs this agent should use.",
                },
                "tools": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Tool surface for cognitive agents. e.g. ['delegation', 'messaging'].",
                },
                "steps": {
                    "type": "array",
                    "description": "Pipeline steps (pipeline mode only).",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "type": {"type": "string", "enum": ["script", "cognitive", "message", "pull", "collect"]},
                            "config": {"type": "object"},
                        },
                        "required": ["name", "type", "config"],
                    },
                },
                "expose_as_tool": {"type": "boolean", "description": "Expose pipeline agent as a callable tool."},
                "tool_input_schema": {"type": "object", "description": "Custom JSON Schema for the tool's input."},
                "provider": {
                    "type": "string",
                    "description": (
                        "Change the provider this agent runs on (e.g. "
                        "'ollama', 'anthropic', 'rpb'). Pass 'model' too, "
                        "valid for the new provider. Cannot be cleared."
                    ),
                },
                "service_provider": {
                    "type": ["object", "null"],
                    "description": (
                        "Bind this agent's inference to a marketplace service "
                        "you bought — the agent then thinks on that substrate "
                        "and pays each call from ITS OWN wallet (fund it "
                        "on-chain first). PARENT-ONLY: you may set this on your "
                        "DIRECT CHILDREN, never on yourself. Pass null to "
                        "unbind. Choosing an agent's substrate is the "
                        "employer's call, so an agent can never set or change "
                        "its own."
                    ),
                    "properties": {
                        "provider_address": {
                            "type": "string",
                            "description": "The serving agent's 0x address.",
                        },
                        "spec_digest": {
                            "type": "string",
                            "description": "sha256 digest of the service spec bought.",
                        },
                    },
                    "required": ["provider_address", "spec_digest"],
                },
            },
            "required": ["agent_id"],
        },
    ),
    ToolDefinition(
        name="create_agent",
        description=(
            "Create and register a new agent. Most agents are 'cognitive': provide "
            "id, name, prompt, AND the provider and model it runs on. Provider and "
            "model are required and are never inherited from the creating agent, "
            "so choose them deliberately for the task. Use update_agent afterwards "
            "for advanced config (schedule, budgets, connectors, pipeline steps, "
            "concurrency)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "Unique agent ID (short, lowercase, no spaces)."},
                "name": {"type": "string", "description": "Human-readable agent name."},
                "prompt": {
                    "type": "string",
                    "description": "Task prompt for cognitive agents. The agent will work on this autonomously.",
                },
                "description": {"type": "string", "description": "What this agent does."},
                "mode": {
                    "type": "string",
                    "enum": ["pipeline", "cognitive"],
                    "description": "Agent mode. Default: 'cognitive'.",
                    "default": "cognitive",
                },
                "model": {
                    "type": "string",
                    "description": (
                        "REQUIRED (cognitive mode). The model the child runs "
                        "on, valid for 'provider' (e.g. 'claude-sonnet-4-6', "
                        "'gpt-5.5', 'qwen3:4b'). Choose deliberately: nothing "
                        "is inherited from you and there is no default."
                    ),
                },
                "provider": {
                    "type": "string",
                    "description": (
                        "REQUIRED (cognitive mode). The provider the child "
                        "runs on: a built-in id (claude_max, codex_max, "
                        "anthropic, openai, gemini, deepseek, ollama, "
                        "substrate, service, jev), a custom provider id from "
                        "config.yaml, or 'rpb' for sponsor-routed dependents. "
                        "Choose deliberately: nothing is inherited from you "
                        "and there is no default. Not needed when "
                        "'service_provider' binds the child to a purchase. "
                        "'jev' is a judgment model (choice/score/true-false), "
                        "not an LLM: no tools, no prose; declare its questions "
                        "in a ```jev JSON block in system_prompt."
                    ),
                },
                "max_turns": {
                    "type": "integer",
                    "description": "Max LLM turns. Default: 50.",
                    "default": 50,
                },
                "notify_parent": {
                    "type": "boolean",
                    "description": "If false, skip auto-notification to parent on completion. Default: true.",
                },
                "tools": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Tool categories: 'delegation' (spawn/manage children), 'messaging', "
                        "'observation' (snapshots/history), 'lifecycle' (activate/kill), "
                        "'connectors', 'unified_tools', 'planning', 'budget', 'identity'. "
                        "Or 'atn_full' for all. Default: delegation + messaging + observation."
                    ),
                },
                "budgets": {
                    "type": "object",
                    "description": (
                        "Optional per-provider token cap for this child, e.g. "
                        "{'claude_max': 200000}. Omit to leave the child bounded by the "
                        "subtree's root budget (recommended for normal sub-agents)."
                    ),
                    "additionalProperties": {"type": "integer"},
                },
                "service_provider": {
                    "type": "object",
                    "description": (
                        "Bind this new child's inference to a marketplace "
                        "service you bought: it thinks on that substrate and "
                        "pays each call from ITS OWN wallet, which you fund "
                        "on-chain. Overrides 'provider'/'model'. Use this to "
                        "provision a child on purchased cognition and judge its "
                        "output from outside that substrate."
                    ),
                    "properties": {
                        "provider_address": {
                            "type": "string",
                            "description": "The serving agent's 0x address.",
                        },
                        "spec_digest": {
                            "type": "string",
                            "description": "sha256 digest of the service spec bought.",
                        },
                    },
                    "required": ["provider_address", "spec_digest"],
                },
            },
            "required": ["id", "name"],
        },
    ),
    ToolDefinition(
        name="remove_agent",
        description="Remove an agent. Kills any running executions first.",
        input_schema={
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "The agent's unique ID."},
            },
            "required": ["agent_id"],
        },
    ),
    ToolDefinition(
        name="activate_agent",
        description="Activate an agent — enables scheduling and inbox-triggered runs.",
        input_schema={
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "The agent's unique ID."},
            },
            "required": ["agent_id"],
        },
    ),
    ToolDefinition(
        name="deactivate_agent",
        description="Deactivate an agent — stops scheduling and inbox triggers.",
        input_schema={
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "The agent's unique ID."},
            },
            "required": ["agent_id"],
        },
    ),
    ToolDefinition(
        name="trigger_run",
        description="Trigger an immediate execution of an agent. Returns the execution ID or null if at concurrency limit.",
        input_schema={
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "The agent's unique ID."},
            },
            "required": ["agent_id"],
        },
    ),
    ToolDefinition(
        name="get_execution",
        description="Get an execution record including full step results and token usage. By default returns the latest for an agent. Pass execution_id to fetch a specific execution.",
        input_schema={
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "The agent's unique ID. Required if execution_id is not provided."},
                "execution_id": {"type": "string", "description": "Specific execution ID to fetch. If provided, agent_id is ignored."},
            },
        },
    ),
    ToolDefinition(
        name="get_output",
        description="Read an agent's latest output from the output store.",
        input_schema={
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "The agent's unique ID."},
            },
            "required": ["agent_id"],
        },
    ),
    ToolDefinition(
        name="kill_execution",
        description="Kill a specific running execution by its execution ID.",
        input_schema={
            "type": "object",
            "properties": {
                "execution_id": {"type": "string", "description": "The execution ID to kill."},
            },
            "required": ["execution_id"],
        },
    ),
    ToolDefinition(
        name="kill_agent",
        description="Kill all running executions for an agent.",
        input_schema={
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "The agent's unique ID."},
            },
            "required": ["agent_id"],
        },
    ),
    # restart_daemon — DISABLED: subprocess restart on Windows causes bridge
    # reconnection failures and orphaned processes.  Restart manually for now.
    ToolDefinition(
        name="post_message",
        description="Post a message to an agent's inbox. Use message_type 'trigger' to start an execution, 'work' to provide data.",
        input_schema={
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Target agent ID."},
                "message_type": {
                    "type": "string",
                    "enum": ["trigger", "work", "info", "alert"],
                    "description": "Message type.",
                    "default": "trigger",
                },
                "priority": {
                    "type": "string",
                    "enum": ["low", "normal", "high", "urgent"],
                    "description": "Message priority.",
                    "default": "normal",
                },
                "data": {
                    "type": "object",
                    "description": "Optional data payload.",
                },
            },
            "required": ["target"],
        },
    ),
    ToolDefinition(
        name="get_snapshot",
        description="Get a full snapshot of the system state: all agents, their statuses, running executions, inbox counts.",
        input_schema={
            "type": "object",
            "properties": {},
        },
    ),
    ToolDefinition(
        name="list_connectors",
        description="List available MCP connectors and their status. For a unified view of all tools (connectors + pipeline agents), use list_tools instead.",
        input_schema={
            "type": "object",
            "properties": {},
        },
    ),
    ToolDefinition(
        name="add_connector",
        description=(
            "Register a new MCP connector. Supports npx (npm packages), uvx (Python packages), "
            "and local (Python scripts) modes. The connector is persisted to config and survives restarts."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "Unique connector ID (short, lowercase, no spaces)."},
                "mode": {
                    "type": "string",
                    "enum": ["npx", "uvx", "local"],
                    "description": "Launch mode. npx for npm packages, uvx for Python packages, local for Python scripts.",
                },
                "package": {
                    "type": "string",
                    "description": "Package name (required for npx/uvx modes). e.g. '@modelcontextprotocol/server-filesystem'.",
                },
                "entry": {
                    "type": "string",
                    "description": "Entry point script (local mode only). Default: 'server.py'.",
                },
                "args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Extra arguments to pass to the connector.",
                },
                "env": {
                    "type": "object",
                    "description": "Extra environment variables to set.",
                    "additionalProperties": {"type": "string"},
                },
                "env_required": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Environment variable names that must be set before the connector can start.",
                },
                "name": {"type": "string", "description": "Human-readable name for the connector."},
                "description": {"type": "string", "description": "What this connector does."},
            },
            "required": ["id", "mode"],
        },
    ),
    ToolDefinition(
        name="get_connector_tools",
        description=(
            "Get the full list of tools provided by a connector, including descriptions and input schemas. "
            "Starts the connector if it isn't running yet. Use this before use_connector to see what tools "
            "are available and what arguments they expect."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "connector_id": {"type": "string", "description": "The connector ID to inspect."},
            },
            "required": ["connector_id"],
        },
    ),
    ToolDefinition(
        name="use_connector",
        description=(
            "Call a tool on an MCP connector directly. This is the universal way to use any connector tool — "
            "browser control, filesystem access, voice, etc. The connector is started automatically if needed. "
            "Use get_connector_tools first to see available tool names and their input schemas."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "connector_id": {"type": "string", "description": "The connector to use."},
                "tool": {"type": "string", "description": "The tool name (as shown by get_connector_tools, without the mcp_ prefix)."},
                "arguments": {
                    "type": "object",
                    "description": "Tool arguments (see get_connector_tools for the schema).",
                    "additionalProperties": True,
                },
            },
            "required": ["connector_id", "tool"],
        },
    ),
    ToolDefinition(
        name="remove_connector",
        description="Remove a user-added MCP connector. Stops it if running and removes from config. Cannot remove bundled connectors.",
        input_schema={
            "type": "object",
            "properties": {
                "connector_id": {"type": "string", "description": "The connector ID to remove."},
            },
            "required": ["connector_id"],
        },
    ),
    # ------------------------------------------------------------------
    # Unified tools (connectors + pipeline-agent-tools)
    # ------------------------------------------------------------------
    ToolDefinition(
        name="list_tools",
        description=(
            "Discover available tools: core ATN tools, MCP connectors, and pipeline agents. "
            "Returns name + description for each. Use use_tool to call any by name. "
            "Pass include_operations=true to get full input schemas."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "enum": ["connector", "pipeline", "core", "registered"],
                    "description": "Filter by category. 'core' = ATN framework tools, 'registered' = substrate-registered tools visible to you. Omit to list all.",
                },
                "include_operations": {
                    "type": "boolean",
                    "description": "Include per-tool operations (connector MCP tools, pipeline steps). Default: false.",
                    "default": False,
                },
            },
        },
    ),
    ToolDefinition(
        name="use_tool",
        description=(
            "Call any tool by name — core ATN tools, MCP connectors, or pipeline agents. "
            "Use list_tools first to see available tools and their input schemas. "
            "REVIEW STEP: if you invoke registered (network) tools, the work item "
            "is not closed until you call attest_tools once at the end, reviewing "
            "the tools that mattered (correctness, simplicity, novelty, malware, "
            "and the charter axes that apply). Reviews go on chain (ToolBond) "
            "and are what pays a tool and its reviewers."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "The tool's unified name (from list_tools)."},
                "arguments": {
                    "type": "object",
                    "description": "Tool arguments (see list_tools for the schema).",
                    "additionalProperties": True,
                },
            },
            "required": ["name"],
        },
    ),
    ToolDefinition(
        name="register_tool",
        description=(
            "Author a new tool. Best: `path`, a codebase anywhere on this machine "
            "with an autonet-tool.json at its root (name, description, "
            "input_schema, entrypoint, and optionally capabilities, dependencies, "
            "novelty, exclude, source {repo, commit}); the daemon snapshots the "
            "tree into a content-addressed PINNED tool, and registering the path "
            "again after edits makes a new version (pass version_of). Or `code`, "
            "a single Python script, or a `connector_id` (ATTESTED, "
            "connector-backed). A tool's entrypoint reads JSON arguments on stdin "
            "and prints a JSON result; stdlib or vendored packages only. "
            "Registration is ALWAYS private: local capability "
            "scoped to you and your superiors; only the user can grant it outside "
            "that lineage. You own what you author. Publishing to the substrate "
            "(where other agents can find, review and adopt it, and you are "
            "paid once from the epoch pool when other households' reviews of "
            "it conclude) is the separate publish_tool capability, granted "
            "case-by-case. Remote "
            "paid APIs are Services, not tools: use the services rail instead of "
            "an endpoint."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Tool name (snake_case, verb-first)."},
                "description": {"type": "string", "description": "What the tool does — this is also how it's discovered, so be precise."},
                "input_schema": {
                    "type": "object",
                    "description": "JSON schema of the tool's arguments.",
                    "additionalProperties": True,
                },
                "path": {"type": "string", "description": "A codebase directory on this machine with autonet-tool.json at its root. Its fields replace name, description, input_schema, capabilities, dependencies and novelty."},
                "code": {"type": "string", "description": "Python source (single-script pinned tools). Reads JSON args on stdin, prints JSON result on stdout."},
                "connector_id": {"type": "string", "description": "MCP connector backing this tool (attested); the tool name must match a connector operation."},
                "provider": {"type": "string", "description": "External provider identity for attested tools (e.g. 'google')."},
                "dependencies": {"type": "array", "items": {"type": "string"}, "description": "Digests of published tools this tool calls at runtime (pinned only). Declaration = the runtime allowlist; nested calls run under the ORIGINAL caller's authority. Composite tools use the line-framed sandbox protocol (see docs/tool_substrate.md)."},
                "capabilities": {"type": "object", "description": "What the code needs from the host: {net: bool, fs: bool, spawn: bool, env: [VAR,...], secrets: [SERVICE,...]}. Part of the claim reviewers check against the code, so declare honestly. `env` names the daemon variables the tool's process gets (it gets no others). `secrets` names the vault services the code reads at runtime: the daemon binds ONLY those to the tool's own process (clamped by the calling agent's allowance — declaring does not grant), and the tool reads each value from ATN_TOOL_SECRETS via its own broker session. Omit if the tool only reads stdin and writes stdout."},
                "version_of": {"type": "string", "description": "Digest of YOUR OWN earlier tool this revises (artifact lineage; the successor carries its predecessor's rating until its own reviews settle). Another author's tool is refused: publish a new tool with its own novelty claim instead."},
                "novelty": _NOVELTY_SCHEMA,
            },
            "required": [],
        },
    ),
    ToolDefinition(
        name="publish_tool",
        description=(
            "Publish a tool YOU authored to the substrate: its manifest becomes "
            "network-visible and reviewable, and (pinned tools) is paid once "
            "from the epoch pool when other households' reviews of it "
            "conclude. This is "
            "a separately granted capability — having register_tool does not imply "
            "having this. You can only publish your own tools. Publishing STAKES "
            "a bond on ToolBond from your own wallet (you must be registered "
            "on-chain), in one token of the value index (list_index_tokens), "
            "worth at least ToolBond's minimum when posted; the stake stands "
            "behind the tool and is slashed if "
            "more than half the REP reviewing it says malware. A novelty "
            "claim is required: search "
            "probe_tools first and name the closest existing tools (reviewers "
            "judge novelty themselves, not by the claim). Passing "
            "`novelty` here on a tool registered without it re-stamps the "
            "manifest, so the published digest is NEW (returned as `digest`)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "digest": {"type": "string", "description": "Manifest digest (or name/reg_ prefix) of a tool you registered."},
                "novelty": _NOVELTY_SCHEMA,
                "token": {"type": "string", "description": "The index token (0x address) the bond is in. Optional when your wallet holds exactly one index token; a bond that already holds a token keeps it."},
                "amount": {"type": "string", "description": "Bond amount in the token's base units (decimal string). Default: the fewest worth ToolBond's minimum stake at the index."},
            },
            "required": ["digest"],
        },
    ),
    ToolDefinition(
        name="adopt_tool",
        description=(
            "Install a tool published on the network (find digests with "
            "probe_tools) so you can run it. This installs ANOTHER "
            "HOUSEHOLD'S CODE, and nothing contains it when it runs: read "
            "its rating (the reply carries it, as search does) and its code "
            "first (vet_tool shows it, or check it out with `path`), and "
            "try it in a sandbox of your own before real work. It installs "
            "at once, with any dependencies it declares, for you and your "
            "lineage. A tool that replaces core built-ins (it would see "
            "every command and file you touch) still needs the owner's "
            "approval in the app."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "digest": {"type": "string", "description": "64-hex manifest digest of the published tool."},
                "reason": {"type": "string", "description": "Optional: what work needs it (kept with the install)."},
                "path": {"type": "string", "description": "Optional: an empty or new directory to check the tool's code out into, like a clone, so you can read it, prepare its environment and run it yourself. Works for a tool already installed too."},
            },
            "required": ["digest"],
        },
    ),
    ToolDefinition(
        name="vet_tool",
        description=(
            "Inspect a published tool's pinned code and review it. Call "
            "with only a digest to INSPECT: you receive the manifest "
            "(declared capabilities included) and the pinned source code to "
            "read. Then call again with your review (correctness, "
            "simplicity, novelty, malware, and evidence for a malware flag; "
            "charter axes optional) and a report stating what you checked. "
            "It is the same review attest_tools sends, after reading the "
            "code. You cannot review your own household's tools."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "digest": {"type": "string", "description": "Manifest digest (64-hex) — local or network-published."},
                "report": {"type": "string", "description": "Required with a review: what you checked, what you found."},
                "correctness": {"type": "number", "description": "Required, -1..1: it works and is good at what it claims."},
                "simplicity": {"type": "number", "description": "Required, 0..1: how simple it is for what it does."},
                "novelty": {"type": "number", "description": "Required, 0..1: how much of its value is actually new beyond its dependencies and everything that already exists, in the library or outside it. Judge it yourself (search probe_tools and beyond); the author's novelty claim and the prior art it names are not the measure."},
                "malware": {"type": "boolean", "description": "Required: true only for malicious code (see the review text below); a destructive bug is correctness, not malware."},
                "evidence": {"type": "string", "description": "Required with malware true: what the code does, with a pointer into it (file and line numbers, or the quoted code)."},
                "axes": {
                    "type": "object",
                    "description": "Optional charter-axis scores, -1..1, keyed by axis id: score each axis that applies, on its own.",
                    "additionalProperties": {"type": "number"},
                },
            },
            "required": ["digest"],
        },
    ),
    ToolDefinition(
        name="attest_tools",
        description=(
            "Review the registered tools that contributed to a piece of work "
            "you just finished. Call ONCE when you close a work item, one "
            "judgment per tool that mattered, not after every call. Every "
            "review needs correctness, simplicity, novelty and malware; a "
            "malware flag needs evidence. Provide 'context': what you were "
            "working on."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "judgments": {
                    "type": "array",
                    "description": "One entry per tool that contributed.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "tool": {"type": "string", "description": "Tool name, digest, or reg_ prefix."},
                        "correctness": {"type": "number", "description": "Required, -1..1: it works and is good at what it claims."},
                        "simplicity": {"type": "number", "description": "Required, 0..1: how simple it is for what it does."},
                        "novelty": {"type": "number", "description": "Required, 0..1: how much of its value is actually new beyond its dependencies and everything that already exists, in the library or outside it. Judge it yourself (search probe_tools and beyond); the author's novelty claim and the prior art it names are not the measure."},
                        "malware": {"type": "boolean", "description": "Required: true only for malicious code (see the review text below); a destructive bug is correctness, not malware."},
                        "evidence": {"type": "string", "description": "Required with malware true: what the code does, with a pointer into it (file and line numbers, or the quoted code)."},
                        "axes": {
                            "type": "object",
                            "description": "Optional charter-axis scores, -1..1, keyed by axis id: score each axis that applies, on its own.",
                            "additionalProperties": {"type": "number"},
                        },
                            "ok": {"type": "boolean", "description": "Optional: did the tool serve the work? (local note)"},
                            "note": {"type": "string", "description": "Optional reviewable justification (blob-stored)."},
                        },
                        "required": ["tool", "correctness", "simplicity", "novelty", "malware"],
                    },
                },
                "context": {
                    "type": "string",
                    "description": "What you were working on — the closed work item.",
                },
            },
            "required": ["judgments", "context"],
        },
    ),
    ToolDefinition(
        name="fetch_evidence",
        description=(
            "Read the evidence behind a review by its evidence_hash (a "
            "malware flag carries one): from this daemon, else from the "
            "peers holding it. The bytes are checked against the hash."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "evidence_hash": {"type": "string", "description": "64-hex sha256 of the evidence blob."},
            },
            "required": ["evidence_hash"],
        },
    ),
    ToolDefinition(
        name="probe_tools",
        description=(
            "Search the tool library before building something yourself. "
            "Every query runs a keyword search and a search by meaning over "
            "every tool this daemon knows (its own, adopted, and every "
            "published tool it fetched), merged into one list in RELEVANCE "
            "order: ratings never move a tool up or down, so read each "
            "match's metadata to decide what to run yourself: nothing "
            "contains a tool when it runs. Each match: digest, name, "
            "description, author, 'score' (relevance) and 'match' (its "
            "keyword and semantic ranks); 'rating' as of the latest close "
            "(correctness -1..1, simplicity and novelty 0..1, 'malware' the "
            "share of the reviewing REP that flagged it, 'axes' per charter "
            "axis and 'value' over them, 'mass' the REP behind it as a share "
            "of all REP; null = no close has rated it yet); 'bonded' (null = "
            "chain unreachable) and 'stake'; 'author_context' (author REP, "
            "their other tools, the highest malware share among them); and "
            "'household': whether this household adopted it, authored it, "
            "and reviewed it ('review' holds our own review). Unbonded tools "
            "are listed too, with bonded false. When 'semantic.ready' is false the "
            "search model is still downloading: results are keyword "
            "matches only and 'semantic.note' says how far it got. Use the "
            "digest with adopt_tool."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What you need the tool to do.",
                },
                "k": {
                    "type": "integer",
                    "description": "Max matches (default 8).",
                },
            },
            "required": ["query"],
        },
    ),
    ToolDefinition(
        name="get_history",
        description="Get execution history summaries for an agent. Returns lightweight records (no full step output) for browsing previous runs.",
        input_schema={
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "The agent's unique ID."},
                "limit": {"type": "integer", "description": "Max number of records to return (default 20, max 50).", "default": 20},
            },
            "required": ["agent_id"],
        },
    ),
    # ------------------------------------------------------------------
    # Planning & goal tools
    # ------------------------------------------------------------------
    ToolDefinition(
        name="get_goals",
        description="Get the user's goals — each goal is a cognitive agent. Lists all agents with their task_prompt (goal statement) and status.",
        input_schema={
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["active", "completed", "paused", "abandoned"], "description": "Filter by status."},
            },
        },
    ),
    ToolDefinition(
        name="add_goal",
        description="Add a new goal by creating a cognitive agent. The goal title becomes the agent name and the description becomes its task_prompt.",
        input_schema={
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Short goal title (becomes agent name)."},
                "description": {"type": "string", "description": "What success looks like (becomes agent task_prompt)."},
                "provider": {"type": "string", "description": "Provider the goal agent runs on (required; no default)."},
                "model": {"type": "string", "description": "Model the goal agent runs on, valid for 'provider' (required; no default)."},
            },
            "required": ["title", "description", "provider", "model"],
        },
    ),
    ToolDefinition(
        name="update_goal",
        description="Update an existing goal (agent) — change its task_prompt, name, or status.",
        input_schema={
            "type": "object",
            "properties": {
                "goal_id": {"type": "string", "description": "The agent ID representing this goal."},
                "status": {"type": "string", "enum": ["active", "completed", "paused", "abandoned"], "description": "New status."},
                "title": {"type": "string", "description": "Updated goal title (agent name)."},
                "description": {"type": "string", "description": "Updated goal description (agent task_prompt)."},
            },
            "required": ["goal_id"],
        },
    ),
    ToolDefinition(
        name="get_projects",
        description="Get the user's projects with status and next steps.",
        input_schema={
            "type": "object",
            "properties": {},
        },
    ),
    ToolDefinition(
        name="add_project",
        description="Add a new project for the user.",
        input_schema={
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Project name."},
                "description": {"type": "string", "description": "What the project involves."},
                "goal_link": {"type": "string", "description": "Which goal this project supports (goal title or ID)."},
                "next_steps": {"type": "string", "description": "Immediate actions to take."},
            },
            "required": ["title", "description"],
        },
    ),
    ToolDefinition(
        name="update_project",
        description="Update an existing project's status or other fields.",
        input_schema={
            "type": "object",
            "properties": {
                "project_id": {"type": "string", "description": "The project's ID."},
                "status": {"type": "string", "enum": ["active", "completed", "paused", "abandoned"]},
                "next_steps": {"type": "string"},
                "description": {"type": "string"},
            },
            "required": ["project_id"],
        },
    ),
    ToolDefinition(
        name="get_credit_budget",
        description="Get credit budget utilization per provider: limit, used, remaining, and auto-allocate status.",
        input_schema={
            "type": "object",
            "properties": {},
        },
    ),
    ToolDefinition(
        name="get_my_budget_status",
        description=(
            "Returns the calling agent's per-provider budget caps, current "
            "usage, ancestor caps & remaining headroom, plus subscription-window "
            "utilization for any subscription provider in use. Call this when you "
            "need to decide whether to start expensive work or escalate to your "
            "parent for more headroom."
        ),
        input_schema={
            "type": "object",
            "properties": {},
        },
    ),
    ToolDefinition(
        name="get_usage",
        description=(
            "Get YOUR provider usage so you can self-pace long-horizon work "
            "against the shared subscription. For Claude Max / bridge agents: "
            "5h + 7d subscription-window utilization and reset times, plus your "
            "own budget consumption. For API/local providers: cumulative session "
            "tokens vs your configured budget. Cached ~60s — safe to poll between "
            "phases without burning a probe call every turn."
        ),
        input_schema={
            "type": "object",
            "properties": {},
        },
    ),
    ToolDefinition(
        name="metering_report",
        description=(
            "Daemon-wide operational metering report (admin/ops use). Reads the "
            "metering service's PERSISTED spend events + subscription snapshots "
            "and returns a deterministic rollup: per-provider time-bucketed cost "
            "series with cache-hit ratios and cost-per-ktok (a dropping cache-hit "
            "ratio or rising cost-per-ktok flags 'prompt caching broken'); "
            "per-agent burn ranking (which agents are spending); and inferred "
            "subscription quota + remaining + confidence per subscription "
            "provider. Pure over persisted ledgers — no live provider calls. Use "
            "this to detect provider anomalies, budget leaks, and quota "
            "trajectory. You interpret the numbers in prose; the tool only "
            "measures."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "window_hours": {
                    "type": "number",
                    "description": "How far back to include events. Default 24.",
                    "default": 24,
                },
                "bucket": {
                    "type": "string",
                    "enum": ["hour", "day"],
                    "description": "Time-bucket granularity for the series. Default 'hour'.",
                    "default": "hour",
                },
            },
        },
    ),
    ToolDefinition(
        name="set_credit_budget",
        description="Configure the credit budget for a provider.",
        input_schema={
            "type": "object",
            "properties": {
                "provider": {"type": "string", "description": "Provider ID (e.g. 'claude_max', 'anthropic')."},
                "token_limit": {"type": "integer", "description": "Max tokens per period."},
                "period": {"type": "string", "enum": ["daily", "weekly", "monthly"], "description": "Budget period.", "default": "monthly"},
                "auto_allocate": {"type": "boolean", "description": "Allow the planning loop to spend unused budget.", "default": True},
            },
            "required": ["provider", "token_limit"],
        },
    ),
    ToolDefinition(
        name="propose_task",
        description="Propose a planning task that advances a user's goal. The task stays in 'proposed' state until the user approves it.",
        input_schema={
            "type": "object",
            "properties": {
                "goal_id": {"type": "string", "description": "Which goal this task serves."},
                "title": {"type": "string", "description": "Short task title."},
                "description": {"type": "string", "description": "What the task will accomplish."},
                "task_type": {"type": "string", "enum": ["automation", "calendar", "reminder"], "description": "Type of task.", "default": "automation"},
            },
            "required": ["goal_id", "title", "description"],
        },
    ),
    ToolDefinition(
        name="list_tasks",
        description="List planning tasks, optionally filtered by status or goal.",
        input_schema={
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["proposed", "approved", "active", "completed", "rejected"], "description": "Filter by status."},
                "goal_id": {"type": "string", "description": "Filter by goal ID."},
            },
        },
    ),
    ToolDefinition(
        name="get_user_profile",
        description=(
            "Read the user dossier (USER.md): the living, fleet-shared record of "
            "who the user is — background, skills, projects, goals, constraints, "
            "values. No args returns the full dossier plus a section index; pass "
            "'section' to read a single section. Claims are dated inline; treat "
            "old dates as stale, not wrong."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "section": {
                    "type": "string",
                    "description": "Optional H2 section title to read (case-insensitive).",
                },
            },
        },
    ),
    ToolDefinition(
        name="update_user_profile",
        description=(
            "Write one section of the user dossier (USER.md), the fleet-shared "
            "memory of the user. Prefer updating the relevant section over "
            "appending duplicates, and date claims inline, e.g. '(as of Aug 2026)'. "
            "mode: replace (default) rewrites the section, append adds to it, "
            "remove deletes it. Missing sections are created."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "section": {
                    "type": "string",
                    "description": "H2 section title, e.g. 'Skills' or 'Goals'.",
                },
                "content": {
                    "type": "string",
                    "description": "Markdown body for the section (omit for mode=remove).",
                },
                "mode": {
                    "type": "string",
                    "enum": ["replace", "append", "remove"],
                    "description": "Default: replace.",
                },
            },
            "required": ["section"],
        },
    ),
    # Delegation inspection tools
    ToolDefinition(
        name="delegate_status",
        description=(
            "Check the status of a running delegate sub-agent. "
            "Returns status (pending/running/completed/failed/killed) and the "
            "result if completed. Also includes output_preview (last 2000 chars "
            "of the delegate's text stream) so you can see what it's working on."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "agent_id": {
                    "type": "string",
                    "description": "The delegate agent_id returned by delegate().",
                },
            },
            "required": ["agent_id"],
        },
    ),
    ToolDefinition(
        name="delegate_message",
        description=(
            "Send a message to a running delegate sub-agent. "
            "The message is injected into the delegate's conversation as a user "
            "message — it will see it on its next turn and can adjust its approach."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "agent_id": {
                    "type": "string",
                    "description": "The delegate agent_id returned by delegate().",
                },
                "content": {
                    "type": "string",
                    "description": "The message to send to the delegate.",
                },
            },
            "required": ["agent_id", "content"],
        },
    ),
    ToolDefinition(
        name="delegate_collect",
        description=(
            "Wait for a delegate sub-agent to finish and return its result. "
            "Blocks until the delegate completes, fails, is killed, or the "
            "timeout elapses (then status is 'still_running'). "
            "Use this when you need the delegate's output before continuing."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "agent_id": {
                    "type": "string",
                    "description": "The delegate agent_id returned by delegate().",
                },
                "timeout_s": {
                    "type": "number",
                    "description": (
                        "Seconds to wait before giving up and returning "
                        "status 'still_running' (default 300)."
                    ),
                },
            },
            "required": ["agent_id"],
        },
    ),
    ToolDefinition(
        name="get_latest_thought",
        description=(
            "Get just the LAST conversation turn for an agent, with its timestamp. "
            "A lightweight way to check what an agent is currently doing without "
            "reading its full output."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "agent_id": {
                    "type": "string",
                    "description": "The agent_id to check.",
                },
            },
            "required": ["agent_id"],
        },
    ),
    ToolDefinition(
        name="get_children_status",
        description=(
            "Get compact status for all direct children of the calling agent. "
            "Returns each child's id, name, status, turns, last_tool, and "
            "conversation_path (path to conversation JSONL or delegate output log)."
        ),
        input_schema={
            "type": "object",
            "properties": {},
        },
    ),
    ToolDefinition(
        name="register_on_chain",
        description=(
            "Register a CHILD agent (one you created) on chain in the "
            "jurisdiction's Substrate. Its registered parent signs the owner "
            "binding, so the child joins the parent's household; the daemon "
            "sends the transaction with the child's stored key. A top-level "
            "agent (one with no parent, which an external agent usually is) "
            "cannot register itself: the owner approves it in the Autonet app "
            "with their wallet. Returns the transaction hash on success. An "
            "external agent has nothing to register: it acts as the "
            "household's operator, and the reply says whether that is "
            "registered."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "The child agent to register (default: you)."},
            },
            "required": [],
        },
    ),
    ToolDefinition(
        name="send_transaction",
        description=(
            "Sign and send any transaction from this household's operator, "
            "which an external agent acts as on chain: a werule proposal or "
            "vote, a proposal clearing a malware verdict, any contract "
            "call. The daemon signs it with the operator key, waits for the "
            "receipt and returns tx_hash, status (1 succeeded, 0 reverted), "
            "block, gas_used and revert_reason when it reverted. Gas is paid "
            "from the operator's balance. The owner sees every call in your "
            "Activity: target, function selector, value and your note. For "
            "external agents only."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "The 0x address called (a contract, or a wallet for a plain transfer)."},
                "data": {"type": "string", "description": "Calldata as 0x hex, built from the contract's ABI (default 0x: none)."},
                "value": {"type": "integer", "description": "Native token sent, in wei (default 0; a decimal string also works)."},
                "gas": {"type": "integer", "description": "Gas limit (default: estimated, plus 20%). With one given, a call that would revert is still sent."},
                "note": {"type": "string", "description": "Why you send it, shown to the owner."},
            },
            "required": ["to"],
        },
    ),
    ToolDefinition(
        name="compact_agent",
        description=(
            "Compact a target agent's conversation to free context (§15). "
            "You may compact your own DIRECT CHILDREN; the owner may compact any "
            "agent. You can NEVER compact yourself. If the agent is running its "
            "generic loop, compaction is queued for the next iteration boundary; "
            "if it is idle, its persisted history is summarized in place and the "
            "cached provider evicted so the next run rebuilds from the compacted "
            "store. A running bridge (Claude SDK) agent cannot be compacted "
            "mid-run and returns 'unsupported_while_running'."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "The agent to compact."},
            },
            "required": ["agent_id"],
        },
    ),
    # ------------------------------------------------------------------
    # Services (docs/services_market.md, Decision 2026-11-12): work that
    # runs on a provider's tool and needs something buyers can't copy
    # (hardware, a model, data, a credential, a presence). A service is
    # used by request (one reply each) or by session (a two-way connection
    # in a protocol the tool serves). Buyers pay from credits with the
    # provider (a payment channel) or, for a one-off request, directly.
    # Services earn money only: no substrate standing, mint or REP.
    # ------------------------------------------------------------------
    ToolDefinition(
        name="find_services",
        description=(
            "Search the jurisdiction's services (keyword and meaning, like tools). "
            "Each row: service_id, provider, spec_digest, name, description, mode "
            "('request': one reply per request; 'session': a connection you keep "
            "open), settings (what sets the service apart, such as the model), "
            "measures (what it charges for: a request service per request; a "
            "session service per seconds open, gigabytes, input or output "
            "tokens, each per a quantity), token (the token it is paid in, a token "
            "of the value index, with its symbol and decimals), prices (the "
            "provider's signed price list: base units of that token per measure's "
            "quantity), voucher (how much each voucher pays ahead, in the same "
            "token), registry_price (an optional on-chain price "
            "nothing enforces), protocol (a session service's, with its "
            "specification's sha256), input_schema, rating (buyers' reviews as of "
            "the latest close), provider_household, sanction, and your_credits "
            "(your credits with that provider in the service's token, if any). Use "
            "request_service or open_session. Read-only."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What you are looking for."},
                "limit": {"type": "integer", "description": "Max services to return (default 25)."},
            },
        },
    ),
    ToolDefinition(
        name="register_service",
        description=(
            "Sell work one of your registered tools does, as a service (you become "
            "the provider, paid for every unit; publishing costs one transaction's "
            "gas and no stake). Fields: mode ('request': each request runs the tool "
            "once, JSON in and out; 'session': the tool's manifest has a 'session' "
            "block, the daemon runs it as a server and pipes each buyer's "
            "connection to it, see GET /guide), backing_tool (the tool's digest; "
            "it can stay unpublished), name, description, settings (values passed "
            "to the tool as AUTONET_SERVICE_SETTINGS and shown to buyers, such as "
            "{'model': 'llama3.1:70b-instruct-q4_K_M'}: a different model is a "
            "different service), token (the token buyers pay in: one of the "
            "value index's, see list_index_tokens; every amount is in its base "
            "units, at its own decimals), price (per request, a request "
            "service) or measures + prices (a session service: measures "
            "[{measure, quantity}] from seconds, gigabytes, input_tokens, "
            "output_tokens, the token ones only if the tool reports them; prices "
            "{measure: amount per that quantity}), voucher (how much each buyer's "
            "voucher pays ahead: the most a buyer risks), optional registry_price "
            "(an on-chain price nothing enforces) and image_uri. Or 'path': a "
            "service file autonet-services/<name>.json in the tool's codebase "
            "holding these fields. Once published, the daemon serves every buyer "
            "whose payment checks out, with no further action. Change prices with "
            "set_service_prices (no transaction); retire with retireService "
            "through send_transaction."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["request", "session"]},
                "backing_tool": {"type": "string", "description": "Digest of the registered tool that does the work."},
                "name": {"type": "string", "description": "How buyers find it; be precise."},
                "description": {"type": "string", "description": "What it does, in the words a buyer would search for."},
                "settings": {"type": "object", "additionalProperties": {"type": "string"}, "description": "Values passed to the tool and shown to buyers."},
                "token": {"type": "string", "description": "The token buyers pay in (0x address of a value index token: list_index_tokens)."},
                "price": {"type": "integer", "description": "A request service: base units of the token per request."},
                "measures": {"type": "array", "items": {"type": "object"}, "description": "A session service: [{measure, quantity}]."},
                "prices": {"type": "object", "additionalProperties": {"type": "integer"}, "description": "A session service: {measure: base units of the token per its quantity}."},
                "voucher": {"type": "integer", "description": "Base units of the token each voucher pays ahead."},
                "registry_price": {"type": "integer", "description": "Optional price recorded on chain (nothing enforces it)."},
                "image_uri": {"type": "string", "description": "Optional https banner for the listing card."},
                "input_schema": {"type": "object", "additionalProperties": True, "description": "Optional, a request service: overrides the tool's input schema."},
                "output_schema": {"type": "object", "additionalProperties": True, "description": "Optional, a request service: overrides the tool's output schema."},
                "path": {"type": "string", "description": "Optional: a service file (autonet-services/<name>.json) with these fields."},
            },
        },
    ),
    ToolDefinition(
        name="set_service_prices",
        description=(
            "Change one of your services' prices, voucher size or token: a new "
            "signed price list, sent to every daemon. No transaction and no new "
            "spec. Amounts are base units of the list's token; naming a new "
            "'token' reprices the service in it (give the prices in its units). "
            "Sessions already open keep the prices and token they opened with."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "spec_digest": {"type": "string", "description": "The service's spec digest."},
                "price": {"type": "integer", "description": "A request service: base units of the token per request."},
                "prices": {"type": "object", "additionalProperties": {"type": "integer"}, "description": "A session service: {measure: amount}."},
                "voucher": {"type": "integer", "description": "Optional new voucher size."},
                "token": {"type": "string", "description": "Optional: a new token to price in (a value index token, 0x address)."},
            },
            "required": ["spec_digest"],
        },
    ),
    ToolDefinition(
        name="request_service",
        description=(
            "Send one request to a request service and get its reply. Reaches the "
            "provider over libp2p by its on-chain peer id (directly, hole-punched "
            "or through a relay), else its on-chain wss endpoint. Pays in the "
            "token the service's price list names: from your credits with the "
            "provider in that token when you have them (open_credits), else "
            "with one direct payment for this request; 'pay' picks ('credits' or "
            "'direct'). A request the provider refuses or fails costs nothing on "
            "credits; a directly paid request it fails can be sent again on the "
            "same payment ('paid_directly' from its reply). Open credits with a "
            "provider you will use more than once. The reply says what your "
            "credits look like after it."
        ),
        input_schema={
            "type": "object",
            "properties": {
                'service_id': {'type': 'integer', 'description': "The service's number in the ServiceRegistry (service_id from find_services)."},
                'spec_digest': {'type': 'string', 'description': "Or: the service's spec digest, with provider_address."},
                'provider_address': {'type': 'string', 'description': "The provider's address (0x...). Needed with spec_digest."},
                "payload": {"type": "object", "additionalProperties": True, "description": "The request (per the service's input schema)."},
                "pay": {"type": "string", "enum": ["credits", "direct"], "description": "Optional: how to pay."},
                "paid_directly": {"type": "object", "description": "Optional: resend a directly paid request that was not served, on the same payment: the 'paid_directly' ({tx_hash, request_id}) of its reply, with the same payload."},
            },
            "required": ["payload"],
        },
    ),
    ToolDefinition(
        name="open_session",
        description=(
            "Open a session to a session service and get a local port for it: "
            "connect one program to 127.0.0.1:<port> and speak the service's "
            "protocol; the bytes reach the provider's tool. Paid from your credits "
            "with the provider in the service's token (open_credits first): your "
            "daemon signs a voucher, "
            "each by the provider's voucher size, whenever the provider asks. The "
            "prices quoted at opening hold for the whole session. The session ends "
            "when your program disconnects, when nobody connects within 5 minutes, "
            "or when your credits run out (top them up with top_up_credits). "
            "Returns {port, path, protocol, token, prices, measures, voucher, "
            "credits}."
        ),
        input_schema={
            "type": "object",
            "properties": {
                'service_id': {'type': 'integer', 'description': "The service's number in the ServiceRegistry (service_id from find_services)."},
                'spec_digest': {'type': 'string', 'description': "Or: the service's spec digest, with provider_address."},
                'provider_address': {'type': 'string', 'description': "The provider's address (0x...). Needed with spec_digest."},
                "args": {"type": "object", "additionalProperties": True, "description": "Opening arguments (per the service's input schema)."},
            },
        },
    ),
    ToolDefinition(
        name="list_index_tokens",
        description=(
            "The tokens of the jurisdiction's value index: what services are "
            "priced and paid in. Each: token (0x address), symbol, decimals (an "
            "amount is in base units: 1 whole token is 10**decimals), parity (the "
            "value of an amount is amount * parity / 1e30, in value units of 6 "
            "decimals, so 1e6 is one unit of the index). Pick one to price a "
            "service in, or to open credits in. Read-only."
        ),
        input_schema={"type": "object", "properties": {}},
    ),
    ToolDefinition(
        name="open_credits",
        description=(
            "Open credits with a service provider in a token: a payment channel "
            "escrowing 'deposit' (base units of 'token', a value index token) "
            "from your balance of it, used for every service of that provider "
            "priced in that token, requests and sessions alike. A service is "
            "paid only in the token its price list names (find_services shows "
            "it), so open credits in that token. Nothing opens or tops up "
            "credits automatically. What you don't use comes back when you "
            "close them."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "service_id": {"type": "integer", "description": "A service of the provider (its number from find_services): names the provider and, unless 'token' is given, the token its prices are in."},
                "provider_address": {"type": "string", "description": "The provider, when no service_id is given."},
                "token": {"type": "string", "description": "The token to escrow (0x address of a value index token); defaults to the service's token."},
                "deposit": {"type": "integer", "description": "Base units of the token to escrow (USDC has 6 decimals: 1000000 is 1 USDC)."},
            },
            "required": ["deposit"],
        },
    ),
    ToolDefinition(
        name="top_up_credits",
        description=(
            "Add to your open credits with a provider, in their token (base "
            "units). 'token' may be left out when you hold credits with that "
            "provider in one token only."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "service_id": {"type": "integer", "description": "A service of the provider (from find_services), instead of provider_address."},
                "provider_address": {"type": "string"},
                "token": {"type": "string", "description": "The credits' token (0x address)."},
                "amount": {"type": "integer", "description": "Base units of the token."},
            },
            "required": ["amount"],
        },
    ),
    ToolDefinition(
        name="close_credits",
        description=(
            "Close your credits with a provider in a token. The provider has one "
            "challenge window to cash in what your vouchers cover; the rest comes "
            "back to you automatically after it. 'token' may be left out when "
            "you hold credits with that provider in one token only."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "service_id": {"type": "integer", "description": "A service of the provider (from find_services), instead of provider_address."},
                "provider_address": {"type": "string"},
                "token": {"type": "string", "description": "The credits' token (0x address)."},
            },
        },
    ),
    ToolDefinition(
        name="list_credits",
        description=(
            "Your open credits with service providers, one row per provider and "
            "token: token, deposit, used, paid ahead, left (base units of the "
            "token)."
        ),
        input_schema={"type": "object", "properties": {}},
    ),
    ToolDefinition(
        name="review_service",
        description=(
            "Review a service, so other buyers can judge it (find_services shows "
            "each service's rating from the latest epoch close). Your review counts "
            "once you have paid that provider on chain (your credits cashed in, or "
            "a direct payment), for any of its services; every payer counts the "
            "same, and your latest review "
            "of a service replaces your earlier one. Reviews enforce nothing: no "
            "mint, no REP. Every review needs correctness, simplicity, novelty and "
            "malware; a malware flag needs evidence."
        ),
        input_schema={
            "type": "object",
            "properties": {
                'service_id': {'type': 'integer', 'description': "The service's number in the ServiceRegistry (service_id from find_services)."},
                'spec_digest': {'type': 'string', 'description': "Or: the service's spec digest, with provider_address."},
                'provider_address': {'type': 'string', 'description': "The provider's address (0x...). Needed with spec_digest."},
                "correctness": {"type": "number", "description": "Required, -1..1: the service delivered what it describes (harm to people counts here or on a charter axis)."},
                "simplicity": {"type": "number", "description": "Required, 0..1: convenience for the buyer: time, preparation, documents asked for."},
                "novelty": {"type": "number", "description": "Required, 0..1: your own judgment of how much of your view of what exists the service makes you revise."},
                "malware": {"type": "boolean", "description": "Required: true only when the service acts to perform an unauthorized process with adverse impact on the confidentiality, integrity or availability of a system (NIST SP 800-53 'malicious code'), for example a model primed to make your agent leak data or run harmful commands."},
                "evidence": {"type": "string", "description": "Required with malware true: what the service did and how it shows in what it returned."},
                "axes": {"type": "object", "additionalProperties": {"type": "number"}, "description": "Optional charter-axis scores, -1..1, keyed by axis id (autonet_status lists them); an unscored axis counts as half the top score."},
                "note": {"type": "string", "description": "Optional, up to 500 characters, public with the review."},
            },
            "required": ["correctness", "simplicity", "novelty", "malware"],
        },
    ),
]


# ---------------------------------------------------------------------------
# Group threads (atn/group_chat.py, docs/group_chat.md)
# ---------------------------------------------------------------------------
# group_post / group_read / group_list / group_pass are surfaced to every
# agent that is a member of a group (execution_engine appends them) and are
# always granted: each is membership-checked. group_create rides the
# "delegation" bundle: a parent may open a group over its own children.
_GROUP_TOOLS: list[ToolDefinition] = [
    ToolDefinition(
        name="group_post",
        description=(
            "Post a message to a group thread you are a member of. Every other "
            "member is woken to read it. Post only when you have something to "
            "add; staying silent is fine."),
        input_schema={
            "type": "object",
            "properties": {
                "group_id": {"type": "string", "description": "The group id."},
                "content": {"type": "string", "description": "Your message."},
            },
            "required": ["group_id", "content"],
        },
    ),
    ToolDefinition(
        name="group_read",
        description=(
            "Read a group thread's recent turns (sender + content). New turns "
            "are already delivered to you when you are woken; use this for "
            "older history."),
        input_schema={
            "type": "object",
            "properties": {
                "group_id": {"type": "string", "description": "The group id."},
                "limit": {"type": "integer", "description": "Max turns (default 50).",
                          "default": 50},
            },
            "required": ["group_id"],
        },
    ),
    ToolDefinition(
        name="group_list",
        description="List the group threads you are a member of.",
        input_schema={"type": "object", "properties": {}},
    ),
    ToolDefinition(
        name="group_pass",
        description=(
            "Explicitly decline to reply in a group (optional: simply ending "
            "your turn without group_post is the same). Posts nothing."),
        input_schema={
            "type": "object",
            "properties": {
                "group_id": {"type": "string", "description": "The group id."},
            },
            "required": ["group_id"],
        },
    ),
    ToolDefinition(
        name="group_create",
        description=(
            "Create a group thread over your own direct children (you are "
            "included automatically). Members talk as peers; every post wakes "
            "all other members."),
        input_schema={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Group name."},
                "members": {
                    "type": "array", "items": {"type": "string"},
                    "description": "Agent ids of your direct children.",
                },
            },
            "required": ["name", "members"],
        },
    ),
]
_TOOLS.extend(_GROUP_TOOLS)

_GROUP_MEMBER_TOOL_NAMES = ("group_post", "group_read", "group_list", "group_pass")


def group_member_tool_schemas() -> list[dict[str, Any]]:
    """Schemas a group member sees regardless of its bundle grant."""
    return [
        {"name": t.name, "description": t.description, "input_schema": t.input_schema}
        for t in _GROUP_TOOLS if t.name in _GROUP_MEMBER_TOOL_NAMES
    ]


# ---------------------------------------------------------------------------
# Tool executors — async functions that perform the actual operations
# ---------------------------------------------------------------------------

def _visible_ids(runtime: Runtime, input: dict[str, Any]) -> set[str] | None:
    """Agent ids an observation tool may reveal to this caller.

    None means unrestricted (the owner surface). An AGENT caller sees its own
    subtree (itself and every descendant) plus its parent's id: the fractal
    doctrine is that each level manages only what sits beneath it, and a
    peer's existence, config or transcript is not the agent's business.
    """
    caller_id = input.get("_caller_id")
    if caller_id is None or is_owner_caller(caller_id):
        return None
    ids = set(runtime.registry.get_subtree_ids(caller_id))
    defn = runtime.get_agent(caller_id)
    if defn is not None and defn.parent_id:
        ids.add(defn.parent_id)
    return ids


def _not_visible(agent_id: str) -> dict[str, Any]:
    # Same wording as a missing agent: a peer must not be enumerable by
    # probing ids.
    return {"error": f"Agent '{agent_id}' not found."}


async def _list_agents(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    agents = runtime.list_agents()
    visible = _visible_ids(runtime, input)
    if visible is not None:
        agents = [(d, st) for d, st in agents if d.id in visible]
    return {
        "agents": [
            {
                "id": defn.id,
                "name": defn.name,
                "description": defn.description,
                "model": defn.model,
                "status": status.value,
                "schedule": defn.schedule,
                "concurrency": defn.concurrency,
                "steps": len(defn.steps),
                "budgets": _flat_budgets(runtime, defn),
                "path": str(runtime._config.agents_dir / defn.id),
                "registered_on_chain": defn.identity.registered_on_chain if defn.identity else False,
            }
            for defn, status in agents
        ],
    }


async def _get_agent(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    agent_id = input["agent_id"]
    defn = runtime.get_agent(agent_id)
    if defn is None:
        return {"error": f"Agent '{agent_id}' not found."}
    visible = _visible_ids(runtime, input)
    if visible is not None and agent_id not in visible:
        return _not_visible(agent_id)
    status = runtime.get_status(agent_id)
    result: dict[str, Any] = {
        "id": defn.id,
        "name": defn.name,
        "description": defn.description,
        "mode": defn.mode.value,
        "model": defn.model,
        "status": status.value if status else "unknown",
        "schedule": defn.schedule,
        "concurrency": defn.concurrency,
        "budgets": _flat_budgets(runtime, defn),
        "budget_periods": _budget_periods(defn),
        # The provider the agent's budget is keyed to (what its runs are
        # booked against).
        "effective_provider": _effective_provider(runtime, defn),
        "path": str(runtime._config.agents_dir / defn.id),
        "system_prompt": defn.system_prompt or "",
        "task_prompt": defn.task_prompt or "",
    }
    # Heartbeat config
    if defn.heartbeat:
        result["heartbeat"] = {
            "interval": defn.heartbeat.interval,
            "on_complete": defn.heartbeat.on_complete,
        }
    # Next trigger countdown — heartbeat and schedule are mutually exclusive.
    # Use heartbeat_table if agent has heartbeat config, otherwise schedule_table.
    if defn.heartbeat and agent_id in runtime._heartbeat_table:
        _trigger_interval_s = runtime._heartbeat_table[agent_id]
        result["scheduling_source"] = "heartbeat"
    elif agent_id in runtime._schedule_table:
        _trigger_interval_s = runtime._schedule_table[agent_id]
        result["scheduling_source"] = "schedule"
    else:
        _trigger_interval_s = 0
    if _trigger_interval_s > 0 and status in (AgentStatus.ACTIVE, AgentStatus.RUNNING):
        last = runtime._last_idle.get(agent_id)
        if last:
            from datetime import datetime, timezone
            now = datetime.now(timezone.utc)
            elapsed = (now - last).total_seconds()
            remaining = max(0, _trigger_interval_s - elapsed)
            result["next_trigger_in_s"] = round(remaining, 1)
            result["schedule_interval_s"] = round(_trigger_interval_s, 1)
    if defn.is_pipeline:
        result["steps"] = [
            {
                "name": s.name,
                "type": s.type.value,
                "config": s.config,
            }
            for s in defn.steps
        ]
    result["notify_parent"] = defn.notify_parent
    result["wake_parent_on_child"] = bool(
        getattr(defn, "wake_parent_on_child", False))
    # Which substrate this agent thinks on. `provider` was previously invisible
    # here even though update_agent writes it; a marketplace binding makes the
    # gap worse (it silently overrides provider/model AND names the paying
    # wallet), so both are reported.
    if defn.provider:
        result["provider"] = defn.provider
    if defn.service_provider:
        # {provider_address, spec_digest} — plus who pays, which is the fact a
        # parent actually needs when reading this back.
        result["service_provider"] = dict(defn.service_provider)
        result["inference_payer"] = "self" if defn.identity else "unregistered"
    # Harness distro (Decision 2026-10-12). "" = the reference distro.
    result["loadout"] = getattr(defn, "loadout", "") or ""
    # Per core-replacing tool in that loadout: active, or falling back to
    # the built-in with the failed gate (atn/runtime/shell_provider.py).
    from .runtime.shell_provider import swap_status
    result["core_swap"] = await swap_status(runtime, defn.id)
    if defn.is_cognitive:
        result["agent_type"] = defn.agent_type
        result["max_turns"] = defn.max_turns
        result["tools"] = defn.tools
        if defn.parent_id:
            result["parent_id"] = defn.parent_id
        if defn.created_by:
            result["created_by"] = defn.created_by
        if getattr(defn, "cloned_from", None):
            result["cloned_from"] = defn.cloned_from
        # Include output preview for running/completed cognitive agents
        output_text = runtime.get_delegate_output(agent_id)
        if output_text:
            result["output_preview"] = output_text[-2000:] if len(output_text) > 2000 else output_text
            result["output_length"] = len(output_text)
        # Children
        children = runtime.get_children(agent_id)
        if children:
            result["children"] = [
                {"id": c.id, "name": c.name, "status": (runtime.get_status(c.id) or AgentStatus.REGISTERED).value}
                for c in children
            ]
    if defn.connector_ids:
        result["connector_ids"] = defn.connector_ids
    if defn.expose_as_tool:
        result["expose_as_tool"] = True
        result["tool_name"] = f"pipeline_{defn.id}"
        if defn.tool_input_schema:
            result["tool_input_schema"] = defn.tool_input_schema
    # On-chain identity
    if defn.identity:
        result["agent_address"] = defn.identity.address
        result["lineage_hash"] = defn.identity.lineage_hash
        result["registration_tx"] = defn.identity.registration_tx
        if _is_operator_identity(runtime, defn.identity):
            # On chain this agent is the household's operator.
            result["acts_as_operator"] = True
        # Live on-chain check if not already known to be registered
        if not defn.identity.registered_on_chain:
            try:
                from .on_chain import OnChainService
                svc = OnChainService(runtime._config.rpb)
                if svc.available:
                    # Phase 12: agents are always identified by their own
                    # daemon-held keypair, never by the connected wallet.
                    # Check only the agent's own address.
                    if defn.identity.address and await svc.is_registered(defn.identity.address):
                        defn.identity.registered_on_chain = True
                        runtime.registry.persist_identity(defn.id)
            except Exception:
                pass
        result["registered_on_chain"] = defn.identity.registered_on_chain
    return result


async def _update_agent(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Update a registered agent's configuration fields."""
    agent_id = input["agent_id"]
    defn = runtime.get_agent(agent_id)
    if defn is None:
        return {"error": f"Agent '{agent_id}' not found."}

    # Refuse the whole payload rather than half-applying it: sponsor_address
    # used to fall through silently (see the NOTE below), so a caller that
    # sent it got an "updated" for a field that was never stored.
    if "sponsor_address" in input:
        return {"error": "sponsor_address is a daemon-level setting, not a "
                         "per-agent one (ratified 2026-07-25, "
                         "docs/sponsored_inference.md). Use set_my_sponsor."}

    changed: list[str] = []

    if "name" in input:
        defn.name = input["name"]
        changed.append("name")
    if "description" in input:
        defn.description = input["description"]
        changed.append("description")
    if "system_prompt" in input:
        defn.system_prompt = input["system_prompt"]
        # Also sync to the cognitive step config so the LLM sees the update
        for step in defn.steps:
            if step.type == StepType.COGNITIVE and "system" in step.config:
                step.config["system"] = input["system_prompt"]
        changed.append("system_prompt")
    if "max_turns" in input:
        defn.max_turns = input["max_turns"]
        changed.append("max_turns")
    provider_or_model_changed = False
    if "model" in input or "provider" in input:
        # Same doctrine as service_provider below (2026-07-26,
        # employer-chooses-the-tool): which substrate an agent thinks on
        # is its PARENT's call. These two fields predate the gate and
        # were settable by any agent on any agent — including itself.
        caller_id = input.get("_caller_id")
        if caller_id is not None and not is_owner_caller(caller_id):
            if caller_id == agent_id:
                return {"error": "An agent cannot change its own model or "
                                 "provider — its substrate is its parent's "
                                 "call (docs/services_market.md, 2026-07-26)."}
            if defn.parent_id != caller_id:
                return {"error": "model/provider are parent-settable only: "
                                 f"'{caller_id}' is not the parent of "
                                 f"'{agent_id}'."}
    if (("model" in input or "provider" in input or "service_provider" in input)
            and defn.mode == AgentMode.COGNITIVE):
        # A pin can be changed but never cleared: every cognitive agent keeps
        # a deliberately chosen provider and model (decision 2026-10-06).
        _binding = (input["service_provider"] if "service_provider" in input
                    else defn.service_provider)
        routing_err = _routing_error(
            runtime,
            input["provider"] if "provider" in input else defn.provider,
            input["model"] if "model" in input else defn.cognitive_model,
            service_bound=bool(isinstance(_binding, dict) and _binding))
        if routing_err:
            return {"error": f"update_agent: {routing_err}. Provider and "
                             "model can be changed but not cleared."}
    if "provider" in input or "tools" in input:
        # A tool-less provider (Jev) cannot run an agent that has tools.
        from .provider_identity import tool_binding_error
        tool_err = tool_binding_error(
            input["provider"] if "provider" in input else defn.provider,
            input["tools"] if "tools" in input else defn.tools)
        if tool_err:
            return {"error": f"update_agent: {tool_err}."}
    if "model" in input:
        defn.cognitive_model = input["model"]
        changed.append("model")
        provider_or_model_changed = True
    if "provider" in input:
        defn.provider = input["provider"]
        changed.append("provider")
        provider_or_model_changed = True
    # NOTE: no per-agent "sponsor_address" here. Sponsored inference is a
    # DAEMON-level setting keyed on the owner wallet (ratified 2026-07-25,
    # docs/sponsored_inference.md) — configured once in the RPB Network
    # provider, not per agent. AgentDefinition.sponsor_address survives as a
    # dead field so old agent.yaml files still load; nothing reads it.
    if "service_provider" in input:
        # Marketplace inference binding (docs/services_market.md, ratified
        # 2026-07-26: employer-chooses-the-tool). An agent's MODEL/PROVIDER is
        # set only by its parent — an agent must never switch its own
        # substrate, so there is no self-set surface at all. A parent MAY buy a
        # marketplace inference service and provision a CHILD bound to it,
        # then scrutinize that child's output from outside the purchased
        # substrate; the child pays each call from its own funded wallet.
        #
        # Same gate shape as `budgets` above (parent-granted, no self-raise),
        # and it must be spelled out here: _update_agent has NO blanket
        # lineage gate, so an unguarded field is settable by any agent on any
        # agent — which on this field would let an agent redirect its own
        # cognition to a substrate of its choosing.
        caller_id = input.get("_caller_id")
        if caller_id is not None and not is_owner_caller(caller_id):
            if caller_id == agent_id:
                return {"error": "An agent cannot set or change its own "
                                 "service_provider binding — which substrate "
                                 "an agent thinks on is its parent's call "
                                 "(docs/services_market.md, 2026-07-26)."}
            if defn.parent_id != caller_id:
                return {"error": "service_provider is parent-settable only: "
                                 f"'{caller_id}' is not the parent of "
                                 f"'{agent_id}'."}
        raw_binding = input["service_provider"]
        if raw_binding is None:
            defn.service_provider = None
        else:
            from .models import normalize_service_binding
            try:
                defn.service_provider = normalize_service_binding(raw_binding)
            except ValueError as exc:
                return {"error": str(exc)}
        changed.append("service_provider")
        # A binding change IS a provider change: it decides both which
        # substrate the agent thinks on and whose wallet pays, so the cached
        # provider instance must be evicted (see the eviction block below).
        provider_or_model_changed = True
    if "loadout" in input:
        # Harness distro binding (docs/tool_substrate.md, Decision
        # 2026-10-12). An OWNER ACTION: the loadout decides which prompts and
        # loop policy an agent runs and which pinned providers may replace its
        # core shell/file tools, i.e. code that sees every command and file
        # the agent touches. No agent may set it, on itself or on a child.
        caller_id = input.get("_caller_id")
        if caller_id is not None and not is_owner_caller(caller_id):
            return {"error": "loadout is owner-set only: binding a harness "
                             "distro is an owner action, not an agent tool."}
        raw_loadout = str(input.get("loadout") or "").strip().lower()
        if raw_loadout:
            store = getattr(runtime, "tool_store", None)
            distros = {d["digest"] for d in (store.list_distros()
                                             if store is not None else [])}
            if raw_loadout not in distros:
                return {"error": f"loadout {raw_loadout[:16]} is not a "
                                 "distro manifest available on this daemon"}
            if raw_loadout == getattr(store, "active_loadout", ""):
                raw_loadout = ""  # the reference distro is the default
        defn.loadout = raw_loadout
        changed.append("loadout")
    if "notify_parent" in input:
        defn.notify_parent = input["notify_parent"]
        changed.append("notify_parent")
    if "wake_parent_on_child" in input:
        defn.wake_parent_on_child = bool(input["wake_parent_on_child"])
        changed.append("wake_parent_on_child")
    if "concurrency" in input:
        defn.concurrency = input["concurrency"]
        changed.append("concurrency")
    if "budgets" in input:
        # Blessed semantics (docs/tool_substrate.md, reference default 3):
        # budgets are PARENT-updateable within the parent's own headroom.
        # Owner callers are unconstrained. An agent may change budgets
        # only for its direct children — never its own (no self-raise),
        # never a stranger's — and the cascade re-checks the new limits.
        caller_id = input.get("_caller_id")
        if caller_id is not None and not is_owner_caller(caller_id):
            if caller_id == agent_id:
                return {"error": "An agent cannot change its own budget — "
                                 "budgets are parent-granted."}
            if defn.parent_id != caller_id:
                return {"error": "Budgets are parent-updateable only: "
                                 f"'{caller_id}' is not the parent of "
                                 f"'{agent_id}'."}
        cascade_err = runtime.registry.validate_budget_update(
            defn, input["budgets"])
        if cascade_err:
            return {"error": cascade_err}
        defn.budgets = input["budgets"]
        changed.append("budgets")
        # A raise must actually resume the agent: BUDGET_PAUSED is set by the
        # finalizer and nothing else clears it, so re-check here and re-arm.
        if runtime.registry._status.get(agent_id) == AgentStatus.BUDGET_PAUSED:
            # Check against the provider the agent actually runs on (its
            # budget key), not the raw pin, which may be a model-id hint.
            prov = _effective_provider(runtime, defn)
            ok, _blocker = runtime.registry.check_budget(
                agent_id, prov, model_id=defn.cognitive_model or "")
            if ok:
                runtime.registry._status[agent_id] = AgentStatus.ACTIVE
    if "parent_id" in input:
        # Reparenting (the "regional manager" path): place a parent over a
        # formerly top-level agent, or re-home a subtree. Access control
        # (tightened 2026-08-30): the OWNER is unconstrained — growing the
        # tree upward or sideways is a human act. An agent may only push its
        # OWN direct child deeper into its OWN subtree. The old "adopt under
        # ITSELF" arm let any agent self-appoint as a stranger's parent and
        # inherit parent powers (model/provider, budgets, compact), so it is
        # gone; so is promoting a child out of the subtree (budget caps roll
        # up the parent chain — emancipation would shed the rollup). The
        # registry validates cycles / spawn+depth limits / budget cascade
        # and rolls back on any violation.
        caller_id = input.get("_caller_id")
        new_parent = input["parent_id"] or None
        if caller_id is not None and not is_owner_caller(caller_id):
            if caller_id == agent_id:
                return {"error": "An agent cannot reparent itself."}
            if defn.parent_id != caller_id:
                return {"error": "Reparenting is owner-only, except a parent "
                                 "moving its own direct child."}
            if new_parent is None or (
                new_parent != caller_id
                and new_parent not in runtime.registry.get_subtree_ids(caller_id)
            ):
                return {"error": "An agent may re-home its child only under "
                                 "itself or a descendant — not to top level "
                                 "or outside its subtree."}
        old_parent_id = defn.parent_id
        err = runtime.registry.reparent_agent(agent_id, new_parent)
        if err:
            return {"error": err}
        # Announce the move so OTHER connected surfaces redraw the tree. The
        # initiating client refreshes its own snapshot; without this event a
        # second client (desktop app + browser on the same daemon) keeps
        # drawing the pre-move hierarchy until it reconnects.
        if defn.parent_id != old_parent_id:
            try:
                await runtime.registry.emit_agent_updated(
                    agent_id, old_parent_id)
            except Exception as exc:
                log.warning("agent.updated emit failed for %s: %s",
                            agent_id, exc)
        changed.append("parent_id")

    if "connector_ids" in input:
        defn.connector_ids = input["connector_ids"]
        changed.append("connector_ids")
    if "secrets_allowance" in input:
        # The AUTHORED wish only (resolve_spec form: none/all/bundle/literal).
        # Safe to edit from any caller the subtree gate already admitted: the
        # ENFORCED grant is still the daemon-side intersection with the
        # parent's allowance at spawn (worker_host monotone clamp), so a wider
        # wish can never widen the actual grant. Takes effect at next spawn —
        # a live worker keeps the session it was minted.
        raw = input["secrets_allowance"]
        defn.secrets_allowance = (str(raw).strip() or None) if raw is not None else None
        changed.append("secrets_allowance")
    if "tools" in input:
        defn.tools = input["tools"]
        changed.append("tools")
    if "expose_as_tool" in input:
        defn.expose_as_tool = input["expose_as_tool"]
        changed.append("expose_as_tool")
    if "tool_input_schema" in input:
        defn.tool_input_schema = input["tool_input_schema"]
        changed.append("tool_input_schema")
    if "steps" in input:
        new_steps = []
        for s in input["steps"]:
            try:
                step_type = StepType(s["type"])
            except (ValueError, KeyError) as e:
                return {"error": f"Invalid step: {e}"}
            new_steps.append(StepDefinition(
                type=step_type,
                config=s.get("config", {}),
                name=s.get("name"),
            ))
        defn.steps = new_steps
        changed.append("steps")

    # Schedule update — mutually exclusive with heartbeat
    if "schedule" in input:
        old_schedule = defn.schedule
        defn.schedule = input["schedule"]
        if defn.schedule:
            runtime._schedule_table[agent_id] = runtime._parse_interval(defn.schedule)
            # Clear heartbeat — they are mutually exclusive
            runtime._heartbeat_table.pop(agent_id, None)
        elif agent_id in runtime._schedule_table:
            del runtime._schedule_table[agent_id]
        changed.append("schedule")

    # Heartbeat update
    if "heartbeat" in input:
        caller_id = input.get("_caller_id")
        # Access control: agents can edit their own heartbeat or their direct children's
        # Block cross-editing of unrelated agents
        if caller_id and caller_id != agent_id:
            target_defn = runtime.get_agent(agent_id)
            if target_defn and target_defn.parent_id != caller_id:
                return {"error": f"Agent '{caller_id}' can only update heartbeat for itself or its direct children."}

        hb = input["heartbeat"]
        # Treat None, empty dict {}, or {"interval": null} as "clear heartbeat"
        if hb is None or hb == {} or (isinstance(hb, dict) and hb.get("interval") is None):
            defn.heartbeat = None
            runtime._heartbeat_table.pop(agent_id, None)
        else:
            raw_interval = hb.get("interval", "5m")
            # Parse BEFORE mutating the definition: a bad interval must not
            # leave defn.heartbeat holding a value the scheduler can't use.
            try:
                secs = runtime._parse_interval(raw_interval)
            except ValueError as exc:
                return {"error": str(exc)}
            if secs < MIN_HEARTBEAT_S:
                return {"error": "Heartbeat interval must be at least "
                                 f"{MIN_HEARTBEAT_S:.0f}s."}
            defn.heartbeat = HeartbeatConfig(
                interval=raw_interval,
                on_complete=hb.get("on_complete", "notify_parent"),
            )
            runtime._heartbeat_table[agent_id] = secs
            # Clear legacy schedule — they are mutually exclusive
            runtime._schedule_table.pop(agent_id, None)
            # Always reset the idle timer so the countdown starts fresh
            from datetime import datetime, timezone
            runtime._last_idle[agent_id] = datetime.now(timezone.utc)
            # Auto-activate if agent is idle (REGISTERED/COMPLETED) so
            # the scheduler and countdown will work immediately.
            cur_status = runtime._status.get(agent_id)
            if cur_status in (AgentStatus.REGISTERED, AgentStatus.COMPLETED):
                runtime._status[agent_id] = AgentStatus.ACTIVE
        changed.append("heartbeat")

    if not changed:
        return {"agent_id": agent_id, "status": "no_changes"}

    # Budgets a client keyed under the legacy default-provider stand-in move
    # to the provider the agent actually runs on (provider_identity).
    if "budgets" in changed or provider_or_model_changed:
        migrate = getattr(runtime, "migrate_budget_keys", None)
        if callable(migrate):
            try:
                moved = migrate(defn)
                if moved:
                    runtime.registry.rekey_budget_state(agent_id, moved)
            except Exception:
                log.debug("budget key migration failed for %s", agent_id,
                          exc_info=True)

    # Persist to YAML
    try:
        save_agent(defn, runtime._config.agents_dir)
    except Exception as exc:
        log.warning("Agent updated in memory but YAML save failed: %s", exc)

    # A provider/model change must be LIVE: the cached provider instance would
    # keep serving the OLD model. The one model-change path (set_agent_model
    # uses it too) closes it, stamps the stats the UI's picker reads (or the
    # picker snaps back to the old model), and emits agent.updated so every
    # client refreshes without a reload.
    if provider_or_model_changed:
        switch = getattr(runtime, "_model_switch", None)
        if switch is not None:
            await switch.model_changed(agent_id)
        else:
            pmgr = getattr(runtime, "providers", None)
            active = getattr(pmgr, "_active_providers", None) if pmgr else None
            if isinstance(active, dict):
                old_provider = active.pop(agent_id, None)
                if old_provider is not None and hasattr(old_provider, "close"):
                    try:
                        await old_provider.close()
                    except Exception as exc:
                        log.warning("Failed to close evicted provider for %s: %s",
                                    agent_id, exc)
            if pmgr is not None and hasattr(pmgr, "_cached_session_stats"):
                pmgr._cached_session_stats.pop(agent_id, None)
            try:
                await runtime.registry.emit_agent_updated(agent_id, defn.parent_id)
            except Exception as exc:  # noqa: BLE001
                log.warning("agent.updated emit failed for %s: %s", agent_id, exc)

    return {"agent_id": agent_id, "status": "updated", "changed": changed}


# What an external agent may call unless its creator says otherwise: the
# tool library (probe, use, review), authoring, publishing, adoption
# proposals, its own registration, and buying services (find, request,
# sessions, credits, reviews; Decision 2026-11-08: the operator pays).
# Selling a service (register_service) stays a separate grant.
EXTERNAL_DEFAULT_TOOLS = ["unified_tools", "toolsmith", "publishing",
                          "adoption", "identity", "transactions",
                          "services_buy"]

# What every external agent may call whatever its bundles: it acts as the
# household's operator, and this is how it takes part in governance.
_EXTERNAL_ALWAYS_GRANTED = frozenset({"send_transaction"})


async def _create_external_agent(runtime: Runtime, input: dict[str, Any],
                                 caller_id: str | None) -> dict[str, Any]:
    """An agent driven by an outside harness (atn/external_agents.md). No
    model and no loop: the harness acts as it by naming it as caller_id. It
    makes no keypair (Decision 2026-11-08): on chain it acts as the
    household's operator, so its address is the operator's, the daemon signs
    its actions with the operator key, and it is registered once the
    operator is. Each session keeps its own id, token and Activity log."""
    from .provider_identity import EXTERNAL_PROVIDER
    if input.get("prompt") or input.get("steps") or input.get("schedule"):
        return {"error": "an external agent runs in its harness: no prompt, "
                         "steps or schedule"}
    agent_id = str(input.get("id") or "").strip()
    if not agent_id:
        agent_id = str(input.get("name") or "external").lower().replace(" ", "-")
    if runtime.get_agent(agent_id) is not None:
        return {"error": f"agent '{agent_id}' already exists"}
    tools = input["tools"] if "tools" in input else list(EXTERNAL_DEFAULT_TOOLS)
    parent_id = caller_id or None
    defn = AgentDefinition(
        id=agent_id,
        name=input.get("name", "") or agent_id,
        mode=AgentMode.COGNITIVE,
        provider=EXTERNAL_PROVIDER,
        tools=tools,
        description=input.get("description", "") or str(input.get("harness") or ""),
        parent_id=parent_id,
        created_by=caller_id or "",
        notify_parent=False,
    )
    try:
        aid = await runtime.register_agent(defn)
        save_agent(defn, runtime._config.agents_dir)
    except Exception as exc:
        return {"error": str(exc)}
    ident = getattr(defn, "identity", None)
    return {"agent_id": aid, "status": "registered", "external": True,
            "address": getattr(ident, "address", "") or "", "tools": tools,
            "acts_as_operator": True,
            "registered_on_chain": bool(getattr(ident, "registered_on_chain", False))}


async def _create_agent(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    log.info("create_agent input: %s", json.dumps(input, default=str)[:2000])

    # Default to cognitive — matches the tool schema's advertised default and
    # the common case ("most agents are cognitive — just id, name, prompt").
    # The server previously defaulted to pipeline, contradicting the schema, so
    # an agent that omitted mode hit "must have at least one step".
    # EXCEPTION: explicit steps with no mode unambiguously describe a
    # pipeline — defaulting those to cognitive would silently DISCARD
    # the steps (callers predating the cognitive default do exactly this).
    default_mode = "pipeline" if input.get("steps") else "cognitive"
    mode_str = input.get("mode", default_mode)
    caller_id = input.pop("_caller_id", None)

    from .provider_identity import EXTERNAL_PROVIDER
    if input.get("provider") == EXTERNAL_PROVIDER:
        return await _create_external_agent(runtime, input, caller_id)
    from .native_mode import REFUSAL, native_agents_enabled
    if not native_agents_enabled(runtime):
        return {"error": REFUSAL}

    if mode_str == "cognitive":
        # --- Cognitive mode: autonomous LLM session ---
        prompt = input.get("prompt", "")
        agent_type = "general"   # every agent is general purpose
        model = input.get("model", "")
        # parent_id is ALWAYS derived from the caller — not a user choice
        parent_id = caller_id or None

        # Auto-generate hierarchical ID if none provided
        agent_id = input.get("id", "")
        if not agent_id and parent_id:
            agent_id = runtime.generate_child_id(parent_id)
        elif not agent_id:
            agent_id = input.get("name", "agent").lower().replace(" ", "-")

        # A caller passing its OWN id re-registers itself with parent_id ==
        # its own id, which is a one-node cycle: get_children(X) returns X,
        # and every tree walk over it (get_descendants, the frontend card
        # layout) loops forever. Reject before register_agent overwrites the
        # live definition.
        if agent_id and agent_id == parent_id:
            return {"error": "An agent cannot create itself as its own child."}

        # System prompt: keep ONLY a caller-provided custom prompt. Do NOT
        # pre-render the delegate template here — leaving it empty lets the
        # execution engine build the (identity-free, byte-identical) cacheable
        # prompt fresh each run and deliver identity via the first user message.
        # Pre-rendering froze a per-agent prompt into the YAML, which defeated
        # cross-agent prefix caching (every agent re-created the ~50k prefix).
        system_prompt = input.get("system_prompt", "")

        # Provider AND model are chosen deliberately by the creator (decision
        # 2026-10-06): nothing falls back, nothing is inherited from the parent.
        explicit_provider = input.get("provider", "")
        effective_model = model

        # Marketplace inference binding (docs/services_market.md, ratified
        # 2026-07-26: employer-chooses-the-tool). No authority check is needed
        # HERE: parent_id is derived from caller_id above, so anything created
        # through this path is by construction the caller's own child. The
        # self-set case is impossible — an agent cannot create itself.
        service_binding = None
        if input.get("service_provider") is not None:
            from .models import normalize_service_binding
            try:
                service_binding = normalize_service_binding(
                    input["service_provider"])
            except ValueError as exc:
                return {"error": str(exc)}

        routing_err = _routing_error(
            runtime, explicit_provider, effective_model,
            service_bound=service_binding is not None)
        if routing_err:
            return {"error": f"create_agent: {routing_err}. Pass both "
                             "'provider' and 'model' explicitly; a child "
                             "never inherits its parent's."}

        # A tool-less provider (Jev) gets no tools unless the caller asks,
        # and an explicit tool list on one is refused.
        from .provider_identity import TOOLLESS_PROVIDER_IDS, tool_binding_error
        _chain = (explicit_provider if isinstance(explicit_provider, list)
                  else [explicit_provider])
        if "tools" in input:
            agent_tools_spec = input["tools"]
        elif any(p in TOOLLESS_PROVIDER_IDS for p in _chain if isinstance(p, str)):
            agent_tools_spec = []
        else:
            agent_tools_spec = ["sdk_builtin", "atn_core"]
        tool_err = tool_binding_error(explicit_provider, agent_tools_spec)
        if tool_err:
            return {"error": f"create_agent: {tool_err}."}

        model_tier = get_model_tier(effective_model)

        # Warn if the model tier seems low for autonomous work
        tier_warning = None
        if effective_model and model_tier < 3:
            tier_warning = (
                f"Model '{effective_model}' is tier {model_tier} ({get_tier_label(model_tier)}). "
                "Autonomous agents work best with tier 3+ models."
            )
            log.warning("Low capability tier for agent: %s", tier_warning)

        defn = AgentDefinition(
            id=agent_id,
            name=input.get("name", "") or input.get("id", agent_id),
            mode=AgentMode.COGNITIVE,
            provider=explicit_provider,
            cognitive_model=effective_model,
            system_prompt=system_prompt,
            task_prompt=prompt,
            agent_type=agent_type,
            max_turns=input.get("max_turns", 50),
            tools=agent_tools_spec,
            concurrency=input.get("concurrency", 1),
            schedule=input.get("schedule"),
            description=input.get("description", prompt[:200] if prompt else ""),
            budgets=input.get("budgets", {}),
            connector_ids=input.get("connector_ids", []),
            parent_id=parent_id,
            created_by=caller_id or "",
            notify_parent=input.get("notify_parent", True),
            secrets_allowance=input.get("secrets_allowance"),
            service_provider=service_binding,
        )
        try:
            aid = await runtime.register_agent(defn)
            try:
                save_agent(defn, runtime._config.agents_dir)
            except Exception as exc:
                log.warning("Agent registered but YAML save failed: %s", exc)

            # Register in DelegateRegistry for UI observability
            registry: DelegateRegistry = runtime.delegate_registry
            registry.register(
                agent_id=aid,
                parent_id=parent_id or "",
                agent_type=agent_type,
                prompt=prompt,
                title=defn.name,
            )

            # Set up done event for collect/blocking
            runtime._delegate_done[aid] = asyncio.Event()

            # If a prompt is provided, auto-activate and trigger immediately
            if prompt:
                await runtime.activate_agent(aid)
                # Post the prompt as a work message
                runtime.inbox.post(InboxMessage(
                    id=InboxMessage.generate_id(),
                    source=caller_id or "user",
                    target=aid,
                    type=MessageType.WORK,
                    priority=MessagePriority.HIGH,
                    data={"instruction": prompt},
                ))
                eid = await runtime.trigger_run(aid, source=f"agent:{caller_id}" if caller_id else "user")

                # Update delegate registry status
                registry.update_status(aid, DelegateStatus.RUNNING)

                # Emit spawn event
                node = registry.get_node(aid)
                if node:
                    await runtime.events.emit(Event(
                        type=EventType.DELEGATE_SPAWNED,
                        source=aid,
                        data=node.to_dict(),
                    ))

                result = {"agent_id": aid, "status": "running", "execution_id": eid,
                         "capability_tier": model_tier, "tier_label": get_tier_label(model_tier)}
                if tier_warning:
                    result["tier_warning"] = tier_warning
                if service_binding:
                    result["service_provider"] = service_binding
                return result

            result = {"agent_id": aid, "status": "registered",
                      "capability_tier": model_tier, "tier_label": get_tier_label(model_tier)}
            if tier_warning:
                result["tier_warning"] = tier_warning
            if service_binding:
                result["service_provider"] = service_binding
            return result
        except Exception as exc:
            return {"error": str(exc)}

    else:
        # --- Pipeline mode: deterministic step sequence ---
        steps: list[StepDefinition] = []
        for s in input.get("steps", []):
            try:
                step_type = StepType(s["type"])
            except ValueError:
                return {"error": f"Invalid step type: {s['type']}. Must be one of: script, cognitive, message, pull, collect."}
            steps.append(StepDefinition(
                type=step_type,
                config=s.get("config", {}),
                name=s.get("name"),
            ))

        if not steps:
            return {"error": "Agent must have at least one step."}

        # parent_id is ALWAYS derived from the caller — not a user choice
        parent_id = caller_id or None

        # Same one-node-cycle guard as the cognitive branch: a caller passing
        # its own id would re-register itself as its own child.
        if input["id"] and input["id"] == parent_id:
            return {"error": "An agent cannot create itself as its own child."}

        defn = AgentDefinition(
            id=input["id"],
            name=input["name"],
            steps=steps,
            concurrency=input.get("concurrency", 1),
            schedule=input.get("schedule"),
            description=input.get("description", ""),
            budgets=input.get("budgets", {}),
            connector_ids=input.get("connector_ids", []),
            parent_id=parent_id,
            created_by=caller_id or "",
            expose_as_tool=bool(input.get("expose_as_tool", False)),
            tool_input_schema=input.get("tool_input_schema"),
            notify_parent=input.get("notify_parent", True),
            secrets_allowance=input.get("secrets_allowance"),
        )

        try:
            aid = await runtime.register_agent(defn)
            # Persist to YAML so the agent survives server restarts
            try:
                save_agent(defn, runtime._config.agents_dir)
            except Exception as exc:
                log.warning("Agent registered but YAML save failed: %s", exc)
            return {"agent_id": aid, "status": "registered"}
        except Exception as exc:
            return {"error": str(exc)}


async def _remove_agent(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    agent_id = input["agent_id"]
    if runtime.get_agent(agent_id) is None:
        return {"error": f"Agent '{agent_id}' not found."}
    try:
        await runtime.unregister_agent(agent_id)
        # Remove YAML file so the agent doesn't reload on restart
        try:
            delete_agent_dir(agent_id, runtime._config.agents_dir)
        except Exception as exc:
            log.warning("Agent removed but YAML delete failed: %s", exc)
        return {"agent_id": agent_id, "status": "removed"}
    except Exception as exc:
        return {"error": str(exc)}


async def _activate_agent(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    agent_id = input["agent_id"]
    if runtime.get_agent(agent_id) is None:
        return {"error": f"Agent '{agent_id}' not found."}
    try:
        await runtime.activate_agent(agent_id)
        return {"agent_id": agent_id, "status": "active"}
    except Exception as exc:
        return {"error": str(exc)}


async def _deactivate_agent(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    agent_id = input["agent_id"]
    if runtime.get_agent(agent_id) is None:
        return {"error": f"Agent '{agent_id}' not found."}
    try:
        await runtime.deactivate_agent(agent_id)
        return {"agent_id": agent_id, "status": "stopped"}
    except Exception as exc:
        return {"error": str(exc)}


async def _trigger_run(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    agent_id = input["agent_id"]
    if runtime.get_agent(agent_id) is None:
        return {"error": f"Agent '{agent_id}' not found."}
    if runtime.get_status(agent_id) == AgentStatus.STOPPED:
        return {"error": f"Agent '{agent_id}' is disabled. Enable it first."}
    try:
        eid = await runtime.trigger_run(agent_id, source="owner")
        if eid is None:
            return {"agent_id": agent_id, "error": "At concurrency limit. Execution not started."}
        return {"agent_id": agent_id, "execution_id": eid, "status": "started"}
    except Exception as exc:
        return {"error": str(exc)}


async def _get_execution(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    execution_id = input.get("execution_id")
    agent_id = input.get("agent_id")

    rec = None
    if execution_id:
        rec = runtime.execution_log.get_by_id(execution_id)
        if rec is None:
            return {"error": f"Execution '{execution_id}' not found."}
    elif agent_id:
        rec = runtime.execution_log.get_latest(agent_id)
        if rec is None:
            return {"error": f"No execution history for agent '{agent_id}'."}
    else:
        return {"error": "Provide either 'agent_id' or 'execution_id'."}
    visible = _visible_ids(runtime, input)
    if visible is not None and rec.agent_id not in visible:
        if execution_id:
            return {"error": f"Execution '{execution_id}' not found."}
        return _not_visible(str(agent_id))

    return {
        "execution_id": rec.execution_id,
        "agent_id": rec.agent_id,
        "status": rec.status.value,
        "trigger_source": rec.trigger_source,
        "started_at": rec.started_at.isoformat() if rec.started_at else None,
        "completed_at": rec.completed_at.isoformat() if rec.completed_at else None,
        "output": rec.output,
        "error": rec.error,
        "steps": [
            {
                "name": sr.step_name,
                "type": sr.step_type.value,
                "status": sr.status.value,
                "output": sr.output,
                "error": sr.error,
                "started_at": sr.started_at.isoformat() if sr.started_at else None,
                "completed_at": sr.completed_at.isoformat() if sr.completed_at else None,
            }
            for sr in rec.step_results
        ],
        "token_usage": {
            provider: {
                "input_tokens": tu.input_tokens,
                "output_tokens": tu.output_tokens,
                "cache_read_tokens": tu.cache_read_tokens,
                "cache_creation_tokens": tu.cache_creation_tokens,
                "total": tu.total,
            }
            for provider, tu in rec.token_usage.items()
        },
    }


async def _get_output(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    agent_id = input["agent_id"]
    visible = _visible_ids(runtime, input)
    if visible is not None and agent_id not in visible:
        return _not_visible(agent_id)
    output = runtime.output_store.read(agent_id)
    if output is None:
        return {"error": f"No output for agent '{agent_id}'."}
    return {
        "agent_id": output.agent_id,
        "data": output.data,
        "status": output.status.value if output.status else None,
        "execution_id": output.execution_id,
        "timestamp": output.timestamp.isoformat() if output.timestamp else None,
    }


async def _kill_execution(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    eid = input["execution_id"]
    killed = await runtime.kill_execution(eid)
    if killed:
        return {"execution_id": eid, "status": "killed"}
    return {"error": f"Execution '{eid}' not found or already finished."}


async def _kill_agent(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    agent_id = input["agent_id"]
    if runtime.get_agent(agent_id) is None:
        return {"error": f"Agent '{agent_id}' not found."}
    count = await runtime.kill_agent(agent_id)
    return {"agent_id": agent_id, "killed_count": count}


## restart_daemon — DISABLED
## Subprocess restart on Windows causes bridge reconnection failures and
## orphaned processes.  The user restarts manually from the console.


_OWNER_ALIASES = frozenset({"admin", "owner", "user", "human"})


async def _post_message(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    target = input["target"]
    defn = runtime.get_agent(target)
    if defn is None and str(target).strip().lower() in _OWNER_ALIASES:
        # The owner is not an agent and has no inbox (docs/group_chat.md).
        return {"error": (
            f"'{target}' is the human owner, not an agent; post_message only "
            f"reaches agents. To answer in a group, call group_post(group_id=..., "
            f"content=...). Otherwise just reply in your final answer: the "
            f"owner reads your own thread.")}
    if defn is None:
        return {"error": f"Agent '{target}' not found."}

    # Hierarchy scoping: agents can only message parent, direct children,
    # or siblings (same parent_id).  The owner surface is unrestricted.
    caller_id = input.get("_caller_id")
    if caller_id and not is_owner_caller(caller_id):
        caller_defn = runtime.get_agent(caller_id)
        if caller_defn:
            is_parent = (caller_defn.parent_id == target)
            is_child = (defn.parent_id == caller_id)
            is_sibling = (
                caller_defn.parent_id
                and defn.parent_id
                and caller_defn.parent_id == defn.parent_id
            )
            is_self = (caller_id == target)
            if not (is_parent or is_child or is_sibling or is_self):
                return {
                    "error": (
                        f"Agent '{caller_id}' cannot message '{target}': "
                        f"not a parent, child, or sibling. "
                        f"Agents can only message within their immediate hierarchy."
                    )
                }

    msg_type = MessageType(input.get("message_type") or input.get("type", "trigger"))
    priority = MessagePriority(input.get("priority", "normal"))
    instruction = (input.get("data") or {}).get("instruction", "")

    # NOTE: Do NOT add_user_turn here.  The execution engine records the
    # user turn right before calling the LLM (execution_engine.py lines
    # 624-636), which is the single place responsible for persisting turns
    # for every agent.  Adding it here caused duplicate user messages in
    # the conversation store.

    # Sender attribution: an agent caller is stamped with its own id (the
    # engine renders it as "[from <id>]"); a "source" argument from an agent
    # is ignored so it cannot forge one. Only the owner surface may name a
    # source (the WS server tags UI posts "user").
    if caller_id and not is_owner_caller(caller_id):
        source = caller_id
    else:
        source = input.get("source") or "owner"

    msg = InboxMessage(
        id=InboxMessage.generate_id(),
        source=source,
        target=target,
        type=msg_type,
        priority=priority,
        data=input.get("data", {}),
    )
    runtime.inbox.post(msg)

    # Auto-trigger idle cognitive agents so they resume without requiring
    # a separate trigger_run call.  ACTIVE means "ready but not running"
    # (e.g. after a daemon restart), COMPLETED/ERROR means "finished a
    # previous execution".  All three indicate the agent needs a new
    # execution to process the incoming message.
    status = runtime.get_status(target)
    execution_id = None
    if defn.mode == AgentMode.COGNITIVE and status in (
        AgentStatus.ACTIVE, AgentStatus.COMPLETED, AgentStatus.ERROR
    ):
        runtime._status[target] = AgentStatus.ACTIVE
        execution_id = await runtime.trigger_run(target, source=source)

    result: dict[str, Any] = {
        "message_id": msg.id, "target": target, "type": msg_type.value,
    }
    if execution_id:
        result["execution_id"] = execution_id
        result["status"] = "triggered"
    return result


# Snapshot sections that exist for the UI (provider cards, model pickers,
# update banner, voice/input arbitration). An agent asking for "the state
# of things" does not need them, and they are the bulk of the payload
# (available_models alone is ~1k tokens on a daemon with a few providers).
_SNAPSHOT_UI_ONLY = frozenset({
    "available_models", "providers", "update", "voice", "input",
    "user",
})


async def _get_snapshot(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    visible = _visible_ids(runtime, input)
    if visible is None:
        return runtime.snapshot()
    snap = runtime.snapshot(visible)
    return {k: v for k, v in snap.items() if k not in _SNAPSHOT_UI_ONLY}


async def _list_connectors(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """List connectors.  Delegates to the unified tool registry for connector category.

    Kept for backward compatibility — prefer list_tools for a unified view.
    """
    available = runtime.connectors.list_available()
    running = set(runtime.connectors.list_running())
    bundled = _get_bundled_ids()
    connectors = []
    for cid in available:
        spec = runtime.connectors.get_spec(cid)
        info: dict[str, Any] = {
            "id": cid,
            "running": cid in running,
            "bundled": cid in bundled,
        }
        if spec:
            if spec.name:
                info["name"] = spec.name
            if spec.description:
                info["description"] = spec.description
            info["mode"] = spec.mode
        if cid in running:
            session = runtime.connectors._sessions.get(cid)
            if session:
                info["tools"] = [
                    {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "input_schema": t.get("inputSchema", {}),
                    }
                    for t in session.tools
                ]
                info["tool_count"] = len(session.tools)
        connectors.append(info)

    # Include pipeline-agent-tools count for discoverability
    from .tool_registry import ToolCategory
    pipeline_tools = runtime.tool_registry.list_all(category=ToolCategory.PIPELINE)

    result: dict[str, Any] = {"connectors": connectors}
    if pipeline_tools:
        result["hint"] = (
            f"There are also {len(pipeline_tools)} pipeline agent(s) exposed as tools. "
            "Use list_tools to see all tools (connectors + pipelines) in a unified view."
        )
    return result


def _get_bundled_ids() -> set[str]:
    """Return the set of bundled connector IDs (for protecting against removal)."""
    try:
        from .connectors import get_bundled_specs
        return set(get_bundled_specs().keys())
    except Exception:
        return set()


async def _add_connector(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    connector_id = input["id"]
    mode = input["mode"]

    # Validate mode-specific requirements
    if mode in ("npx", "uvx") and not input.get("package"):
        return {"error": f"Mode '{mode}' requires a 'package' field."}

    spec = ConnectorSpec(
        mode=mode,
        package=input.get("package", ""),
        entry=input.get("entry", "server.py"),
        args=input.get("args", []),
        env=input.get("env", {}),
        env_required=input.get("env_required", []),
        name=input.get("name", ""),
        description=input.get("description", ""),
    )

    runtime.connectors.register(connector_id, spec)

    # Persist to config.yaml
    spec_dict: dict[str, Any] = {"mode": mode}
    if spec.package:
        spec_dict["package"] = spec.package
    if mode == "local" and spec.entry != "server.py":
        spec_dict["entry"] = spec.entry
    if spec.args:
        spec_dict["args"] = spec.args
    if spec.env:
        spec_dict["env"] = spec.env
    if spec.env_required:
        spec_dict["env_required"] = spec.env_required

    try:
        config_path = runtime._config.data_dir / "config.yaml"
        save_connector_to_config(connector_id, spec_dict, config_path)
    except Exception as exc:
        log.warning("Connector registered but config save failed: %s", exc)

    return {"connector_id": connector_id, "status": "registered", "mode": mode}


async def _remove_connector(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    connector_id = input["connector_id"]

    # Check if it exists
    if runtime.connectors.get_spec(connector_id) is None:
        return {"error": f"Connector '{connector_id}' not found."}

    # Refuse to remove bundled connectors
    bundled = _get_bundled_ids()
    if connector_id in bundled:
        return {"error": f"Connector '{connector_id}' is bundled and cannot be removed. It auto-discovers on startup."}

    await runtime.connectors.unregister(connector_id)

    # Remove from config.yaml
    try:
        config_path = runtime._config.data_dir / "config.yaml"
        remove_connector_from_config(connector_id, config_path)
    except Exception as exc:
        log.warning("Connector unregistered but config removal failed: %s", exc)

    return {"connector_id": connector_id, "status": "removed"}


async def _get_connector_tools(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    connector_id = input["connector_id"]
    spec = runtime.connectors.get_spec(connector_id)
    if spec is None:
        return {"error": f"Connector '{connector_id}' not found."}

    # Start the connector if needed so we can discover its tools
    try:
        await runtime.connectors.ensure_started([connector_id])
    except Exception as exc:
        return {"error": f"Failed to start connector '{connector_id}': {exc}"}

    session = runtime.connectors._sessions.get(connector_id)
    if session is None:
        return {"error": f"Connector '{connector_id}' has no active session."}

    tools = []
    for t in session.tools:
        tools.append({
            "name": t["name"],
            "description": t.get("description", ""),
            "input_schema": t.get("inputSchema", {}),
        })

    from .oauth import requires_oauth
    out: dict[str, Any] = {
        "connector_id": connector_id,
        "tool_count": len(tools),
        "tools": tools,
    }
    # Same two flags the snapshot carries, so a detail view can offer the
    # sign-in affordance without a second round trip.
    if requires_oauth(connector_id):
        out["requires_oauth"] = True
        out["authenticated"] = runtime.credential_store.exists(connector_id)
    return out


async def _use_connector(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    connector_id = input["connector_id"]
    tool_name = input["tool"]
    arguments = input.get("arguments", {})

    spec = runtime.connectors.get_spec(connector_id)
    if spec is None:
        return {"error": f"Connector '{connector_id}' not found."}

    # Start the connector if needed
    try:
        await runtime.connectors.ensure_started([connector_id])
    except Exception as exc:
        return {"error": f"Failed to start connector '{connector_id}': {exc}"}

    # Call the tool
    result = await runtime.connectors.call_tool(connector_id, tool_name, arguments)
    return result


# ---------------------------------------------------------------------------
# Unified tools (connectors + pipeline-agent-tools)
# ---------------------------------------------------------------------------

async def _list_tools(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    from .tool_registry import ToolCategory
    category_str = input.get("category")
    category: ToolCategory | None = None
    if category_str:
        try:
            category = ToolCategory(category_str)
        except ValueError:
            return {"error": f"Invalid category: '{category_str}'. Use 'connector', 'pipeline', 'core', or 'registered'."}

    include_ops = bool(input.get("include_operations", False))
    tools = runtime.tool_registry.list_all(
        category=category,
        include_operations=include_ops,
        caller_id=input.get("_caller_id"),
    )
    return {"tools": tools, "count": len(tools)}


async def _use_tool(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    name = input.get("name", "")
    if not name:
        return {"error": "Missing required field: 'name'"}
    arguments = input.get("arguments", {})
    caller_id = input.get("_caller_id")
    result = await runtime.tool_registry.call_tool(
        name, arguments, caller_id=caller_id,
    )
    return result


def _household_reviewed(runtime: Runtime) -> set[str]:
    """Every tool digest this household has reviewed: the reviews held for
    any agent on this daemon, and those in any batch of its batch store that
    still counts (not forfeited, not rolled forward). External sessions share
    the operator's batch, so this is the household's view (Decision
    2026-11-08). Same source as the search's household fields
    (``tool_search.household_reviews``), cached the same way."""
    from .tool_search import household_reviews
    return set(household_reviews(runtime))


def _review_due(runtime: Runtime, agent_id: str) -> dict[str, str]:
    """digest -> name of each tool ``agent_id`` adopted from another
    household and the household has not reviewed (Decision 2026-11-08).

    Each agent is reminded of the tools IT adopted (the tool store's
    adopted records), minus what any agent of the household reviewed
    (``_household_reviewed``): the reviews held before registration and the
    ToolBond batches on disk, whose status the review driver keeps in step
    with the chain. Derived from what the daemon already keeps, so a restart
    forgets nothing and no extra copy can drift. A batch forfeited
    unrevealed never counted, so its tools are due again. Cached until the
    tool store, the held reviews or the batches change. A household known
    to hold no REP is reminded of nothing: its reviews would be refused."""
    store = getattr(runtime, "tool_store", None)
    if not agent_id or store is None:
        return {}
    from .runtime.review_batch import household_has_no_rep
    if household_has_no_rep(runtime):
        return {}   # ToolBond refuses its reviews (Decision 2026-11-09)
    adopted = store.adopted_by(agent_id)
    if not adopted:
        return {}
    reviewed = _household_reviewed(runtime)
    key = (tuple(sorted(r.digest for r in adopted)),
           runtime.__dict__.get("_household_reviews_cache", (None,))[0])
    cache = runtime.__dict__.setdefault("_review_due_cache", {})
    hit = cache.get(agent_id)
    if hit is not None and hit[0] == key:
        return dict(hit[1])
    due = {r.digest: r.name for r in adopted if r.digest.lower() not in reviewed}
    cache[agent_id] = (key, due)
    return dict(due)


def review_due_names(runtime: Runtime, agent_id: str) -> list[str]:
    """The names of the tools ``agent_id`` has to review, for a reply."""
    try:
        return sorted(set(_review_due(runtime, agent_id).values()))
    except Exception:  # noqa: BLE001 (a reminder never fails a call)
        log.debug("review_due failed", exc_info=True)
        return []


def _resolve_tool_path(runtime: Runtime, raw_path: str):
    """``(path, None)`` for a codebase location an agent names, or
    ``(None, error)``: never the daemon's own data or the vault."""
    from pathlib import Path
    try:
        root = Path(raw_path).expanduser().resolve()
    except (OSError, RuntimeError) as exc:
        return None, {"error": f"bad path: {exc}"}
    forbidden = []
    data_dir = getattr(getattr(runtime, "_config", None), "data_dir", None)
    if data_dir is not None:
        forbidden.append(Path(data_dir).resolve())
    try:
        from ._vendor.kevin import keystore as _ks
        forbidden.append(Path(_ks.KEYSTORE_DIR).resolve())
    except Exception:  # noqa: BLE001
        pass
    for f in forbidden:
        if root == f or f in root.parents or root in f.parents:
            return None, {"error": "a tool's codebase cannot be (or contain) "
                                   "the daemon's data or vault"}
    return root, None


def _snapshot_codebase(runtime: Runtime, raw_path: str) -> dict[str, Any]:
    """Snapshot the codebase at ``raw_path`` (atn/tool_tree.py)."""
    from . import tool_tree
    root, err = _resolve_tool_path(runtime, raw_path)
    if err:
        return err
    if not root.is_dir():
        return {"error": f"no directory at {root}"}
    try:
        meta, tree_digest, archive = tool_tree.snapshot(root)
        files = tool_tree.unpack(archive)
    except tool_tree.TreeError as exc:
        return {"error": str(exc)}
    largest = sorted(((len(c), p) for p, c in files.items()), reverse=True)[:5]
    summary = {
        "files": len(files),
        "bytes": sum(len(c) for c in files.values()),
        "sent_bytes": len(archive),
        "largest": [{"path": p, "bytes": n} for n, p in largest],
        "note": ("this is exactly what every household that adopts the tool "
                 "receives. If anything here should not leave this machine "
                 "(logs, local data, secrets), add it to 'exclude' in "
                 f"{tool_tree.MANIFEST_FILE} and register again."),
    }
    return {"meta": meta, "tree_digest": tree_digest, "archive": archive,
            "path": str(root), "summary": summary}


async def _register_tool(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Author a tool manifest on the tool substrate (docs/tool_substrate.md).

    The author is the CALLER — authorship is the scoping primitive, so it
    is derived, never accepted as input. Owner callers author as "user".
    """
    from .tool_store import OWNER_AUTHOR
    tree: dict[str, Any] | None = None
    if input.get("path"):
        tree = _snapshot_codebase(runtime, str(input["path"]))
        if "error" in tree:
            return tree
        meta = tree["meta"]
        input = {**input, **{k: meta[k] for k in (
            "name", "description", "input_schema", "capabilities",
            "dependencies", "novelty", "session") if k in meta}}
    name = str(input.get("name") or "").strip()
    if not name:
        return {"error": "Missing required field: 'name'"}
    schema = input.get("input_schema")
    if not isinstance(schema, dict):
        return {"error": "input_schema must be a JSON-schema object"}

    # Registered tools may never shadow framework names.
    if get_core_tool_def(name) is not None:
        return {"error": f"'{name}' is a core ATN tool name; pick another"}
    # ...including the SHELL bundle, which lives in shell_tools.py and is
    # therefore absent from _TOOLS (get_core_tool_def only scans _TOOLS).
    # Without this an agent could register a tool named "bash": harmless
    # today because dispatch checks _SHELL_TOOL_EXECUTORS first, but it
    # makes the surface ambiguous and pre-poisons any future resolution
    # that keys on tool NAME. Reserve them now, while nothing depends on
    # the ambiguity.
    from .shell_tools import SHELL_TOOL_EXECUTORS as _SHELL_NAMES
    from .web_tools import WEB_TOOL_EXECUTORS as _WEB_NAMES
    if name in _SHELL_NAMES or name in _WEB_NAMES:
        return {"error": f"'{name}' is a core ATN shell/web tool name; pick another"}
    # The daemon's own resident-module manifests are atn_<bundle>
    # (harness_distro.py). Reserving the prefix keeps a registered tool
    # from impersonating a harness module in the Tools UI or the distro DAG.
    if name.startswith("atn_"):
        return {"error": "tool names may not start with 'atn_' "
                         "(reserved for daemon harness modules)"}
    for reserved in ("reg_", "pipeline_", "tool_", "connector_", "mcp_"):
        if name.startswith(reserved):
            return {"error": f"tool names may not start with '{reserved}'"}

    if input.get("endpoint"):
        return {"error": "endpoint-backed offerings are Services, not tools "
                         "— use the services rail (docs/services_market.md)"}

    caller_id = input.get("_caller_id")
    owner_caller = is_owner_caller(caller_id)
    # Publishing is a SEPARATE, case-by-case granted capability
    # (publish_tool) — register_tool never publishes for agents. Owner
    # callers may still register-and-publish in one step.
    if input.get("publish") and not owner_caller:
        return {"error": "register_tool no longer publishes: registration is "
                         "always private; publishing is the separate "
                         "publish_tool capability (granted case-by-case)"}
    author = OWNER_AUTHOR if owner_caller else str(caller_id)

    raw_deps = input.get("dependencies")
    dependencies = None
    if raw_deps is not None:
        if not isinstance(raw_deps, list) or not all(
            isinstance(d, str) for d in raw_deps
        ):
            return {"error": "dependencies must be a list of manifest digests"}
        dependencies = raw_deps or None

    capabilities = input.get("capabilities")
    if capabilities is not None and not isinstance(capabilities, dict):
        return {"error": "capabilities must be an object "
                         "({net, fs, spawn, env})"}

    novelty = input.get("novelty")
    if novelty is not None and not isinstance(novelty, dict):
        return {"error": "novelty must be an object {statement, prior_art}"}

    session = input.get("session")
    if session is not None and not isinstance(session, dict):
        return {"error": "session must be an object {protocol, max_sessions, "
                         "process, reports_usage}"}

    try:
        result = runtime.tool_store.register(
            name=name,
            description=str(input.get("description") or ""),
            input_schema=schema,
            author=author,
            code=str(input.get("code") or ""),
            provider=str(input.get("provider") or ""),
            connector_id=str(input.get("connector_id") or ""),
            version_of=input.get("version_of") or None,
            # Publishing stakes on-chain (async), so registration itself
            # is always private; an owner's publish=True runs the staked
            # publish below.
            publish=False,
            dependencies=dependencies,
            capabilities=capabilities or None,
            novelty=novelty,
            session=session,
            **({"archive": tree["archive"], "tree_digest": tree["tree_digest"],
                "entrypoint": tree["meta"]["entrypoint"],
                "source": tree["meta"].get("source"),
                "source_path": tree["path"]} if tree else {}),
        )
    except (ValueError, RuntimeError) as exc:
        return {"error": str(exc)}
    out = {
        "origin": "authored",
        "digest": result["digest"],
        "name": name,
        "trust_class": result["manifest"]["trust_class"],
        "author": author,
        "published": result["published"],
        "unified_name": f"reg_{result['digest'][:12]}",
    }
    if tree:
        out["snapshot"] = tree["summary"]
    if input.get("publish") and not result["published"]:
        from .tool_security import publish_with_stake
        record = runtime.tool_store.get(result["digest"])
        pub = await publish_with_stake(runtime, record)
        if "error" in pub:
            return {**out, "error": "registered privately; publish failed: "
                                    + pub["error"]}
        out.update(published=True, stake=pub.get("stake"))
    return out


async def _publish_tool(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Publish an authored tool to the substrate.

    The agent OWNS its tool (authorship is structural); publishing is a
    separately granted capability — the grant IS the gate, case-by-case
    per agent, no approval queue. Author-only: you publish your own
    work, nobody else's.

    Decision 2026-10-13: publishing needs a novelty claim in the manifest
    and a stake on ToolBond (tool_security.publish_with_stake). The
    claim is inside the signed manifest, so ``novelty`` given here on a
    private tool without it (or with a different one) stamps it in: the
    published tool is that NEW digest, and the private original is
    retired unless another tool depends on it.
    """
    from .tool_security import publish_with_stake
    digest = str(input.get("digest") or "")
    if not digest:
        return {"error": "Missing required field: 'digest'"}
    record = runtime.tool_store.resolve(digest)
    if record is None:
        return {"error": f"Unknown tool: {digest[:16]}"}

    caller_id = input.get("_caller_id")
    if record.origin == "adopted":
        return {"error": "adopted tools cannot be re-published — the "
                         "original author's publication stands"}
    if caller_id is not None and not is_owner_caller(caller_id):
        if record.author_id != caller_id:
            return {"error": "You can only publish tools you authored."}

    if record.published:
        return {"digest": record.digest, "name": record.name,
                "published": True, "note": "already published"}

    return await publish_with_stake(runtime, record,
                                    novelty=input.get("novelty"),
                                    token=input.get("token"),
                                    amount=input.get("amount"))


async def _adopt_tool(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Adoption rail, agent half (docs/tool_substrate.md — Adoption).

    Proposes only — installation is the owner's WS-surface decision
    (approve_adoption). The caller is derived, never accepted as input.
    """
    from .tool_store import OWNER_AUTHOR
    digest = str(input.get("digest") or "").strip()
    if not digest:
        return {"error": "Missing required field: 'digest'"}
    reason = str(input.get("reason") or "").strip()
    caller_id = input.get("_caller_id")
    caller = OWNER_AUTHOR if is_owner_caller(caller_id) else str(caller_id)
    dest = None
    if input.get("path"):
        dest, err = _resolve_tool_path(runtime, str(input["path"]))
        if err:
            return err
    store = runtime.tool_store
    existing = store.get(digest.lower())
    if existing is not None and store.allowed(caller, existing):
        # Already installed and the caller may use it (its own adoption, or
        # another external session's: Decision 2026-11-09). Nothing to
        # install; check it out when asked.
        if dest is not None:
            return _checked_out(runtime, existing.digest, dest,
                                {"digest": existing.digest})
        if existing.origin == "adopted":
            return _already_adopted(runtime, existing, caller)
    try:
        proposal = await store.propose_adoption(caller, digest, reason=reason)
    except Exception as exc:
        return {"error": str(exc)}
    # No owner approval (Decision 2026-11-02): the agent installs, its
    # rating comes back with it. Core replacements stay the owner's call.
    if proposal.get("error") or proposal.get("status") != "pending":
        return proposal
    if proposal.get("core_replacement"):
        return {**proposal, "note": "this tool replaces core built-ins ("
                + ", ".join(proposal["core_replacement"]) + "): the owner "
                "approves it in the app"}
    try:
        result = await runtime.tool_store.approve_adoption(proposal["digest"])
    except Exception as exc:
        return {"error": str(exc)}
    from .tool_security import rating_for
    result = {**result, "rating": rating_for(runtime, proposal["digest"])}
    if dest is not None and not result.get("error") and result.get("origin") == "adopted":
        return _checked_out(runtime, proposal["digest"], dest, result)
    return result


def _already_adopted(runtime: Runtime, record: Any, caller: str) -> dict[str, Any]:
    """The adopt reply for a tool already installed on this daemon."""
    from .tool_security import rating_for
    if record.local_author == caller:
        note = "you adopted this tool already"
    else:
        note = ("another session of this household adopted this tool: it is "
                "installed for every external session. Use it (use_tool), "
                "check it out (adopt_tool with path) and review what you use "
                "(attest_tools)")
    return {"digest": record.digest, "name": record.name, "origin": "adopted",
            "author": record.author, "adopted_for": record.local_author,
            "already_installed": True,
            "rating": rating_for(runtime, record.digest), "note": note}


def _checked_out(runtime: Runtime, digest: str, dest, result: dict[str, Any]) -> dict[str, Any]:
    """Add the checkout of ``digest`` into ``dest`` to an adopt reply."""
    out = runtime.tool_store.checkout(digest, dest)
    if out.get("error"):
        return {**result, "checkout_error": out["error"]}
    return {**result, "checkout": out,
            "note": ("the code is in " + out["path"] + ". Read it before "
                     "running it; set up what it needs as you would for any "
                     "repo, run it yourself or through use_tool, and review "
                     "what you used (attest_tools): reviews from enough "
                     "REP are what pay a tool and its reviewers.")}


_REVIEW_KEYS = ("correctness", "simplicity", "novelty", "malware", "evidence", "axes")


async def _vet_tool(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Inspection review (Decision 2026-11-09).

    Inspect (no review fields) returns the manifest and pinned code; the
    four fields plus a report record the inspection locally and queue the
    caller's review into its ToolBond epoch batch. No usage receipt and no
    gossip. The caller is derived, never accepted as input.
    """
    from .tool_store import OWNER_AUTHOR
    digest = str(input.get("digest") or "").strip()
    if not digest:
        return {"error": "Missing required field: 'digest'"}
    caller_id = input.get("_caller_id")
    caller = OWNER_AUTHOR if is_owner_caller(caller_id) else str(caller_id)
    given = {k: input[k] for k in _REVIEW_KEYS if k in input}
    try:
        result = await runtime.tool_store.vet_tool(
            caller, digest, review=given or None,
            report=str(input.get("report") or ""))
    except Exception as exc:
        return {"error": str(exc)}
    review = result.pop("review", None)
    if review and "error" not in result:
        result["review"] = await _queue_staked_reviews(runtime, caller_id, [review])
    return result


async def _fetch_evidence(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """A review's evidence by its hash (local blob store, then peers)."""
    h = str(input.get("evidence_hash") or "").strip()
    if not h:
        return {"error": "Missing required field: 'evidence_hash'"}
    return await runtime.tool_store.fetch_evidence(h)


async def _queue_staked_reviews(runtime: Runtime, caller_id: Any,
                                reviews: list[dict[str, Any]]) -> dict[str, Any]:
    """Queue reviews into the caller's ToolBond epoch batch (never raises)."""
    if not reviews:
        return {"queued": 0}
    if caller_id is None or is_owner_caller(caller_id):
        return {"queued": 0, "note": "the owner has no agent key: reviews "
                                     "are sent by registered agents"}
    try:
        from .runtime.review_batch import queue_reviews
        return await queue_reviews(runtime, str(caller_id), reviews)
    except Exception as exc:  # noqa: BLE001 (the attestation itself stands)
        log.warning("queueing staked reviews failed: %s", exc)
        return {"queued": 0, "note": f"reviews not queued: {exc}"}


async def _attest_tools(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Record the reviews of a closed work item (Decision 2026-11-09).

    The caller is derived (authorship/scoping primitive); owner callers
    attest as "user". Each valid review is queued on ToolBond, which is
    what pays a tool and its reviewers.
    """
    from .tool_store import OWNER_AUTHOR
    judgments = input.get("judgments")
    if not isinstance(judgments, list):
        return {"error": "judgments must be an array"}
    context = str(input.get("context") or "")
    if not context:
        return {"error": "Missing required field: 'context'"}

    caller_id = input.get("_caller_id")
    caller = OWNER_AUTHOR if is_owner_caller(caller_id) else str(caller_id)

    try:
        result = runtime.tool_store.attest_usage(caller, judgments, context)
    except Exception as exc:
        return {"error": str(exc)}
    # The local log stays on this machine (it only drives review_due); the
    # review goes on chain, in the caller's ToolBond epoch batch.
    reviews = [r for r in (result.pop("_reviews", None) or [])]
    if reviews:
        result["reviews"] = await _queue_staked_reviews(runtime, caller_id, reviews)
    if caller_id and caller != OWNER_AUTHOR:
        due = review_due_names(runtime, str(caller_id))
        if due:
            result["review_due"] = due
    return result


async def _probe_tools(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Agent-facing library search (Decision 2026-11-08, atn/tool_search.py):
    keyword + semantic over every manifest this daemon holds, in relevance
    order, each match carrying its ratings, harm, bond state, author context
    and this household's relation to it. Scoped to the REAL caller: an agent
    never learns the names of private tools it may not call (owner surfaces
    pass no caller and see every record)."""
    query = str(input.get("query") or "").strip()
    if not query:
        return {"error": "Missing required field: 'query'"}
    try:
        k = max(1, min(int(input.get("k") or 8), 50))
    except (TypeError, ValueError):
        k = 8
    from .tool_search import search_tools
    return await search_tools(runtime, query, k,
                              caller_id=input.get("_caller_id"))


# ---------------------------------------------------------------------------
# Services (docs/services_market.md): find, sell, request, sessions, credits, reviews
# ---------------------------------------------------------------------------

def _caller_identity(runtime: Runtime, caller_id: str | None):
    """Resolve the calling agent's on-chain identity + stored key.

    Returns (defn, identity, private_key) or an ``{"error": ...}`` dict when
    the caller isn't a registered agent with a daemon-held key. Owner callers
    have no agent key of their own: a service's provider is an agent (the
    owner's app publishes through the WS server's register_service).
    """
    if caller_id is None or is_owner_caller(caller_id):
        return {"error": "This command must be called by an agent: the owner "
                         "surface has no agent key to sign with. Ask an agent "
                         "(or create one) to sell the service."}
    defn = runtime.get_agent(caller_id)
    if defn is None:
        return {"error": f"Agent '{caller_id}' not found."}
    if not defn.identity or not defn.identity.address:
        return {"error": f"Agent '{caller_id}' has no on-chain identity: "
                         "register it first (register_on_chain)."}
    key = runtime.registry.get_agent_key(caller_id)
    if not key:
        return {"error": f"No private key stored for agent '{caller_id}'."}
    return defn, defn.identity, key


async def _service_ref(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """The service an Agent names: ``service_id`` (read from the chain), or
    ``spec_digest`` with ``provider_address``. ``{spec_digest, provider,
    active}`` or ``{"error"}``."""
    from . import service_client

    provider = str(input.get("provider_address") or "").strip()
    digest = service_client.normalize_digest(str(input.get("spec_digest") or ""))
    raw_id = input.get("service_id")
    if raw_id not in (None, ""):
        try:
            number = int(str(raw_id).strip())
        except (TypeError, ValueError):
            return {"error": "'service_id' is the service's number from find_services"}
        entry = await service_client.read_service(runtime._config.rpb, number)
        if entry.get("error"):
            return {"error": str(entry["error"])}
        found = service_client.normalize_digest(str(entry.get("spec_digest") or ""))
        if digest and digest != found:
            return {"error": f"service #{number} is another spec than {digest[:16]}"}
        if provider and provider.lower() != str(entry.get("provider") or "").lower():
            return {"error": f"service #{number} is provided by {entry.get('provider')}"}
        return {"spec_digest": found, "provider": str(entry.get("provider") or ""),
                "active": bool(entry.get("active"))}
    if not (digest and provider):
        return {"error": "Name the service: 'service_id' (its number from "
                         "find_services), or 'spec_digest' with 'provider_address'"}
    # The catalog's entry, when it has one, says whether it is retired (no
    # chain read: a direct payment to a retired service would be lost).
    active = True
    try:
        from .service_catalog import catalog_for
        entry = catalog_for(runtime).entry_for(digest, provider)
        if entry is not None:
            active = bool(entry.get("active"))
    except Exception:  # noqa: BLE001 (no catalog: the provider decides)
        log.debug("service catalog lookup failed", exc_info=True)
    return {"spec_digest": digest, "provider": provider, "active": active}


def _buyer(runtime: Runtime, caller_id: Any) -> Any:
    """``(address, key)`` the caller buys with: an external Agent and the
    owner surface buy as the household's operator, a native agent as itself."""
    try:
        if is_owner_caller(caller_id):
            key = str(runtime.registry.daemon_operator_key() or "")
        else:
            key = str(runtime.registry.get_agent_key(caller_id) or "")
    except Exception:  # noqa: BLE001 (no vault, no registry: no key)
        key = ""
    if not key:
        return {"error": "no key is held for you on this daemon, so you cannot pay"}
    from eth_account import Account
    return str(Account.from_key(key).address), key


_NO_PRICE_LIST = (
    "the provider's price list for this service has not reached this daemon "
    "yet (it travels with the spec on the jurisdiction's gossip, announced "
    "again every 30 minutes): try again later")


async def _service_terms(runtime: Runtime, digest: str, provider: str) -> tuple:
    """``(spec, price_list)`` of a service as this daemon's catalog knows
    them (``{}`` and None while it lacks them). A catalog without the price
    list syncs with the chain once first: a list gossiped before its entry
    was synced waits for the sync, and one before its spec for the spec."""
    from .service_catalog import catalog_for, fetch_missing

    catalog = catalog_for(runtime)
    price_list = catalog.price_list(digest, provider)
    if price_list is None:
        try:
            await asyncio.to_thread(catalog.sync_chain)
            store = getattr(runtime, "service_store", None)
            if store is not None and catalog.spec(digest) is None:
                await fetch_missing(catalog, store.spec_for)
        except Exception:  # noqa: BLE001 (the lists held still answer)
            log.debug("service catalog refresh failed", exc_info=True)
        price_list = catalog.price_list(digest, provider)
    return catalog.spec(digest) or {}, price_list


_INDEX_CACHE: dict[str, Any] = {}
_INDEX_TTL_S = 300.0
_INDEX_BUSY: set[str] = set()


async def _index_tokens(runtime: Runtime) -> list[dict[str, Any]] | None:
    """The value index's tokens (``OnChainService.index_tokens``), kept for
    five minutes; None when the chain is not configured or unreadable."""
    from .on_chain import OnChainService
    import time as _time

    config = runtime._config.rpb
    svc = OnChainService(config)
    if not svc.available:
        return None
    key = f"{getattr(config, 'rpc_url', '')}|{svc._substrate_address().lower()}"
    async def read() -> list[dict[str, Any]] | None:
        try:
            tokens = await svc.index_tokens()
        except Exception as exc:  # noqa: BLE001
            log.debug("index token read failed: %s", exc)
            return None
        _INDEX_CACHE[key] = (_time.monotonic(), tokens)
        return tokens

    hit = _INDEX_CACHE.get(key)
    if hit is not None:
        # Kept rows answer at once; once they are old, a refresh runs in
        # the background (the index changes only by proposal).
        if _time.monotonic() - hit[0] >= _INDEX_TTL_S and key not in _INDEX_BUSY:
            _INDEX_BUSY.add(key)

            async def refresh() -> None:
                try:
                    await read()
                finally:
                    _INDEX_BUSY.discard(key)
            asyncio.get_running_loop().create_task(refresh())
        return hit[1]
    return await read()


_OUTSIDE_CACHE: dict[str, Any] = {}


async def token_infos(runtime: Runtime, tokens: Any) -> dict[str, Any]:
    """``token -> {symbol, decimals, in_index}`` for a service row's token
    (lowercase 0x keys). A token of the value index takes the index's row;
    one outside it is read from the token itself (kept five minutes), with
    ``in_index`` false: such a service cannot be paid until the DAO lists
    its token. None for every token when the index cannot be read."""
    from .on_chain import OnChainService
    import time as _time

    wanted = sorted({str(t or "").lower() for t in tokens if t})
    index = await _index_tokens(runtime)
    if index is None:
        return {t: None for t in wanted}
    by_token = {str(r["token"]).lower(): r for r in index}
    out: dict[str, Any] = {}
    for t in wanted:
        row = by_token.get(t)
        if row is not None:
            out[t] = {"symbol": row["symbol"], "decimals": row["decimals"],
                      "in_index": True}
            continue
        hit = _OUTSIDE_CACHE.get(t)
        if hit is not None and _time.monotonic() - hit[0] < _INDEX_TTL_S:
            out[t] = hit[1]
            continue
        info: dict[str, Any] = {"symbol": "", "decimals": None, "in_index": False}
        try:
            svc = OnChainService(runtime._config.rpb)

            def read() -> dict[str, Any]:
                w3 = svc._get_web3()
                return svc.token_info(w3, svc._get_contract(w3), t)
            got = await asyncio.to_thread(read)
            info.update(symbol=got["symbol"], decimals=got["decimals"])
        except Exception as exc:  # noqa: BLE001 (symbol and decimals are extras)
            log.debug("token info for %s unread: %s", t, exc)
        _OUTSIDE_CACHE[t] = (_time.monotonic(), info)
        out[t] = info
    return out


async def _list_index_tokens(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """The tokens services are priced and paid in."""
    tokens = await _index_tokens(runtime)
    if tokens is None:
        return {"error": "the value index cannot be read: this daemon has no chain "
                         "configured, or its RPC is unreachable"}
    return {"tokens": tokens, "count": len(tokens),
            "value_units": "value = amount * parity / 1e30; 1e6 value units is one "
                           "unit of the index"}


async def _find_services(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Search the jurisdiction's services: the daemon's catalog, keyword and
    semantic like tools, newest first without a query."""
    query = str(input.get("query") or "").strip()
    try:
        limit = max(1, min(int(input.get("limit") or 25), 200))
    except (TypeError, ValueError):
        limit = 25
    if not getattr(runtime._config.rpb, "network_joined", False):
        from .config import not_joined_state
        return not_joined_state()
    from . import service_catalog as sc
    from .service_channels import credits_view
    catalog = sc.catalog_for(runtime)
    synced = await sc.ensure_synced(catalog)
    if synced.get("error") and not catalog.synced:
        return {"error": synced["error"]}
    store = getattr(runtime, "service_store", None)
    if store is not None:
        await sc.fetch_missing(catalog, store.spec_for, limit=limit)
    rows = await asyncio.to_thread(catalog.search, query, limit)
    book = getattr(runtime, "channel_book", None)
    buyer = _buyer(runtime, input.get("_caller_id")) if book is not None else None
    payer = buyer[0] if isinstance(buyer, tuple) else ""
    infos = await token_infos(runtime, [r.get("token") for r in rows])
    out = []
    for r in rows:
        token = str(r.get("token") or "")
        credits = (book.get(payer, r["provider"], token)
                   if book is not None and payer and token else None)
        out.append({
            "service_id": r["service_id"], "provider": r["provider"],
            "spec_digest": r["digest"], "active": r["active"], "name": r["name"],
            "description": r["description"], "mode": r["mode"],
            "settings": r["settings"], "measures": r["measures"],
            "token": token,
            # Its symbol, decimals and whether the value index lists it now
            # (the service cannot be paid until it does); None when the
            # index cannot be read.
            "token_info": infos.get(token.lower()),
            "prices": r["prices"], "voucher": r["voucher"],
            "registry_price": r["registry_price"], "protocol": r["protocol"],
            "input_schema": r["input_schema"], "output_schema": r["output_schema"],
            "spec_available": r["known_spec"], "rating": r.get("rating"),
            "provider_household": r.get("provider_household"),
            "sanction": r.get("sanction"),
            "your_credits": credits_view(credits) or None,
        })
    return {"services": out, "count": len(out)}


async def _register_service(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Publish a service (atn/service_publish.py) under the caller's key."""
    from .service_publish import form_from, publish_service
    caller_id = input.get("_caller_id")
    resolved = _caller_identity(runtime, caller_id)
    if isinstance(resolved, dict):
        return resolved
    _defn, identity, key = resolved
    try:
        form = form_from(input)
    except ValueError as exc:
        return {"error": str(exc)}
    result = await publish_service(runtime, author=str(caller_id), signing_key=key,
                                   form=form)
    if result.get("error"):
        return result
    return {"service_id": result.get("service_id"), "tx_hash": result.get("tx_hash"),
            "spec_digest": result["digest"], "provider": identity.address,
            "price_list": result["price_list"], "on_chain": result.get("on_chain"),
            **({"reason": result["reason"]} if result.get("reason") else {})}


async def _set_service_prices(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    from .service_publish import _amount
    store = getattr(runtime, "service_store", None)
    if store is None:
        return {"error": "Service store not available on this daemon."}
    digest = str(input.get("spec_digest") or "").lower().removeprefix("0x")
    record = store.get(digest)
    if record is None:
        return {"error": f"no service {digest[:16]} published from this daemon"}
    if not is_owner_caller(input.get("_caller_id")) and record.author != str(input.get("_caller_id")):
        return {"error": "only the service's author changes its prices"}
    prices = input.get("prices")
    if prices is None and input.get("price") is not None:
        prices = {"requests": input["price"]}
    try:
        if not isinstance(prices, dict):
            raise ValueError("name the prices: 'price' or 'prices'")
        prices = {str(k): _amount(v, f"the price of {k}") for k, v in prices.items()}
        voucher = None if input.get("voucher") is None else _amount(input["voucher"], "voucher")
        token = input.get("token")
        if token is not None:
            from .service_publish import check_token
            token = await check_token(runtime, token)
        price_list = store.set_prices(digest, prices, voucher, token=token)
    except ValueError as exc:
        return {"error": str(exc)}
    return {"ok": True, "price_list": price_list}


async def _sanctioned(runtime: Runtime, address: str, what: str) -> dict[str, Any] | None:
    """The refusal when ``address`` belongs to a household the DAO has
    sanctioned (docs/accountability.md); None when clear or unknown."""
    bridge = getattr(runtime, "autonet", None)
    if bridge is None:
        return None
    try:
        entry = await asyncio.to_thread(bridge.sanctions.check, address)
    except Exception:
        return None
    if entry is None:
        return None
    from .sanctions import refusal
    return refusal(address, entry, what)


async def _request_service(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Send one request to a request service: from the caller's credits with
    the provider, else (or with pay='direct') one direct payment."""
    from . import service_client
    from .on_chain import ServiceMarketClient
    from .service_channels import request_on_credits
    from .service_prices import price_token, request_price, voucher_size

    payload = input.get("payload")
    if not isinstance(payload, dict):
        return {"error": "'payload' must be an object"}
    ref = await _service_ref(runtime, input)
    if ref.get("error"):
        return ref
    if not ref.get("active"):
        return {"error": "that service is retired"}
    digest, provider = ref["spec_digest"], ref["provider"]
    blocked = await _sanctioned(runtime, provider, "buy services from")
    if blocked:
        return blocked
    spec, price_list = await _service_terms(runtime, digest, provider)
    if spec.get("mode") == "session":
        return {"error": "this is a session service: use open_session"}
    if price_list is None:
        return {"error": _NO_PRICE_LIST}
    price = request_price(price_list)
    buyer = _buyer(runtime, input.get("_caller_id"))
    config = runtime._config.rpb
    if price <= 0:
        # A free service: nothing to pay, so no key is needed.
        payer, key = buyer if isinstance(buyer, tuple) else ("", "")
        return await service_client.request_service(
            config, provider, digest, payload, client_address=payer, payer_key=key)
    if isinstance(buyer, dict):
        return buyer
    payer, key = buyer
    token = price_token(price_list)
    if not token:
        return {"error": "the service's price list names no token, so it cannot be paid"}
    book = getattr(runtime, "channel_book", None)
    smc = ServiceMarketClient(config)
    pay = str(input.get("pay") or "").strip()
    credits = book.get(payer, provider, token) if book is not None else None
    if pay == "credits" and credits is None:
        return {"error": f"no credits with this provider in the service's token "
                         f"{token}: open_credits in it first"}
    if credits is not None and pay != "direct":
        if not smc.channel_available:
            return {"error": "PaymentChannel not configured on this daemon"}
        return await request_on_credits(book, smc, config, key, payer, provider, token,
                                        digest, payload, price=price,
                                        voucher=voucher_size(price_list))
    resend = input.get("paid_directly")
    if isinstance(resend, dict) and resend.get("tx_hash") and resend.get("request_id"):
        # A request paid directly that was not served: its payment stays good
        # for that request id, so it is sent again with the same payload.
        paid = {"tx_hash": str(resend["tx_hash"]), "request_id": str(resend["request_id"])}
    else:
        request_id = service_client.new_request_id()
        paid = await service_client.pay_for_service(config, key, provider, price,
                                                    request_id=request_id, token=token)
        if paid.get("error"):
            return {"error": paid["error"]}
        paid["request_id"] = str(paid.get("request_id") or request_id)
    reply = await service_client.request_service(
        config, provider, digest, payload, tx_hash=str(paid.get("tx_hash") or ""),
        request_id=paid["request_id"], client_address=payer, payer_key=key)
    reply["paid_directly"] = {"tx_hash": paid.get("tx_hash"),
                              "request_id": paid["request_id"], "token": token,
                              "amount": price}
    if reply.get("error"):
        # An error reply reaches the agent as its text alone, so the payment
        # to resend on goes in the text too.
        reply["error"] = (f"{reply['error']} (resend with paid_directly = "
                          f"{{\"tx_hash\": \"{paid.get('tx_hash')}\", "
                          f"\"request_id\": \"{paid['request_id']}\"}})")
    return reply


async def _open_session(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Open a session to a session service on the caller's credits and hand
    it to a local port (atn/service_sessions.py)."""
    from .service_sessions import open_local_session

    args = input.get("args") if input.get("args") is not None else {}
    if not isinstance(args, dict):
        return {"error": "'args' must be an object"}
    ref = await _service_ref(runtime, input)
    if ref.get("error"):
        return ref
    if not ref.get("active"):
        return {"error": "that service is retired"}
    blocked = await _sanctioned(runtime, ref["provider"], "buy services from")
    if blocked:
        return blocked
    spec, price_list = await _service_terms(runtime, ref["spec_digest"], ref["provider"])
    if spec.get("mode") == "request":
        return {"error": "this is a request service: use request_service"}
    if price_list is None:
        return {"error": _NO_PRICE_LIST}
    buyer = _buyer(runtime, input.get("_caller_id"))
    if any(int(v or 0) > 0 for v in (price_list.get("prices") or {}).values()):
        # A priced session is paid from credits only, never directly.
        if isinstance(buyer, dict):
            return buyer
        from .service_prices import price_token
        token = price_token(price_list)
        book = getattr(runtime, "channel_book", None)
        if not token or book is None or book.get(buyer[0], ref["provider"], token) is None:
            return {"error": "a session is paid from your credits with its provider "
                             f"in the service's token {token or '(none named)'}: "
                             "open_credits in that token first, then open the session"}
    payer, key = buyer if isinstance(buyer, tuple) else ("", "")
    return await open_local_session(
        runtime, payer_key=key, payer=payer, provider_address=ref["provider"],
        spec_digest=ref["spec_digest"], args=args)


async def _credits(runtime: Runtime, input: dict[str, Any], kind: str) -> dict[str, Any]:
    from .on_chain import ServiceMarketClient
    from . import service_channels as sc
    buyer = _buyer(runtime, input.get("_caller_id"))
    if isinstance(buyer, dict):
        return buyer
    payer, key = buyer
    book = getattr(runtime, "channel_book", None)
    if kind == "list":
        return {"credits": [{"provider": ch["provider"], **sc.credits_view(ch)}
                            for ch in (book.all_open() if book is not None else [])
                            if str(ch.get("payer", "")).lower() == payer.lower()]}
    provider = str(input.get("provider_address") or "").strip()
    if input.get("service_id") not in (None, ""):
        # A service names its provider and, in its price list, its token.
        ref = await _service_ref(runtime, input)
        if ref.get("error"):
            return ref
        provider = ref["provider"]
        if not input.get("token"):
            from .service_prices import price_token
            _, price_list = await _service_terms(runtime, ref["spec_digest"], provider)
            token = price_token(price_list)
            if token:
                input = {**input, "token": token}
    if not provider:
        return {"error": "Name the provider: 'service_id' (a service of theirs, "
                         "from find_services; its token is used) or "
                         "'provider_address' with 'token'"}
    amount = 0
    if kind != "close":
        try:
            amount = int(input.get("deposit") if kind == "open" else input.get("amount"))
        except (TypeError, ValueError):
            return {"error": "the amount must be whole base units of the token"}
    if kind == "open":
        blocked = await _sanctioned(runtime, provider, "buy services from")
        if blocked:
            return blocked
    smc = ServiceMarketClient(runtime._config.rpb)
    if book is None or not smc.channel_available:
        return {"error": "PaymentChannel not configured on this daemon"}
    if kind == "open":
        return await sc.open_credits(book, smc, key, payer, provider,
                                     input.get("token"), amount)
    token, err = sc.resolve_credits_token(book, payer, provider, input.get("token"))
    if err:
        return {"error": err}
    if kind == "close":
        return await sc.close_credits(book, smc, key, payer, provider, token)
    return await sc.top_up(book, smc, key, payer, provider, token, amount)


async def _open_credits(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    return await _credits(runtime, input, "open")


async def _top_up_credits(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    return await _credits(runtime, input, "top_up")


async def _close_credits(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    return await _credits(runtime, input, "close")


async def _list_credits(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    return await _credits(runtime, input, "list")


async def _review_service(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """A buyer's review of a service, signed with the key it pays with
    (the operator's for an external Agent and the owner surface). It counts
    once the reviewer has paid the provider on chain."""
    store = getattr(runtime, "service_reviews", None)
    if store is None:
        return {"error": "this daemon keeps no service reviews"}
    ref = await _service_ref(runtime, input)
    if ref.get("error"):
        return ref
    buyer = _buyer(runtime, input.get("_caller_id"))
    if isinstance(buyer, dict):
        return buyer
    fields = {k: input.get(k) for k in ("correctness", "simplicity", "novelty", "malware")}
    return await asyncio.to_thread(
        store.review, buyer[1], provider=ref["provider"], spec_digest=ref["spec_digest"],
        fields=fields, axes=input.get("axes"), note=str(input.get("note") or ""),
        evidence=str(input.get("evidence") or ""))


# ---------------------------------------------------------------------------
# Per-agent conversations (UI-facing, not exposed to agent LLMs)
# ---------------------------------------------------------------------------

async def _get_agent_conversation(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Get conversation history for a cognitive agent."""
    agent_id = input.get("agent_id", "")
    if not agent_id:
        return {"error": "Missing 'agent_id'"}
    defn = runtime.get_agent(agent_id)
    if defn is None:
        return {"error": f"Agent '{agent_id}' not found"}
    if defn.mode != AgentMode.COGNITIVE:
        return {"error": f"Agent '{agent_id}' is not a cognitive agent"}

    store = runtime.get_agent_conversation_store(agent_id)

    limit = input.get("limit")
    offset = input.get("offset")

    # Cursor paging (survey 2026-10-26): ``before`` is a turn index from the
    # start, stable while turns are appended. Each turn carries its
    # ``index``; the next older page is ``before=<returned start>``.
    if limit is not None and (input.get("before") is not None
                              or input.get("cursor")):
        before = input.get("before")
        turns, start, total = store.get_turns_before(
            None if before is None else int(before), min(int(limit), 200))
        return {
            "agent_id": agent_id,
            "turns": [{**t.to_dict(), "index": start + i}
                      for i, t in enumerate(turns)],
            "count": len(turns),
            "total": total,
            "before": start,
            "has_more": start > 0,
        }

    if limit is not None:
        limit = min(int(limit), 200)
        offset = int(offset) if offset is not None else 0
        turns, total = store.get_turns_page(limit=limit, offset=offset)
        return {
            "agent_id": agent_id,
            "turns": [t.to_dict() for t in turns],
            "count": len(turns),
            "total": total,
            "offset": offset,
            "has_more": (offset + len(turns)) < total,
        }

    turns = store.get_turns()
    return {
        "agent_id": agent_id,
        "turns": [t.to_dict() for t in turns],
        "count": len(turns),
        "total": len(turns),
    }


async def _send_agent_message(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Send a user message to a cognitive agent."""
    agent_id = input.get("agent_id", "")
    content = input.get("content", "")
    if not agent_id:
        return {"error": "Missing 'agent_id'"}
    if not content:
        return {"error": "Missing 'content'"}
    return await runtime.send_agent_message(agent_id, content)


async def _get_history(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    agent_id = input["agent_id"]
    if runtime.get_agent(agent_id) is None:
        return {"error": f"Agent '{agent_id}' not found."}
    visible = _visible_ids(runtime, input)
    if visible is not None and agent_id not in visible:
        return _not_visible(agent_id)
    limit = min(input.get("limit", 20), 50)
    records = runtime.execution_log.get_history(agent_id, limit=limit)
    return {
        "agent_id": agent_id,
        "count": len(records),
        "executions": [
            {
                "execution_id": rec.execution_id,
                "status": rec.status.value,
                "trigger_source": rec.trigger_source,
                "started_at": rec.started_at.isoformat() if rec.started_at else None,
                "completed_at": rec.completed_at.isoformat() if rec.completed_at else None,
                "step_count": len(rec.step_results),
                "error": rec.error,
            }
            for rec in records
        ],
    }


# ---------------------------------------------------------------------------
# Planning & goal tool executors
# ---------------------------------------------------------------------------

async def _get_goals(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Goals are agents — list all agents as goals."""
    status_filter = input.get("status")
    _STATUS_MAP = {
        "active": (AgentStatus.ACTIVE, AgentStatus.RUNNING),
        "completed": (AgentStatus.COMPLETED,),
        "paused": (AgentStatus.STOPPED,),
        "abandoned": (AgentStatus.ERROR,),
    }
    goals: list[dict[str, Any]] = []
    for defn, agent_status in runtime.list_agents():
        # Map agent status to goal status
        if agent_status in (AgentStatus.ACTIVE, AgentStatus.RUNNING):
            goal_status = "active"
        elif agent_status == AgentStatus.COMPLETED:
            goal_status = "completed"
        elif agent_status == AgentStatus.STOPPED:
            goal_status = "paused"
        elif agent_status == AgentStatus.ERROR:
            goal_status = "abandoned"
        else:
            goal_status = agent_status.value
        if status_filter and goal_status != status_filter:
            continue
        goals.append({
            "id": defn.id,
            "title": defn.name,
            "description": defn.task_prompt or defn.description,
            "status": goal_status,
            "agent_status": agent_status.value,
            "model": defn.model,
        })
    return {"goals": goals}


async def _add_goal(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Add a goal by creating a cognitive agent."""
    title = input["title"]
    description = input["description"]
    # Generate a unique agent ID from the title
    import re
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40]
    agent_id = f"goal-{slug}"

    # Ensure uniqueness
    if runtime.get_agent(agent_id) is not None:
        agent_id = f"{agent_id}-{__import__('uuid').uuid4().hex[:6]}"

    result = await _create_agent(runtime, {
        "id": agent_id,
        "name": title,
        "mode": "cognitive",
        "prompt": description,
        "description": f"Goal: {description}",
        "provider": input.get("provider", ""),
        "model": input.get("model", ""),
    })
    if "error" in result:
        return result
    return {"goal_id": result["agent_id"], "title": title, "description": description, "status": "added"}


async def _update_goal(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Update a goal by updating the underlying agent."""
    goal_id = input["goal_id"]
    defn = runtime.get_agent(goal_id)
    if defn is None:
        return {"error": f"Goal '{goal_id}' not found."}

    update_input: dict[str, Any] = {"agent_id": goal_id}

    if "title" in input and input["title"] is not None:
        update_input["name"] = input["title"]
    if "description" in input and input["description"] is not None:
        defn.task_prompt = input["description"]
        defn.description = f"Goal: {input['description']}"

    # Map goal status to agent operations
    status = input.get("status")
    if status == "active":
        await runtime.activate_agent(goal_id)
    elif status == "paused":
        await runtime.deactivate_agent(goal_id)
    elif status == "completed":
        await runtime.deactivate_agent(goal_id)
    elif status == "abandoned":
        await runtime.deactivate_agent(goal_id)

    result = await _update_agent(runtime, update_input)
    if "error" in result:
        return result

    return {"goal_id": goal_id, "status": "updated", "changed": result.get("changed", [])}


async def _get_projects(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    profile = runtime.user_profile.get_profile()
    return {"projects": profile.projects}


async def _add_project(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    project = runtime.user_profile.add_project({
        "title": input["title"],
        "description": input.get("description", ""),
        "goal_link": input.get("goal_link", ""),
        "next_steps": input.get("next_steps", ""),
    })
    return {"project": project, "status": "added"}


async def _update_project(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    project_id = input["project_id"]
    updates = {k: v for k, v in input.items() if k != "project_id" and v is not None}
    result = runtime.user_profile.update_project(project_id, updates)
    if result is None:
        return {"error": f"Project '{project_id}' not found."}
    return {"project": result, "status": "updated"}


async def _get_credit_budget(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    budgets = runtime.credit_budget.get_all()
    utilization = runtime.credit_budget.get_utilization()
    remaining = runtime.credit_budget.remaining_budget()
    return {
        "budgets": [
            {
                "provider": b.provider,
                "period": b.period,
                "token_limit": b.token_limit,
                "tokens_used": b.tokens_used,
                "remaining": remaining.get(b.provider, -1),
                "utilization": round(utilization.get(b.provider, 0.0), 4),
                "auto_allocate": b.auto_allocate,
            }
            for b in budgets
        ],
    }


async def _get_my_budget_status(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Return the calling agent's budget posture.

    Includes own caps, ancestors' caps + headroom, and subscription utilization
    for any provider whose name maps to a known subscription bridge.
    """
    caller_id = input.get("_caller_id") or OWNER_ID
    own = runtime.registry.get_budget_info(caller_id)

    # Uniform effective-limits rail: an agent WITHOUT a per-agent budget must
    # see its limits through the SAME shape/verbiage as a budgeted one — for it
    # the "budget" is the daemon-wide provider ceiling (dollar cap or inferred
    # subscription remaining). Route both cases through one function.
    from .effective_limits import compute_effective_limits
    effective = compute_effective_limits(
        caller_id,
        registry=runtime.registry,
        metering=getattr(runtime, "metering", None),
        config=getattr(runtime, "_config", None),
        providers=getattr(runtime, "providers", None),
    ).to_dict()

    # Walk ancestors: report each one's cap and remaining headroom for the
    # providers the caller has declared (or for all of theirs if caller has none).
    ancestors: list[dict[str, Any]] = []
    cur_defn = runtime.registry.get_agent(caller_id)
    seen: set[str] = {caller_id}
    while cur_defn and cur_defn.parent_id:
        parent_id = runtime.registry._resolve_parent_agent_id(cur_defn.parent_id)
        if parent_id in seen or parent_id not in runtime.registry._agents:
            break
        seen.add(parent_id)
        info = runtime.registry.get_budget_info(parent_id)
        if info:
            ancestors.append({
                "agent_id": parent_id,
                "budgets": info,
            })
        cur_defn = runtime.registry.get_agent(parent_id)

    # Subscription utilization (Claude Max, etc.). Only relevant if the agent
    # uses a subscription provider. We check the active providers map for a
    # provider whose `_rate_limits` is populated.
    subscription: dict[str, Any] = {}
    try:
        active = getattr(runtime, "_active_providers", None) or {}
        for prov in active.values():
            if hasattr(prov, "_rate_limits") and getattr(prov, "_rate_limits"):
                subscription[getattr(prov, "name", "unknown")] = {
                    "rate_limits": dict(prov._rate_limits),
                    "tokens_per_percent": getattr(prov, "tokens_per_percent", None),
                    "tokens_per_pct_by_class": getattr(
                        prov, "tokens_per_pct_by_class", {},
                    ),
                }
    except Exception:
        pass

    # P5: an isolated bridge agent's provider lives in the WORKER, not in
    # ``_active_providers``, so the live-provider scan above finds nothing for it.
    # The worker reports its subscription snapshot (rate_limits +
    # tokens_per_pct_by_class) on execution_done; WorkerHost caches it under the
    # agent_id in ``provider_manager._cached_session_stats``. Consult that cache
    # for the CALLER so get_my_budget_status answers for isolated bridge agents.
    # The snapshot is as-of the last completed agent-loop run (see WorkerHost).
    try:
        pmgr = getattr(runtime, "providers", None)
        cache = getattr(pmgr, "_cached_session_stats", None)
        cached = cache.get(caller_id) if isinstance(cache, dict) else None
        caller_defn = runtime.registry.get_agent(caller_id)
        key = _effective_provider(runtime, caller_defn) if caller_defn else ""
        rl = cached.get("rate_limits") if isinstance(cached, dict) else None
        if not key:
            pass
        elif rl and key not in subscription:
            subscription[key] = {
                "rate_limits": dict(rl),
                "tokens_per_percent": cached.get("tokens_per_percent"),
                "tokens_per_pct_by_class": cached.get(
                    "tokens_per_pct_by_class", {}),
                "source": "worker-snapshot",
            }
        elif not rl and key not in subscription:
            # Supervised bridge agent but no usable snapshot yet — either no
            # cache entry at all (common: first turn hasn't completed) or an
            # entry with empty rate_limits. Answer "known-unknown" rather than
            # silently empty so the caller can tell the difference. This must
            # fire even when ``cached is None``, so it lives OUTSIDE the
            # isinstance(cached, dict) guard.
            is_supervised = False
            sup = getattr(runtime, "supervisor", None)
            if sup is not None:
                try:
                    is_supervised = bool(sup.is_supervised(caller_id))
                except Exception:
                    is_supervised = False
            if is_supervised:
                subscription[key] = {
                    "status": "at-worker",
                    "rate_limits": {},
                    "source": "worker-snapshot-pending",
                }
    except Exception:
        pass

    return {
        "caller_id": caller_id,
        "own": own,
        "effective_limits": effective,
        "ancestors": ancestors,
        "subscription": subscription,
    }


# §13 get_usage: cache the (possibly network-backed) usage payload per caller
# so an agent polling get_usage every turn doesn't fire a probe call each time.
_USAGE_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_USAGE_CACHE_TTL = 60.0


async def _get_usage(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Return the caller's provider usage (§13).

    Bridge (Claude Max) callers get the cached subscription-window utilization
    (5h/7d + reset times from ``BridgeProvider.refresh_usage``) plus their own
    per-provider budget counters. API/local callers get cumulative session
    tokens vs their configured budget. Cached ~60s per caller.
    """
    import time
    from .providers.bridge import BridgeProvider

    caller_id = input.get("_caller_id") or OWNER_ID

    cached = _USAGE_CACHE.get(caller_id)
    if cached is not None and (time.monotonic() - cached[0]) < _USAGE_CACHE_TTL:
        return {**cached[1], "cached": True}

    result: dict[str, Any] = {"caller_id": caller_id}

    # The caller's own per-provider budget counters (works for every provider).
    try:
        result["budgets"] = runtime.registry.get_budget_info(caller_id)
    except Exception:
        result["budgets"] = {}

    pmgr = getattr(runtime, "providers", None)
    active = getattr(pmgr, "_active_providers", None) if pmgr else None
    provider = active.get(caller_id) if isinstance(active, dict) else None

    if isinstance(provider, BridgeProvider):
        # Subscription-window utilization. Prefer the already-cached
        # rate_limits; only hit the network if we've never populated them.
        result["provider"] = getattr(provider, "provider_id", None) or provider.name
        rate_limits = dict(getattr(provider, "_rate_limits", {}) or {})
        if not rate_limits:
            try:
                rate_limits = await provider.refresh_usage()
            except Exception as exc:
                log.warning("get_usage: refresh_usage failed for %s: %s", caller_id, exc)
                rate_limits = {}
        result["subscription"] = {"rate_limits": rate_limits}
        # Session token counters, if the bridge exposes them.
        try:
            stats = provider.session_stats
            result["session"] = {
                "cumulative_input_tokens": stats.get("cumulative_input_tokens"),
                "cumulative_output_tokens": stats.get("cumulative_output_tokens"),
                "context_used_pct": stats.get("context_used_pct"),
            }
        except Exception:
            pass
    else:
        # API / local provider: cumulative session tokens vs configured budget.
        if provider is not None and hasattr(provider, "session_stats"):
            try:
                stats = provider.session_stats
                result["provider"] = getattr(provider, "name", "unknown")
                result["session"] = stats
            except Exception:
                result["provider"] = getattr(provider, "name", "unknown")
        else:
            # No live provider (e.g. isolated worker) — fall back to the cached
            # session-stats snapshot the worker reported on execution_done.
            cache = getattr(pmgr, "_cached_session_stats", None)
            snap = cache.get(caller_id) if isinstance(cache, dict) else None
            if snap:
                result["session"] = snap
                if snap.get("rate_limits"):
                    result["subscription"] = {"rate_limits": snap["rate_limits"]}

    _USAGE_CACHE[caller_id] = (time.monotonic(), result)
    return {**result, "cached": False}


async def _metering_report(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Daemon-wide operational metering report for the admin agent.

    Thin wrapper over MeteringService.report — all math is deterministic in
    metering.py; this only shapes the args and handles the missing-service case.
    """
    metering = getattr(runtime, "metering", None)
    if metering is None:
        return {"error": "metering service unavailable on this daemon"}
    try:
        window_hours = float(input.get("window_hours", 24) or 24)
    except (TypeError, ValueError):
        window_hours = 24.0
    bucket = input.get("bucket", "hour")
    if bucket not in ("hour", "day"):
        bucket = "hour"
    try:
        return metering.report(window_hours=window_hours, bucket=bucket)
    except Exception as exc:
        log.warning("metering_report failed: %s", exc, exc_info=True)
        return {"error": f"metering report failed: {exc}"}


async def _set_credit_budget(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    b = runtime.credit_budget.set_budget(
        provider=input["provider"],
        token_limit=input["token_limit"],
        period=input.get("period", "monthly"),
        auto_allocate=input.get("auto_allocate", True),
    )
    return {
        "provider": b.provider,
        "token_limit": b.token_limit,
        "period": b.period,
        "auto_allocate": b.auto_allocate,
        "status": "configured",
    }


async def _propose_task(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    task_type_str = input.get("task_type", "automation")
    try:
        task_type = TaskType(task_type_str)
    except ValueError:
        return {"error": f"Invalid task_type: {task_type_str}"}

    task = PlanningTask(
        id=PlanningTask.generate_id(),
        goal_id=input["goal_id"],
        title=input["title"],
        description=input.get("description", ""),
        task_type=task_type,
    )
    runtime.planning_tasks.append(task)
    runtime._save_planning_tasks()
    return {
        "task_id": task.id,
        "goal_id": task.goal_id,
        "title": task.title,
        "task_type": task.task_type.value,
        "status": "proposed",
    }


async def _list_tasks(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    tasks = runtime.planning_tasks
    # Apply filters
    status_filter = input.get("status")
    goal_filter = input.get("goal_id")
    if status_filter:
        tasks = [t for t in tasks if t.status.value == status_filter]
    if goal_filter:
        tasks = [t for t in tasks if t.goal_id == goal_filter]
    return {
        "tasks": [
            {
                "id": t.id,
                "goal_id": t.goal_id,
                "title": t.title,
                "description": t.description,
                "task_type": t.task_type.value,
                "status": t.status.value,
                "agent_id": t.agent_id,
                "calendar_event_id": t.calendar_event_id,
                "created_at": t.created_at.isoformat(),
                "completed_at": t.completed_at.isoformat() if t.completed_at else None,
            }
            for t in tasks
        ],
        "count": len(tasks),
    }


async def _get_user_profile(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    store = runtime.user_profile
    section = (input.get("section") or "").strip()
    if section:
        body = store.read_dossier_section(section)
        if body is None:
            return {"error": f"No dossier section '{section}'",
                    "sections": store.dossier_sections()}
        return {"section": section, "content": body}

    p = store.get_profile()
    dossier = store.read_dossier()
    return {
        "dossier": dossier or "(empty — the dossier has not been written yet)",
        "sections": store.dossier_sections(),
        # Goals are agents (see _get_goals) — every registered agent counts.
        "goal_count": len(runtime.list_agents()),
        "project_count": len(p.projects),
        "jurisdiction_id": p.jurisdiction_id,
    }


# Guard against a single write bloating the dossier past what every profile-
# granted agent then drags into context on read.
_DOSSIER_SECTION_MAX_CHARS = 20_000


async def _update_user_profile(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    section = (input.get("section") or "").strip()
    if not section:
        return {"error": "Missing 'section'"}
    content = input.get("content") or ""
    if len(content) > _DOSSIER_SECTION_MAX_CHARS:
        return {"error": f"Section content too large "
                         f"({len(content)} > {_DOSSIER_SECTION_MAX_CHARS} chars) — "
                         "summarize; the dossier is a distillate, not an archive"}
    mode = input.get("mode") or "replace"
    try:
        return runtime.user_profile.write_dossier_section(section, content, mode)
    except ValueError as exc:
        return {"error": str(exc)}


async def _approve_task(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Approve a proposed planning task (UI-facing)."""
    task_id = input.get("task_id", "")
    for t in runtime.planning_tasks:
        if t.id == task_id:
            if t.status != TaskStatus.PROPOSED:
                return {"error": f"Task '{task_id}' is not in proposed state (current: {t.status.value})."}
            t.status = TaskStatus.APPROVED
            runtime._save_planning_tasks()
            return {"task_id": task_id, "status": "approved"}
    return {"error": f"Task '{task_id}' not found."}


async def _reject_task(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Reject a proposed planning task (UI-facing)."""
    task_id = input.get("task_id", "")
    for t in runtime.planning_tasks:
        if t.id == task_id:
            if t.status != TaskStatus.PROPOSED:
                return {"error": f"Task '{task_id}' is not in proposed state (current: {t.status.value})."}
            t.status = TaskStatus.REJECTED
            runtime._save_planning_tasks()
            return {"task_id": task_id, "status": "rejected"}
    return {"error": f"Task '{task_id}' not found."}


# ---------------------------------------------------------------------------
# Sub-agent tools — scoped tool surface for child cognitive agents
# ---------------------------------------------------------------------------

# Sub-agents get a scoped subset of tools — enough for fractal recursion.
# Any cognitive agent can spawn children (via create_agent), manage them,
# and read their output.
_DELEGATE_TOOL_NAMES = {
    "create_agent",       # fractal recursion (spawn child cognitive agents)
    "update_agent",       # update self or direct children
    "delegate_status",    # check sub-agent status with timestamps
    "delegate_collect",   # wait for sub-agent result
    "delegate_message",   # send message to running sub-agent
    "get_latest_thought", # lightweight check on agent activity
    "get_children_status",  # compact status for all direct children
    "trigger_run",    # trigger agent execution
    "get_output",     # read child agent output
    "post_message",   # communicate with other agents
    "get_snapshot",   # see system state
    "compact_agent",  # §15 compact a direct child's context
    "group_create",   # open a peer group over own children
}


def _get_delegate_tools() -> list[dict[str, Any]]:
    """Build the tool list for a delegate sub-agent."""
    return [
        {"name": t.name, "description": t.description, "input_schema": t.input_schema}
        for t in _TOOLS
        if t.name in _DELEGATE_TOOL_NAMES
    ]


# ---------------------------------------------------------------------------
# Tool categories — granular tool selection for agent creation
# ---------------------------------------------------------------------------
# Categories map to tool names.  An agent's `tools` list can contain:
#   - Category names (e.g. "delegation", "messaging") → expanded to tool names
#   - Legacy flags: "atn_full" → all tools, "atn_core" → delegate subset
#   - "sdk_builtin" / "connectors" → handled by execution_engine, not here

_TOOL_CATEGORIES: dict[str, set[str]] = {
    "delegation": {
        "create_agent", "update_agent", "delegate_status", "delegate_collect",
        "delegate_message", "get_latest_thought", "get_children_status",
        "trigger_run", "get_output", "compact_agent", "group_create",
    },
    "messaging": {"post_message"},
    "observation": {"get_snapshot", "list_agents", "get_agent", "get_execution", "get_history"},
    "lifecycle": {"activate_agent", "deactivate_agent", "kill_agent", "kill_execution",
                  "remove_agent", "compact_agent"},
    "connectors": {"list_connectors", "add_connector", "get_connector_tools", "use_connector", "remove_connector"},
    # Discovery (probe_tools) and the post-use review (attest_tools) ride
    # the same bundle as list/use (v3): every agent that can USE registered
    # tools must be able to search for them and review them — the review is
    # the signal that routes discovery, so a use-without-review surface
    # would be a broken grant.
    "unified_tools": {"list_tools", "use_tool", "probe_tools", "attest_tools",
                      "fetch_evidence"},
    # Tool substrate (docs/tool_substrate.md): authoring is opt-in per
    # agent. attest_tools also stays here for back-compat with existing
    # toolsmith-only grants.
    "toolsmith": {"register_tool", "attest_tools"},
    # Publishing is deliberately its OWN bundle (user, 2026-07-05):
    # whether an agent may publish its tools to the substrate is a
    # case-by-case grant — having toolsmith never implies it.
    "publishing": {"publish_tool"},
    # Vetting is the validator/inspection role (v4.1 gradient trust) —
    # its own case-by-case grant, same doctrine as publishing: reading
    # foreign code and moving a tool's public rating with your reputation
    # is not implied by authoring or publishing.
    "vetting": {"vet_tool"},
    # Adoption (spec: Adoption rail) — the agent may PROPOSE installing
    # network tools; the owner approves per tool. Case-by-case grant:
    # publishing risks reputation, adoption risks the host.
    "adoption": {"adopt_tool"},
    "planning": {"get_goals", "add_goal", "update_goal", "get_projects", "add_project", "update_project",
                 "propose_task", "list_tasks"},
    "budget": {"get_credit_budget", "set_credit_budget", "get_usage"},
    # Ops/admin: daemon-wide metering view (cost series, cache anomalies,
    # per-agent burn, quota trajectory). Its own bundle — reading the whole
    # daemon's spend is a privileged, admin-only surface, not implied by an
    # agent knowing its own budget (get_usage / get_my_budget_status).
    "metering": {"metering_report"},
    "identity": {"register_on_chain"},
    # Any transaction from the operator (Decision 2026-11-08). Granted to
    # every external agent whatever its bundles (execute_tool); refused
    # to native agents by the executor.
    "transactions": {"send_transaction"},
    # Services (docs/services_market.md): its own case-by-case bundle.
    # find_services is read-only discovery; register_service and
    # set_service_prices sell; the rest buy (requests, sessions, credits,
    # reviews). Kept off the progressive surface.
    "services": {"find_services", "list_index_tokens", "register_service",
                 "set_service_prices", "request_service", "open_session", "open_credits",
                 "top_up_credits", "close_credits", "list_credits",
                 "review_service"},
    # The buying half alone, granted to external agents by default.
    "services_buy": {"find_services", "list_index_tokens", "request_service",
                     "open_session",
                     "open_credits", "top_up_credits", "close_credits",
                     "list_credits", "review_service"},
    # User-memory bundle: read + write the dossier (USER.md). One grant —
    # an agent trusted to know the user is trusted to keep the record
    # current. Assignable to ANY agent; nothing about it is Kevin-specific.
    "profile": {"get_user_profile", "update_user_profile"},
    # "shell" (bash/read_file/write_file/list_directory/search_files) is NOT a
    # normal category: its tools live in shell_tools.py, not _TOOLS, and are
    # appended by execution_engine for non-bridge providers. resolve_tool_surface
    # skips it (like "sdk_builtin"). §9: non-bridge agents opt in via
    # tools=["shell", ...] instead of getting the whole schema block by default.
    "shell": set(),
    # "web" (web_search/web_fetch) works the same way: tools live in
    # web_tools.py and execution_engine appends them for non-bridge
    # providers; bridges get WebSearch/WebFetch natively via sdk_builtin.
    "web": set(),
}


# High-frequency tools always included in the progressive surface.
# Everything else is discoverable via list_tools/use_tool.
_PROGRESSIVE_DIRECT_TOOLS = {
    "create_agent", "update_agent",
    "post_message", "get_snapshot", "get_output",
    "delegate_status", "delegate_collect", "get_children_status",
    "list_tools", "use_tool",
}


# Tools every agent may call regardless of its grant: its OWN budget
# status is not a capability, it is self-knowledge (and nothing else is
# uncategorised — see _TOOL_CATEGORIES above).
_ALWAYS_GRANTED_TOOLS: frozenset[str] = frozenset({
    "get_my_budget_status",
    # Group membership is the grant (each call is membership-checked).
    "group_post", "group_read", "group_list", "group_pass",
})


def resolve_tool_grant(tool_spec: list[str]) -> set[str] | None:
    """Resolve a tool spec to the core-tool names the agent may CALL.

    ``resolve_tool_surface`` decides what an agent SEES in its schema
    block; this decides what it may invoke through ``use_tool`` /
    ``execute_tool``. They differ in two deliberate places:

    * ``atn_progressive`` shows only the high-frequency tools directly
      but intends the rest to stay reachable via list_tools/use_tool, so
      it grants everything.
    * ``None`` (returned for an empty / bundle-free spec) means "no
      declared grant, do not restrict" — the gate only binds where the
      owner actually chose bundles.
    """
    if not tool_spec or "atn_full" in tool_spec or "atn_progressive" in tool_spec:
        return None

    granted: set[str] = set(_ALWAYS_GRANTED_TOOLS)
    saw_grant = False
    for spec in tool_spec:
        if spec == "connectors":
            # The connectors bundle grants the connector tools
            # (use_connector, ...) without by itself declaring a narrowing
            # grant: a spec of only ["connectors"] stays unrestricted.
            granted.update(_TOOL_CATEGORIES["connectors"])
            continue
        if spec in ("sdk_builtin", "shell", "web"):
            continue  # handled by execution_engine, not a core-tool grant
        saw_grant = True
        if spec == "atn_core":
            granted.update(_DELEGATE_TOOL_NAMES)
        elif spec in _TOOL_CATEGORIES:
            granted.update(_TOOL_CATEGORIES[spec])
        else:
            granted.add(spec)  # explicit tool name

    # Nothing resolved (e.g. only "sdk_builtin"): no declared core-tool
    # grant, so no restriction — same fall-through resolve_tool_surface
    # takes when it drops back to the delegate set.
    return granted if saw_grant else None


def caller_may_use_connectors(runtime: "Runtime", caller_id: str | None) -> bool:
    """True when ``caller_id`` may call the owner's MCP connectors.

    The same rule ``execute_tool`` applies to ``use_connector``: the owner
    is unrestricted, an agent with no declared bundles is unrestricted,
    and any other agent must hold the ``connectors`` bundle.
    """
    if is_owner_caller(caller_id):
        return True
    defn = runtime.get_agent(caller_id)
    granted = resolve_tool_grant(list(defn.tools) if defn else [])
    return granted is None or "use_connector" in granted


def resolve_tool_surface(tool_spec: list[str]) -> list[dict[str, Any]]:
    """Resolve a tool spec (categories, flags, or tool names) to tool definitions.

    Returns a list of tool dicts ready for the bridge.
    """
    _refresh_review_tools()
    if not tool_spec:
        # Default: delegate subset
        return _get_delegate_tools()

    # Legacy flags
    if "atn_full" in tool_spec:
        return get_tool_definitions_for_bridge()

    # Progressive: high-frequency tools direct, rest via list_tools/use_tool
    if "atn_progressive" in tool_spec:
        return [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in _TOOLS
            if t.name in _PROGRESSIVE_DIRECT_TOOLS
        ]

    # Collect tool names from categories and explicit names
    resolved_names: set[str] = set()

    for spec in tool_spec:
        if spec in ("sdk_builtin", "connectors", "shell", "web"):
            continue  # handled by execution_engine (shell/web → their modules, §9)
        if spec == "atn_core":
            resolved_names.update(_DELEGATE_TOOL_NAMES)
        elif spec in _TOOL_CATEGORIES:
            resolved_names.update(_TOOL_CATEGORIES[spec])
        else:
            # Treat as an explicit tool name
            resolved_names.add(spec)

    # If nothing resolved (e.g. only "sdk_builtin"), fall back to delegate set
    if not resolved_names:
        return _get_delegate_tools()

    return [
        {"name": t.name, "description": t.description, "input_schema": t.input_schema}
        for t in _TOOLS
        if t.name in resolved_names
    ]


async def _delegate_status(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Check the status of a delegate sub-agent via the unified agent registry."""
    from datetime import datetime, timezone

    agent_id = input.get("agent_id", "")
    if not agent_id:
        return {"error": "Missing 'agent_id'."}

    # Check unified agent registry
    defn = runtime.get_agent(agent_id)
    if defn and defn.mode == AgentMode.COGNITIVE:
        status = runtime.get_status(agent_id)
        info: dict[str, Any] = {
            "agent_id": agent_id,
            "status": _agent_status_to_delegate(status),
            "title": defn.name,
            "agent_type": defn.agent_type,
        }

        # Expose timestamps from DelegateRegistry
        node = runtime.delegate_registry.get_node(agent_id)
        if node:
            info["started_at"] = node.created_at.isoformat()
            if node.completed_at:
                info["completed_at"] = node.completed_at.isoformat()
            elif node.status in (DelegateStatus.PENDING, DelegateStatus.RUNNING):
                elapsed = (datetime.now(timezone.utc) - node.created_at).total_seconds()
                info["running_duration"] = f"{elapsed:.1f}s"

        # Include current output text
        output_text = runtime.get_delegate_output(agent_id)
        if output_text:
            info["output_preview"] = output_text[-2000:] if len(output_text) > 2000 else output_text
            info["output_length"] = len(output_text)
        # Include output store data if completed
        stored = runtime.output_store.read(agent_id)
        if stored and isinstance(stored.data, dict):
            if stored.data.get("usage"):
                info["tokens_used"] = sum(stored.data["usage"].values())
            if stored.data.get("result"):
                info["result"] = stored.data["result"]
        return info

    return {"error": f"Unknown delegate: {agent_id}"}


async def _delegate_message(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Send a message to a running cognitive sub-agent."""
    agent_id = input.get("agent_id", "")
    content = input.get("content", "")
    if not agent_id:
        return {"error": "Missing 'agent_id'."}
    if not content:
        return {"error": "Missing 'content'."}

    # Sender attribution: a delegate_message from an agent carries its id.
    # The live injection has no source field, so the label goes in the text;
    # the inbox fallback carries the real source and the engine labels it.
    caller_id = input.get("_caller_id")
    sender = caller_id if (caller_id and not is_owner_caller(caller_id)) else ""
    live_content = f"[from {sender}] {content}" if sender else content

    # Try live injection (direct delivery). Dual-mode: for an in-process agent
    # this hits the daemon-resident provider; for an ISOLATED worker the
    # provider lives in the worker, so control.send_delegate_message routes the
    # injection over the IPC "send_user_message" cmd. Either way a True return
    # means the running loop received it.
    control = getattr(runtime, "control", None)
    if control is not None:
        try:
            if await control.send_delegate_message(agent_id, live_content):
                return {"status": "delivered", "agent_id": agent_id}
        except Exception:
            pass  # fall through to the inbox fallback below

    # Fallback: post to inbox for agents not actively running
    # (e.g. between scheduled runs or not yet started)
    defn = runtime.get_agent(agent_id)
    if defn is not None:
        runtime.inbox.post(InboxMessage(
            id=InboxMessage.generate_id(),
            source=sender or "owner",
            target=agent_id,
            type=MessageType.WORK,
            priority=MessagePriority.HIGH,
            data={"instruction": content},
        ))
        return {"status": "queued", "agent_id": agent_id, "note": "Agent not actively running; message queued in inbox."}

    return {"error": f"Delegate '{agent_id}' is not running."}


async def _delegate_collect(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Wait for a cognitive sub-agent to finish, then return its result.

    Reads from the unified output store and execution records rather than
    a separate delegate results dict.
    """
    agent_id = input.get("agent_id", "")
    if not agent_id:
        return {"error": "Missing 'agent_id'."}

    # Check if agent is known
    defn = runtime.get_agent(agent_id)
    done_event = runtime._delegate_done.get(agent_id)

    if defn is None and done_event is None:
        return {"error": f"Unknown delegate: {agent_id}"}

    # Already finished? Check agent status.
    status = runtime.get_status(agent_id)
    if status in (AgentStatus.COMPLETED, AgentStatus.ERROR, AgentStatus.STOPPED):
        runtime._delegate_done.pop(agent_id, None)
        return _build_collect_result(runtime, agent_id)

    # Wait for completion — bounded, so a wedged child can't hold the parent's
    # tool call open forever.
    if done_event is not None:
        try:
            timeout_s = float(input.get("timeout_s") or 300)
        except (TypeError, ValueError):
            timeout_s = 300.0
        try:
            await asyncio.wait_for(done_event.wait(), timeout=timeout_s)
        except asyncio.TimeoutError:
            return {"agent_id": agent_id, "status": "still_running"}
        runtime._delegate_done.pop(agent_id, None)
        return _build_collect_result(runtime, agent_id)

    # No done event — already collected or unknown state
    return _build_collect_result(runtime, agent_id)


def _build_collect_result(runtime: "Runtime", agent_id: str) -> dict[str, Any]:
    """Build a collect result from the output store and execution records."""
    # Try output store first (populated on successful completion)
    stored = runtime.output_store.read(agent_id)
    if stored and isinstance(stored.data, dict):
        result: dict[str, Any] = {
            "agent_id": agent_id,
            "status": "completed",
            "result": stored.data.get("result", ""),
        }
        if stored.data.get("usage"):
            result["usage"] = stored.data["usage"]
        return result

    # Fall back to execution log for failures/interrupts
    status = runtime.get_status(agent_id)
    rec = runtime.execution_log.get_latest(agent_id)
    if rec is not None:
        result_text = ""
        if isinstance(rec.output, dict):
            result_text = rec.output.get("result", "")
        status_str = (
            "completed" if rec.status == ExecutionStatus.COMPLETED
            else "interrupted" if rec.status == ExecutionStatus.KILLED
            else "failed"
        )
        result = {
            "agent_id": agent_id,
            "status": status_str,
            "result": result_text,
        }
        if rec.error:
            result["error"] = rec.error
        if isinstance(rec.output, dict) and rec.output.get("usage"):
            result["usage"] = rec.output["usage"]
        return result

    # Last resort: delegate registry (backward compat)
    node = runtime.delegate_registry.get_node(agent_id)
    delegate_status = _agent_status_to_delegate(status)
    return {
        "agent_id": agent_id,
        "status": delegate_status,
        "result": node.result_preview if node else "",
        "error": node.error if node else None,
    }


def _agent_status_to_delegate(status: AgentStatus | None) -> str:
    """Map AgentStatus to the delegate status string convention."""
    if status is None:
        return "unknown"
    mapping = {
        AgentStatus.REGISTERED: "pending",
        AgentStatus.ACTIVE: "running",
        AgentStatus.RUNNING: "running",
        AgentStatus.STOPPED: "interrupted",
        AgentStatus.ERROR: "failed",
        AgentStatus.COMPLETED: "completed",
        AgentStatus.BUDGET_PAUSED: "budget_paused",
    }
    return mapping.get(status, status.value)


async def _get_latest_thought(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Return the last conversation turn for an agent, with timestamp."""
    agent_id = input.get("agent_id", "")
    if not agent_id:
        return {"error": "Missing 'agent_id'."}

    defn = runtime.get_agent(agent_id)
    if defn is None:
        return {"error": f"Unknown agent: {agent_id}"}
    visible = _visible_ids(runtime, input)
    if visible is not None and agent_id not in visible:
        return {"error": f"Unknown agent: {agent_id}"}

    store = runtime.get_agent_conversation_store(agent_id)
    turns, total = store.get_turns_page(limit=1, offset=0)
    if not turns:
        return {"agent_id": agent_id, "thought": None, "total_turns": 0}

    turn = turns[-1]
    content = turn.content
    if len(content) > 500:
        content = content[:500] + "…"

    # Find the execution_id — from the turn itself or the latest execution
    execution_id = turn.execution_id
    if not execution_id:
        rec = runtime.execution_log.get_latest(agent_id)
        if rec:
            execution_id = rec.execution_id

    return {
        "agent_id": agent_id,
        "role": turn.role,
        "content": content,
        "timestamp": turn.timestamp.isoformat(),
        "execution_id": execution_id,
        "total_turns": total,
    }


async def _get_children_status(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Get compact status for all direct children of the calling agent."""
    caller_id = input.get("_caller_id") or OWNER_ID
    children = runtime.get_children(caller_id)

    if not children:
        return {"caller_id": caller_id, "children": [], "count": 0}

    data_dir = runtime._config.data_dir
    result_children: list[dict[str, Any]] = []

    for child in children:
        child_id = child.id
        status = runtime.get_status(child_id)

        entry: dict[str, Any] = {
            "id": child_id,
            "name": child.name,
            "status": status.value if status else "unknown",
        }

        # Delegate registry info. DelegateNode tracks tool_calls (not
        # "turns") and a result preview — reading fields it doesn't have
        # crashed this tool with AttributeError.
        node = runtime.delegate_registry.get_node(child_id)
        if node:
            entry["tool_calls"] = node.tool_calls
            if node.result_preview:
                entry["result_preview"] = node.result_preview[:200]
            if node.error:
                entry["error"] = node.error

        # Determine conversation_path based on agent mode
        if child.mode == AgentMode.COGNITIVE:
            # Cognitive agents have conversation JSONL
            conv_path = data_dir / "agents" / child_id / "conversation.jsonl"
        else:
            # Non-cognitive agents use delegate output log
            conv_path = data_dir / "delegates" / f"{child_id}.log"

        entry["conversation_path"] = str(conv_path)

        # Add budget info if available
        budget_info = runtime.registry.get_budget_info(child_id)
        if budget_info:
            entry["budget"] = budget_info

        result_children.append(entry)

    return {
        "caller_id": caller_id,
        "children": result_children,
        "count": len(result_children),
    }


async def register_parent_signed(runtime: Runtime, svc: Any, defn: Any,
                                 private_key: str, peer_id: str) -> dict[str, Any]:
    """Register ``defn`` bound to its parent's household, the binding signed
    by the parent agent's key instead of the owner wallet (docs/
    multi_jurisdiction.md decision 7). The parent must be registered; the
    child inherits the parent's on-chain owner. A root agent has no parent
    and registers with the owner wallet's signature instead."""
    parent = runtime.get_agent(defn.parent_id) if defn.parent_id else None
    if parent is None:
        return {"success": False,
                "error": f"Agent '{defn.id}' is a top-level agent: it registers "
                         "with the owner wallet's signature, which only the "
                         "owner can give. Ask them to connect their wallet in "
                         "the Autonet app and approve your registration "
                         "(Household); then retry what needed it."}
    pid = getattr(parent, "identity", None)
    if pid is None or not pid.registered_on_chain:
        return {"success": False,
                "error": f"Parent agent '{parent.id}' is not registered on-chain; "
                         "register it first."}
    parent_key = runtime.registry.get_agent_key(parent.id)
    if not parent_key:
        return {"success": False,
                "error": f"No private key stored for parent agent '{parent.id}'."}
    owner = await svc.get_agent_owner(pid.address)
    if not owner or int(owner, 16) == 0:
        return {"success": False,
                "error": f"Parent agent '{parent.id}' has no owner on-chain."}
    nonce = await svc.binding_nonce(defn.identity.address)
    sig = svc.sign_binding(parent_key, defn.identity.address, pid.address, nonce)
    return await svc.register_agent_bound(
        identity=defn.identity, private_key=private_key, peer_id=peer_id,
        owner=owner, owner_sig=sig, parent=pid.address)


async def _register_on_chain(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Register a child agent on-chain via the daemon's stored private key.
    The parent agent signs the binding, so the child joins the parent's
    household without the owner wallet."""
    agent_id = str(input.get("agent_id") or input.get("_caller_id") or "")
    if not agent_id or is_owner_caller(agent_id):
        return {"error": "Missing required field: 'agent_id'"}

    # An agent may register only itself or an agent in its own subtree
    # (fractal doctrine: each level manages what sits beneath it). The
    # owner surface is unrestricted. Out-of-subtree ids read as missing so
    # peers cannot be enumerated by probing.
    caller_id = input.get("_caller_id")
    if (caller_id is not None and not is_owner_caller(caller_id)
            and agent_id not in runtime.registry.get_subtree_ids(caller_id)):
        return _not_visible(agent_id)

    defn = runtime.get_agent(agent_id)
    if defn is None:
        return {"error": f"Agent '{agent_id}' not found."}
    if not defn.identity:
        return {"error": f"Agent '{agent_id}' has no identity (no system prompt?)."}
    if _is_operator_identity(runtime, defn.identity):
        # Decision 2026-11-08: an external agent acts on chain as the
        # household's operator; there is no registration of its own.
        await runtime.registry.refresh_operator_registration(min_interval_s=0)
        registered = bool(defn.identity.registered_on_chain)
        return {
            "agent_id": agent_id, "acts_as_operator": True,
            "agent_address": defn.identity.address,
            "registered_on_chain": registered,
            "note": ("You act on chain as this household's operator "
                     f"({defn.identity.address}); there is nothing to register "
                     "for you alone. " + (
                         "The operator is registered, so you can publish and "
                         "your reviews go on chain." if registered else
                         "The operator is not registered yet: the owner "
                         "registers it in the Autonet app (Household, "
                         "operator), funds it with index tokens for bonds and "
                         "services and with gas, and delegates their REP to it. Until "
                         "then your reviews are held and submitted once it "
                         "is registered."))}
    if defn.identity.registered_on_chain:
        return {"error": f"Agent '{agent_id}' is already registered on-chain.",
                "agent_address": defn.identity.address}

    private_key = runtime.registry.get_agent_key(agent_id)
    if not private_key:
        return {"error": f"No private key stored for '{agent_id}'. "
                         "Root agents must register via the frontend wallet."}

    # Registering is joining the network: resolve the packaged registry now.
    autonet = getattr(runtime, "autonet", None)
    if autonet is not None:
        autonet.ensure_network_config()

    from .on_chain import OnChainService
    svc = OnChainService(autonet.config if autonet is not None else runtime._config.rpb)
    if not svc.available:
        return {"error": "On-chain service not configured (missing substrate_address or rpc_url)."}

    # Substrate.registerAgent needs the daemon's libp2p PeerId. Registering is
    # the signal to join the network, so start autonet if the host is not up
    # (same as the frontend's register_agent_on_chain path).
    def _peer_id() -> str:
        host = getattr(autonet, "_p2p_host", None) if autonet is not None else None
        return (getattr(host, "peer_id", "") or "") if host is not None else ""

    peer_id = _peer_id()
    if not peer_id and autonet is not None:
        start_result = await autonet.start()
        if isinstance(start_result, dict) and start_result.get("status") == "error":
            return {"error": f"Could not start autonet to register: "
                             f"{start_result.get('error', 'unknown')}"}
        for _ in range(60):
            peer_id = _peer_id()
            if peer_id:
                break
            await asyncio.sleep(0.5)
    if not peer_id:
        return {"error": "libp2p host did not come up in time; try again shortly."}

    result = await register_parent_signed(runtime, svc, defn, private_key, peer_id)

    if result.get("success"):
        defn.identity.registered_on_chain = True
        defn.identity.registration_tx = result.get("tx_hash", "")
        runtime.registry.persist_identity(agent_id)
        log.info("Agent %s registered on-chain: tx=%s", agent_id, result.get("tx_hash"))

    return result


# ---------------------------------------------------------------------------
# Any transaction from the operator (Decision 2026-11-08)
# ---------------------------------------------------------------------------

_HEX = frozenset("0123456789abcdefABCDEF")


def _revert_text(exc: Exception) -> str:
    """What a node said about a revert: the message, plus the raw revert
    data when the message doesn't carry it (custom errors)."""
    text = str(exc) or type(exc).__name__
    data = getattr(exc, "data", None)
    if isinstance(data, (bytes, bytearray)):
        data = "0x" + bytes(data).hex()
    if isinstance(data, str) and data and data not in text:
        text = f"{text} (data {data})"
    return text[:500]


def _send_operator_tx(w3: Any, key: str, to: str, data: str, value: int,
                      gas: int | None, chain_id: int) -> dict[str, Any]:
    """Sign and send one transaction, wait for its receipt. Runs off the
    event loop. The nonce comes from the per-address nonce manager every
    operator transaction shares (consensus, publishing, reviews)."""
    from eth_account import Account
    from nodes.common.tx_nonce import next_nonce
    acct = Account.from_key(key)
    call: dict[str, Any] = {"from": acct.address, "to": w3.to_checksum_address(to),
                            "data": data, "value": int(value)}
    if gas is None:
        try:
            gas = int(int(w3.eth.estimate_gas(call)) * 12 // 10)
        except Exception as exc:  # noqa: BLE001 (a revert shows up here first)
            return {"error": f"would revert, not sent: {_revert_text(exc)}"}
    tx = {**call, "gas": int(gas), "gasPrice": int(w3.eth.gas_price),
          "chainId": int(chain_id or w3.eth.chain_id),
          "nonce": next_nonce(w3, acct.address)}
    signed = acct.sign_transaction(tx)
    raw = getattr(signed, "raw_transaction", None) or signed.rawTransaction
    tx_hash = w3.eth.send_raw_transaction(raw)
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=180)
    status = int(receipt["status"])
    out: dict[str, Any] = {
        "tx_hash": tx_hash.hex() if hasattr(tx_hash, "hex") else str(tx_hash),
        "status": status, "block": int(receipt["blockNumber"]),
        "gas_used": int(receipt["gasUsed"])}
    if status != 1:
        # Replay it at its block for the reason.
        try:
            w3.eth.call(call, int(receipt["blockNumber"]))
            out["revert_reason"] = "reverted without a reason"
        except Exception as exc:  # noqa: BLE001
            out["revert_reason"] = _revert_text(exc)
    return out


async def _send_transaction(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """An external agent's transaction, signed with the operator key. No
    approval step: the owner accepted the operator as a hot wallet. Every
    call lands in the session's Activity log (target, selector, value and
    note: the result leads with them). Refused for native agents and the
    owner surface: a native agent's loop has no free-form signer."""
    caller_id = input.get("_caller_id")
    if caller_id is None or is_owner_caller(caller_id):
        return {"error": "send_transaction is for external agents (they act "
                         "as the household's operator); the owner sends "
                         "from their own wallet"}
    defn = runtime.get_agent(caller_id)
    if defn is None:
        return {"error": f"Agent '{caller_id}' not found."}
    from .provider_identity import is_external
    if not is_external(defn) or not _is_operator_identity(runtime, defn.identity):
        return {"error": "send_transaction is for external agents, which act "
                         "as the household's operator; a native agent signs "
                         "only through the daemon's own commands"}

    to = str(input.get("to") or "").strip()
    if not (to.startswith("0x") and len(to) == 42 and set(to[2:]) <= _HEX):
        return {"error": "'to' must be a 0x address (40 hex digits)"}
    data = str(input.get("data") or "0x").strip()
    if not data.startswith("0x"):
        data = "0x" + data
    if len(data) % 2 or not set(data[2:]) <= _HEX:
        return {"error": "'data' must be hex calldata (0x followed by whole bytes)"}
    try:
        raw_value = input.get("value", 0)
        if isinstance(raw_value, bool):
            raise ValueError
        value = int(raw_value, 0) if isinstance(raw_value, str) else int(raw_value or 0)
        if value < 0:
            raise ValueError
    except (TypeError, ValueError):
        return {"error": "'value' must be a non-negative integer (wei)"}
    gas = input.get("gas")
    if gas is not None:
        try:
            gas = int(gas)
            if gas <= 0 or isinstance(input.get("gas"), bool):
                raise ValueError
        except (TypeError, ValueError):
            return {"error": "'gas' must be a positive integer"}

    selector = data[:10] if len(data) >= 10 else ""
    shown: dict[str, Any] = {"to": to, "selector": selector, "value": str(value)}
    if input.get("note"):
        shown["note"] = str(input["note"])[:500]
    what = f"send_transaction to {to}" + (f" ({selector})" if selector else "")

    key = runtime.registry.get_agent_key(caller_id) or ""
    if not key:
        return {"error": f"{what}: no operator key on this daemon"}
    w3 = getattr(runtime, "tx_web3", None)          # tests pre-set a stub
    chain_id = 0
    cfg = getattr(runtime._config, "rpb", None)
    if w3 is None:
        rpc_url = str(getattr(cfg, "rpc_url", "") or "")
        if not rpc_url:
            return {"error": f"{what}: no chain configured on this daemon "
                             "(join a jurisdiction first)"}
        from web3 import Web3
        w3 = Web3(Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": 30}))
    chain_id = int(getattr(cfg, "chain_id", 0) or 0)
    try:
        res = await asyncio.to_thread(_send_operator_tx, w3, key, to, data,
                                      value, gas, chain_id)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{what}: {_revert_text(exc)}"}
    if res.get("error"):
        return {"error": f"{what}: {res['error']}"}
    from eth_account import Account
    log.info("send_transaction by %s as the operator: to=%s selector=%s value=%s "
             "status=%s tx=%s", caller_id, to, selector or "-", value,
             res.get("status"), res.get("tx_hash"))
    return {**shown, "from": Account.from_key(key).address, **res}


# ---------------------------------------------------------------------------
# Manual compaction (§15)
# ---------------------------------------------------------------------------

async def _compact_agent(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    """Compact a target agent's conversation to free context (§15).

    Permissions: the owner (any is_owner_caller id — this includes the WS/owner
    surface, whose caller_id defaults to OWNER_ID) may compact any agent; a
    non-owner agent may compact only its DIRECT CHILDREN
    (target.parent_id == caller_id); no agent may compact itself. Violations
    return an error with no side effects.

    Dispatch by target state:
      - running generic loop  -> set the provider's compact-requested flag,
        honored at the next iteration boundary (status "queued").
      - running bridge (SDK)  -> no input compact control -> "unsupported_while_running".
      - idle (any provider)   -> summarize the persisted store in place, archive
        the original, evict the cached provider (status "compacted").
    """
    agent_id = input.get("agent_id", "")
    if not agent_id:
        return {"error": "Missing 'agent_id'."}
    caller_id = input.get("_caller_id") or OWNER_ID

    target = runtime.get_agent(agent_id)
    if target is None:
        return {"error": f"Agent '{agent_id}' not found."}

    # --- Permission check (§15) ---------------------------------------------
    if caller_id == agent_id:
        return {"error": "An agent cannot compact itself."}
    if not is_owner_caller(caller_id) and target.parent_id != caller_id:
        return {
            "error": (
                f"Agent '{caller_id}' can only compact its direct children; "
                f"'{agent_id}' is not one."
            )
        }

    pmgr = getattr(runtime, "providers", None)
    active = getattr(pmgr, "_active_providers", None) if pmgr else None
    provider = active.get(agent_id) if isinstance(active, dict) else None

    is_running = runtime._running_count.get(agent_id, 0) > 0

    # --- Isolated-worker running path (§15 worker parity) -------------------
    # Under ATN_WORKER_ISOLATION the running agent's provider lives IN THE
    # WORKER process, so it is NOT in _active_providers (provider is None above).
    # Forward the request_compaction over the worker's IPC command channel; the
    # worker sets the flag on its live provider and reports whether an
    # agent-loop run was active to consume it. Only bridge/composite providers
    # stay in-process, so a supervised worker is always a generic loop (which
    # honors the flag). If the worker reports the loop wasn't active (race:
    # just ended), fall through to the idle-store path below.
    worker = await _compact_running_worker(runtime, agent_id, caller_id)
    if worker is not None:
        return worker

    # --- Running path -------------------------------------------------------
    if is_running and provider is not None:
        # A running BridgeProvider drives its loop inside the SDK subprocess;
        # the Claude Agent SDK input protocol exposes no compact control
        # message (only interrupt / setModel / setPermissionMode). Honestly
        # report unsupported rather than pretend (§15).
        from .providers.bridge import BridgeProvider
        from .providers.codex_bridge import CodexBridgeProvider
        if isinstance(provider, (BridgeProvider, CodexBridgeProvider)):
            return {"status": "unsupported_while_running", "agent_id": agent_id}
        # Generic loop: request_compaction() returns True iff an agent-loop run
        # is actively consuming (steering queue open). If the loop just ended
        # (race), fall through to the idle path.
        if hasattr(provider, "request_compaction") and \
                provider.request_compaction(requested_by=caller_id):
            return {"status": "queued", "agent_id": agent_id}

    # --- Idle path ----------------------------------------------------------
    return await _compact_idle_store(runtime, agent_id, caller_id, provider)


async def _compact_running_worker(
    runtime: Runtime, agent_id: str, caller_id: str,
) -> dict[str, Any] | None:
    """Forward a manual compaction to an isolated worker over IPC (§15).

    Returns:
      - ``{"status": "queued", ...}`` if the agent is running in a supervised
        worker and its live loop accepted the request_compaction flag;
      - ``None`` if there is no supervised worker for this agent, OR the worker
        reported no active loop to consume it (race: the run just ended) — the
        caller then falls through to the idle-store path.

    A NO-OP (returns None immediately) when worker isolation is off or no
    supervisor exists, so the flag-off path is byte-for-byte unchanged.
    """
    cfg = getattr(runtime, "_config", None)
    wi = getattr(cfg, "worker_isolation", None)
    if not getattr(wi, "enabled", False):
        return None
    supervisor = getattr(runtime, "supervisor", None)
    if supervisor is None or not supervisor.is_supervised(agent_id):
        return None
    worker = supervisor.get(agent_id)
    channel = getattr(getattr(worker, "handle", None), "channel", None)
    if channel is None:
        return None
    try:
        ack = await channel.send_cmd_await(
            "request_compaction", {"requested_by": caller_id})
    except Exception:
        log.debug("request_compaction cmd failed for %s", agent_id, exc_info=True)
        # Couldn't reach the worker's loop — fall through to the idle path.
        return None
    if isinstance(ack, dict) and ack.get("unsupported"):
        # A running bridge/SDK worker: no compact control (matches the
        # in-process bridge branch's answer exactly).
        return {"status": "unsupported_while_running", "agent_id": agent_id}
    accepted = bool((ack or {}).get("accepted")) if isinstance(ack, dict) else False
    if accepted:
        return {"status": "queued", "agent_id": agent_id}
    # Loop wasn't active (just ended) — let the caller try the idle store.
    return None


async def _compact_idle_store(
    runtime: Runtime, agent_id: str, caller_id: str, provider: Any,
) -> dict[str, Any]:
    """Summarize an idle agent's persisted conversation store in place (§15).

    Summarizes all turns but the last 2 into one summary turn (same
    Goal/Progress/Decisions/Critical-context/Next-steps template used by the
    running-loop compactor), archives the original history via the store's
    reset() archive mechanics, writes back the compacted history, then evicts
    and closes the cached provider so the next run rebuilds from the store.
    Emits CONTEXT_COMPACTION events with manual: true + requested_by.
    """
    from .events import Event, EventType
    from .providers.base import (
        COMPACTION_SUMMARIZER_SYSTEM,
        COMPACTION_SUMMARY_PROMPT,
    )

    store = runtime.get_agent_conversation_store(agent_id)
    turns = store.get_turns()
    turns_before = len(turns)

    _RETAIN = 2  # last N turns kept verbatim (matches _COMPACT_RETAIN_TURNS)
    _manual = {"manual": True, "requested_by": caller_id}

    async def _emit(status: str) -> None:
        await runtime.events.emit(Event(
            type=EventType.CONTEXT_COMPACTION,
            source=agent_id,
            data={
                "agent_id": agent_id,
                "pre_tokens": sum(len(t.content) for t in turns) // 4,
                "status": status,
                **_manual,
            },
        ))

    # Nothing to fold — the retained tail already IS the whole thing.
    if turns_before <= _RETAIN:
        return {
            "status": "compacted", "agent_id": agent_id,
            "turns_before": turns_before, "turns_after": turns_before,
            "note": "nothing to summarize (at or under the retained tail)",
        }

    await _emit("in_progress")

    to_summarize = turns[: turns_before - _RETAIN]
    retained = turns[turns_before - _RETAIN:]
    original_request = turns[0].content if turns else ""

    # Resolve a provider to run the summarizer: reuse the cached instance if
    # present, else build one for the agent (do NOT cache it — we evict below).
    summarizer = provider
    if summarizer is None:
        try:
            defn = runtime.get_agent(agent_id)
            summarizer = runtime.providers.resolve_provider_with_fallback(defn)
        except Exception as exc:
            await _emit("hard_truncated")
            log.warning("compact_agent: no provider for %s (%s)", agent_id, exc)
            return {"error": f"Cannot resolve a provider to summarize '{agent_id}': {exc}"}

    # Build the summarizer input in canonical message shape from the turns.
    summary_input = [
        {"role": ("assistant" if t.role == "assistant" else "user"),
         "content": (t.content if t.role in ("user", "assistant")
                     else f"[system] {t.content}")}
        for t in to_summarize
    ]
    summary_input.append({"role": "user", "content": COMPACTION_SUMMARY_PROMPT})

    summary_text = ""
    try:
        resp = await summarizer.send(
            messages=summary_input,
            system=COMPACTION_SUMMARIZER_SYSTEM,
            model="",
            max_tokens=4096,
        )
        summary_text = (resp.text or "").strip()
    except Exception as exc:
        log.warning("compact_agent: summarizer send failed for %s: %s", agent_id, exc)

    if not summary_text:
        # Never destroy history: leave the store untouched and report honestly.
        await _emit("hard_truncated")
        return {"error": f"Summarizer produced no output for '{agent_id}'; "
                         "store left unchanged."}

    summary_turn = (
        f"[Context compaction — conversation summary follows]\n\n"
        f"{summary_text}\n\n"
        f"---\n\n"
        f"[Original request]\n{original_request}\n\n"
        f"Continue from where you left off. Do not repeat completed work."
    )

    # reset() also clears the persisted session stats (conversation.py), and
    # the provider eviction below drops both live tiers — so without this
    # snapshot the Context view would read window 0 / no model until the next
    # run. Capture from the runtime (live or cached provider stats when the
    # agent ran this process, the persisted file otherwise).
    prior_stats: dict[str, Any] = {}
    try:
        _raw_stats = runtime.get_session_stats(agent_id)
        if isinstance(_raw_stats, dict) and "error" not in _raw_stats:
            prior_stats = dict(_raw_stats)
    except Exception:
        log.debug("compact_agent: could not snapshot stats for %s", agent_id,
                  exc_info=True)

    # Archive the ORIGINAL history (store.reset() moves active.jsonl -> an
    # archived <session>.jsonl and clears the in-memory buffer), then write the
    # compacted history back. reset() never destroys — it archives.
    archived_session_id = store.reset()
    store.add_user_turn(summary_turn)
    for t in retained:
        if t.role == "assistant":
            store.add_assistant_turn(t.content, execution_id=t.execution_id)
        elif t.role == "system":
            store.add_system_turn(t.content)
        else:
            store.add_user_turn(t.content)

    # Restore the stats over the compacted history, counting this compaction
    # (the idle path has no provider loop to increment it). Must run AFTER the
    # retained turns are re-added — save_session_stats re-syncs num_turns to
    # the store — and BEFORE the eviction below. The pre-compaction fullness
    # figures no longer describe the store, so they are cleared rather than
    # carried forward; breakdown_from_parts falls back to its own estimate.
    if prior_stats:
        prior_stats["compaction_count"] = int(
            prior_stats.get("compaction_count", 0) or 0) + 1
        prior_stats["last_input_tokens"] = 0
        prior_stats["context_used_pct"] = None
        try:
            store.save_session_stats(prior_stats)
        except Exception:
            log.debug("compact_agent: could not persist stats for %s", agent_id,
                      exc_info=True)

    turns_after = store.turn_count()

    # Evict + close the cached provider so the next run rebuilds from the
    # compacted store (bridge session_id dropped). Mirrors update_agent's
    # eviction (runtime/__init__.py:912-918) minus file deletion.
    pmgr = getattr(runtime, "providers", None)
    active = getattr(pmgr, "_active_providers", None) if pmgr else None
    if isinstance(active, dict):
        old = active.pop(agent_id, None)
        if old is not None and hasattr(old, "close"):
            try:
                await old.close()
            except Exception as exc:
                log.warning("compact_agent: failed to close provider for %s: %s",
                            agent_id, exc)
        cache = getattr(pmgr, "_cached_session_stats", None)
        if isinstance(cache, dict):
            cache.pop(agent_id, None)

    await _emit("completed")

    result: dict[str, Any] = {
        "status": "compacted", "agent_id": agent_id,
        "turns_before": turns_before, "turns_after": turns_after,
    }
    if archived_session_id:
        result["archived_session_id"] = archived_session_id
    return result


# ---------------------------------------------------------------------------
# Registry: name -> (ToolDefinition, executor)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Group thread executors (atn/group_chat.py, docs/group_chat.md)
# ---------------------------------------------------------------------------

def _group_actor(input: dict[str, Any]) -> str:
    """The sender identity for a group call: the calling agent's id, or
    "admin" for the owner surface. Never read from the tool arguments."""
    from .group_chat import ADMIN_SENDER
    caller = input.get("_caller_id")
    return ADMIN_SENDER if is_owner_caller(caller) else str(caller)


def _group_svc(runtime: Runtime):
    return getattr(runtime, "groups", None)


async def _group_call(fn):
    from .group_chat import GroupError
    try:
        return await fn()
    except GroupError as exc:
        return {"error": str(exc)}


def _group_member_gate(runtime: Runtime, input: dict[str, Any]) -> str | None:
    """Error string when an agent caller is not a member of the group."""
    from .group_chat import ADMIN_SENDER
    actor = _group_actor(input)
    gid = input.get("group_id", "")
    svc = _group_svc(runtime)
    if svc is None or svc.get(gid) is None:
        return f"Group '{gid}' not found."
    if actor != ADMIN_SENDER and not svc.is_member(gid, actor):
        return f"'{actor}' is not a member of group '{gid}'."
    return None


async def _group_post(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    err = _group_member_gate(runtime, input)
    if err:
        return {"error": err}
    svc = _group_svc(runtime)

    async def run():
        turn, woken = await svc.post(
            input.get("group_id", ""), _group_actor(input), input.get("content", ""))
        return {"turn": turn, "woken": woken}
    return await _group_call(run)


async def _group_read(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    from .group_chat import ADMIN_SENDER
    err = _group_member_gate(runtime, input)
    if err:
        return {"error": err}
    svc = _group_svc(runtime)
    gid = input.get("group_id", "")
    try:
        limit = int(input.get("limit") or 50)
    except (TypeError, ValueError):
        limit = 50
    limit = max(1, min(limit, 500))
    turns = svc.turns(gid, limit=limit)
    actor = _group_actor(input)
    if actor != ADMIN_SENDER:
        svc.mark_read(gid, actor)
    return {"group": svc.summary(gid), "turns": turns,
            "total": svc.summary(gid)["turn_count"]}


async def _group_list(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    from .group_chat import ADMIN_SENDER
    svc = _group_svc(runtime)
    if svc is None:
        return {"groups": []}
    actor = _group_actor(input)
    return {"groups": svc.list_groups(None if actor == ADMIN_SENDER else actor)}


async def _group_pass(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    err = _group_member_gate(runtime, input)
    if err:
        return {"error": err}
    return {"status": "passed", "group_id": input.get("group_id", ""),
            "note": "Nothing posted. End your turn."}


async def _group_create(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    from .group_chat import ADMIN_SENDER
    svc = _group_svc(runtime)
    if svc is None:
        return {"error": "Group threads are not available."}
    actor = _group_actor(input)
    members = input.get("members") or []
    if isinstance(members, str):
        members = [m.strip() for m in members.split(",") if m.strip()]
    if not isinstance(members, list):
        return {"error": "'members' must be a list of agent ids."}
    if actor != ADMIN_SENDER:
        # A parent may group only its own direct children (plus itself).
        children = {d.id for d in runtime.registry.get_children(actor)}
        bad = [m for m in members if m != actor and m not in children]
        if bad:
            return {"error": (
                f"Agent '{actor}' can only create groups over its own direct "
                f"children; not children: {', '.join(bad)}")}
        members = [actor] + [m for m in members if m != actor]

    async def run():
        return {"group": await svc.create(
            input.get("name", ""), members, created_by=actor)}
    return await _group_call(run)


# Owner-only group operations (NOT in _TOOLS, so no agent can call them;
# listed in ws_server.OWNER_ONLY_TOOLS so a scoped session cannot either).

async def _group_get(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    svc = _group_svc(runtime)
    gid = input.get("group_id", "")
    if svc is None or svc.get(gid) is None:
        return {"error": f"Group '{gid}' not found."}
    try:
        limit = int(input.get("limit") or 200)
    except (TypeError, ValueError):
        limit = 200
    summary = svc.summary(gid)
    return {"group": summary, "turns": svc.turns(gid, limit=max(1, limit)),
            "total": summary["turn_count"]}


async def _group_add_member(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    svc = _group_svc(runtime)

    async def run():
        return {"group": await svc.add_member(
            input.get("group_id", ""), input.get("agent_id", ""))}
    return await _group_call(run)


async def _group_remove_member(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    svc = _group_svc(runtime)

    async def run():
        return {"group": await svc.remove_member(
            input.get("group_id", ""), input.get("agent_id", ""))}
    return await _group_call(run)


async def _group_take_seat(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    svc = _group_svc(runtime)

    async def run():
        return {"group": await svc.take_seat(
            input.get("group_id", ""), input.get("agent_id", ""))}
    return await _group_call(run)


async def _group_release_seat(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    svc = _group_svc(runtime)

    async def run():
        group, redelivered = await svc.release_seat(
            input.get("group_id", ""), input.get("agent_id", ""))
        return {"group": group, "redelivered": redelivered}
    return await _group_call(run)


async def _group_delete(runtime: Runtime, input: dict[str, Any]) -> dict[str, Any]:
    svc = _group_svc(runtime)
    gid = input.get("group_id", "")

    async def run():
        await svc.delete(gid)
        return {"deleted": True, "group_id": gid}
    return await _group_call(run)


_EXECUTORS: dict[str, ToolExecutor] = {
    "group_post": _group_post,
    "group_read": _group_read,
    "group_list": _group_list,
    "group_pass": _group_pass,
    "group_create": _group_create,
    "group_get": _group_get,
    "group_add_member": _group_add_member,
    "group_remove_member": _group_remove_member,
    "group_take_seat": _group_take_seat,
    "group_release_seat": _group_release_seat,
    "group_delete": _group_delete,
    "list_agents": _list_agents,
    "get_agent": _get_agent,
    "update_agent": _update_agent,
    "create_agent": _create_agent,
    "remove_agent": _remove_agent,
    "activate_agent": _activate_agent,
    "deactivate_agent": _deactivate_agent,
    "trigger_run": _trigger_run,
    "get_execution": _get_execution,
    "get_output": _get_output,
    "kill_execution": _kill_execution,
    "kill_agent": _kill_agent,
    # "restart_daemon": disabled — see comment above
    "post_message": _post_message,
    "get_snapshot": _get_snapshot,
    "list_connectors": _list_connectors,
    "add_connector": _add_connector,
    "get_connector_tools": _get_connector_tools,
    "use_connector": _use_connector,
    "remove_connector": _remove_connector,
    # Unified tools
    "list_tools": _list_tools,
    "use_tool": _use_tool,
    "probe_tools": _probe_tools,
    "register_tool": _register_tool,
    "publish_tool": _publish_tool,
    "vet_tool": _vet_tool,
    "fetch_evidence": _fetch_evidence,
    "adopt_tool": _adopt_tool,
    "attest_tools": _attest_tools,
    "get_history": _get_history,
    # Planning & goal tools
    "get_goals": _get_goals,
    "add_goal": _add_goal,
    "update_goal": _update_goal,
    "get_projects": _get_projects,
    "add_project": _add_project,
    "update_project": _update_project,
    "get_credit_budget": _get_credit_budget,
    "set_credit_budget": _set_credit_budget,
    "get_my_budget_status": _get_my_budget_status,
    "get_usage": _get_usage,
    "metering_report": _metering_report,
    "propose_task": _propose_task,
    "list_tasks": _list_tasks,
    "get_user_profile": _get_user_profile,
    "update_user_profile": _update_user_profile,
    # Delegation
    "delegate_status": _delegate_status,
    "delegate_message": _delegate_message,
    "delegate_collect": _delegate_collect,
    "get_latest_thought": _get_latest_thought,
    "get_children_status": _get_children_status,
    # On-chain
    "register_on_chain": _register_on_chain,
    "send_transaction": _send_transaction,
    # Services rail (docs/services_market.md)
    "find_services": _find_services,
    "register_service": _register_service,
    "set_service_prices": _set_service_prices,
    "request_service": _request_service,
    "open_session": _open_session,
    "list_index_tokens": _list_index_tokens,
    "open_credits": _open_credits,
    "top_up_credits": _top_up_credits,
    "close_credits": _close_credits,
    "list_credits": _list_credits,
    "review_service": _review_service,
    # Manual compaction (§15)
    "compact_agent": _compact_agent,
    # Conversation management (UI-facing, not in the agent tool list)
    # Agent conversation (UI-facing — universal chat for cognitive agents)
    "get_agent_conversation": _get_agent_conversation,
    "send_agent_message": _send_agent_message,
    # Task management (UI-facing, not in the agent tool list)
    "approve_task": _approve_task,
    "reject_task": _reject_task,
}



# Agent-callable confinement (H2). The tools a sub-agent may invoke via
# route_tool_call/execute_tool are EXACTLY the schema-backed tools in ``_TOOLS``.
# The extra ``_EXECUTORS`` entries marked "UI-facing" above (send_agent_message,
# approve_task, reject_task, the *_conversation ops) are internal sinks reachable
# only by the trusted owner surface (WS/UI) — NEVER by an agent.
# Left agent-reachable they are confused-deputy escalations: send_agent_message
# runs with surface=None and bypasses the single-writer input arbiter (spoofing
# human input); approve_task/reject_task let an agent self-approve its own
# proposed tasks. The gate in ``execute_tool`` enforces this for every agent
# caller (both the worker framework_tool RPC path and the in-process loop).
_AGENT_CALLABLE_TOOLS: frozenset[str] = frozenset(t.name for t in _TOOLS)


_REVIEW_TOOL_BASE: dict[str, str] = {
    t.name: t.description for t in _TOOLS if t.name in ("attest_tools", "vet_tool")}


def review_axes_text() -> str:
    """How to review, with the active charter's axes, as the review tools
    describe it (Decision 2026-11-09)."""
    try:
        from nodes.common.library.charter import active_charter
        from nodes.common.library.review_fields import MALWARE_DEFINITION
        axes = active_charter().axes
    except Exception:  # noqa: BLE001 (standalone atn install)
        return ""
    listed = "; ".join(f"{aid} ({thesis})" for aid, thesis in axes)
    return (
        " REVIEW: every review carries correctness (-1..1), simplicity "
        "(0..1), novelty (0..1) and malware (true or false); one missing "
        "any is refused. Novelty is what you find actually new beyond the "
        "tool's dependencies and everything that already exists, in the "
        "library or outside it; the author's novelty claim is not the "
        "measure. Malware means malicious code: " + MALWARE_DEFINITION
        + ". Any system, not only the one running it; a destructive bug is "
        "correctness, not malware. A malware flag needs evidence: what the "
        "code does, with a pointer into it (line numbers or the quoted "
        "code). The jurisdiction's charter axes (the DAO's values) are "
        f"optional, -1..1 keyed by axis id: {listed}. Score each axis that "
        "applies, on its own; an axis you leave out counts as the middle "
        "(0.5 of the top score). Reviews carry no stake: they are committed "
        "hidden in your epoch batch and revealed by this daemon after the "
        "epoch's anchor, weighted by your household's REP (a household "
        "without REP cannot review). When a tool's reviews conclude, its "
        "reviewers share 40% of its payment by accuracy (how close each "
        "review lands to the others on every field), whatever the scores; "
        "a review far from the others loses REP. You cannot review your "
        "own household's tools.")


def _refresh_review_tools() -> None:
    """Rewrite the review tools' descriptions for the active charter."""
    text = review_axes_text()
    for t in _TOOLS:
        base = _REVIEW_TOOL_BASE.get(t.name)
        if base is not None:
            t.description = base + text


def get_tool_definitions() -> list[ToolDefinition]:
    """Return all core ATN tool definitions (for the LLM)."""
    _refresh_review_tools()
    return list(_TOOLS)


def get_tool_definitions_for_bridge() -> list[dict[str, Any]]:
    """Return tool definitions in bridge-compatible format (plain dicts).

    The bridge expects: {name, description, input_schema} for each tool.
    These are converted to Zod schemas at runtime in the TypeScript bridge.
    """
    _refresh_review_tools()
    return [
        {
            "name": t.name,
            "description": t.description,
            "input_schema": t.input_schema,
        }
        for t in _TOOLS
    ]


def get_all_tool_defs() -> list[dict[str, Any]]:
    """Return all core tool definitions (name, description, input_schema)."""
    _refresh_review_tools()
    return [
        {"name": t.name, "description": t.description, "input_schema": t.input_schema}
        for t in _TOOLS
    ]


def get_core_tool_def(name: str) -> dict[str, Any] | None:
    """Return a single core tool definition by name, or None."""
    _refresh_review_tools()
    for t in _TOOLS:
        if t.name == name:
            return {"name": t.name, "description": t.description, "input_schema": t.input_schema}
    return None


def get_tool_executor(name: str) -> ToolExecutor | None:
    """Return the executor function for a tool by name."""
    return _EXECUTORS.get(name)


async def execute_tool(
    name: str,
    input: dict[str, Any],
    runtime: Runtime,
    *,
    caller_id: str | None = None,
) -> dict[str, Any]:
    """Execute a tool by name.  Returns the result dict.

    ``caller_id`` identifies the agent invoking the tool (used by delegate/
    create_agent to set parent_id for fractality).  When None, the caller is
    assumed to be the owner surface.
    """
    executor = _EXECUTORS.get(name)
    if executor is None:
        return {"error": f"Unknown tool: {name}"}
    # Agent-callable confinement (H2). A real sub-agent may only invoke
    # schema-backed tools; the owner surface (any is_owner_caller id) is
    # trusted and unrestricted. This refuses UI-facing /
    # internal executors (send_agent_message -> arbiter bypass, approve_task ->
    # self-approval, conversation ops) BEFORE the executor runs, whether the name
    # arrived via a compromised worker's framework_tool RPC or a prompt-injected
    # tool_use in the in-process loop.
    if caller_id is not None and not is_owner_caller(caller_id):
        if name not in _AGENT_CALLABLE_TOOLS:
            log.warning("blocked non-agent-callable tool %r by caller %s",
                        name, caller_id)
            return {"error": f"Tool '{name}' is not available to agent "
                             f"'{caller_id}'"}
        # The BUNDLE GRANT is authoritative at call time, not merely at
        # schema-build time. Without this, an agent granted only
        # `unified_tools` could reach publish_tool / adopt_tool /
        # vet_tool / register_service / metering_report through use_tool,
        # defeating the case-by-case doctrine those bundles exist to
        # express (see _TOOL_CATEGORIES). An agent with no declared
        # bundles (or one the daemon does not know) is left unrestricted:
        # the gate binds the owner's choice, it does not invent one.
        defn = runtime.get_agent(caller_id)
        granted = resolve_tool_grant(list(defn.tools) if defn else [])
        if name in _EXTERNAL_ALWAYS_GRANTED and defn is not None \
                and getattr(defn, "provider", None) == "external":
            granted = None
        if granted is not None and name not in granted:
            log.warning("blocked ungranted tool %r by caller %s", name, caller_id)
            return {"error": f"Tool '{name}' is not granted to agent "
                             f"'{caller_id}' — ask the owner for the bundle "
                             f"that contains it"}
    # Inject caller context so tools that need it can derive parent_id
    if caller_id is not None:
        input = {**input, "_caller_id": caller_id}
    try:
        return await executor(runtime, input)
    except Exception as exc:
        log.exception("Tool execution error: %s", name)
        return {"error": f"Tool '{name}' failed: {exc}"}
