"""Paperclip as a hopper MCP server, plus provenance extraction.

Paperclip is a virtual filesystem over ~11M full-text papers (PubMed Central,
bioRxiv, medRxiv, arXiv) plus FDA documents and clinical trials. The MCP arm of
the feature-design stage hands it to the model so it can consult the literature
while deciding what to measure.

TRANSPORT IS HOPPER'S JOB, NOT OURS (since hopper 0.10.0)
--------------------------------------------------------
This module used to carry a JSON-RPC client and a hand-rolled tool loop,
because hopper had no tool support: `CanonicalRequest` had no `tools` field and
the adapters discarded `tool_use` blocks, so a model's tool request was
silently dropped. hopper 0.10.0 added `ToolDefinition`, `ToolCall`,
`ToolUsePart`/`ToolResultPart` and a normalized `MCPServer` with a generic
`headers` dict -- so all of that is deleted, and what remains is configuration.

Paperclip authenticates with `X-API-Key`, which Anthropic's native connector
cannot express (it sends `Authorization: Bearer` only). hopper handles that
split itself: OpenAI's Responses API takes arbitrary headers and runs the
server natively, while the Anthropic adapter detects the non-Bearer auth and
falls back to its own client-side MCP loop. Both routes give the model the same
tool; see `caveats()` for what does differ.
"""
from __future__ import annotations

import os
from typing import Any

from hopper.types import MCPServer

MCP_URL = "https://paperclip.gxl.ai/mcp"
KEY_ENV = "PAPERCLIP_API_KEY"
SERVER_NAME = "paperclip"


class PaperclipError(RuntimeError):
    """Paperclip is unusable -- missing key, or a bad server config."""


def api_key() -> str:
    key = os.environ.get(KEY_ENV)
    if not key:
        raise PaperclipError(
            f"{KEY_ENV} is not set. The MCP arm needs a Paperclip key; put it "
            f"in .env, or drop --mcp to run without literature access.")
    return key


def server() -> MCPServer:
    """Paperclip in hopper's normalized MCP form.

    Resolved once per experiment, before any generation, so a missing key fails
    up front rather than after the first call has been paid for.
    """
    return MCPServer(name=SERVER_NAME, url=MCP_URL,
                     headers={"X-API-Key": api_key()})


def calls_from_envelope(env: Any) -> list[dict]:
    """The Paperclip commands a generation actually ran, read off the envelope.

    Derived rather than logged. hopper resolves MCP calls inside the adapter, so
    `response.tool_calls` is empty by the time the caller sees it -- but the
    replayed conversation in `request_sent["messages"]` carries the tool_use and
    tool_result blocks, which is the record we want: which literature this model
    consulted, not merely that it consulted some.

    Returns [] for a provider that ran the server natively (OpenAI), where the
    calls happen on the provider's side and never enter the local transcript.
    That absence is itself informative and `caveats()` says so, so an empty list
    must not be read as "the model ignored the literature".
    """
    out: list[dict] = []
    pending: dict[str, dict] = {}
    for msg in (env.request_sent or {}).get("messages", []) or []:
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for block in content:
            btype = (block.get("type") if isinstance(block, dict)
                     else getattr(block, "type", None))
            if btype == "tool_use":
                bid = block.get("id") if isinstance(block, dict) else block.id
                inp = block.get("input") if isinstance(block, dict) else block.input
                row = {"command": str((inp or {}).get("command", ""))[:200],
                       "chars": 0, "ok": True}
                pending[bid] = row
                out.append(row)
            elif btype == "tool_result":
                rid = (block.get("tool_use_id") if isinstance(block, dict)
                       else getattr(block, "tool_use_id", None))
                body = (block.get("content") if isinstance(block, dict)
                        else getattr(block, "content", ""))
                row = pending.get(rid)
                if row is not None:
                    row["chars"] = len(str(body))
                    row["ok"] = not (block.get("is_error") if isinstance(block, dict)
                                     else getattr(block, "is_error", False))
    return out


def caveats() -> list[str]:
    """Known asymmetries between providers, recorded with every MCP run.

    Both providers get the same server and the same single `paperclip` tool, so
    the capability is equivalent -- but the route is not, and a run should carry
    that on the record rather than in someone's memory.
    """
    return [
        "OpenAI runs Paperclip through its native Responses-API MCP connector "
        "(it accepts arbitrary headers); Anthropic cannot express X-API-Key "
        "natively, so hopper runs its own client-side MCP loop instead.",
        "Consequence for token accounting: the client-side loop replays every "
        "tool result into the prompt each turn, so Anthropic's input_tokens "
        "include the literature read and OpenAI's largely do not. Do not "
        "compare raw token counts across providers on the MCP arm.",
        "Consequence for provenance: per-command logs are recoverable only on "
        "the client-side loop. An empty mcp_calls.json on a native-connector "
        "run does not mean the model skipped the literature.",
    ]
