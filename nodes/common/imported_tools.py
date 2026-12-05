"""Imported tools: another jurisdiction's tools taken into this one's
library by proposal, without a stake and without pay.

The DAO sets the Registry entry ``jurisdiction.autonet.imported_tools`` by
ordinary proposal, to a JSON list of sources:

    [{"source": "<chain_id>:<DAO address>", "tools": ["<digest>", ...]}]

Every daemon of the jurisdiction reads it (``atn/config.py``,
``registry_key_reader``), fetches each listed manifest by its digest from
whichever daemon holds it, as for a gossiped registration, and adds it to
its search index; the code is adopted the same way, by digest. An imported
tool never enters the epoch-close: it is not staked, reviewed, paid or
concluded here, and its original author earns nothing in this jurisdiction.
A tool dropped from the entry leaves the search index. A proposal lists a
composite's dependencies with it; the list is checked by the voters, not
by the daemon.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict

IMPORTED_TOOLS_KEY = "imported_tools"   # jurisdiction.<id>.imported_tools
MAX_TOOLS = 4096

_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_SOURCE = re.compile(r"^\d+:0x[0-9a-fA-F]{40}$")


def parse_imported_tools(raw: Any) -> Dict[str, str]:
    """``{digest: source}`` from the Registry value; {} when unset or
    malformed. A malformed source or digest is skipped, not fatal."""
    if raw in (None, ""):
        return {}
    try:
        doc = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        return {}
    if isinstance(doc, dict):
        doc = [doc]
    if not isinstance(doc, list):
        return {}
    out: Dict[str, str] = {}
    for entry in doc:
        if not isinstance(entry, dict):
            continue
        source = str(entry.get("source") or "").strip()
        if not _SOURCE.match(source):
            continue
        for d in entry.get("tools") or []:
            digest = str(d or "").strip().lower()
            if _DIGEST.match(digest) and len(out) < MAX_TOOLS:
                out.setdefault(digest, source.lower())
    return out
