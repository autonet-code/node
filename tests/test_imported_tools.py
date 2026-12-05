"""Imported tools (nodes/common/imported_tools.py): the Registry entry's
digests are queued for fetch, never enter the epoch, and leave the index
when dropped from the entry."""

from __future__ import annotations

import json

from nodes.common.imported_tools import parse_imported_tools
from nodes.common.library.tool_manifest import TOOL_MANIFEST_KIND
from nodes.common.library_service import LibraryService

SRC = "296:0x26A5eDBcb00B4163C3B9Fa8B93bdd4f7c0786Ce7"
A, B = "a" * 64, "b" * 64


def test_parse():
    raw = json.dumps([{"source": SRC, "tools": [A, B.upper(), "nothex", A]}])
    assert parse_imported_tools(raw) == {A: SRC.lower(), B: SRC.lower()}
    assert parse_imported_tools(json.dumps({"source": SRC, "tools": [A]})) == {A: SRC.lower()}
    for bad in ("", None, "not json", json.dumps([{"source": "x", "tools": [A]}])):
        assert parse_imported_tools(bad) == {}


def _manifest(name):
    return {"kind": TOOL_MANIFEST_KIND, "name": name, "description": f"{name} does a thing", "version": "1.0.0",
            "entrypoint": "main.py", "input_schema": {"type": "object"},
            "files": {"main.py": "c" * 64}}


def test_queued_never_in_epoch_and_dropped(tmp_path):
    svc = LibraryService(rpb_address="0x" + "ab" * 20, data_root=tmp_path)
    m = _manifest("imp_tool")
    digest = svc._blob_store.add_json(m)
    got = svc.set_imported_tools({digest: SRC})
    assert got["queued"] == 1
    assert digest in svc.take_pending_remote_manifests()
    assert svc.imported_source(digest) == SRC
    # Fetched and indexed like a gossiped manifest; still nothing in the epoch.
    assert svc.index_remote_manifest(m)
    assert svc._artifact_index.has(digest)
    assert svc.epoch_status()["buffered_events"] == 0
    # Dropped from the Registry entry: out of the index and the queue.
    got = svc.set_imported_tools({})
    assert not svc._artifact_index.has(digest)
    assert svc.imported_source(digest) == ""
    assert svc.take_pending_remote_manifests() == []
