"""Shared test setup for the C-3 code: import paths, a network guard (every test runs with sockets disabled) and log redirection so no test
writes into research/revamp/c3/."""
from __future__ import annotations

import socket
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
C3 = HERE.parent
ROOT = C3.parents[2]
for _p in (C3, ROOT / "analysis" / "revamp" / "main", ROOT / "research" / "revamp" / "design" / "am15_staging"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

FIX = HERE / "fixtures"


def _blocked(*a, **k):
    raise RuntimeError("network access attempted inside a C-3 test")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)
    monkeypatch.setattr(socket, "getaddrinfo", _blocked)


@pytest.fixture(autouse=True)
def quiet_logs(monkeypatch, tmp_path):
    import c3_label_frame as LF
    import c3_validate as V
    try:
        import c3_draw as D
        monkeypatch.setattr(D, "LOG", tmp_path / "logs" / "c3_draw.log")
    except (ImportError, AttributeError):
        pass
    monkeypatch.setattr(V, "LOG", tmp_path / "logs" / "c3_validate.log")
    monkeypatch.setattr(V, "RAW_DIR", tmp_path / "validator_raw")
    monkeypatch.setattr(V, "SRC_DIR", tmp_path / "sources")
    monkeypatch.setattr(V, "CANARY_DIR", tmp_path / "canary")
    monkeypatch.setattr(V, "VOID_LOG_PATH", tmp_path / "C3_VOID_LOG.jsonl")
    monkeypatch.setattr(LF, "LOG", tmp_path / "logs" / "c3_label_frame.log")
    (tmp_path / "logs").mkdir(exist_ok=True)
