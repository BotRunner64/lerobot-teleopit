from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from lerobot_teleopit.training.worker import (
    _read_int_option,
    configure_logger,
    is_main_process,
)


def test_main_process_uses_global_rank() -> None:
    assert is_main_process({"RANK": "0", "LOCAL_RANK": "3"})
    assert not is_main_process({"RANK": "2", "LOCAL_RANK": "0"})
    assert is_main_process({})


def test_swanlab_hook_runs_only_on_main_process(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []
    fake_swanlab = SimpleNamespace(sync_wandb=lambda **kwargs: calls.append(kwargs))
    monkeypatch.setitem(sys.modules, "swanlab", fake_swanlab)

    configure_logger("swanlab", "online", main_process=False)
    configure_logger("swanlab", "online", main_process=True)

    assert calls == [{"mode": "online", "wandb_run": False}]


def test_both_logger_keeps_wandb_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []
    fake_swanlab = SimpleNamespace(sync_wandb=lambda **kwargs: calls.append(kwargs))
    monkeypatch.setitem(sys.modules, "swanlab", fake_swanlab)

    configure_logger("both", "offline", main_process=True)

    assert calls == [{"mode": "offline", "wandb_run": True}]


def test_wandb_logger_does_not_import_swanlab(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "swanlab", raising=False)
    configure_logger("wandb", "online", main_process=True)


def test_worker_reads_required_lerobot_batch_size() -> None:
    assert _read_int_option(["--batch_size=8"], "--batch_size") == 8
    assert _read_int_option(["--batch_size", "8"], "--batch_size") == 8
    with pytest.raises(ValueError, match="Missing required"):
        _read_int_option([], "--batch_size")
