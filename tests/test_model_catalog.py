import pytest

from snoozy_scribe import model_catalog
from snoozy_scribe.model_catalog import CATALOG, CHAT, CLEANUP, default_for, pick, recommended

GB = 1024**3
QWEN3 = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
E4B = "mlx-community/gemma-4-e4b-it-4bit"
A4B = "mlx-community/gemma-4-26b-a4b-it-4bit"
UNBOUND = "nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit"


@pytest.mark.parametrize(
    "gb, repo",
    [(4, QWEN3), (8, QWEN3), (15, QWEN3), (16, E4B), (31, E4B), (32, A4B), (63, A4B), (64, UNBOUND), (128, UNBOUND)],
)
def test_chat_default(gb, repo):
    assert default_for(CHAT, gb * GB) == repo


@pytest.mark.parametrize("gb, repo", [(8, QWEN3), (16, E4B), (64, E4B)])
def test_cleanup_default(gb, repo):
    assert default_for(CLEANUP, gb * GB) == repo


def test_recommended():
    assert recommended(CLEANUP, 64 * GB) == [QWEN3, E4B]
    assert recommended(CHAT, 16 * GB) == [QWEN3, E4B]
    assert recommended(CHAT, 4 * GB) == []


def test_default_reads_this_macs_ram(monkeypatch):
    monkeypatch.setattr(model_catalog.sysutil, "ram_bytes", lambda: 32 * GB)
    assert default_for(CHAT) == A4B
    assert [p.repo for p in model_catalog.fits()] == [QWEN3, E4B, A4B]


def test_pick():
    assert pick("org/unknown") is None
    assert pick(E4B).vision


def test_catalog_shape():
    assert all(p.uses and p.uses <= {CHAT, CLEANUP} for p in CATALOG)
    repos = [p.repo for p in CATALOG]
    assert len(repos) == len(set(repos))


def test_unknown_use_raises():
    with pytest.raises(ValueError):
        recommended("tts", 64 * GB)
    with pytest.raises(ValueError):
        default_for("tts", 64 * GB)
