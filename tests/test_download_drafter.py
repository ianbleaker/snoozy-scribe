"""A finished model download chains its measured drafter's (#193)."""

import pytest

from snoozy_scribe.server import models
from snoozy_scribe.server.download import Downloader


@pytest.fixture
def downloader(monkeypatch):
    d = Downloader()
    started = []
    monkeypatch.setattr(d, "start", started.append)
    monkeypatch.setattr(models, "drafter_for", lambda repo: "org/drafter" if repo == "org/target" else None)
    monkeypatch.setattr(models, "is_downloaded", lambda repo: False)
    d.started = started
    return d


def _finish(d, repo, error=None, cancelled=False):
    d.active_repo = repo
    d._cancelled = cancelled
    d._finished(repo, error)


def test_success_chains_the_drafter(downloader):
    _finish(downloader, "org/target")
    assert downloader.started == ["org/drafter"]
    assert downloader.active_repo is None


def test_error_or_cancel_does_not_chain(downloader):
    _finish(downloader, "org/target", error="disk full")
    _finish(downloader, "org/target", cancelled=True)
    assert downloader.started == []


def test_drafter_already_downloaded_does_not_chain(downloader, monkeypatch):
    monkeypatch.setattr(models, "is_downloaded", lambda repo: repo == "org/drafter")
    _finish(downloader, "org/target")
    assert downloader.started == []


def test_drafter_download_itself_and_other_models_do_not_chain(downloader):
    _finish(downloader, "org/drafter")
    _finish(downloader, "org/other")
    assert downloader.started == []
