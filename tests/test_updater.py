"""Unit tests for the release updater engine (``app.updater``).

Zero live network / subprocess access: every ``urllib.request.urlopen``
and ``subprocess.run`` / ``subprocess.Popen`` call is monkeypatched
with local fixtures only (CI must never hit GitHub or the user's git
remotes).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import threading
import tomllib
import urllib.error
import urllib.request
from pathlib import Path
from typing import Self

import pytest

from app import updater
from app.updater import (
    ChecksumMismatchError,
    DownloadCancelled,
    ReleaseAsset,
    ReleaseInfo,
    RuntimeEnv,
    UpdateStatus,
    detect_runtime_env,
    download_and_verify_asset,
    fetch_latest_release,
    find_checksums_asset,
    get_app_version,
    is_newer_version,
    parse_sha256sums,
    parse_version,
    select_release_asset,
    spawn_source_restart,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

# FIPS 180-4 digest of the empty string.
_EMPTY_SHA256 = (
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
)


class _FakeResponse:
    """Minimal ``urlopen`` context-manager result over static bytes."""

    def __init__(self, payload: bytes, headers: dict | None = None) -> None:
        self._payload = payload
        self.headers = headers or {}

    def read(self, size: int | None = None) -> bytes:
        if size is None:
            data, self._payload = self._payload, b""
        else:
            data = self._payload[:size]
            self._payload = self._payload[size:]
        return data

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> bool:
        return False


# ---------------------------------------------------------------------------
# Version discovery & SemVer ordering
# ---------------------------------------------------------------------------


def _pyproject_version() -> str:
    """Return the version declared in the repo's ``pyproject.toml``."""
    with (REPO_ROOT / "pyproject.toml").open("rb") as fh:
        data = tomllib.load(fh)
    return data["project"]["version"]


def test_get_app_version_unfrozen_reads_pyproject() -> None:
    expected = _pyproject_version()
    assert get_app_version() == expected
    # The shipped version must be valid SemVer and at least 0.2.0.
    assert parse_version(expected) >= parse_version("0.2.0")


def test_get_app_version_frozen_prefers_bundled_version_file(
    tmp_path: Path, monkeypatch
) -> None:
    meipass = tmp_path / "dist"
    meipass.mkdir()
    (meipass / "VERSION").write_text("9.9.9\n", encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(meipass), raising=False)
    assert get_app_version() == "9.9.9"


def test_get_app_version_frozen_falls_back_to_pyproject(
    tmp_path: Path, monkeypatch
) -> None:
    meipass = tmp_path / "dist"
    meipass.mkdir()
    shutil.copy(REPO_ROOT / "pyproject.toml", meipass / "pyproject.toml")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(meipass), raising=False)
    assert get_app_version() == _pyproject_version()


def test_parse_version_semver_ordering() -> None:
    assert parse_version("0.2.0-rc.1") < parse_version("0.2.0")
    assert parse_version("0.2.0") < parse_version("0.10.0")
    assert parse_version("2") == parse_version("2.0.0")
    assert parse_version("v1.0.0") == parse_version("1.0.0")
    assert parse_version("1.0.0+build.5") == parse_version("1.0.0")
    assert parse_version("") == (0, 0, 0, 0, ())


def test_is_newer_version_ordering() -> None:
    assert is_newer_version("v0.1.1", "0.1.0")
    assert is_newer_version("0.10.0", "0.2.0")
    assert not is_newer_version("0.1.0", "0.1.0")
    assert not is_newer_version("0.2.0-rc.1", "0.2.0")


# ---------------------------------------------------------------------------
# GitHub release queries
# ---------------------------------------------------------------------------


def _release_payload(
    tag: str = "v0.2.0",
    body: str | None = None,
    assets: list[tuple[str, str]] | None = None,
) -> dict:
    data: dict = {
        "tag_name": tag,
        "name": f"Release {tag}",
        "html_url": (
            "https://github.com/nhj717/HARF-drawing/releases/tag/" f"{tag}"
        ),
        "prerelease": False,
        "published_at": "2026-01-01T00:00:00Z",
        "assets": [
            {"name": name, "browser_download_url": url, "size": 10}
            for name, url in (assets or [])
        ],
    }
    if body is not None:
        data["body"] = body
    return data


def test_fetch_latest_release_parses_body_and_assets(monkeypatch) -> None:
    payload = _release_payload(
        body="## Changes\n- faster drawing",
        assets=[("SHA256SUMS.txt", "https://example/SHA256SUMS.txt")],
    )
    encoded = json.dumps(payload).encode("utf-8")
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *a, **k: _FakeResponse(encoded),
    )
    result = fetch_latest_release(current_version="0.1.0")
    assert result.status is UpdateStatus.UPDATE_AVAILABLE
    assert result.latest_version == "v0.2.0"
    release = result.release
    assert release is not None
    assert release.body == "## Changes\n- faster drawing"
    assert release.assets == (
        ReleaseAsset("SHA256SUMS.txt", "https://example/SHA256SUMS.txt", 10),
    )


def test_fetch_latest_release_body_defaults_to_empty(monkeypatch) -> None:
    encoded = json.dumps(_release_payload()).encode("utf-8")
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *a, **k: _FakeResponse(encoded),
    )
    result = fetch_latest_release(current_version="0.1.0")
    assert result.release is not None
    assert result.release.body == ""


def test_fetch_latest_release_up_to_date(monkeypatch) -> None:
    encoded = json.dumps(_release_payload(tag="v0.1.0")).encode("utf-8")
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *a, **k: _FakeResponse(encoded),
    )
    result = fetch_latest_release(current_version="0.1.0")
    assert result.status is UpdateStatus.UP_TO_DATE


def test_fetch_latest_release_http_error_mapping(monkeypatch) -> None:
    def _raise(code: int):
        def _inner(*args, **kwargs):
            raise urllib.error.HTTPError("url", code, "msg", None, None)

        return _inner

    monkeypatch.setattr(urllib.request, "urlopen", _raise(404))
    result = fetch_latest_release(current_version="0.1.0")
    assert result.status is UpdateStatus.NO_RELEASES

    monkeypatch.setattr(urllib.request, "urlopen", _raise(403))
    result = fetch_latest_release(current_version="0.1.0")
    assert result.status is UpdateStatus.RATE_LIMITED
    assert result.error_message


def test_find_checksums_asset() -> None:
    assets = [
        ReleaseAsset("setup.exe", "u1"),
        ReleaseAsset("SHA256SUMS.txt", "u2"),
    ]
    found = find_checksums_asset(assets)
    assert found is not None and found.url == "u2"
    assert find_checksums_asset([assets[0]]) is None


# ---------------------------------------------------------------------------
# Checksums & downloads
# ---------------------------------------------------------------------------


def test_empty_payload_sha256_matches_fips_digest() -> None:
    assert hashlib.sha256(b"").hexdigest() == _EMPTY_SHA256


def test_parse_sha256sums() -> None:
    sums = parse_sha256sums(
        f"{_EMPTY_SHA256}  HARF-Drawing-Setup-0.2.0-win64.exe\n"
        f"{_EMPTY_SHA256} *other.zip\n"
        "not a checksum line\n"
    )
    assert sums == {
        "HARF-Drawing-Setup-0.2.0-win64.exe": _EMPTY_SHA256,
        "other.zip": _EMPTY_SHA256,
    }


def test_download_and_verify_asset_terminal_progress(
    tmp_path: Path, monkeypatch
) -> None:
    payload = b"x" * 1000
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *a, **k: _FakeResponse(
            payload, {"Content-Length": str(len(payload))}
        ),
    )
    events: list[tuple[float, int, int | None]] = []
    dest = tmp_path / "asset.zip"
    out = download_and_verify_asset(
        "https://example/asset.zip",
        dest,
        expected_sha256=digest,
        progress_cb=lambda frac, done, total: events.append(
            (frac, done, total)
        ),
    )
    assert out == dest
    assert dest.read_bytes() == payload
    # The terminal callback fires with fraction exactly 1.0.
    assert events[-1] == (1.0, 1000, 1000)
    assert not Path(str(dest) + ".part").exists()


def test_download_and_verify_asset_tampered_bit_raises_and_cleans(
    tmp_path: Path, monkeypatch
) -> None:
    payload = b"A" * 500
    expected = hashlib.sha256(payload).hexdigest()
    tampered = bytearray(payload)
    tampered[0] ^= 0x01  # flip exactly one bit
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *a, **k: _FakeResponse(
            bytes(tampered), {"Content-Length": "500"}
        ),
    )
    dest = tmp_path / "asset.zip"
    with pytest.raises(ChecksumMismatchError) as excinfo:
        download_and_verify_asset(
            "https://example/asset.zip", dest, expected_sha256=expected
        )
    # The reported *actual* digest must differ from the empty-file
    # digest: this proves the non-empty tampered bytes were really
    # hashed (verification ran on the flushed, complete .part file).
    assert _EMPTY_SHA256 not in str(excinfo.value)
    # Neither the target nor the .part staging file survives a mismatch.
    assert not dest.exists()
    assert not Path(str(dest) + ".part").exists()


def test_download_and_verify_asset_cancel_unlinks_part(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *a, **k: _FakeResponse(b"payload", {"Content-Length": "7"}),
    )
    cancel = threading.Event()
    cancel.set()
    dest = tmp_path / "asset.zip"
    with pytest.raises(DownloadCancelled):
        download_and_verify_asset(
            "https://example/asset.zip", dest, cancel_event=cancel
        )
    assert not dest.exists()
    assert not Path(str(dest) + ".part").exists()


# ---------------------------------------------------------------------------
# Runtime environment detection & asset selection
# ---------------------------------------------------------------------------


def test_detect_runtime_env_matrix(tmp_path: Path, monkeypatch) -> None:
    # Unfrozen run inside this repository: source checkout.
    assert detect_runtime_env(frozen=False) is RuntimeEnv.SOURCE_GIT
    # A linked worktree keeps a ``.git`` *file*, not a directory.
    with monkeypatch.context() as m:
        m.setattr(updater, "resource_root", lambda: tmp_path)
        (tmp_path / ".git").write_text("gitdir: /elsewhere/main\n")
        assert detect_runtime_env(frozen=False) is RuntimeEnv.SOURCE_GIT
    # A directory with no .git at all.
    plain = tmp_path / "plain"
    plain.mkdir()
    with monkeypatch.context() as m:
        m.setattr(updater, "resource_root", lambda: plain)
        assert detect_runtime_env(frozen=False) is RuntimeEnv.UNKNOWN
    # Frozen classification.
    inno_dir = tmp_path / "inno"
    inno_dir.mkdir()
    (inno_dir / "unins000.exe").write_bytes(b"")
    assert (
        detect_runtime_env(
            exe_path=inno_dir / "HARF.exe",
            platform_name="win32",
            frozen=True,
        )
        is RuntimeEnv.WINDOWS_INNO
    )
    portable = tmp_path / "portable"
    portable.mkdir()
    assert (
        detect_runtime_env(
            exe_path=portable / "HARF.exe",
            platform_name="win32",
            frozen=True,
        )
        is RuntimeEnv.WINDOWS_PORTABLE
    )
    assert (
        detect_runtime_env(platform_name="darwin", frozen=True)
        is RuntimeEnv.MACOS_APP
    )
    assert (
        detect_runtime_env(platform_name="linux", frozen=True)
        is RuntimeEnv.UNKNOWN
    )


_ASSETS = [
    ReleaseAsset("HARF-Drawing-Setup-0.2.0-win64.exe", "u1"),
    ReleaseAsset("HARF-Drawing-0.2.0-windows-portable.zip", "u2"),
    ReleaseAsset("HARF-Drawing-0.2.0-macos-arm64.dmg", "u3"),
    ReleaseAsset("HARF-Drawing-0.2.0-macos-x86_64.dmg", "u4"),
    ReleaseAsset("SHA256SUMS.txt", "u5"),
]


def test_select_release_asset_matrix() -> None:
    asset, reason = select_release_asset(_ASSETS, RuntimeEnv.WINDOWS_INNO)
    assert reason is None and asset is not None
    assert asset.name.endswith("-win64.exe")

    asset, reason = select_release_asset(_ASSETS, RuntimeEnv.WINDOWS_PORTABLE)
    assert reason is None and asset is not None
    assert asset.name.endswith("portable.zip")

    asset, reason = select_release_asset(
        _ASSETS, RuntimeEnv.MACOS_APP, machine="arm64"
    )
    assert reason is None and asset is not None
    assert asset.name.endswith("arm64.dmg")

    asset, reason = select_release_asset(
        _ASSETS, RuntimeEnv.MACOS_APP, machine="x86_64"
    )
    assert reason is None and asset is not None
    assert asset.name.endswith("x86_64.dmg")

    # arm64 Macs fall back to the x86_64 build via Rosetta 2.
    x86_only = [a for a in _ASSETS if not a.name.endswith("arm64.dmg")]
    asset, reason = select_release_asset(
        x86_only, RuntimeEnv.MACOS_APP, machine="arm64"
    )
    assert reason is None and asset is not None
    assert asset.name.endswith("x86_64.dmg")


def test_select_release_asset_refusals() -> None:
    # An Intel Mac refused when only an arm64 .dmg is published.
    arm_only = [a for a in _ASSETS if not a.name.endswith("x86_64.dmg")]
    asset, reason = select_release_asset(
        arm_only, RuntimeEnv.MACOS_APP, machine="x86_64"
    )
    assert asset is None and reason is not None
    assert "arm64" in reason

    # Missing installer asset for the Inno environment.
    no_setup = [a for a in _ASSETS if not a.name.endswith("win64.exe")]
    asset, reason = select_release_asset(no_setup, RuntimeEnv.WINDOWS_INNO)
    assert asset is None and reason is not None
    assert "installer" in reason

    # Source checkouts have no downloadable artifact.
    asset, reason = select_release_asset(_ASSETS, RuntimeEnv.SOURCE_GIT)
    assert asset is None and reason is not None


# ---------------------------------------------------------------------------
# Source (git) updates
# ---------------------------------------------------------------------------


def _git_completed(
    stdout: str = "", returncode: int = 0, stderr: str = ""
) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(["git"], returncode, stdout, stderr)


def test_run_source_git_update_refuses_dirty_tree(
    tmp_path: Path, monkeypatch
) -> None:
    def fake_run_git(repo, *args):
        assert args[0] != "pull"
        if args[0] == "status":
            return _git_completed(stdout=" M src/models.py\n")
        return _git_completed()

    monkeypatch.setattr(updater, "_run_git", fake_run_git)
    result = updater.run_source_git_update(repo_dir=tmp_path)
    assert not result.ok
    assert "dirty" in result.message


def test_run_source_git_update_refuses_detached_head(
    tmp_path: Path, monkeypatch
) -> None:
    def fake_run_git(repo, *args):
        if args[0] == "status":
            return _git_completed()
        if args[0] == "symbolic-ref":
            return _git_completed(returncode=1)
        return _git_completed()

    monkeypatch.setattr(updater, "_run_git", fake_run_git)
    result = updater.run_source_git_update(repo_dir=tmp_path)
    assert not result.ok
    assert "detached HEAD" in result.message


def test_run_source_git_update_refuses_ahead_branch(
    tmp_path: Path, monkeypatch
) -> None:
    def fake_run_git(repo, *args):
        if args[0] == "status":
            return _git_completed()
        if args[0] == "symbolic-ref":
            return _git_completed(stdout="main\n")
        if args[0] == "rev-list":
            return _git_completed(stdout="1 0\n")
        return _git_completed()

    monkeypatch.setattr(updater, "_run_git", fake_run_git)
    result = updater.run_source_git_update(repo_dir=tmp_path)
    assert not result.ok
    assert "ahead" in result.message


def test_run_source_git_update_refuses_diverged_branch(
    tmp_path: Path, monkeypatch
) -> None:
    def fake_run_git(repo, *args):
        if args[0] == "status":
            return _git_completed()
        if args[0] == "symbolic-ref":
            return _git_completed(stdout="main\n")
        if args[0] == "rev-list":
            return _git_completed(stdout="1 2\n")
        return _git_completed()

    monkeypatch.setattr(updater, "_run_git", fake_run_git)
    result = updater.run_source_git_update(repo_dir=tmp_path)
    assert not result.ok
    assert "diverged" in result.message


def test_run_source_git_update_up_to_date_never_pulls(
    tmp_path: Path, monkeypatch
) -> None:
    def fake_run_git(repo, *args):
        if args[0] == "status":
            return _git_completed()
        if args[0] == "symbolic-ref":
            return _git_completed(stdout="main\n")
        if args[0] == "rev-parse":
            return _git_completed(stdout="cccc3333\n")
        if args[0] == "fetch":
            return _git_completed()
        if args[0] == "rev-list":
            return _git_completed(stdout="0 0\n")
        raise AssertionError(f"unexpected git call: {args}")

    monkeypatch.setattr(updater, "_run_git", fake_run_git)
    result = updater.run_source_git_update(repo_dir=tmp_path)
    assert result.ok
    assert result.message == "already up to date"
    assert result.head_before == "cccc3333"
    # 'pull' is never invoked on the up-to-date path: the generic
    # raise above fires on any unlisted git call (incl. pull).


def test_run_source_git_update_behind_pulls_ff_only_and_syncs(
    tmp_path: Path, monkeypatch
) -> None:
    git_calls: list[tuple[str, ...]] = []
    uv_calls: list[list[str]] = []
    heads = iter(("aaaa1111", "bbbb2222"))

    def fake_run_git(repo, *args):
        git_calls.append(args)
        if args[0] == "status":
            return _git_completed()
        if args[0] == "symbolic-ref":
            return _git_completed(stdout="main\n")
        if args[0] == "rev-parse":
            return _git_completed(stdout=next(heads))
        if args[0] == "rev-list":
            return _git_completed(stdout="0 2\n")
        if args[0] == "pull":
            return _git_completed(stdout="Fast-forward\n")
        return _git_completed()

    def fake_subprocess_run(cmd, **kwargs):
        uv_calls.append(list(cmd))
        return _git_completed(stdout="synced")

    monkeypatch.setattr(updater, "_run_git", fake_run_git)
    monkeypatch.setattr(subprocess, "run", fake_subprocess_run)
    result = updater.run_source_git_update(repo_dir=tmp_path, uv_bin="uv")
    assert result.ok
    assert result.branch == "main"
    assert result.head_before == "aaaa1111"
    assert result.head_after == "bbbb2222"
    # Exactly one fast-forward-only pull and one uv sync.
    assert [c for c in git_calls if c[0] == "pull"] == [("pull", "--ff-only")]
    assert uv_calls == [["uv", "sync"]]


# ---------------------------------------------------------------------------
# Launcher / restart helpers
# ---------------------------------------------------------------------------


def test_launch_installer_or_reveal_windows_inno(monkeypatch) -> None:
    spawned: list[list[str]] = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        subprocess, "Popen", lambda cmd, **k: spawned.append(list(cmd))
    )
    should_quit = updater.launch_installer_or_reveal(
        RuntimeEnv.WINDOWS_INNO, Path("/tmp/setup.exe")
    )
    assert should_quit is True
    assert spawned[0][0] == "/tmp/setup.exe"
    assert "/SILENT" in spawned[0]
    assert "/RESTARTAPPLICATIONS" in spawned[0]


def test_launch_installer_or_reveal_macos_reveals(monkeypatch) -> None:
    spawned: list[list[str]] = []
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        subprocess, "Popen", lambda cmd, **k: spawned.append(list(cmd))
    )
    should_quit = updater.launch_installer_or_reveal(
        RuntimeEnv.MACOS_APP, Path("/tmp/app.dmg")
    )
    assert should_quit is False
    assert spawned == [["open", "/tmp/app.dmg"]]


def test_spawn_source_restart_forwards_argv(monkeypatch) -> None:
    spawned: list[list[str]] = []
    monkeypatch.setattr(
        subprocess, "Popen", lambda cmd, **k: spawned.append(list(cmd))
    )
    spawn_source_restart(["--config", "c.json"])
    assert spawned == [
        [sys.executable, "-m", "app.main", "--config", "c.json"]
    ]


# ---------------------------------------------------------------------------
# Update workers (no event loop needed for direct helper calls)
# ---------------------------------------------------------------------------


def test_install_worker_requires_checksum_entry(monkeypatch) -> None:
    from app.workers import UpdateInstallWorker

    release = ReleaseInfo(
        tag="v0.2.0",
        name="v0.2.0",
        html_url="https://example/rel",
        prerelease=False,
        published_at=None,
        assets=(),
    )
    asset = ReleaseAsset(
        "HARF-Drawing-Setup-0.2.0-win64.exe", "https://example/exe"
    )
    checksums = ReleaseAsset("SHA256SUMS.txt", "https://example/sums")
    sums_text = f"{_EMPTY_SHA256}  some-other-file.zip\n"
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *a, **k: _FakeResponse(sums_text.encode("utf-8")),
    )
    worker = UpdateInstallWorker(
        RuntimeEnv.WINDOWS_INNO, release, asset, checksums
    )
    with pytest.raises(ChecksumMismatchError):
        worker._expected_sha256()


def test_install_worker_without_checksums_allows_plain_download() -> None:
    from app.workers import UpdateInstallWorker

    release = ReleaseInfo(
        tag="v0.2.0",
        name=None,
        html_url="https://example/rel",
        prerelease=False,
        published_at=None,
        assets=(),
    )
    worker = UpdateInstallWorker(
        RuntimeEnv.WINDOWS_PORTABLE, release, None, None
    )
    assert worker._expected_sha256() is None


# ---------------------------------------------------------------------------
# Packaging / CI contracts
# ---------------------------------------------------------------------------


def test_inno_installer_run_flags_relaunch_silently() -> None:
    text = (
        REPO_ROOT / "packaging" / "windows" / "installer.iss"
    ).read_text(encoding="utf-8")
    run_block = text.split("[Run]", 1)[1]
    # Inno ';' comment lines must not leak into the contract checks.
    code_lines = [
        line
        for line in run_block.splitlines()
        if line.strip() and not line.lstrip().startswith(";")
    ]
    run_code = "\n".join(code_lines)
    # 'skipifsilent' must stay absent: /SILENT in-place upgrades also
    # relaunch the app.
    assert "skipifsilent" not in run_code
    flags_lines = [line for line in code_lines if "Flags:" in line]
    assert flags_lines, "expected at least one [Run] Flags: line"
    for line in flags_lines:
        assert "nowait" in line
        assert "postinstall" in line


def test_release_workflow_publishes_checksums_and_notes() -> None:
    text = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(
        encoding="utf-8"
    )
    assert "SHA256SUMS.txt" in text
    assert "generate_release_notes: true" in text
