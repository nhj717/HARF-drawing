"""Release update engine for the HARF-Drawing workstation.

Pure standard-library implementation (plus
:func:`src.io_utils.default_user_config_path`) with **zero Qt imports**,
so it can be unit-tested headlessly and safely embedded in frozen
builds.  The Qt layer wraps these primitives; this module never touches
PySide6.

Responsibilities:

* Version discovery (frozen ``VERSION`` file, ``pyproject.toml``, or
  ``importlib.metadata``) and SemVer-aware ordering.
* Runtime environment detection (Inno installer, Windows portable zip,
  macOS app bundle, source checkout).
* GitHub latest-release queries with graceful rate-limit handling.
* Streaming downloads with SHA-256 verification and cancellation.
* ``git``-based source updates plus installer/restart spawning.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import platform
import re
import subprocess
import sys
import threading
import tomllib
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from src.io_utils import default_user_config_path

__all__ = [
    "GITHUB_REPO",
    "GITHUB_URL",
    "ChecksumMismatchError",
    "DownloadCancelled",
    "ReleaseAsset",
    "ReleaseInfo",
    "RuntimeEnv",
    "SourceUpdateResult",
    "UpdateCheckResult",
    "UpdateStatus",
    "detect_runtime_env",
    "download_and_verify_asset",
    "download_staging_dir",
    "fetch_latest_release",
    "find_checksums_asset",
    "get_app_version",
    "is_newer_version",
    "launch_installer_or_reveal",
    "parse_sha256sums",
    "parse_version",
    "resource_root",
    "run_source_git_update",
    "select_release_asset",
    "spawn_source_restart",
    "verify_file_sha256",
]

GITHUB_REPO = "nhj717/HARF-drawing"
GITHUB_URL = f"https://github.com/{GITHUB_REPO}"
_GITHUB_API_LATEST = "https://api.github.com/repos/{repo}/releases/latest"
_CHECKSUMS_ASSET_NAME = "SHA256SUMS.txt"
_CHUNK_SIZE = 64 * 1024

_INNO_ASSET_RE = re.compile(r"^HARF-Drawing-Setup-.*-win64\.exe$")
_PORTABLE_ASSET_RE = re.compile(r"^HARF-Drawing-.*-windows-portable\.zip$")
_MACOS_ASSET_RE = re.compile(
    r"^HARF-Drawing-.*-macos-(?P<arch>arm64|x86_64|universal2)\.dmg$"
)
_SHA256_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+)$")

# Orderable version: (major, minor, patch, is_final, pre-release ids).
# ``is_final`` is 1 for a final release and 0 for any pre-release, so
# ``0.2.0-rc.1 < 0.2.0``; identifiers rank numeric (0, int) below
# alphanumeric (1, str) per SemVer.
_VersionTuple = tuple[int, int, int, int, tuple[tuple[int, int | str], ...]]


# ---------------------------------------------------------------------------
# Version discovery
# ---------------------------------------------------------------------------


def resource_root() -> Path:
    """Directory holding read-only bundled assets (frozen or dev repo).

    PyInstaller sets ``sys.frozen`` and unpacks spec ``datas`` into
    ``sys._MEIPASS`` (``--onefile``) or the executable's ``_internal``
    directory (``--onedir``, also exposed via ``sys._MEIPASS``).
    Unfrozen, this is the repository root.
    """
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _pyproject_version(pyproject: Path) -> str | None:
    """Read ``[project].version`` from a ``pyproject.toml`` file."""
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None
    version = data.get("project", {}).get("version")
    if isinstance(version, str) and version.strip():
        return version.strip()
    return None


def get_app_version() -> str:
    """Best-effort application version for frozen and source runs.

    Frozen builds read the bundled ``VERSION`` file (written by the
    PyInstaller spec) first; both frozen and source runs then fall back
    to ``pyproject.toml`` and finally ``importlib.metadata``.
    """
    root = resource_root()
    if getattr(sys, "frozen", False):
        version_file = root / "VERSION"
        if version_file.is_file():
            version = version_file.read_text(encoding="utf-8").strip()
            if version:
                return version
    version = _pyproject_version(root / "pyproject.toml")
    if version is not None:
        return version
    try:
        from importlib.metadata import PackageNotFoundError
        from importlib.metadata import version as _package_version

        return _package_version("harf-drawing")
    except PackageNotFoundError:
        return "0.0.0"


def parse_version(version_str: str) -> _VersionTuple:
    """Parse a version string into an orderable tuple.

    Handles an optional ``v`` prefix, missing minor/patch segments,
    build metadata (``+...``), and SemVer pre-release tags so that
    ``0.2.0-rc.1 < 0.2.0 < 0.10.0``.
    """
    text = version_str.strip()
    if text[:1].lower() == "v":
        text = text[1:]
    text = text.split("+", 1)[0].strip()
    if not text:
        return (0, 0, 0, 0, ())
    core, _, pre_text = text.partition("-")
    numbers: list[int] = []
    for segment in core.split("."):
        match = re.match(r"\d+", segment.strip())
        numbers.append(int(match.group()) if match else 0)
    while len(numbers) < 3:
        numbers.append(0)
    identifiers: tuple[tuple[int, int | str], ...] = ()
    if pre_text:
        parsed: list[tuple[int, int | str]] = []
        for identifier in pre_text.split("."):
            if not identifier:
                continue
            if identifier.isdigit():
                parsed.append((0, int(identifier)))
            else:
                parsed.append((1, identifier.lower()))
        identifiers = tuple(parsed)
    is_final = 0 if pre_text else 1
    return (numbers[0], numbers[1], numbers[2], is_final, identifiers)


def is_newer_version(latest: str, current: str) -> bool:
    """Return ``True`` when ``latest`` sorts strictly above ``current``."""
    return parse_version(latest) > parse_version(current)


# ---------------------------------------------------------------------------
# Runtime environment detection
# ---------------------------------------------------------------------------


class RuntimeEnv(Enum):
    """How the application was deployed on this machine."""

    WINDOWS_INNO = "windows-inno"
    WINDOWS_PORTABLE = "windows-portable"
    MACOS_APP = "macos-app"
    SOURCE_GIT = "source-git"
    UNKNOWN = "unknown"


def detect_runtime_env(
    exe_path: Path | None = None,
    platform_name: str | None = None,
    frozen: bool | None = None,
) -> RuntimeEnv:
    """Classify how this running instance was deployed.

    ``exe_path`` / ``platform_name`` / ``frozen`` default to the current
    process (``sys.executable`` / ``sys.platform`` / ``sys.frozen``) so
    tests can probe alternative configurations.
    """
    if frozen is None:
        is_frozen = bool(getattr(sys, "frozen", False))
    else:
        is_frozen = frozen
    name = sys.platform if platform_name is None else platform_name
    if is_frozen:
        if name == "win32":
            exe = Path(sys.executable) if exe_path is None else Path(exe_path)
            try:
                has_uninstaller = any(exe.parent.glob("unins*.exe"))
            except OSError:
                has_uninstaller = False
            if has_uninstaller:
                return RuntimeEnv.WINDOWS_INNO
            return RuntimeEnv.WINDOWS_PORTABLE
        if name == "darwin":
            return RuntimeEnv.MACOS_APP
        return RuntimeEnv.UNKNOWN
    # Works for both a plain ``.git`` directory and a worktree's
    # ``.git`` file.
    if (resource_root() / ".git").exists():
        return RuntimeEnv.SOURCE_GIT
    return RuntimeEnv.UNKNOWN


# ---------------------------------------------------------------------------
# GitHub release queries
# ---------------------------------------------------------------------------


class UpdateStatus(Enum):
    """Outcome classification of a latest-release check."""

    UP_TO_DATE = "up-to-date"
    UPDATE_AVAILABLE = "update-available"
    NO_RELEASES = "no-releases"
    RATE_LIMITED = "rate-limited"
    ERROR = "error"


@dataclass(frozen=True)
class ReleaseAsset:
    """One downloadable file attached to a GitHub release."""

    name: str
    url: str
    size: int | None = None


@dataclass(frozen=True)
class ReleaseInfo:
    """Summary of a GitHub release."""

    tag: str
    name: str | None
    html_url: str
    prerelease: bool
    published_at: str | None
    assets: tuple[ReleaseAsset, ...]
    # Markdown release notes body (``payload["body"]``), "" when absent.
    body: str = ""


@dataclass(frozen=True)
class UpdateCheckResult:
    """Result of :func:`fetch_latest_release`."""

    status: UpdateStatus
    current_version: str
    latest_version: str | None = None
    release: ReleaseInfo | None = None
    error_message: str | None = None


def _parse_release_payload(payload: Any) -> ReleaseInfo:
    """Convert a GitHub ``/releases/latest`` JSON body to ``ReleaseInfo``."""
    if not isinstance(payload, dict):
        raise TypeError("release payload is not an object")
    assets = tuple(
        ReleaseAsset(
            name=str(asset["name"]),
            url=str(asset.get("browser_download_url") or ""),
            size=(
                int(asset["size"])
                if isinstance(asset.get("size"), int)
                else None
            ),
        )
        for asset in payload.get("assets", [])
        if isinstance(asset, dict)
    )
    return ReleaseInfo(
        tag=str(payload["tag_name"]),
        name=(
            str(payload["name"]) if payload.get("name") is not None else None
        ),
        html_url=str(payload.get("html_url") or ""),
        prerelease=bool(payload.get("prerelease", False)),
        published_at=(
            str(payload["published_at"])
            if payload.get("published_at") is not None
            else None
        ),
        assets=assets,
        body=str(payload.get("body") or ""),
    )


def fetch_latest_release(
    repo: str = GITHUB_REPO,
    current_version: str | None = None,
    timeout: float = 15.0,
) -> UpdateCheckResult:
    """Query GitHub for the latest release of ``repo``.

    Maps HTTP ``404`` to ``NO_RELEASES``, HTTP ``403``/``429`` to
    ``RATE_LIMITED``, and any network/URLError to ``ERROR``; never
    raises for those conditions.
    """
    current = get_app_version() if current_version is None else current_version
    request = urllib.request.Request(
        _GITHUB_API_LATEST.format(repo=repo),
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"HARF-Drawing/{current}",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return UpdateCheckResult(UpdateStatus.NO_RELEASES, current)
        if exc.code in (403, 429):
            return UpdateCheckResult(
                UpdateStatus.RATE_LIMITED,
                current,
                error_message=(
                    f"GitHub API rate limit exceeded (HTTP {exc.code}); "
                    "retry later"
                ),
            )
        return UpdateCheckResult(
            UpdateStatus.ERROR,
            current,
            error_message=f"GitHub API request failed with HTTP {exc.code}",
        )
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return UpdateCheckResult(
            UpdateStatus.ERROR,
            current,
            error_message=f"release check failed: {exc}",
        )
    try:
        release = _parse_release_payload(payload)
    except (KeyError, TypeError, ValueError) as exc:
        return UpdateCheckResult(
            UpdateStatus.ERROR,
            current,
            error_message=f"malformed release payload: {exc}",
        )
    latest = release.tag
    status = (
        UpdateStatus.UPDATE_AVAILABLE
        if is_newer_version(latest, current)
        else UpdateStatus.UP_TO_DATE
    )
    return UpdateCheckResult(
        status,
        current,
        latest_version=latest,
        release=release,
    )


# ---------------------------------------------------------------------------
# Asset selection
# ---------------------------------------------------------------------------


def _normalize_machine(machine: str | None) -> str:
    text = (machine or "").strip().lower()
    if text in ("arm64", "aarch64"):
        return "arm64"
    if text in ("x86_64", "amd64", "x64"):
        return "x86_64"
    return text


def find_checksums_asset(assets: list[ReleaseAsset]) -> ReleaseAsset | None:
    """Return the release's ``SHA256SUMS.txt`` asset, if published."""
    for asset in assets:
        if asset.name == _CHECKSUMS_ASSET_NAME:
            return asset
    return None


def select_release_asset(
    assets: list[ReleaseAsset],
    env: RuntimeEnv,
    machine: str | None = None,
) -> tuple[ReleaseAsset | None, str | None]:
    """Pick the release artifact matching ``env`` (and CPU architecture).

    Returns ``(asset, None)`` on success or ``(None, refusal_reason)``
    when no usable artifact exists for this environment.
    """
    if env is RuntimeEnv.WINDOWS_INNO:
        for asset in assets:
            if _INNO_ASSET_RE.match(asset.name):
                return asset, None
        return None, (
            "no Windows installer asset found "
            "(expected HARF-Drawing-Setup-<version>-win64.exe)"
        )
    if env is RuntimeEnv.WINDOWS_PORTABLE:
        for asset in assets:
            if _PORTABLE_ASSET_RE.match(asset.name):
                return asset, None
        return None, (
            "no Windows portable asset found "
            "(expected HARF-Drawing-<version>-windows-portable.zip)"
        )
    if env is RuntimeEnv.MACOS_APP:
        arch = _normalize_machine(
            platform.machine() if machine is None else machine
        )
        candidates = [arch, "universal2"]
        if arch == "arm64":
            # Rosetta 2 can run the Intel build as a last resort.
            candidates.append("x86_64")
        for wanted in candidates:
            for asset in assets:
                matched = _MACOS_ASSET_RE.match(asset.name)
                if matched and matched.group("arch") == wanted:
                    return asset, None
        arm64_only = any(
            matched.group("arch") == "arm64"
            for matched in (
                _MACOS_ASSET_RE.match(asset.name) for asset in assets
            )
            if matched
        )
        if arch == "x86_64" and arm64_only:
            return None, (
                "this release only ships an arm64 .dmg, which cannot run "
                "on an Intel Mac; use a universal2 build or build from source"
            )
        return None, (
            f"no macOS .dmg found for architecture '{arch}' "
            f"(expected HARF-Drawing-<version>-macos-{arch}.dmg)"
        )
    return None, (
        f"no downloadable update artifact for runtime environment "
        f"'{env.value}'"
    )


# ---------------------------------------------------------------------------
# Checksums, downloads
# ---------------------------------------------------------------------------


class ChecksumMismatchError(RuntimeError):
    """Raised when a downloaded file fails its SHA-256 verification."""


class DownloadCancelled(RuntimeError):
    """Raised when a download is aborted via its cancel event."""


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse ``sha256sum`` output into a ``{filename: hex_digest}`` map."""
    sums: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        match = _SHA256_LINE_RE.match(line)
        if match:
            sums[match.group(2).strip()] = match.group(1).lower()
    return sums


def verify_file_sha256(path: Path, expected_hex: str) -> None:
    """Verify ``path``'s SHA-256 against ``expected_hex`` (constant-time).

    Raises :class:`ChecksumMismatchError` on mismatch.
    """
    expected = expected_hex.strip().lower()
    with open(path, "rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if not hmac.compare_digest(actual, expected):
        raise ChecksumMismatchError(
            f"SHA-256 mismatch for {path.name}: "
            f"expected {expected}, got {actual}"
        )


def download_staging_dir(tag: str) -> Path:
    """Per-release staging directory for update downloads."""
    safe_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", tag.strip()) or "unknown"
    return default_user_config_path().parent / "updates" / safe_tag


def download_and_verify_asset(
    url: str,
    dest: Path,
    expected_sha256: str | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[float, int, int | None], None] | None = None,
    timeout: float = 30.0,
) -> Path:
    """Stream ``url`` to ``dest`` through a ``.part`` file, then verify.

    Downloads in 64 KiB chunks, honours ``cancel_event`` (raising
    :class:`DownloadCancelled` and unlinking the ``.part`` file), calls
    ``progress_cb(fraction, bytes_done, total_bytes)`` while streaming
    (when the size is known) and once more with ``1.0`` on completion,
    verifies the SHA-256 of the ``.part`` file when ``expected_sha256``
    is given (unlinking it and raising :class:`ChecksumMismatchError`
    on mismatch), and finally atomically moves it onto ``dest``.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": f"HARF-Drawing/{get_app_version()}"},
    )
    done = 0
    total_bytes: int | None = None
    try:
        with (
            urllib.request.urlopen(request, timeout=timeout) as response,
            open(part, "wb") as handle,
        ):
            header = response.headers.get("Content-Length")
            if header and header.isdigit():
                total_bytes = int(header)
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise DownloadCancelled(
                        f"download of {dest.name} was cancelled"
                    )
                chunk = response.read(_CHUNK_SIZE)
                if not chunk:
                    break
                handle.write(chunk)
                done += len(chunk)
                if progress_cb is not None and total_bytes:
                    progress_cb(
                        min(done / total_bytes, 1.0), done, total_bytes
                    )
        # Verify only after the buffered file handle is closed and
        # flushed: hashing inside the ``with`` block could read a file
        # whose final chunk still sits in the userspace write buffer.
        if expected_sha256 is not None:
            verify_file_sha256(part, expected_sha256)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    if progress_cb is not None:
        progress_cb(1.0, done, total_bytes)
    part.replace(dest)
    return dest


# ---------------------------------------------------------------------------
# Source (git) updates
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceUpdateResult:
    """Outcome of a ``git pull --ff-only`` + ``uv sync`` source update."""

    ok: bool
    message: str
    branch: str | None = None
    head_before: str | None = None
    head_after: str | None = None


def _run_git(
    repo_dir: Path,
    *args: str,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    return subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def run_source_git_update(
    repo_dir: Path | None = None,
    uv_bin: str | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> SourceUpdateResult:
    """Update a clean source checkout via ``git pull`` + ``uv sync``.

    Refuses (with ``ok=False`` and a clear message) dirty trees,
    detached HEAD, a missing upstream, and ahead/diverged branches;
    only fast-forwards a branch that is strictly behind its upstream.
    """
    repo = resource_root() if repo_dir is None else Path(repo_dir)

    def report(message: str) -> None:
        if progress_cb is not None:
            progress_cb(message)

    try:
        status = _run_git(repo, "status", "--porcelain")
    except FileNotFoundError:
        return SourceUpdateResult(
            False, "git executable not found on PATH"
        )
    if status.returncode != 0:
        return SourceUpdateResult(
            False, "not a git repository (or git is unavailable)"
        )
    if status.stdout.strip():
        return SourceUpdateResult(
            False,
            "working tree is dirty; commit or stash your changes "
            "before updating",
        )
    branch = _run_git(repo, "symbolic-ref", "--quiet", "--short", "HEAD")
    branch_name = branch.stdout.strip() if branch.returncode == 0 else ""
    if not branch_name:
        return SourceUpdateResult(
            False, "detached HEAD; check out a branch before updating"
        )

    head = _run_git(repo, "rev-parse", "HEAD")
    head_before = head.stdout.strip() if head.returncode == 0 else None

    report(f"Fetching updates for branch '{branch_name}'...")
    fetch = _run_git(repo, "fetch", "--tags", "--prune")
    if fetch.returncode != 0:
        return SourceUpdateResult(
            False,
            "git fetch failed: "
            f"{fetch.stderr.strip() or fetch.stdout.strip()}",
            branch=branch_name,
        )
    counts = _run_git(
        repo, "rev-list", "--left-right", "--count", "HEAD...@{u}"
    )
    if counts.returncode != 0:
        return SourceUpdateResult(
            False,
            "no upstream branch is configured for the current branch",
            branch=branch_name,
        )
    parts = counts.stdout.split()
    if len(parts) != 2:
        return SourceUpdateResult(
            False,
            "could not parse ahead/behind counts from git",
            branch=branch_name,
        )
    ahead, behind = int(parts[0]), int(parts[1])
    if ahead > 0 and behind > 0:
        return SourceUpdateResult(
            False,
            "local and remote branches have diverged "
            f"({ahead} ahead, {behind} behind); reconcile manually",
            branch=branch_name,
        )
    if ahead > 0:
        return SourceUpdateResult(
            False,
            f"local branch is {ahead} commit(s) ahead of the remote; "
            "push or reset before updating",
            branch=branch_name,
        )
    if behind == 0:
        return SourceUpdateResult(
            True,
            "already up to date",
            branch=branch_name,
            head_before=head_before,
            head_after=head_before,
        )
    report(f"Fast-forwarding {behind} commit(s)...")
    pull = _run_git(repo, "pull", "--ff-only")
    if pull.returncode != 0:
        return SourceUpdateResult(
            False,
            "git pull --ff-only failed: "
            f"{pull.stderr.strip() or pull.stdout.strip()}",
            branch=branch_name,
        )
    head = _run_git(repo, "rev-parse", "HEAD")
    head_after = head.stdout.strip() if head.returncode == 0 else None

    uv = uv_bin or "uv"
    report("Syncing dependencies with uv...")
    try:
        sync = subprocess.run(
            [uv, "sync"],
            cwd=str(repo),
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return SourceUpdateResult(
            False,
            f"'{uv}' executable not found; run 'uv sync' manually",
            branch=branch_name,
        )
    if sync.returncode != 0:
        return SourceUpdateResult(
            False,
            "uv sync failed: "
            f"{sync.stderr.strip() or sync.stdout.strip()}",
            branch=branch_name,
        )
    return SourceUpdateResult(
        True,
        f"updated branch '{branch_name}' to the latest remote commit",
        branch=branch_name,
        head_before=head_before,
        head_after=head_after,
    )


# ---------------------------------------------------------------------------
# Launcher / restart helpers
# ---------------------------------------------------------------------------


def launch_installer_or_reveal(env: RuntimeEnv, asset_path: Path) -> bool:
    """Launch the downloaded updater artifact for ``env``.

    Returns ``True`` only when the caller should quit the application
    immediately (Windows Inno installer running a silent in-place
    upgrade that closes and restarts the app itself).  Windows portable
    zips and macOS ``.dmg`` images are merely revealed to the user
    (``explorer.exe /select,...`` / ``open``), returning ``False``.
    """
    asset_path = Path(asset_path)
    if env is RuntimeEnv.WINDOWS_INNO:
        if sys.platform != "win32":
            return False
        creationflags = (
            getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
        subprocess.Popen(
            [
                str(asset_path),
                "/SILENT",
                "/CLOSEAPPLICATIONS",
                "/RESTARTAPPLICATIONS",
            ],
            creationflags=creationflags,
            close_fds=True,
        )
        return True
    if env is RuntimeEnv.WINDOWS_PORTABLE:
        if sys.platform == "win32":
            subprocess.Popen(["explorer.exe", f"/select,{asset_path}"])
        return False
    if env is RuntimeEnv.MACOS_APP:
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(asset_path)])
        return False
    return False


def spawn_source_restart(argv: list[str] | None = None) -> None:
    """Re-launch the app from source in a detached child process."""
    forwarded = list(sys.argv[1:]) if argv is None else list(argv)
    subprocess.Popen(
        [sys.executable, "-m", "app.main", *forwarded],
        cwd=str(resource_root()),
    )
