"""Run artifacts on a private Hugging Face model repo (FOUNDATION §3).

Remote layout: ``<run>/last.pt``, ``<run>/best.pt``, ``<run>/log.sqlite``.
Files pushed together land in one commit, so a checkpoint and its log never
disagree remotely. Locally the same layout lives under ``<root>/runs``.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError


def load_hf_token(secrets_path: Path | None = None) -> str | None:
    """Return ``HF_TOKEN`` from the environment or ``[huggingface].token`` in ``secrets.toml``."""
    env = os.environ.get("HF_TOKEN")
    if env:
        return env
    candidates = [secrets_path] if secrets_path is not None else [Path.cwd() / "secrets.toml"]
    if secrets_path is None:
        here = Path(__file__).resolve()
        for parent in here.parents:
            candidate = parent / "secrets.toml"
            if candidate not in candidates:
                candidates.append(candidate)
            if (parent / "pyproject.toml").is_file():
                break
    for path in candidates:
        if path is not None and path.is_file():
            try:
                data = tomllib.loads(path.read_text())
            except (OSError, tomllib.TOMLDecodeError):
                continue
            token = data.get("huggingface", {}).get("token")
            if isinstance(token, str) and token.strip():
                return token.strip()
    return None


class ArtifactStore:
    def __init__(self, root: Path, repo_id: str | None, *, token: str | None = None) -> None:
        """``repo_id = None`` keeps everything local (tests, offline runs)."""
        self.root = Path(root)
        self.repo_id = repo_id
        self.api = HfApi(token=token or os.environ.get("HF_TOKEN")) if repo_id else None
        self._repo_ready = False

    @property
    def remote(self) -> bool:
        return self.api is not None

    def run_dir(self, run: str) -> Path:
        return self.root / "runs" / run

    def local(self, run: str, filename: str) -> Path:
        return self.run_dir(run) / filename

    def fetch(self, run: str, filename: str, *, refresh: bool = False) -> Path | None:
        """Local file if present, else download it; ``None`` when it exists nowhere.

        With ``refresh=True``, checks Hugging Face via ETag and downloads only when
        the remote file changed (0 bytes transferred when already up to date).
        """
        path = self.local(run, filename)
        if not refresh and path.is_file():
            return path
        if not self.remote:
            return path if path.is_file() else None
        try:
            downloaded = self.api.hf_hub_download(
                self.repo_id,
                f"{run}/{filename}",
                local_dir=self.root / "runs",
                force_download=False,
            )
        except (EntryNotFoundError, RepositoryNotFoundError):
            return path if path.is_file() else None
        return Path(downloaded)

    def fetch_remote_copy(self, run: str, filename: str) -> Path | None:
        """Download ``run/filename`` into the HF cache without overwriting ``self.local``; ``None`` if absent."""
        if not self.remote:
            return None
        try:
            downloaded = self.api.hf_hub_download(self.repo_id, f"{run}/{filename}", force_download=False)
        except (EntryNotFoundError, RepositoryNotFoundError):
            return None
        return Path(downloaded)

    def list_runs(self, *, include_remote: bool = True) -> dict[str, list[str]]:
        """Return ``{run_name: sorted(filenames)}`` across local cache and optional HF repo."""
        runs: dict[str, set[str]] = {}
        local_runs = self.root / "runs"
        if local_runs.is_dir():
            for entry in local_runs.iterdir():
                if entry.is_dir():
                    files = {f.name for f in entry.iterdir() if f.is_file()}
                    if files:
                        runs.setdefault(entry.name, set()).update(files)
        if include_remote and self.remote:
            try:
                for rel in self.api.list_repo_files(self.repo_id):
                    if "/" not in rel:
                        continue
                    run_name, filename = rel.split("/", 1)
                    if "/" not in filename:
                        runs.setdefault(run_name, set()).add(filename)
            except RepositoryNotFoundError:
                pass
        return {name: sorted(files) for name, files in sorted(runs.items())}

    def push(self, run: str, filenames: list[str], message: str) -> bool:
        """Upload ``filenames`` of ``run`` in one commit. ``False`` when local only."""
        if not self.remote:
            return False
        self._ensure_repo()
        operations = [
            CommitOperationAdd(path_in_repo=f"{run}/{name}", path_or_fileobj=str(self.local(run, name)))
            for name in filenames
            if self.local(run, name).is_file()
        ]
        if operations:
            self.api.create_commit(self.repo_id, operations=operations, commit_message=message)
        return bool(operations)

    def squash(self) -> None:
        """Drop the history of old checkpoints (run by hand when the repo grows)."""
        self._ensure_repo()
        self.api.super_squash_history(self.repo_id)

    def _ensure_repo(self) -> None:
        if not self._repo_ready:
            self.api.create_repo(self.repo_id, private=True, exist_ok=True)
            self._repo_ready = True
