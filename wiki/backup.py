"""
Wiki backup - local tarball creation and rotation.

Creates timestamped tarballs of the vault directory.
Keeps last N backups, deletes older ones.
"""
import logging
import os
import tarfile
import tempfile
from datetime import datetime
from pathlib import Path
from typing import List

logger = logging.getLogger(__name__)


class WikiBackup:
    """Tarball backup manager for the wiki vault."""

    def __init__(self, vault_path: Path, backup_dir: Path, keep_last_n: int = 30) -> None:
        self.vault_path = vault_path
        self.backup_dir = backup_dir
        # Always keep at least the backup that was just created
        self.keep_last_n = max(1, int(keep_last_n))

    def create_tarball(self) -> Path:
        """
        Create a timestamped tarball of the vault.
        Returns the path to the new tarball.

        The archive is written to a temp file and renamed only on success, so a
        failed run never leaves a partial vault-*.tar.gz that counts toward
        rotation.
        """
        self.backup_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tarball_name = f"vault-{timestamp}.tar.gz"
        tarball_path = self.backup_dir / tarball_name

        fd, tmp_name = tempfile.mkstemp(dir=str(self.backup_dir), prefix=".vault-", suffix=".partial")
        os.close(fd)
        try:
            with tarfile.open(tmp_name, "w:gz") as tar:
                tar.add(self.vault_path, arcname="vault")
            os.replace(tmp_name, tarball_path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

        size_mb = tarball_path.stat().st_size / (1024 * 1024)
        logger.info("Created vault backup: %s (%.1f MB)", tarball_name, size_mb)

        self._rotate_backups(keep=tarball_path)
        return tarball_path

    def list_backups(self) -> List[Path]:
        """List existing backups sorted by date (newest first)."""
        if not self.backup_dir.exists():
            return []
        backups = sorted(
            self.backup_dir.glob("vault-*.tar.gz"),
            key=lambda p: (p.stat().st_mtime, p.name),
            reverse=True,
        )
        return backups

    def _rotate_backups(self, keep: Path) -> None:
        """Delete backups beyond the keep_last_n limit, never the one just made."""
        backups = [b for b in self.list_backups() if b != keep]
        for old_backup in backups[self.keep_last_n - 1:]:
            try:
                old_backup.unlink()
                logger.info("Deleted old backup: %s", old_backup.name)
            except FileNotFoundError:
                pass
