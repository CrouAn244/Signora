import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "private_dir.ps1"
EVERYONE = "*S-1-1-0"

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="ACL NTFS chỉ có trên Windows")


def run(action: str, path: Path, backup: Path) -> int:
    command = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(SCRIPT)]
    command += ["-Action", action, "-Path", str(path), "-BackupDir", str(backup)]
    return subprocess.run(command, capture_output=True, timeout=120).returncode


def icacls(*args: str) -> None:
    subprocess.run(["icacls", *args], check=True, capture_output=True, timeout=60)


def test_apply_removes_other_accounts_and_check_sees_children(tmp_path: Path) -> None:
    root, backup = tmp_path / "thư mục có dấu", tmp_path / "acl"
    child = root / "con" / "a.txt"
    child.parent.mkdir(parents=True)
    child.write_text("cũ", encoding="utf-8")
    icacls(str(root), "/grant", f"{EVERYONE}:(OI)(CI)M")
    assert run("Check", root, backup) == 1

    assert run("Apply", root, backup) == 0
    assert len(list(backup.glob("*.acl"))) == 1
    assert child.read_text(encoding="utf-8") == "cũ"
    (root / "mới.txt").write_text("ghi được", encoding="utf-8")
    assert run("Check", root, backup) == 0

    icacls(str(child), "/grant", f"{EVERYONE}:R")  # quyền gán thẳng ở một tệp con
    assert run("Check", root, backup) == 1
