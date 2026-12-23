import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "private_dir.ps1"
EVERYONE = "*S-1-1-0"

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="ACL NTFS chỉ có trên Windows")


def powershell7_modules(tmp_path: Path) -> str:
    """PSModulePath như khi Windows PowerShell 5.1 bị gọi từ PowerShell 7 (máy CI).

    Module Security của bản 7 đứng trước và 5.1 không nạp được, nên Get-Acl mất."""
    module = tmp_path / "ps7" / "Microsoft.PowerShell.Security"
    module.mkdir(parents=True)
    (module / f"{module.name}.psd1").write_text(
        "@{ ModuleVersion='7.0.0.0'; CompatiblePSEditions=@('Core'); PowerShellVersion='3.0'\n"
        "FunctionsToExport=@(); CmdletsToExport=@('Get-Acl', 'Set-Acl')\n"
        "NestedModules='khong-co.dll' }",
        encoding="utf-8",
    )
    system = Path(os.environ["SYSTEMROOT"]) / "System32/WindowsPowerShell/v1.0/Modules"
    return f"{module.parent}{os.pathsep}{system}"


@pytest.fixture(params=["5.1", "gọi từ PowerShell 7"])
def modules(request: pytest.FixtureRequest, tmp_path: Path) -> dict[str, str]:
    return {} if request.param == "5.1" else {"PSMODULEPATH": powershell7_modules(tmp_path)}


def run(action: str, path: Path, backup: Path, modules: dict[str, str]) -> int:
    command = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(SCRIPT)]
    command += ["-Action", action, "-Path", str(path), "-BackupDir", str(backup)]
    environment = {**os.environ, **modules}
    done = subprocess.run(command, capture_output=True, timeout=120, env=environment)
    # Script hỏng cũng thoát 1 như "sai quyền": phải tách hai trường hợp.
    assert not done.stderr, done.stderr.decode(errors="replace")
    return done.returncode


def icacls(*args: str) -> None:
    subprocess.run(["icacls", *args], check=True, capture_output=True, timeout=60)


def test_apply_removes_other_accounts_and_check_sees_children(
    tmp_path: Path, modules: dict[str, str]
) -> None:
    root, backup = tmp_path / "thư mục có dấu", tmp_path / "acl"
    child = root / "con" / "a.txt"
    child.parent.mkdir(parents=True)
    child.write_text("cũ", encoding="utf-8")
    icacls(str(root), "/grant", f"{EVERYONE}:(OI)(CI)M")
    assert run("Check", root, backup, modules) == 1

    assert run("Apply", root, backup, modules) == 0
    assert len(list(backup.glob("*.acl"))) == 1
    assert child.read_text(encoding="utf-8") == "cũ"
    (root / "mới.txt").write_text("ghi được", encoding="utf-8")
    assert run("Check", root, backup, modules) == 0

    icacls(str(child), "/grant", f"{EVERYONE}:R")  # quyền gán thẳng ở một tệp con
    assert run("Check", root, backup, modules) == 1
