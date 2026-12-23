import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from scripts.release_manifest import ReleaseManifest, main
from tests.api.release_support import (
    ROOT,
    SHA,
    Machine,
    create,
    make_bundle,
    make_client,
    powershell7_modules,
    windows,
)


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    return make_bundle(tmp_path / "bundle")


@pytest.fixture
def machine(tmp_path: Path, bundle: Path) -> Machine:
    return Machine(tmp_path, bundle)


def test_create_pins_bundle_and_client(bundle: Path, tmp_path: Path) -> None:
    client = make_client(tmp_path / "app.zip")
    out = tmp_path / "v1.json"
    assert create(bundle, out, "--client", str(client)) == 0
    release = ReleaseManifest.model_validate_json(out.read_bytes())
    assert release.bundle.digest == sha256((bundle / "bundle.json").read_bytes()).hexdigest()
    assert release.bundle.model_role == "app_demo" and release.source_sha == SHA
    assert release.client is not None and release.client.archive == "app.zip"
    assert release.client.sha256 == sha256(client.read_bytes()).hexdigest()
    assert main(["validate", str(out)]) == 0
    assert create(bundle, out) == 1, "manifest đã có thì không ghi đè"


def test_create_refuses_corrupt_bundle_or_unpinned_image(bundle: Path, tmp_path: Path) -> None:
    out = tmp_path / "v1.json"
    assert create(bundle, out, "--image", "signora-api:latest") == 1
    (bundle / "weights.npz").write_bytes(b"khac")
    assert create(bundle, out) == 1
    assert not out.exists()


BAD_CLIENTS: dict[str, Callable[[Path], object]] = {
    "other_commit": lambda path: make_client(path, "b" * 40),
    "dirty": lambda path: make_client(path, f"{SHA}-dirty"),
    "no_sha": lambda path: make_client(path, info=b"{}"),
    "info_not_object": lambda path: make_client(path, info=b"[]"),
    "no_info": lambda path: make_client(path, info=None),
    "no_exe": lambda path: make_client(path, exe=None),
    "not_zip": lambda path: path.write_bytes(b"zip"),
}


@pytest.mark.parametrize("make", BAD_CLIENTS.values(), ids=BAD_CLIENTS)
def test_create_refuses_client_of_another_build(
    make: Callable[[Path], object], bundle: Path, tmp_path: Path
) -> None:
    client, out = tmp_path / "app.zip", tmp_path / "v1.json"
    make(client)
    assert create(bundle, out, "--client", str(client)) == 1 and not out.exists()
    assert main(["client", str(client), "--source-sha", SHA]) == 1


@pytest.mark.parametrize(
    "changes",
    [{"exe": b"khac"}, {"extra": b"la"}, {"sums": None}],
    ids=["changed", "extra", "no_sums"],
)
def test_client_must_match_its_own_checksums(
    changes: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    client = make_client(tmp_path / "app.zip", **changes)
    assert main(["client", str(client), "--source-sha", SHA]) == 1
    assert "sha256" in capsys.readouterr().err.lower()
    assert main(["client", str(make_client(client)), "--source-sha", SHA]) == 0


def test_schema_file_matches_model() -> None:
    saved = json.loads((ROOT / "infra/release.schema.json").read_text(encoding="utf-8"))
    assert saved == ReleaseManifest.model_json_schema()


# --- workflow ---


def workflow(name: str) -> dict[str, Any]:
    yaml: Any = pytest.importorskip("yaml")
    path = ROOT / ".github/workflows" / name
    # BaseLoader: giữ khoá "on" là chuỗi thay vì đổi thành True.
    loaded: dict[str, Any] = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    return loaded


def test_cd_runs_only_for_version_tags_on_labelled_runner() -> None:
    cd = workflow("cd.yml")
    assert cd["on"] == {"push": {"tags": ["v*"]}}
    assert cd["jobs"]["deploy"]["runs-on"] == ["self-hosted", "windows", "signora-local"]
    assert cd["jobs"]["deploy"]["needs"] == "verify"
    assert cd["concurrency"]["cancel-in-progress"] == "false"


def test_hosted_workflows_have_read_only_token_and_all_actions_are_pinned() -> None:
    names = {path.name for path in (ROOT / ".github/workflows").glob("*.yml")}
    assert names == {"ci.yml", "cd.yml", "build-exe.yml"}
    for name in names:
        loaded = workflow(name)
        assert loaded["permissions"] == {"contents": "read"}
        for job in loaded["jobs"].values():
            assert name == "cd.yml" or "self-hosted" not in job["runs-on"]
            for step in job["steps"]:
                if "uses" in step:
                    assert re.search(r"@[0-9a-f]{40}$", step["uses"]), step["uses"]


def test_ci_keeps_both_os_results_and_opencv_matches_the_app() -> None:
    jobs = workflow("ci.yml")["jobs"]
    assert jobs["test"]["strategy"]["fail-fast"] == "false"
    install = "uv pip install --no-deps --require-hashes -r .github/requirements-opencv.txt"
    assert install in [step.get("run") for step in jobs["postgres"]["steps"]]
    pinned = (ROOT / ".github/requirements-opencv.txt").read_text(encoding="utf-8")
    app = re.search(
        r"opencv-contrib-python==([\d.]+)", (ROOT / "pyproject.toml").read_text("utf-8")
    )
    assert app is not None and f"opencv-contrib-python-headless=={app[1]} " in pinned


def test_exe_build_is_locked_smoked_and_required_before_release() -> None:
    build = workflow("build-exe.yml")
    # Không chạy ở mọi push, nhưng bấm tay được để có kết quả cho đúng SHA sắp phát hành.
    assert "workflow_dispatch" in build["on"] and build["on"]["push"]["paths"]
    for path in build["on"]["push"]["paths"]:
        assert list(ROOT.glob(path)), f"đường dẫn không còn tồn tại: {path}"
    steps = build["jobs"]["build-exe"]["steps"]
    commands = [step.get("run", "") for step in steps]
    assert "uv sync --locked --no-default-groups --group app --group build" in commands
    packaging = next(step for step in steps if "build_exe.ps1" in step.get("run", ""))
    assert "SkipSmoke" not in packaging["run"]
    assert not any("continue-on-error" in step for step in steps)
    assert packaging["env"]["MODEL_URL"] in (ROOT / "README.md").read_text(encoding="utf-8")
    for step in steps:
        if step.get("shell") == "powershell":
            # Runner ghi tệp không BOM, Windows PowerShell 5.1 đọc chữ có dấu sẽ sai.
            assert step["run"].isascii(), step["name"]
    gate = "\n".join(step.get("run", "") for step in workflow("cd.yml")["jobs"]["verify"]["steps"])
    assert re.search(r"^green build-exe\.yml", gate, re.M)


# --- build_exe.ps1 với PyInstaller giả, kho Git tạm ---

# "python -m PyInstaller" tìm trong thư mục làm việc trước nên gặp tệp này.
FAKE_PYINSTALLER = """
import os, pathlib, shutil, sys
app = pathlib.Path(sys.argv[sys.argv.index("--distpath") + 1]) / "Signora"
shutil.rmtree(app, ignore_errors=True)
(app / "_internal" / "assets").mkdir(parents=True)
shutil.copy("app.exe", app / "Signora.exe")
shutil.copy(os.environ["SIGNORA_BUILD_INFO"], app / "_internal" / "assets")
shutil.copy(os.environ["SIGNORA_BUILD_MODEL"], app / "_internal" / "assets")
"""
FAKE_APP = """
class App { static int Main(string[] a) {
  bool ok = System.Environment.GetEnvironmentVariable("FAKE_SMOKE_FAIL") == null;
  System.IO.File.WriteAllText(a[1], "{\\"ok\\":" + (ok ? "true" : "false") + ",\\"checks\\":[]}");
  return ok ? 0 : 1; } }
"""


class BuildRepo:
    def __init__(self, tmp_path: Path) -> None:
        self.root, self.work = tmp_path / "kho mã", tmp_path / "lam viec"
        for folder in (self.root / "scripts", self.root / "src/signora", self.work):
            folder.mkdir(parents=True)
        shutil.copy(ROOT / "scripts/build_exe.ps1", self.root / "scripts")
        (self.work / "model.task").write_bytes(b"model gia")
        (self.root / "src/signora/__init__.py").touch()
        self.source = self.root / "src/signora/keypoints.py"
        self.source.write_text(f"ASSET_SHA256 = {sha256(b'model gia').hexdigest()!r}\n", "utf-8")
        (self.work / "PyInstaller.py").write_text(FAKE_PYINSTALLER, encoding="utf-8")
        (self.work / "app.cs").write_text(FAKE_APP, encoding="utf-8")
        compiler = Path(os.environ["SYSTEMROOT"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
        subprocess.run([compiler, "/nologo", "app.cs"], cwd=self.work, check=True)
        clean = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        self.env = clean | powershell7_modules(tmp_path)
        # Như repo thật: thiếu thì __pycache__ của lượt build trước bị tính là sửa dở.
        (self.root / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")
        self.git("init", "--quiet")
        self.git("add", ".")
        self.git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "--quiet", "-m", "t")
        self.head = self.git("rev-parse", "HEAD")

    def git(self, *arguments: str) -> str:
        command = ["git", "-C", str(self.root), *arguments]
        done = subprocess.run(command, env=self.env, capture_output=True, text=True, check=True)
        return done.stdout.strip()

    def build(self, *arguments: str, **env: str) -> int:
        command = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]
        script = str(self.root / "scripts/build_exe.ps1")
        done = subprocess.run(
            [*command, script, "-Python", sys.executable, "-Model", "model.task", *arguments],
            cwd=self.work,
            env={**self.env, **env},
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        self.output = done.stdout + done.stderr
        return done.returncode

    def archives(self) -> list[str]:
        return sorted(path.name for path in (self.work / "dist").glob("*.zip*"))


@windows
def test_build_exports_client_that_a_release_accepts(tmp_path: Path) -> None:
    repo = BuildRepo(tmp_path)
    assert repo.build() == 0, repo.output
    name = f"Signora-{repo.head[:12]}.zip"
    assert repo.archives() == [name, f"{name}.sha256"]
    archive = repo.work / "dist" / name
    assert main(["client", str(archive), "--source-sha", repo.head]) == 0
    line = archive.with_name(f"{name}.sha256").read_text(encoding="utf-8")
    assert line == f"{sha256(archive.read_bytes()).hexdigest()}  {name}\n"
    # Lượt sau tự kiểm lỗi: không được để lại .zip cũ như thể vừa build xong.
    assert repo.build(FAKE_SMOKE_FAIL="1") == 1, repo.output
    assert repo.archives() == []


@windows
def test_uncommitted_build_is_marked_and_refused(tmp_path: Path) -> None:
    repo = BuildRepo(tmp_path)
    # SHA sạch khai bằng tay sẽ che mã chưa commit.
    assert repo.build("-SourceSha", repo.head) == 1 and "chỉ lấy từ Git" in repo.output
    with repo.source.open("a", encoding="utf-8") as stream:
        stream.write("# sửa dở\n")
    assert repo.build() == 0, repo.output
    archive = repo.work / "dist" / f"Signora-{repo.head[:12]}-dirty.zip"
    assert main(["client", str(archive), "--source-sha", repo.head]) == 1
    assert main(["client", str(archive), "--source-sha", f"{repo.head}-dirty"]) == 0


# --- deploy.ps1: các ca bị từ chối trước khi đụng tới Docker ---


def run_script(name: str, state: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    state.mkdir(exist_ok=True)
    (state / "compose.env").write_text("X=1\n", encoding="utf-8")
    command = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]
    return subprocess.run(
        [*command, str(ROOT / "scripts" / name), "-StateDir", str(state), *arguments],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )


def edit(change: Callable[[dict[str, Any]], None]) -> Callable[[Path, Path], None]:
    def apply(manifest: Path, _: Path) -> None:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        change(data)
        manifest.write_text(json.dumps(data), encoding="utf-8")

    return apply


@windows
@pytest.mark.parametrize(
    "spoil",
    [
        edit(lambda m: m["bundle"].update(digest="1" * 64)),
        edit(lambda m: m["bundle"].update(extractor_version="mediapipe-khac")),
        edit(lambda m: m["bundle"].update(model_role="evaluation")),
        edit(lambda m: m.update(source_sha="HEAD")),
        edit(lambda m: m.pop("api_image")),
        lambda _, bundle: (bundle / "weights.npz").write_bytes(b"hong"),
        lambda _, bundle: (bundle / "la.txt").write_bytes(b"thua"),
    ],
    ids=["digest", "extractor", "role", "sha", "no_image", "bad_weights", "extra_file"],
)
def test_deploy_rejects_before_touching_services(
    spoil: Callable[[Path, Path], object], bundle: Path, tmp_path: Path
) -> None:
    manifest, state = tmp_path / "v1.json", tmp_path / "trạng thái"
    assert create(bundle, manifest) == 0
    spoil(manifest, bundle)
    done = run_script("deploy.ps1", state, "-Manifest", str(manifest), "-BundleDir", str(bundle))
    assert done.returncode == 2, done.stdout + done.stderr
    assert not list((state / "bundles").iterdir()) and not list((state / "releases").iterdir())
    log = (state / "deploy.log").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["event"] for line in log] == ["deploy_rejected"]


@windows
@pytest.mark.parametrize("script", ["deploy.ps1", "rollback.ps1"])
def test_second_run_is_refused_while_locked(script: str, bundle: Path, tmp_path: Path) -> None:
    manifest, state = tmp_path / "v1.json", tmp_path / "state"
    assert create(bundle, manifest) == 0
    state.mkdir()
    holder = subprocess.Popen(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            f"$f=[IO.File]::Open('{state / 'deploy.lock'}','OpenOrCreate','ReadWrite','None');"
            "'locked'; [Console]::In.ReadLine()",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "locked"
        extra = ["-Manifest", str(manifest)] if script == "deploy.ps1" else []
        assert run_script(script, state, *extra).returncode == 3
    finally:
        holder.communicate("\n", timeout=10)


@windows
def test_rollback_without_previous_release_is_refused(tmp_path: Path) -> None:
    assert run_script("rollback.ps1", tmp_path / "state").returncode == 2


# --- deploy.ps1 và rollback.ps1 với Docker giả ---


def compose_calls(machine: Machine) -> list[list[str]]:
    return [call for call in machine.docker_calls() if call[0] == "compose"]


@windows
def test_deploy_stores_client_built_from_the_release_commit(machine: Machine) -> None:
    client = make_client(machine.tmp / "app.zip")
    manifest = machine.manifest("v1.0.0", None, "--client", str(client))
    assert machine.deploy(manifest) == 2 and "Không thấy client" in machine.output
    client.rename(machine.state / "inbox" / "app.zip")
    assert machine.deploy(manifest) == 0, machine.output
    stored = machine.state / "releases" / "v1.0.0" / "app.zip"
    pinned = json.loads(manifest.read_text("utf-8"))["client"]["sha256"]
    assert sha256(stored.read_bytes()).hexdigest() == pinned
    # Chạy lại không cần inbox nữa, nhưng bản đã lưu vẫn bị kiểm.
    (machine.state / "inbox" / "app.zip").unlink()
    assert machine.deploy(manifest) == 0, machine.output
    make_client(stored, exe=b"MZ ban build khac cung ma")
    assert machine.deploy(manifest) == 2 and "khác release manifest" in machine.output


@windows
@pytest.mark.parametrize("make", BAD_CLIENTS.values(), ids=BAD_CLIENTS)
def test_deploy_refuses_client_of_another_build(
    make: Callable[[Path], object], machine: Machine
) -> None:
    """Manifest viết tay ghim đúng hash của một client sai: hash khớp vẫn phải bị từ chối."""
    client = make_client(machine.tmp / "app.zip")
    manifest = machine.manifest("v1.0.0", None, "--client", str(client))
    make(client)
    digest = sha256(client.read_bytes()).hexdigest()
    edit(lambda m: m["client"].update(sha256=digest))(manifest, client)
    assert machine.deploy(manifest, "-ClientArchive", str(client)) == 2, machine.output
    assert "TỪ CHỐI: Client" in machine.output
    assert machine.docker_calls() == [] and machine.pointers() == ("", "")
    assert not list((machine.state / "releases").iterdir())


@windows
@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ({"FAKE_REVISION": "b" * 40}, f"Image dựng từ '{'b' * 40}'"),
        ({"FAKE_REVISION": ""}, "Image dựng từ ''"),
        ({"FAKE_NO_IMAGE": "1"}, "Không có image sha256:"),
    ],
    ids=["other_commit", "no_label", "missing"],
)
def test_deploy_refuses_unusable_image_and_keeps_running_release(
    fault: dict[str, str], reason: str, machine: Machine
) -> None:
    assert machine.deploy(machine.manifest("v1.0.0")) == 0, machine.output
    before = compose_calls(machine)
    assert machine.deploy(machine.manifest("v2.0.0"), **fault) == 2, machine.output
    assert reason in machine.output
    assert compose_calls(machine) == before, "không được đụng dịch vụ đang chạy"
    assert machine.pointers() == ("v1.0.0", "")
    pulls = [call for call in machine.docker_calls() if call[0] == "pull"]
    assert len(pulls) == ("FAKE_NO_IMAGE" in fault)


def events(machine: Machine) -> list[dict[str, str]]:
    lines = (machine.state / "deploy.log").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


@windows
@pytest.mark.parametrize("script", ["deploy.ps1", "rollback.ps1"])
def test_failed_release_keeps_its_api_log(script: str, machine: Machine) -> None:
    """Lui bản thay container, nên log của API hỏng phải được chép ra trước đó."""
    first, second = machine.manifest("v1.0.0"), machine.manifest("v2.0.0")
    assert machine.deploy(first) == 0, machine.output
    if script == "deploy.ps1":
        assert machine.deploy(second, FAKE_BROKEN="v2.0.0") == 1, machine.output
        broken, running = "v2.0.0", "v1.0.0"
    else:
        assert machine.deploy(second) == 0, machine.output
        assert machine.run("rollback.ps1", FAKE_BROKEN="v1.0.0") == 1, machine.output
        broken, running = "v1.0.0", "v2.0.0"
    failed = next(e for e in events(machine) if e["event"] in ("deploy_failed", "rollback_failed"))
    log = Path(failed["api_log"])
    assert log.parent == machine.state / "releases" / broken
    assert log.read_text(encoding="utf-8").strip() == f"{broken}: không nạp được bundle"
    calls = compose_calls(machine)
    saved = next(i for i, call in enumerate(calls) if "logs" in call)
    restored = [
        i for i, c in enumerate(calls) if c[-1] == "api" and "up" in c and running in str(c)
    ]
    assert saved < restored[-1], "chép log sau khi container đã bị thay thì mất lý do"


@windows
def test_rollback_still_runs_when_the_api_log_cannot_be_read(machine: Machine) -> None:
    first, second = machine.manifest("v1.0.0"), machine.manifest("v2.0.0")
    assert machine.deploy(first) == 0, machine.output
    assert machine.deploy(second, FAKE_BROKEN="v2.0.0", FAKE_NO_LOGS="1") == 1, machine.output
    assert [e["event"] for e in events(machine)][-2:] == ["deploy_failed", "rolled_back"]
    assert machine.pointers() == ("v1.0.0", "")


@windows
def test_same_manifest_can_be_deployed_again_but_never_changed(machine: Machine) -> None:
    first, second = machine.manifest("v1.0.0"), machine.manifest("v2.0.0")
    assert machine.deploy(first) == 0 and machine.deploy(second) == 0, machine.output
    before = len(compose_calls(machine))
    assert machine.deploy(second) == 0, machine.output
    assert any("up" in call and call[-1] == "api" for call in compose_calls(machine)[before:])
    assert machine.pointers() == ("v2.0.0", "v1.0.0"), "bản để lui phải còn là v1.0.0"

    edit(lambda m: m.update(created_at="2026-01-01T00:00:00Z"))(second, second)
    before = len(compose_calls(machine))
    assert machine.deploy(second) == 2 and "bất biến" in machine.output
    assert len(compose_calls(machine)) == before
    assert machine.run("rollback.ps1") == 0, machine.output
    assert machine.pointers() == ("v1.0.0", "v2.0.0")


def test_powershell_scripts_have_bom() -> None:
    """Thiếu BOM thì Windows PowerShell 5.1 đọc tiếng Việt sai mã và có thể lỗi cú pháp."""
    for path in (ROOT / "scripts").glob("*.ps1"):
        assert path.read_bytes().startswith(b"\xef\xbb\xbf"), path.name
        code = re.sub(r"(?m)^\s*#.*$", "", path.read_text(encoding="utf-8-sig"))
        assert not re.search(r"Get-FileHash|Compress-Archive|Expand-Archive", code), path.name
