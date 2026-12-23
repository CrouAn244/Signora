import json
import re
import subprocess
import sys
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from scripts.release_manifest import ReleaseManifest, main
from tests.api.support import make_manifest

ROOT = Path(__file__).resolve().parents[2]
IMAGE = "signora-api:v1@sha256:" + "0" * 64
SHA = "a" * 40


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    folder = tmp_path / "bundle"
    folder.mkdir()
    (folder / "weights.npz").write_bytes(b"gia lap")
    manifest = make_manifest(files={"weights.npz": sha256(b"gia lap").hexdigest()})
    (folder / "bundle.json").write_text(manifest.model_dump_json(), encoding="utf-8")
    return folder


def create(bundle: Path, out: Path, *extra: str, version: str = "v1.0.0") -> int:
    arguments = ["create", "--version", version, "--image", IMAGE, "--source-sha", SHA]
    return main([*arguments, "--bundle", str(bundle), "--out", str(out), *extra])


def test_create_pins_bundle_and_client(bundle: Path, tmp_path: Path) -> None:
    client = tmp_path / "app.zip"
    client.write_bytes(b"zip")
    out = tmp_path / "v1.json"
    assert create(bundle, out, "--client", str(client)) == 0
    release = ReleaseManifest.model_validate_json(out.read_bytes())
    assert release.bundle.digest == sha256((bundle / "bundle.json").read_bytes()).hexdigest()
    assert release.bundle.model_role == "app_demo" and release.source_sha == SHA
    assert release.client is not None and release.client.sha256 == sha256(b"zip").hexdigest()
    assert main(["validate", str(out)]) == 0
    assert create(bundle, out) == 1, "manifest đã có thì không ghi đè"


def test_create_refuses_corrupt_bundle_or_unpinned_image(bundle: Path, tmp_path: Path) -> None:
    out = tmp_path / "v1.json"
    assert create(bundle, out, "--image", "signora-api:latest") == 1
    (bundle / "weights.npz").write_bytes(b"khac")
    assert create(bundle, out) == 1
    assert not out.exists()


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


# --- deploy.ps1: các ca bị từ chối trước khi đụng tới Docker ---

windows = pytest.mark.skipif(sys.platform != "win32", reason="cần Windows PowerShell")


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


def test_powershell_scripts_have_bom() -> None:
    """Thiếu BOM thì Windows PowerShell 5.1 đọc tiếng Việt sai mã và có thể lỗi cú pháp."""
    for path in (ROOT / "scripts").glob("*.ps1"):
        assert path.read_bytes().startswith(b"\xef\xbb\xbf"), path.name
