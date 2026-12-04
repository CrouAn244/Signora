import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# Biến môi trường chọn repo/worktree/index của Git: kế thừa từ tiến trình cha (ví dụ hook)
# sẽ chuyển lệnh sang repo khác và làm kết quả kiểm ignore sai.
GIT_REPO_VARIABLES = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_NAMESPACE",
    "GIT_PREFIX",
)


def isolated_git_env() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if key not in GIT_REPO_VARIABLES}


@pytest.fixture(scope="session")
def git_executable() -> str:
    executable = shutil.which("git")
    if executable is None:
        pytest.fail("Git must be installed and available in PATH", pytrace=False)
    return executable


@pytest.fixture(scope="session")
def ignore_repo(tmp_path_factory: pytest.TempPathFactory, git_executable: str) -> Path:
    repo = tmp_path_factory.mktemp("ignore-policy")
    result = subprocess.run(
        [git_executable, "init", "--template=", str(repo)],
        env=isolated_git_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"git init failed ({result.returncode}): {result.stderr}"
    shutil.copyfile(ROOT / ".gitignore", repo / ".gitignore")
    (repo / "empty-excludes").write_text("", encoding="utf-8")
    return repo


@pytest.mark.parametrize(
    ("relative_path", "expected_code"),
    [
        ("data/x.csv", 0),
        ("synthetic.mp4", 0),
        ("synthetic.webm", 0),
        ("synthetic.avi", 0),
        ("synthetic.mov", 0),
        ("synthetic.mkv", 0),
        ("synthetic.zip", 0),
        ("kp.npy", 0),
        ("kp.npz", 0),
        ("synthetic.pt", 0),
        ("synthetic.ckpt", 0),
        ("synthetic.onnx", 0),
        ("synthetic.safetensors", 0),
        ("synthetic.joblib", 0),
        ("synthetic.task", 0),
        ("mlruns/synthetic.txt", 0),
        ("mlartifacts/synthetic.txt", 0),
        (".dvc/cache/synthetic.txt", 0),
        (".dvc/tmp/synthetic.txt", 0),
        ("outputs/synthetic.txt", 0),
        ("logs/synthetic.txt", 0),
        (".env", 0),
        (".env.local", 0),
        ("synthetic.pem", 0),
        ("synthetic.key", 0),
        ("src/signora/__init__.py", 1),
        (".env.example", 1),
        ("manifests/synthetic.csv", 1),
        ("manifests/synthetic.json", 1),
        ("uv.lock", 1),
        (".github/workflows/ci.yml", 1),
    ],
)
def test_gitignore_policy(
    relative_path: str, expected_code: int, ignore_repo: Path, git_executable: str
) -> None:
    result = subprocess.run(
        [
            git_executable,
            "-c",
            f"core.excludesFile={ignore_repo / 'empty-excludes'}",
            "check-ignore",
            "--no-index",
            "-q",
            "--",
            relative_path,
        ],
        cwd=ignore_repo,
        env=isolated_git_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode in (0, 1), (
        f"git check-ignore failed ({result.returncode}): {result.stderr}"
    )
    assert result.returncode == expected_code, f"Unexpected ignore policy: {relative_path}"


def run_policy(
    tmp_path: Path,
    git_executable: str,
    *,
    remove_mp4: bool = False,
    without_git: bool = False,
    outer_git_dir: bool = False,
) -> subprocess.CompletedProcess[str]:
    repo = tmp_path / "repo"
    tests = repo / "tests"
    tests.mkdir(parents=True)
    shutil.copyfile(ROOT / "tests/test_gitignore.py", tests / "test_gitignore.py")
    rules = (ROOT / ".gitignore").read_text(encoding="utf-8")
    if remove_mp4:
        rules = "\n".join(line for line in rules.splitlines() if line != "*.mp4")
    (repo / ".gitignore").write_text(rules, encoding="utf-8")
    subprocess.run(
        [git_executable, "init", "--template=", str(repo)],
        check=True,
        capture_output=True,
        env=isolated_git_env(),
    )
    (repo / ".git/info").mkdir(exist_ok=True)
    (repo / ".git/info/exclude").write_text("*.py\n*.mp4\n", encoding="utf-8")
    excludes = tmp_path / "external-ignore"
    excludes.write_text("*.py\n*.mp4\n", encoding="utf-8")
    config = tmp_path / "global-config"
    config.write_text(f'[core]\nexcludesFile = "{excludes.as_posix()}"\n', encoding="utf-8")
    env = os.environ.copy()
    env["GIT_CONFIG_GLOBAL"] = str(config)
    if without_git:
        env["PATH"] = ""
    if outer_git_dir:
        outer = tmp_path / "outer"
        subprocess.run(
            [git_executable, "init", "--template=", str(outer)],
            check=True,
            capture_output=True,
            env=isolated_git_env(),
        )
        (outer / ".git/info").mkdir(exist_ok=True)
        (outer / ".git/info/exclude").write_text("*.mp4\n", encoding="utf-8")
        env["GIT_DIR"] = str(outer / ".git")
        env["GIT_WORK_TREE"] = str(repo)
    case = (
        "synthetic.mp4-0"
        if remove_mp4 or without_git or outer_git_dir
        else "src/signora/__init__.py-1"
    )
    return subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            f"tests/test_gitignore.py::test_gitignore_policy[{case}]",
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("remove_mp4", [False, True])
def test_external_excludes_cannot_change_policy(
    tmp_path: Path, git_executable: str, remove_mp4: bool
) -> None:
    result = run_policy(tmp_path, git_executable, remove_mp4=remove_mp4)
    assert result.returncode == (1 if remove_mp4 else 0), result.stdout + result.stderr
    if remove_mp4:
        assert "Unexpected ignore policy: synthetic.mp4" in result.stdout


def test_missing_git_has_actionable_failure(tmp_path: Path, git_executable: str) -> None:
    result = run_policy(tmp_path, git_executable, without_git=True)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "Git must be installed and available in PATH" in result.stdout
    assert "FileNotFoundError" not in result.stdout


@pytest.mark.parametrize("remove_mp4", [False, True])
def test_inherited_git_repo_variables_cannot_change_policy(
    tmp_path: Path, git_executable: str, remove_mp4: bool
) -> None:
    result = run_policy(tmp_path, git_executable, remove_mp4=remove_mp4, outer_git_dir=True)
    assert result.returncode == (1 if remove_mp4 else 0), result.stdout + result.stderr
    if remove_mp4:
        assert "Unexpected ignore policy: synthetic.mp4" in result.stdout
