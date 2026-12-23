<#
.SYNOPSIS
  Đóng gói app desktop thành thư mục onedir, tự kiểm trong thư mục có dấu rồi nén thành client của release.
.DESCRIPTION
  Tự kiểm đạt thì xuất Signora-<12 ký tự đầu của SHA>.zip và .zip.sha256 vào OutDir. Mã chưa commit thì tên tệp và
  build-info.json có hậu tố -dirty, release_manifest.py và deploy.ps1 từ chối bản đó. -SkipSmoke không xuất .zip.
.EXAMPLE
  powershell -File scripts/build_exe.ps1 -Python .venv/Scripts/python.exe -Model D:/models/holistic_landmarker.task
#>
[CmdletBinding()]
param(
  [string]$Python = "python",
  [Parameter(Mandatory)][string]$Model,
  [string]$OutDir = "dist",
  [string]$WorkDir = "build",
  [string]$SourceSha = "",
  [string]$BuildId = "",
  [int]$SmokeTimeoutSeconds = 240,
  [switch]$SkipSmoke
)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$Root = Split-Path -Parent $PSScriptRoot
$Python = (Get-Command $Python).Source
$Model = (Resolve-Path $Model).Path
New-Item -ItemType Directory -Force $OutDir, $WorkDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path
$WorkDir = (Resolve-Path $WorkDir).Path

function Invoke-Checked([scriptblock]$Command, [string]$Step) {
  & $Command
  if ($LASTEXITCODE -ne 0) { throw "$Step thất bại (mã $LASTEXITCODE)" }
}

function Get-Sha256([string]$Path) {
  # Không dùng Get-FileHash: gọi gián tiếp từ PowerShell 7 thì PSModulePath làm 5.1 không thấy lệnh đó.
  $stream = [IO.File]::OpenRead($Path)
  $hasher = [Security.Cryptography.SHA256]::Create()
  try { return [BitConverter]::ToString($hasher.ComputeHash($stream)).Replace('-', '').ToLowerInvariant() }
  finally { $stream.Dispose(); $hasher.Dispose() }
}

if ($SourceSha -match "^[0-9a-f]{40}$") { throw "SHA phát hành chỉ lấy từ Git; -SourceSha dành cho bản thử, cần có hậu tố" }
if (-not $SourceSha) {
  $SourceSha = Invoke-Checked { git -C $Root rev-parse HEAD } "git rev-parse"
  if (Invoke-Checked { git -C $Root status --porcelain -- apps src scripts pyproject.toml uv.lock } "git status") { $SourceSha += "-dirty" }
}
if (-not $BuildId) { $BuildId = (Get-Date).ToUniversalTime().ToString("yyyyMMdd-HHmmss") }

# Xoá tệp .zip cũ của cùng mã ngay từ đầu: lượt này lỗi giữa chừng thì không để lại bản chưa tự kiểm.
$Zip = Join-Path $OutDir ("Signora-{0}.zip" -f ($SourceSha -replace "^([0-9a-f]{12})[0-9a-f]{28}", '$1'))
foreach ($Old in $Zip, "$Zip.sha256") { if (Test-Path -LiteralPath $Old) { Remove-Item -LiteralPath $Old } }

$env:PYTHONPATH = "$Root\src;$Root"
$env:PYTHONUTF8 = "1"
$Expected = Invoke-Checked { & $Python -c "from signora.keypoints import ASSET_SHA256; print(ASSET_SHA256)" } "Đọc hash model"
$Actual = Get-Sha256 $Model
if ($Actual -ne $Expected) { throw "Model sai SHA-256: $Actual, cần $Expected" }

$Info = [ordered]@{
  build_id = $BuildId; source_sha = $SourceSha; model_sha256 = $Actual
  python = (& $Python -c "import platform; print(platform.python_version())")
}
$InfoPath = Join-Path $WorkDir "build-info.json"
[IO.File]::WriteAllText($InfoPath, ($Info | ConvertTo-Json))

$Asset = Join-Path $WorkDir "holistic_landmarker.task"  # tên app tìm, dù tệp nguồn đặt tên khác
Copy-Item $Model $Asset -Force
$env:SIGNORA_BUILD_MODEL = $Asset
$env:SIGNORA_BUILD_INFO = $InfoPath
Invoke-Checked {
  & $Python -m PyInstaller --noconfirm --clean --log-level WARN --distpath $OutDir --workpath $WorkDir `
    (Join-Path $Root "apps\desktop\packaging\signora.spec")
} "PyInstaller"

$App = Join-Path $OutDir "Signora"
# Bản phát hành không được lẫn dữ liệu, trọng số hay secret.
$Banned = Get-ChildItem $App -Recurse -File | Where-Object {
  $_.Extension -in ".pt", ".pth", ".ckpt", ".onnx", ".safetensors", ".joblib", ".pkl", ".npz", ".npy",
    ".mp4", ".webm", ".avi", ".mov", ".mkv", ".csv", ".env", ".key" -or
  $_.FullName -match "\\(torch|sklearn|transformers|mlflow)\\"
}
if ($Banned) { throw "Bản đóng gói có tệp bị cấm: $($Banned.FullName -join ', ')" }

$Sums = Join-Path $App "SHA256SUMS"
$Lines = Get-ChildItem $App -Recurse -File | Where-Object FullName -ne $Sums | Sort-Object FullName | ForEach-Object {
  "{0}  {1}" -f (Get-Sha256 $_.FullName),
    $_.FullName.Substring($App.Length + 1).Replace("\", "/")
}
[IO.File]::WriteAllLines($Sums, [string[]]$Lines)
$Size = (Get-ChildItem $App -Recurse -File | Measure-Object Length -Sum).Sum / 1MB
Write-Host ("Đã đóng gói {0}: {1} tệp, {2:N0} MB, mã nguồn {3}" -f $App, $Lines.Count, $Size, $SourceSha)
if ($SkipSmoke) { return }

# Chạy bản sao trong thư mục có dấu, môi trường không có Python: gần với máy người dùng nhất có thể.
$Trial = Join-Path $WorkDir "Thư mục kiểm thử có dấu"
if (Test-Path $Trial) { Remove-Item -Recurse -Force $Trial }
Copy-Item -Recurse $App (Join-Path $Trial "Signora")
$Report = Join-Path $Trial "bao-cao.json"
$Start = New-Object Diagnostics.ProcessStartInfo (Join-Path $Trial "Signora\Signora.exe")
$Start.Arguments = "--smoke `"$Report`""
$Start.WorkingDirectory = $Trial
$Start.UseShellExecute = $false
$Start.EnvironmentVariables["PATH"] = "$env:SystemRoot\System32;$env:SystemRoot"
foreach ($Name in @($Start.EnvironmentVariables.Keys)) {
  if ($Name -match "^(PYTHON|QT_|QML|VIRTUAL_ENV|SIGNORA_(BUILD|MODEL))") { $Start.EnvironmentVariables.Remove($Name) }
}
$Process = [Diagnostics.Process]::Start($Start)
if (-not $Process.WaitForExit($SmokeTimeoutSeconds * 1000)) {
  $Process.Kill()
  throw "Tự kiểm quá $SmokeTimeoutSeconds giây"
}
if (-not (Test-Path $Report)) { throw "Tự kiểm dừng cứng, mã thoát $($Process.ExitCode)" }
$Result = Get-Content -Raw -Encoding UTF8 $Report | ConvertFrom-Json
foreach ($Check in $Result.checks) {
  Write-Host ("{0} {1}: {2} ({3} ms)" -f $(if ($Check.ok) { "PASS" } else { "FAIL" }), $Check.name, $Check.detail, $Check.ms)
}
Copy-Item $Report (Join-Path $OutDir "smoke-report.json") -Force
Remove-Item -Recurse -Force $Trial
if (-not $Result.ok -or $Process.ExitCode -ne 0) { throw "Tự kiểm bản đóng gói không đạt" }
Write-Host "Tự kiểm đạt."

# Không dùng Compress-Archive: bản đi kèm 5.1 ghi tên tệp trong .zip bằng "\".
Invoke-Checked { & $Python -m zipfile -c $Zip $App } "Nén client"
$ZipSha = Get-Sha256 $Zip
[IO.File]::WriteAllText("$Zip.sha256", "$ZipSha  $(Split-Path -Leaf $Zip)`n")
Write-Host ("Client {0}: {1:N0} MB, SHA-256 {2}" -f $Zip, ((Get-Item -LiteralPath $Zip).Length / 1MB), $ZipSha)
