# DVC cho cache keypoint (D11). Kho DVC nằm cạnh cache, ngoài Git; Git chỉ giữ con trỏ .dvc.
#   -Action Init     tạo kho DVC và remote local
#   -Action Push     đóng băng cache, đẩy sang remote, chép con trỏ vào manifests/dvc/
#   -Action Restore  dựng lại cache từ con trỏ vào -RestoreTo (thư mục mới hoặc rỗng)
param(
    [Parameter(Mandatory)][ValidateSet('Init', 'Push', 'Restore')][string]$Action,
    [string]$CacheDir = 'D:/signora-derived/keypoints',
    [string]$Remote = 'D:/signora-dvc-remote',
    [string]$PointerDir,
    [string]$RestoreTo = 'D:/signora-derived/keypoints-restore'
)
$ErrorActionPreference = 'Stop'
$env:DVC_NO_ANALYTICS = '1'

$uv = Get-Command uv, "$env:APPDATA/Python/Python3*/Scripts/uv.exe" -ErrorAction SilentlyContinue |
    Select-Object -First 1 -ExpandProperty Source
if (-not $uv) { throw 'không thấy uv trong PATH hay thư mục user của Python' }

function Invoke-Dvc {
    # Không dùng Stop cho lệnh ngoài: PowerShell 5.1 coi stderr của uv là lỗi.
    $ErrorActionPreference = 'Continue'
    & $uv tool run --from 'dvc==3.67.1' dvc @args
    if ($LASTEXITCODE -ne 0) { throw "dvc $args thoát $LASTEXITCODE" }
}

function Initialize-Repo([string]$Root) {
    New-Item -ItemType Directory -Force $Root | Out-Null
    Set-Location -LiteralPath $Root
    if (-not (Test-Path '.dvc')) { Invoke-Dvc init --no-scm --quiet }
    Invoke-Dvc remote add --default --force local $Remote
}

function Protect-Dir([string[]]$Dirs) {
    # Đặt quyền trước khi có dữ liệu bên trong.
    & (Join-Path $PSScriptRoot 'private_dir.ps1') -Action Apply -Path $Dirs
    if ($LASTEXITCODE -ne 0) { throw 'chưa đặt được quyền thư mục' }
}

$name = Split-Path $CacheDir -Leaf
# PowerShell 5.1 chạy bằng -File: $PSScriptRoot còn rỗng lúc tính giá trị mặc định trong param.
if (-not $PointerDir) { $PointerDir = Join-Path $PSScriptRoot '../manifests/dvc' }
$PointerDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($PointerDir)
$pointer = Join-Path $PointerDir "$name.dvc"
Push-Location
try {
    switch ($Action) {
        'Init' {
            New-Item -ItemType Directory -Force $Remote | Out-Null
            Initialize-Repo (Split-Path $CacheDir -Parent)
            Protect-Dir @((Join-Path (Split-Path $CacheDir -Parent) '.dvc'), $Remote)
        }
        'Push' {
            if (-not (Test-Path $CacheDir)) { throw "chưa có cache: $CacheDir" }
            Initialize-Repo (Split-Path $CacheDir -Parent)
            Invoke-Dvc add $name
            Invoke-Dvc push "$name.dvc"
            New-Item -ItemType Directory -Force $PointerDir | Out-Null
            Copy-Item "$name.dvc" $pointer
            Write-Output "con trỏ: $pointer (commit tệp này)"
        }
        'Restore' {
            if (-not (Test-Path $pointer)) { throw "chưa có con trỏ: $pointer" }
            if ((Test-Path $RestoreTo) -and (Get-ChildItem -Force $RestoreTo)) {
                throw "$RestoreTo không rỗng"
            }
            New-Item -ItemType Directory -Force $RestoreTo | Out-Null
            Protect-Dir $RestoreTo
            Initialize-Repo $RestoreTo
            Copy-Item $pointer "$name.dvc"
            Invoke-Dvc pull "$name.dvc"
            Invoke-Dvc status
        }
    }
}
finally { Pop-Location }
