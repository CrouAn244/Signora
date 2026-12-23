# Quyền thư mục cho dữ liệu dẫn xuất từ người thật: chỉ tài khoản đang chạy, SYSTEM, Administrators.
#   -Action Check   thoát 1 nếu thư mục hoặc bất kỳ mục con nào cho tài khoản khác
#   -Action Apply   lưu ACL cũ (icacls /save) vào -BackupDir, bỏ thừa kế, đặt quyền, rồi Check
# Hoàn lại: icacls <thư mục cha> /restore <tệp .acl>
param(
    [Parameter(Mandatory)][ValidateSet('Check', 'Apply')][string]$Action,
    [string[]]$Path = @(
        'D:/signora-derived/keypoints', 'D:/signora-derived/.dvc', 'D:/signora-dvc-remote'),
    [string]$BackupDir = 'D:/signora-derived/acl-backup'
)
$ErrorActionPreference = 'Stop'
$me = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$allowed = @($me, 'S-1-5-18', 'S-1-5-32-544')  # SYSTEM, Administrators
$sidType = [Security.Principal.SecurityIdentifier]

# Không dùng Get-Acl: 5.1 bị gọi từ PowerShell 7 thì không nạp được module Security.
function Get-Sids($Acl) {
    $Acl.GetAccessRules($true, $true, $sidType) | ForEach-Object { $_.IdentityReference.Value }
}

function Test-Private([string]$Root) {
    $acl = (Get-Item -LiteralPath $Root -Force).GetAccessControl('Access')
    $bad = 0
    if (-not $acl.AreAccessRulesProtected) { $bad++ }
    $items = @(Get-Item -LiteralPath $Root -Force) +
        @(Get-ChildItem -LiteralPath $Root -Recurse -Force)
    foreach ($item in $items) {
        if (Get-Sids $item.GetAccessControl('Access') | Where-Object { $_ -notin $allowed }) { $bad++ }
    }
    # Chỉ in số đếm, không in tên tệp.
    Write-Host "${Root}: $($items.Count) mục, sai quyền $bad"
    return $bad -eq 0
}

$ok = $true
foreach ($entry in $Path) {
    $item = Get-Item -LiteralPath $entry -Force
    if (-not $item.PSIsContainer -or -not $item.Parent) { throw "cần thư mục, không phải gốc ổ: $entry" }
    $root = $item.FullName
    if ($Action -eq 'Apply') {
        New-Item -ItemType Directory -Force $BackupDir | Out-Null
        $name = ($root -replace '[:\\ ]+', '_') + (Get-Date -Format '_yyyyMMdd-HHmmss') + '.acl'
        $backup = Join-Path $BackupDir $name
        icacls $root /save $backup /T /Q | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "không lưu được ACL cũ của $root" }
        icacls $root /inheritance:r /grant:r "*${me}:(OI)(CI)F" '*S-1-5-18:(OI)(CI)F' `
            '*S-1-5-32-544:(OI)(CI)F' /Q | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "không đặt được quyền cho $root" }
        # /inheritance:r chỉ bỏ quyền thừa kế; gỡ nốt quyền gán thẳng cho tài khoản khác.
        Get-Sids $item.GetAccessControl('Access') | Where-Object { $_ -notin $allowed } |
            Select-Object -Unique | ForEach-Object { icacls $root /remove "*$_" /Q | Out-Null }
        Write-Host "ACL cũ: $backup"
    }
    if (-not (Test-Private $root)) { $ok = $false }
}
if (-not $ok) { exit 1 }
