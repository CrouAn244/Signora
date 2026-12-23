<#
.SYNOPSIS
Lui về release trước (previous.txt) hoặc release đã deploy được chỉ định.

.DESCRIPTION
Phục hồi cùng lúc image API, bundle, snapshot ảnh minh hoạ và mức migration của bản đó, rồi kiểm bằng
suy luận thật. Ảnh đã thu hồi vẫn bị chặn sau khi lui. Client
.zip của bản đó nằm ở releases\<phiên bản>\. Mã thoát: 0 thành công; 1 lỗi, đã trở về bản đang chạy;
2 bị từ chối; 3 đang có lượt khác; 4 không trở về được bản đang chạy.
#>
param(
    [string]$Version,
    [string]$IllustrationDir,
    [string]$StateDir = 'D:\signora-releases',
    [string]$EnvFile,
    [string]$ProjectName = 'signora',
    [int]$TimeoutSeconds = 120
)
. (Join-Path $PSScriptRoot 'release_common.ps1')

$lock = $null
try {
    try {
        Initialize-State $StateDir $EnvFile $ProjectName $TimeoutSeconds
        $lock = Lock-State
        if (-not $lock) { Write-Host 'Đang có lượt deploy/rollback khác, dừng.'; exit 3 }
        $current = Read-Pointer 'current'
        if (-not $Version) { $Version = Read-Pointer 'previous' }
        if (-not $Version) { throw 'Chưa có bản trước để lui' }
        if ($Version -cnotmatch '^v[0-9A-Za-z.-]+$') { throw 'Phiên bản không hợp lệ' }
        if ($Version -eq $current) { throw "$Version đang chạy" }
        if (-not [IO.File]::Exists((Join-Path $script:StateDir "releases\$Version\release.env"))) { throw "$Version chưa từng deploy trên máy này" }
        if (Get-IllustrationPin (Read-Release (Join-Path $script:StateDir "releases\$Version\manifest.json"))) {
            Merge-Revoked (Get-IllustrationSource $IllustrationDir)
        }
    } catch {
        Write-Host "TỪ CHỐI: $($_.Exception.Message)"
        exit 2
    }

    Write-Event 'rollback_start' @{ version = $Version; from = "$current" }
    try {
        Start-Release $Version $current
    } catch {
        $reason = $_.Exception.Message
        Write-Event 'rollback_failed' @{ version = $Version; reason = $reason; api_log = Save-ApiLog $Version }
        if (-not $current) { exit 4 }
        try {
            Start-Release $current $Version
            Write-Event 'restored' @{ version = $current }
        } catch {
            Write-Event 'restore_failed' @{ version = $current; reason = $_.Exception.Message }
            exit 4
        }
        exit 1
    }
    if ($current) { Write-Pointer 'previous' $current }
    Write-Pointer 'current' $Version
    Write-Event 'rollback_ok' @{ version = $Version }
} finally {
    if ($lock) { $lock.Dispose() }
}
exit 0
