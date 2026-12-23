<#
.SYNOPSIS
Deploy một release đã ghim lên Docker Compose của máy này; lỗi thì tự lui về bản đang chạy trước đó.

.DESCRIPTION
Mọi kiểm tra (manifest, digest image/bundle/client, snapshot ảnh, role, extractor, mã nguồn của image và
client) làm trước khi đụng tới dịch vụ đang chạy. Mã thoát: 0 thành công; 1 deploy lỗi, đã lui (hoặc dừng
API nếu chưa có bản trước); 2 release bị từ chối, dịch vụ không đổi; 3 đang có lượt deploy khác; 4 lui bản cũng lỗi.

.EXAMPLE
scripts\deploy.ps1 -Manifest releases\v1.0.0.json -BundleDir D:\signora-releases\inbox\app-1
#>
param(
    [Parameter(Mandatory)][string]$Manifest,
    [string]$BundleDir,
    [string]$ClientArchive,
    [string]$IllustrationDir,
    [string]$ExpectedVersion,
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

        $release = Read-Release $Manifest
        $version = $release.release_version
        if ($ExpectedVersion -and $version -cne $ExpectedVersion) { throw "Manifest là $version, cần $ExpectedVersion" }
        $folder = Join-Path $script:StateDir "releases\$version"
        $saved = Join-Path $folder 'manifest.json'
        if ([IO.File]::Exists($saved) -and (Get-Sha256 $saved) -ne (Get-Sha256 $Manifest)) {
            throw "$version đã phát hành với nội dung khác; release là bất biến, hãy tăng phiên bản"
        }

        $bundleStore = Join-Path $script:StateDir "bundles\$($release.bundle.digest)"
        if (-not [IO.Directory]::Exists($bundleStore)) {
            if (-not $BundleDir) { $BundleDir = Join-Path $script:StateDir "inbox\$($release.bundle.bundle_version)" }
            Assert-Bundle $BundleDir $release.bundle
            $staging = "$bundleStore.new"
            if ([IO.Directory]::Exists($staging)) { Remove-Item -LiteralPath $staging -Recurse -Force }
            Copy-Item -LiteralPath $BundleDir -Destination $staging -Recurse
            Assert-Bundle $staging $release.bundle
            Move-Item -LiteralPath $staging -Destination $bundleStore
        }
        Assert-Bundle $bundleStore $release.bundle
        $pin = Get-IllustrationPin $release
        if ($pin) {
            $source = Get-IllustrationSource $IllustrationDir
            Import-Snapshot $pin $source
        }
        $clientStore = $null
        if ($release.PSObject.Properties['client'] -and $release.client) {
            $clientStore = Join-Path $folder $release.client.archive
            if ([IO.File]::Exists($clientStore)) { $ClientArchive = $clientStore }
            elseif (-not $ClientArchive) { $ClientArchive = Join-Path $script:StateDir "inbox\$($release.client.archive)" }
            Assert-Client $ClientArchive $release
        }
        $tag = Assert-Image $release

        [IO.Directory]::CreateDirectory($folder) | Out-Null
        if ($clientStore -and -not [IO.File]::Exists($clientStore)) {
            Copy-Item -LiteralPath $ClientArchive -Destination "$clientStore.new"
            Assert-Client "$clientStore.new" $release
            Move-Item -LiteralPath "$clientStore.new" -Destination $clientStore
        }
        $lines = @(
            "SIGNORA_API_IMAGE='$tag'",
            "SIGNORA_BUNDLE_HOST_DIR='$($bundleStore.Replace('\', '/'))'",
            "SIGNORA_EXPECTED_ROLE='$($release.bundle.model_role)'",
            "SIGNORA_EXPECTED_DIGEST='$($release.bundle.digest)'",
            "SIGNORA_EXPECTED_EXTRACTOR='$($release.bundle.extractor_version)'"
        )
        # Không ghim ảnh thì giữ thư mục ghi trong compose.env như trước.
        if ($pin) { $lines += "SIGNORA_ILLUSTRATION_HOST_DIR='$($IllustrationStore.Replace('\', '/'))'" }
        [IO.File]::WriteAllText((Join-Path $folder 'release.env'), ($lines -join "`n") + "`n", $Utf8)
        if (-not [IO.File]::Exists($saved)) { Copy-Item -LiteralPath $Manifest -Destination $saved }
        if ($pin) { Merge-Revoked $source }
    } catch {
        Write-Host "TỪ CHỐI: $($_.Exception.Message)"
        if ($lock) { Write-Event 'deploy_rejected' @{ manifest = $Manifest; reason = $_.Exception.Message } }
        exit 2
    }

    $current = Read-Pointer 'current'
    Write-Event 'deploy_start' @{ version = $version; from = "$current" }
    try {
        Start-Release $version $current
    } catch {
        $reason = $_.Exception.Message
        Write-Event 'deploy_failed' @{ version = $version; reason = $reason; api_log = Save-ApiLog $version }
        try {
            if ($current) {
                Start-Release $current $version
                Write-Event 'rolled_back' @{ version = $current }
            } else {
                Invoke-Compose $version @('stop', 'api') | Out-Host
                Write-Event 'api_stopped' @{ version = $version }
            }
        } catch {
            Write-Event 'rollback_failed' @{ version = "$current"; reason = $_.Exception.Message }
            exit 4
        }
        exit 1
    }
    if ($current -and $current -ne $version) { Write-Pointer 'previous' $current }
    Write-Pointer 'current' $version
    Write-Event 'deploy_ok' @{ version = $version }
} finally {
    if ($lock) { $lock.Dispose() }
}
exit 0
