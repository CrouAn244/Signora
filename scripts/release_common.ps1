# Hàm chung của deploy.ps1 và rollback.ps1 (Windows PowerShell 5.1). Lưu tệp ở UTF-8 có BOM.
#
# Thư mục trạng thái (ngoài Git), mặc định D:\signora-releases:
#   inbox\<bundle_version>\      bundle chép vào chờ deploy
#   bundles\<digest>\            bundle đã kiểm, bất biến
#   releases\<phiên bản>\        manifest.json, release.env, client .zip
#   current.txt, previous.txt    phiên bản đang chạy và bản trước
#   deploy.log                   nhật ký, mỗi dòng một JSON

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2
$RepoRoot = Split-Path -Parent $PSScriptRoot
# Không có console (runner chạy dạng dịch vụ) thì giữ nguyên bảng mã.
try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch { }
$Utf8 = New-Object System.Text.UTF8Encoding($false)

# Biến môi trường của shell thắng --env-file nên phải bỏ, nếu không release.env mất tác dụng.
foreach ($name in 'API_IMAGE', 'BUNDLE_HOST_DIR', 'EXPECTED_ROLE', 'EXPECTED_DIGEST', 'EXPECTED_EXTRACTOR') {
    Remove-Item "Env:SIGNORA_$name" -ErrorAction SilentlyContinue
}

function Initialize-State([string]$StateDir, [string]$EnvFile, [string]$ProjectName, [int]$TimeoutSeconds) {
    $script:StateDir = [IO.Path]::GetFullPath($StateDir)
    foreach ($folder in 'inbox', 'bundles', 'releases') {
        [IO.Directory]::CreateDirectory((Join-Path $script:StateDir $folder)) | Out-Null
    }
    if (-not $EnvFile) {
        $EnvFile = Join-Path $script:StateDir 'compose.env'
        if (-not [IO.File]::Exists($EnvFile)) { $EnvFile = Join-Path $RepoRoot 'infra\.env' }
    }
    if (-not [IO.File]::Exists($EnvFile)) { throw "Không thấy tệp mật khẩu $EnvFile (xem infra/.env.example)" }
    $script:EnvFile = [IO.Path]::GetFullPath($EnvFile)
    $script:ProjectName = $ProjectName
    $script:TimeoutSeconds = $TimeoutSeconds
}

function Lock-State {
    try {
        return [IO.File]::Open((Join-Path $StateDir 'deploy.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
    } catch [IO.IOException] {
        return $null
    }
}

function Write-Event([string]$Event, [hashtable]$Fields) {
    $entry = [ordered]@{ ts = (Get-Date).ToUniversalTime().ToString('s') + 'Z'; event = $Event }
    foreach ($key in ($Fields.Keys | Sort-Object)) { $entry[$key] = $Fields[$key] }
    $line = ConvertTo-Json $entry -Compress
    [IO.File]::AppendAllText((Join-Path $StateDir 'deploy.log'), "$line`n", $Utf8)
    Write-Host "[$Event] $(($Fields.Keys | Sort-Object | ForEach-Object { "$_=$($Fields[$_])" }) -join ' ')"
}

function Read-Pointer([string]$Name) {
    $path = Join-Path $StateDir "$Name.txt"
    if ([IO.File]::Exists($path)) { return [IO.File]::ReadAllText($path).Trim() }
    return $null
}

function Write-Pointer([string]$Name, [string]$Version) {
    $path = Join-Path $StateDir "$Name.txt"
    [IO.File]::WriteAllText("$path.new", $Version, $Utf8)
    Move-Item -LiteralPath "$path.new" -Destination $path -Force
}

function Get-Sha256([string]$Path) {
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Read-Json([string]$Path) {
    return [IO.File]::ReadAllText($Path) | ConvertFrom-Json
}

function Read-Release([string]$Path) {
    $release = Read-Json $Path
    $rules = @(
        @('format_version', '^release-v1$'),
        @('release_version', '^v[0-9]+\.[0-9]+\.[0-9]+(-[A-Za-z0-9.]+)?$'),
        @('source_sha', '^[0-9a-f]{40}$'),
        @('api_image.reference', '^[a-z0-9][a-z0-9._/-]*(:[A-Za-z0-9._-]+)?$'),
        @('api_image.digest', '^sha256:[0-9a-f]{64}$'),
        @('bundle.bundle_version', '^[A-Za-z0-9._-]{1,80}$'),
        @('bundle.digest', '^[0-9a-f]{64}$'),
        @('bundle.model_role', '^(evaluation|app_demo)$'),
        @('bundle.feature_schema_version', '^kp-v1$'),
        @('bundle.extractor_version', '^[A-Za-z0-9._-]{1,128}$'),
        @('bundle.extractor_asset_sha256', '^[0-9a-f]{64}$')
    )
    if ($release.PSObject.Properties['client'] -and $release.client) {
        $rules += , @('client.archive', '^[A-Za-z0-9._-]+\.zip$')
        $rules += , @('client.sha256', '^[0-9a-f]{64}$')
    }
    foreach ($rule in $rules) {
        $value = $release
        foreach ($part in $rule[0].Split('.')) {
            if ($null -eq $value -or -not $value.PSObject.Properties[$part]) { throw "Release manifest thiếu $($rule[0])" }
            $value = $value.$part
        }
        if ($value -cnotmatch $rule[1]) { throw "Release manifest: $($rule[0]) không hợp lệ" }
    }
    return $release
}

function Assert-Bundle([string]$Folder, $Pin) {
    $manifestPath = Join-Path $Folder 'bundle.json'
    if (-not [IO.File]::Exists($manifestPath)) { throw "Không thấy bundle.json trong $Folder" }
    if ((Get-Sha256 $manifestPath) -ne $Pin.digest) { throw 'Digest bundle khác release manifest' }
    $bundle = Read-Json $manifestPath
    foreach ($name in 'bundle_version', 'model_role', 'feature_schema_version', 'extractor_version', 'extractor_asset_sha256') {
        if ($bundle.$name -cne $Pin.$name) { throw "Bundle có $name=$($bundle.$name), release manifest ghi $($Pin.$name)" }
    }
    $listed = @($bundle.files.PSObject.Properties | ForEach-Object { $_.Name })
    $present = @(Get-ChildItem -LiteralPath $Folder -Recurse -Force | ForEach-Object { $_.Name } | Where-Object { $_ -ne 'bundle.json' })
    if (@(Compare-Object $listed $present).Count) { throw 'Bundle thiếu hoặc thừa tệp' }
    foreach ($file in $bundle.files.PSObject.Properties) {
        if ((Get-Sha256 (Join-Path $Folder $file.Name)) -ne $file.Value) { throw "Bundle hỏng: sai sha256 $($file.Name)" }
    }
}

function Find-Image([string]$Name) {
    # stderr của lệnh native bị PS 5.1 biến thành lỗi khi chuyển hướng, nên tạm nới ErrorAction.
    $ErrorActionPreference = 'Continue'
    $text = docker image inspect $Name 2>$null
    if ($LASTEXITCODE -ne 0) { return $null }
    return ($text -join "`n" | ConvertFrom-Json)[0]
}

function Assert-Image($Release) {
    # Trả về thẻ local gắn với đúng digest đã ghim.
    $digest = $Release.api_image.digest
    $image = Find-Image $digest
    if (-not $image) {
        docker pull --quiet "$($Release.api_image.reference)@$digest" | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "Không có image $digest trên máy và không tải được" }
        $image = Find-Image "$($Release.api_image.reference)@$digest"
    }
    $known = @($image.Id) + @($image.RepoDigests | ForEach-Object { $_.Split('@')[1] })
    if ($known -notcontains $digest) { throw 'Digest image API khác release manifest' }
    $labels = $image.Config.Labels
    $revision = if ($labels -and $labels.PSObject.Properties['org.opencontainers.image.revision']) { $labels.'org.opencontainers.image.revision' }
    if ($revision -ne $Release.source_sha) { throw "Image dựng từ '$revision', release manifest ghi $($Release.source_sha)" }
    $tag = "signora-api:release-$($Release.release_version)"
    docker tag $image.Id $tag
    if ($LASTEXITCODE -ne 0) { throw 'Không gắn được thẻ image' }
    return $tag
}

function Invoke-Compose([string]$Version, [string[]]$Arguments) {
    $releaseEnv = Join-Path $StateDir "releases\$Version\release.env"
    docker compose -p $ProjectName --env-file $EnvFile --env-file $releaseEnv -f (Join-Path $RepoRoot 'infra\compose.yaml') @Arguments
    if ($LASTEXITCODE -ne 0) { throw "docker compose $($Arguments[0..2] -join ' ') lỗi (mã $LASTEXITCODE)" }
}

function Get-MigrationNumber([string]$Version, [string]$Action) {
    $text = Invoke-Compose $Version @('run', '--rm', '--no-deps', '-T', 'migrate', 'python', '-m', 'services.api.migrate', $Action)
    return [int](@($text)[-1])
}

function Start-Release([string]$Version, [string]$Leaving) {
    # Chạy một release đã chuẩn bị rồi kiểm bằng suy luận thật. $Leaving: release vừa chạy trước đó,
    # dùng image của nó để lùi migration mà image đích không biết.
    $release = Read-Release (Join-Path $StateDir "releases\$Version\manifest.json")
    Assert-Bundle (Join-Path $StateDir "bundles\$($release.bundle.digest)") $release.bundle
    Assert-Image $release | Out-Null
    # postgres dùng chung mọi release: không tạo lại khi đường dẫn checkout đổi.
    Invoke-Compose $Version @('up', '-d', '--no-recreate', '--wait', 'postgres') | Out-Host
    if ($Leaving -and $Leaving -ne $Version) {
        $target = Get-MigrationNumber $Version 'head'
        if ((Get-MigrationNumber $Leaving 'current') -gt $target) {
            Invoke-Compose $Leaving @('run', '--rm', '--no-deps', '-T', 'migrate', 'python', '-m', 'services.api.migrate', 'down', '--to', "$target") | Out-Host
        }
    }
    Invoke-Compose $Version @('run', '--rm', '--no-deps', '-T', 'migrate') | Out-Host
    Invoke-Compose $Version @('up', '-d', '--no-deps', '--no-build', '--force-recreate', '--wait', '--wait-timeout', "$TimeoutSeconds", 'api') | Out-Host
    Invoke-Compose $Version @(
        'exec', '-T', 'api', 'python', '-m', 'services.api.smoke',
        '--bundle-version', $release.bundle.bundle_version,
        '--role', $release.bundle.model_role,
        '--extractor', $release.bundle.extractor_version
    ) | Out-Host
}
