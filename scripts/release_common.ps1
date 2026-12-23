# Hàm chung của deploy.ps1 và rollback.ps1 (Windows PowerShell 5.1). Lưu tệp ở UTF-8 có BOM.
#
# Thư mục trạng thái (ngoài Git), mặc định D:\signora-releases:
#   inbox\<bundle_version>\      bundle chép vào chờ deploy
#   bundles\<digest>\            bundle đã kiểm, bất biến
#   illustrations\               kho ảnh minh hoạ mount vào API: snapshots\<bản>\ bất biến, pin.json theo
#                                release đang chạy, revoked.json chỉ thêm và dùng chung mọi release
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
foreach ($name in 'API_IMAGE', 'BUNDLE_HOST_DIR', 'EXPECTED_ROLE', 'EXPECTED_DIGEST', 'EXPECTED_EXTRACTOR', 'ILLUSTRATION_HOST_DIR') {
    Remove-Item "Env:SIGNORA_$name" -ErrorAction SilentlyContinue
}

function Initialize-State([string]$StateDir, [string]$EnvFile, [string]$ProjectName, [int]$TimeoutSeconds) {
    $script:StateDir = [IO.Path]::GetFullPath($StateDir)
    $script:IllustrationStore = Join-Path $script:StateDir 'illustrations'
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
    # Không dùng Get-FileHash: gọi gián tiếp từ PowerShell 7 thì PSModulePath làm 5.1 không thấy lệnh đó.
    $stream = [IO.File]::OpenRead($Path)
    $hasher = [Security.Cryptography.SHA256]::Create()
    try { return [BitConverter]::ToString($hasher.ComputeHash($stream)).Replace('-', '').ToLowerInvariant() }
    finally { $stream.Dispose(); $hasher.Dispose() }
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
    if (Get-IllustrationPin $release) {
        $rules += , @('illustrations.snapshot_version', '^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$')
        $rules += , @('illustrations.snapshot_sha256', '^[0-9a-f]{64}$')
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

function Assert-Client([string]$Path, $Release) {
    # Hash đúng chưa đủ: manifest có thể đã ghim nhầm bản app build từ mã khác. Bố cục .zip khớp với
    # pin_client của release_manifest.py, nơi đã đối chiếu từng tệp với SHA256SUMS.
    if (-not [IO.File]::Exists($Path)) { throw "Không thấy client $Path" }
    if ((Get-Sha256 $Path) -ne $Release.client.sha256) { throw "Client $Path khác release manifest" }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    try { $zip = [IO.Compression.ZipFile]::OpenRead($Path) } catch { throw 'Client không phải tệp .zip đọc được' }
    try {
        $info = $zip.GetEntry('Signora/_internal/assets/build-info.json')
        if (-not $info -or -not $zip.GetEntry('Signora/Signora.exe')) { throw 'Client .zip không phải bản app đã đóng gói' }
        $reader = New-Object System.IO.StreamReader($info.Open())
        try { $build = $reader.ReadToEnd() | ConvertFrom-Json } finally { $reader.Dispose() }
    } finally { $zip.Dispose() }
    $built = if ($build -and $build.PSObject.Properties['source_sha']) { $build.source_sha }
    if ($built -cne $Release.source_sha) { throw "Client build từ mã '$built', release manifest ghi $($Release.source_sha)" }
}

# --- Ảnh minh hoạ. Định dạng do signora.retrieval.snapshot quy định. ---

function Get-IllustrationPin($Release) {
    if ($Release.PSObject.Properties['illustrations']) { return $Release.illustrations }
    return $null
}

function Get-IllustrationSource([string]$Path) {
    # Gốc mà công cụ duyệt ảnh phát hành và ghi thu hồi vào.
    if (-not $Path) {
        foreach ($line in [IO.File]::ReadAllLines($EnvFile)) {
            if ($line -match '^\s*SIGNORA_ILLUSTRATION_HOST_DIR\s*=\s*(.*?)\s*$') { $Path = $Matches[1].Trim('"', "'") }
        }
    }
    if (-not $Path) { throw 'Release ghim ảnh minh hoạ: cần -IllustrationDir hoặc SIGNORA_ILLUSTRATION_HOST_DIR trong compose.env' }
    return [IO.Path]::GetFullPath([IO.Path]::Combine((Join-Path $RepoRoot 'infra'), $Path))
}

function Assert-Snapshot([string]$Folder, $Pin) {
    $path = Join-Path $Folder 'snapshot.json'
    if (-not [IO.File]::Exists($path)) { throw "Không thấy snapshot.json trong $Folder" }
    if ((Get-Sha256 $path) -ne $Pin.snapshot_sha256) { throw 'Hash snapshot ảnh minh hoạ khác release manifest' }
    $snapshot = Read-Json $path
    if ($snapshot.snapshot_version -cne $Pin.snapshot_version) {
        throw "Snapshot ảnh là $($snapshot.snapshot_version), release manifest ghi $($Pin.snapshot_version)"
    }
    $images = Join-Path $Folder 'images'
    $listed = @($snapshot.sets | ForEach-Object { $_.steps } | ForEach-Object { "$($_.image_sha256).$($_.image_type)" } | Sort-Object -Unique)
    if (-not $listed.Count) { throw 'Snapshot ảnh minh hoạ rỗng' }
    if (-not [IO.Directory]::Exists($images)) { throw 'Snapshot ảnh minh hoạ thiếu thư mục images' }
    $present = @(Get-ChildItem -LiteralPath $images -Force | ForEach-Object { $_.Name })
    if (@(Compare-Object $listed $present).Count) { throw 'Snapshot ảnh minh hoạ thiếu hoặc thừa ảnh' }
    foreach ($name in $listed) {
        if ((Get-Sha256 (Join-Path $images $name)) -ne $name.Split('.')[0]) { throw "Snapshot ảnh minh hoạ hỏng: sai sha256 $name" }
    }
}

function Import-Snapshot($Pin, [string]$Source) {
    $store = Join-Path $IllustrationStore "snapshots\$($Pin.snapshot_version)"
    if (-not [IO.Directory]::Exists($store)) {
        $origin = Join-Path $Source "snapshots\$($Pin.snapshot_version)"
        Assert-Snapshot $origin $Pin
        $staging = Join-Path $IllustrationStore 'staging'
        if ([IO.Directory]::Exists($staging)) { Remove-Item -LiteralPath $staging -Recurse -Force }
        [IO.Directory]::CreateDirectory((Split-Path -Parent $store)) | Out-Null
        Copy-Item -LiteralPath $origin -Destination $staging -Recurse
        Assert-Snapshot $staging $Pin
        Move-Item -LiteralPath $staging -Destination $store
    }
    Assert-Snapshot $store $Pin
}

function Write-Atomic([string]$Path, [string]$Text) {
    # API đọc lại tệp này trong lúc chạy nên không được có khoảng trống giữa bản cũ và bản mới.
    [IO.File]::WriteAllText("$Path.new", $Text, $Utf8)
    if ([IO.File]::Exists($Path)) { [IO.File]::Replace("$Path.new", $Path, [NullString]::Value) }
    else { [IO.File]::Move("$Path.new", $Path) }
}

function Read-Revoked([string]$Path) {
    # Không đọc được thì dừng: chạy tiếp có thể hiện lại ảnh đã thu hồi.
    if (-not [IO.File]::Exists($Path)) { throw "Không thấy danh sách thu hồi $Path" }
    $content = Read-Json $Path
    if (-not $content -or -not $content.PSObject.Properties['set_ids'] -or $content.set_ids -isnot [array]) { throw "Danh sách thu hồi hỏng: $Path" }
    return $content.set_ids
}

function Merge-Revoked([string]$Source) {
    # Chỉ thêm, không bớt: lui về snapshot cũ không bật lại bộ đã thu hồi.
    $path = Join-Path $IllustrationStore 'revoked.json'
    $ids = @(Read-Revoked (Join-Path $Source 'revoked.json'))
    if ([IO.File]::Exists($path)) { $ids += @(Read-Revoked $path) }
    Write-Atomic $path (ConvertTo-Json @{ set_ids = @($ids | Sort-Object -Unique -CaseSensitive) } -Compress)
}

function Assert-ServedSnapshot([string]$Version, $Pin) {
    # API không có đường này hoặc phục vụ bản khác nghĩa là image và ảnh không đi cùng nhau.
    $code = "import json,urllib.request as u; s=json.load(u.urlopen('http://127.0.0.1:8000/v1/lookup/status', timeout=30))['illustrations']; print(s['snapshot_version'] or s['problem'])"
    $served = @(Invoke-Compose $Version @('exec', '-T', 'api', 'python', '-c', $code))[-1]
    if ($served -cne $Pin.snapshot_version) { throw "API phục vụ ảnh '$served', release ghim $($Pin.snapshot_version)" }
    Write-Host "PASS ảnh minh hoạ $served"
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

function Save-ApiLog([string]$Version) {
    # Gọi trước khi lui: bản cũ lên thay container thì lý do lỗi mất theo. Không được làm hỏng việc lui bản.
    try {
        $path = Join-Path $StateDir "releases\$Version\api-$((Get-Date).ToUniversalTime().ToString('yyyyMMdd-HHmmss')).log"
        $text = @(Invoke-Compose $Version @('logs', '--no-color', '--no-log-prefix', '--tail', '300', 'api')) -join "`n"
        [IO.File]::WriteAllText($path, "$text`n", $Utf8)
        return $path
    } catch {
        return "không lấy được: $($_.Exception.Message)"
    }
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
    $pin = Get-IllustrationPin $release
    if ($pin) { Assert-Snapshot (Join-Path $IllustrationStore "snapshots\$($pin.snapshot_version)") $pin }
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
    if ($pin) {
        $text = [ordered]@{ snapshot_version = $pin.snapshot_version; snapshot_sha256 = $pin.snapshot_sha256 }
        Write-Atomic (Join-Path $IllustrationStore 'pin.json') (ConvertTo-Json $text -Compress)
    }
    Invoke-Compose $Version @('up', '-d', '--no-deps', '--no-build', '--force-recreate', '--wait', '--wait-timeout', "$TimeoutSeconds", 'api') | Out-Host
    Invoke-Compose $Version @(
        'exec', '-T', 'api', 'python', '-m', 'services.api.smoke',
        '--bundle-version', $release.bundle.bundle_version,
        '--role', $release.bundle.model_role,
        '--extractor', $release.bundle.extractor_version
    ) | Out-Host
    if ($pin) { Assert-ServedSnapshot $Version $pin }
}
