param(
    [long]$StartSeed,
    [int]$BatchSize = 50,
    [int]$Radius = 10000000,
    [int]$Coarse = 1024,
    [int]$RefineStep = 16,
    [int]$Rounds = 0
)

$ErrorActionPreference = 'Stop'
$proj = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $proj
$Host.UI.RawUI.WindowTitle = '蘑菇岛自动接力扫描'

$gpuScript   = Join-Path $proj 'gpu\gpu_scan.py'
# 不同窗口半径各用各的进度/日志文件，避免两个接力互相覆盖 next（1千万沿用旧文件名）
if ($Radius -eq 10000000) { $sfx = '' }
elseif ($Radius % 1000000 -eq 0) { $sfx = '_r' + [int]($Radius / 1000000) + 'm' }
else { $sfx = '_r' + $Radius }
$stateFile   = Join-Path $proj "auto_state$sfx.json"
$logFile     = Join-Path $proj "auto_log$sfx.csv"
$recordFile  = Join-Path $proj 'records.csv'
$chartScript = Join-Path $proj 'charts\make_chart.py'

# 便携包自带解释器和依赖，优先用它；没有再退回系统里的 python
$bundledPy = Join-Path $proj 'python\python.exe'
if (Test-Path $bundledPy) { $pythonExe = $bundledPy } else { $pythonExe = 'python' }

if (-not (Test-Path $bundledPy) -and -not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host '找不到 python（便携包里也没有自带解释器），无法使用 GPU 扫描。' -ForegroundColor Red
    exit 1
}
if (-not (Test-Path $gpuScript)) {
    Write-Host "找不到 $gpuScript。" -ForegroundColor Red
    exit 1
}
& $pythonExe -c "import numpy, pyopencl" *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Python 缺少 numpy 或 pyopencl，无法使用 GPU。' -ForegroundColor Red
    exit 1
}

# ---------- 状态：跑到哪个种子、当前纪录 ----------
$next = 0L; $best = 0L; $bestSeed = 0L; $bestWhere = ''
$state = $null
if (Test-Path $stateFile) {
    try { $state = Get-Content $stateFile -Raw | ConvertFrom-Json } catch { $state = $null }
}
if ($state) {
    if ($PSBoundParameters.ContainsKey('StartSeed')) { $next = [long]$StartSeed } else { $next = [long]$state.next }
    $best      = [long]$state.best
    $bestSeed  = [long]$state.bestSeed
    $bestWhere = [string]$state.bestWhere
}
else {
    if ($PSBoundParameters.ContainsKey('StartSeed')) { $next = [long]$StartSeed }
    elseif ($Radius -ge 30000000) { $next = 300000000L }   # 3千万窗口首次从 3 亿起扫
    else { $next = 1000000000L }                            # 1千万窗口首次从 10 亿起扫
}

if (-not (Test-Path $logFile)) {
    Set-Content -Path $logFile -Encoding UTF8 -Value 'time,from,to,elapsed_s,batch_best,batch_seed,new_record'
}

# 没有历史状态时，从已有的 result_*.csv 里恢复最高纪录，避免把旧纪录当成“新纪录”
if ($best -eq 0) {
    foreach ($f in (Get-ChildItem -Path $proj -Filter 'result_*.csv')) {
        foreach ($r in (Import-Csv $f.FullName | Where-Object { $_.found -eq 'true' })) {
            $a = [long]$r.largest_area
            if ($a -gt $best) { $best = $a; $bestSeed = [long]$r.seed; $bestWhere = $f.Name }
        }
    }
}

$hasRecordRow = $false
if (Test-Path $recordFile) {
    $hasRecordRow = ((Get-Item $recordFile).Length -gt 10)
}
else {
    Set-Content -Path $recordFile -Encoding UTF8 -Value 'time,seed,area,span,center_x,center_z,batch_from,batch_to,radius,coarse,refine'
}
if ($best -gt 0 -and -not $hasRecordRow) {
    [System.IO.File]::AppendAllText($recordFile, (("{0},{1},{2},{3},{4},{5},{6},{7},{8},{9},{10}" -f `
        (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $bestSeed, $best, 0, 0, 0, '历史最高', $bestWhere, $Radius, $Coarse, $RefineStep) + "`r`n"), (New-Object System.Text.UTF8Encoding($false)))
}

function Save-State {
    $o = [ordered]@{
        next      = $next
        best      = $best
        bestSeed  = $bestSeed
        bestWhere = $bestWhere
        radius    = $Radius
        coarse    = $Coarse
        refine    = $RefineStep
    }
    ($o | ConvertTo-Json) | Set-Content -Path $stateFile -Encoding UTF8
}

Clear-Host
if ($Radius -ge 10000000 -and $Radius % 10000000 -eq 0) { $rLabel = "$([int]($Radius / 10000000))千万" }
elseif ($Radius -ge 10000) { $rLabel = "$([int]($Radius / 10000))万" }
else { $rLabel = "$Radius" }
Write-Host '==========================================================' -ForegroundColor Cyan
Write-Host ("     蘑菇岛自动接力扫描   r=$rLabel / 粗扫 $Coarse / 精扫 $RefineStep") -ForegroundColor Cyan
Write-Host '==========================================================' -ForegroundColor Cyan
Write-Host "起始种子：$next     每轮：$BatchSize 个     半径：$Radius" -ForegroundColor Yellow
if ($best -gt 0) {
    Write-Host ("当前纪录：{0:N0} 格²（种子 {1}，来自 {2}）" -f $best, $bestSeed, $bestWhere) -ForegroundColor Green
}
Write-Host '每扫完一轮自动接着下一轮；按 Ctrl+C 停止，进度已存盘，下次可续跑。' -ForegroundColor DarkGray
Write-Host ''

Save-State
$round = 0
while ($true) {
    $round++
    if ($Rounds -gt 0 -and $round -gt $Rounds) { break }

    $from = $next
    $to = $from + $BatchSize - 1
    $stamp = Get-Date -Format 'MMdd_HHmmss'
    $csv = "result_${from}_${to}_r${Radius}_c${Coarse}_s${RefineStep}_$stamp.csv"
    $t0 = Get-Date

    Write-Host ''
    Write-Host ("=========== 第 {0} 轮：种子 {1} ~ {2} ===========" -f $round, $from, $to) -ForegroundColor Cyan
    & $pythonExe $gpuScript --seeds "${from}:${to}" --radius $Radius --coarse $Coarse --refine-step $RefineStep --csv $csv
    if ($LASTEXITCODE -ne 0) {
        Write-Host '这一轮失败（GPU / 驱动异常？），60 秒后重试同一批。' -ForegroundColor Red
        Start-Sleep -Seconds 60
        $round--
        continue
    }

    $csvPath = Join-Path $proj $csv
    $elapsed = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
    $batchBest = 0L
    $batchSeed = 0L
    $batchSpan = 0
    $bx = 0; $bz = 0
    $row = $null
    if (Test-Path $csvPath) {
        $row = Import-Csv $csvPath | Where-Object { $_.found -eq 'true' } |
               Sort-Object { [long]$_.largest_area } -Descending | Select-Object -First 1
    }
    if ($row) {
        $batchBest = [long]$row.largest_area
        $batchSeed = [long]$row.seed
        $batchSpan = [int]$row.span
        $bx = [long]$row.center_x
        $bz = [long]$row.center_z
    }

    $slot = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
    if ($batchBest -gt 0) {
        Write-Host ("本轮最佳：{0:N0} 格²   种子 {1}   {2} 秒" -f $batchBest, $batchSeed, $elapsed) -ForegroundColor Gray
    }
    else {
        Write-Host ("本轮没有找到蘑菇岛   {0} 秒" -f $elapsed) -ForegroundColor DarkGray
    }

    $isRecord = ($batchBest -gt $best)
    if ($isRecord) {
        $best = $batchBest
        $bestSeed = $batchSeed
        $bestWhere = "$from-$to"
        Write-Host ''
        Write-Host '  ****************************************************' -ForegroundColor Yellow
        Write-Host ("  *** 新纪录！{0:N0} 格²   种子 {1}" -f $best, $bestSeed) -ForegroundColor Yellow
        Write-Host ("  *** 传送：/tp @s {0} 100 {1}" -f $bx, $bz) -ForegroundColor Yellow
        Write-Host '  ****************************************************' -ForegroundColor Yellow
        [System.IO.File]::AppendAllText($recordFile, (("{0},{1},{2},{3},{4},{5},{6},{7},{8},{9},{10}" -f `
            $slot, $bestSeed, $best, $batchSpan, $bx, $bz, $from, $to, $Radius, $Coarse, $RefineStep) + "`r`n"), (New-Object System.Text.UTF8Encoding($false)))
        if (Test-Path $chartScript) {
            & $pythonExe $chartScript | Out-Null
            if ($LASTEXITCODE -eq 0) { Write-Host '图表已更新（charts 与桌面）' -ForegroundColor Green }
            else { Write-Host '图表更新失败（Excel 可能正开着），数据已记录。' -ForegroundColor Yellow }
        }
    }

    [System.IO.File]::AppendAllText($logFile, (("{0},{1},{2},{3},{4},{5},{6}" -f `
        $slot, $from, $to, $elapsed, $batchBest, $batchSeed, $isRecord) + "`r`n"), (New-Object System.Text.UTF8Encoding($false)))

    $next = $to + 1
    Save-State
    Write-Host ("下一轮起点：{0}   当前纪录：{1:N0}（种子 {2}）" -f $next, $best, $bestSeed) -ForegroundColor DarkGray
}

Write-Host ''
Write-Host '扫描结束。' -ForegroundColor Green
