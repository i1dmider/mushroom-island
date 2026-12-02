# run_grain_search.ps1 —— 颗粒感优先的搜索流水线（v2）
#
# 每轮处理一个区块（默认 10 万种子）：
#   1) grain.py score  给整段种子打颗粒感分数（CPU，约 214 颗/秒）
#   2) grain.py pick   取分数最高的 Pct%（默认 8%，历史覆盖率：>=4M 84%、>=4.5M 80%）
#   3) gpu_scan.py --seeds-file 只扫这批种子（GPU）
#   4) 把进度写回 grain_state.json，可随时中断续跑
#
# 用法：
#   powershell -ExecutionPolicy Bypass -File run_grain_search.ps1 -StartSeed 1100020000
#   powershell -ExecutionPolicy Bypass -File run_grain_search.ps1 -StartSeed 1100020000 -Pct 10 -Chunk 200000
#
param(
    [long]$StartSeed = 1100020000,
    [int]$Chunk = 100000,
    [double]$Pct = 8,
    [double]$MinGrain = 0,        # >0 时改用固定颗粒感阈值（方案 A=0.95 / 方案 B=0.98），忽略 -Pct
    [int]$MaxRounds = 0,          # 0 = 一直跑；N = 跑满 N 轮后停止
    [int]$Radius = 10000000,
    [int]$Coarse = 1024,
    [int]$RefineStep = 32,
    [double]$FillMin = 0.95,      # >0 时把 GPU 的多余算力用这个阈值的种子填满（0 = 不填）
    [string]$StatePath = ""
)

$ErrorActionPreference = "Stop"
# 输出统一 UTF-8，避免重定向到日志后中文乱码
try {
    [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
    $OutputEncoding = [Console]::OutputEncoding
} catch { }
$root = Split-Path -Parent $MyInvocation.MyCommand.Path    # 本脚本就在仓库根目录
if (-not $StatePath) { $StatePath = Join-Path $root "grain_state.json" }

# 优先用便携包自带的解释器：对方电脑上通常没有 python，
# 而 Windows 自带的 python.exe 只是应用商店的占位程序，会静默返回非 0 退出码
$pyExe = Join-Path $root "python\python.exe"
if (-not (Test-Path $pyExe)) { $pyExe = "python" }

$state = $null
if (Test-Path $StatePath) {
    $raw = Get-Content $StatePath -Raw -Encoding UTF8
    if (-not [string]::IsNullOrWhiteSpace($raw)) { $state = $raw | ConvertFrom-Json }
}
if ($null -eq $state) {
    $state = [pscustomobject]@{ next = $StartSeed; best = 0; best_seed = 0 }
}

$logDir = Join-Path $root "grain_runs"
if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Path $logDir | Out-Null }
# 扫描结果统一放在 grain_runs\results，避免几千个 csv 堆在项目根目录
$resDir = Join-Path $logDir "results"
if (-not (Test-Path $resDir)) { New-Item -ItemType Directory -Path $resDir | Out-Null }

$modeText = if ($MinGrain -gt 0) { "g_sq >= $MinGrain" } else { "top $Pct%" }
$roundText = if ($MaxRounds -gt 0) { ", $MaxRounds round(s)" } else { "" }
Write-Output "grain search | start $($state.next) | chunk $Chunk | $modeText$roundText | $(Get-Date -Format 'HH:mm:ss')"

# 后台打分任务：把下一个区块的颗粒感打分放到子进程里跑，
# 与当前区块的 GPU 扫描并行，GPU 不再空等 CPU（每轮省下约 33 秒）
function Start-ScoreJob([long]$f, [long]$t, [string]$out) {
    $py = $pyExe
    $g = Join-Path $root "gpu\grain.py"
    return Start-Job -ScriptBlock {
        param($py, $g, $f, $t, $out)
        $t0 = Get-Date
        & $py $g score --from $f --to $t --out $out
        if ($LASTEXITCODE -ne 0) { throw "grain score exit $LASTEXITCODE" }
        # 侧车文件记录本块打分实际耗时，主流程据此决定 GPU 还能再接多少颗补扫种子
        [System.IO.File]::WriteAllText("$out.sec", [string]((Get-Date) - $t0).TotalSeconds,
            (New-Object System.Text.UTF8Encoding($false)))
    } -ArgumentList $py, $g, $f, $t, $out
}

# 读一次 GPU 状态（频率/功耗/温度），用于诊断「跑久了变慢」是降频还是被别的程序抢占。
# nvidia-smi 不存在时返回空串，不影响主流程。
function Get-GpuStat {
    try {
        $o = & nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu,utilization.gpu `
            --format=csv,noheader,nounits 2>$null
        if ($LASTEXITCODE -eq 0 -and $o) {
            return (($o | Select-Object -First 1) -split ',' | ForEach-Object { $_.Trim() }) -join '/'
        }
    } catch { }
    return ''
}

$round = 0
$scoreJob = $null
$perSeedSec = 2.0      # 每颗候选的 GPU 扫描耗时，随实测自适应
while ($true) {
    $round++
    $from = [long]$state.next
    $to = $from + $Chunk - 1
    $scores = Join-Path $logDir ("scores_{0}_{1}.csv" -f $from, $to)
    $picked = Join-Path $logDir ("seeds_{0}_{1}.txt" -f $from, $to)
    $csv = Join-Path $resDir ("result_grain_{0}_{1}_r{2}_c{3}_s{4}.csv" -f $from, $to, $Radius, $Coarse, $RefineStep)

    # 本轮的分段计时/GPU 状态，用于定位「跑久了变慢」
    $tRound = Get-Date
    $scanSec = 0.0
    $gpuBefore = ''
    $gpuAfter = ''
    $bestA = 0
    $bestS = 0

    if ($null -eq $scoreJob) {
        Write-Output "[$from .. $to] round $round scoring ... $(Get-Date -Format 'HH:mm:ss')"
        $scoreJob = Start-ScoreJob $from $to $scores
    }
    Wait-Job $scoreJob | Out-Null
    if ($scoreJob.State -ne 'Completed') {
        $msg = (Receive-Job $scoreJob 2>&1 | Out-String)
        Remove-Job $scoreJob -Force
        throw "grain score failed ($from..$to): $msg; python = $pyExe, check gpu\dump_noise.exe"
    }
    Remove-Job $scoreJob
    $scoreJob = $null
    # 本块打分的实际耗时：GPU 扫完这批候选后还有多少空档，就靠它算
    $scoreSec = 0.0
    $secFile = "$scores.sec"
    if (Test-Path $secFile) {
        $scoreSec = [double]((Get-Content $secFile -Raw -Encoding UTF8).Trim())
        Remove-Item $secFile -ErrorAction SilentlyContinue
    }
    if ($MinGrain -gt 0) {
        & $pyExe (Join-Path $root "gpu\grain.py") pick --in $scores --min-score $MinGrain --out $picked
    } else {
        & $pyExe (Join-Path $root "gpu\grain.py") pick --in $scores --pct $Pct --out $picked
    }
    if ($LASTEXITCODE -ne 0) { throw "grain pick failed ($from..$to); python = $pyExe" }

    # pick 里已按 g_sq 从高到低排序，所以扫描顺序天然是「0.98+ 先扫，0.965~0.98 补扫」
    # 这里立刻把下一块的打分挂到后台，和本次 GPU 扫描并行
    $nextFrom = $to + 1
    $nextTo = $nextFrom + $Chunk - 1
    $nextScores = Join-Path $logDir ("scores_{0}_{1}.csv" -f $nextFrom, $nextTo)
    $scoreJob = Start-ScoreJob $nextFrom $nextTo $nextScores

    $pickedCount = 0
    if (Test-Path $picked) {
        $pickedCount = @(Get-Content $picked -Encoding UTF8 | Where-Object { $_.Trim() }).Count
    }

    # GPU 填空：主池（>= MinGrain）扫完仍有富余算力时，从 [FillMin, MinGrain) 里
    # 按 g_sq 从高到低补扫，把空档填满，避免 GPU 干等 CPU 打分
    if ($FillMin -gt 0 -and $MinGrain -gt 0 -and $scoreSec -gt 0) {
        $idle = $scoreSec - $pickedCount * $perSeedSec
        if ($idle -ge $perSeedSec) {
            $extra = [int][Math]::Floor($idle / $perSeedSec)
            $fill = Join-Path $logDir ("fill_{0}_{1}.txt" -f $from, $to)
            & $pyExe (Join-Path $root "gpu\grain.py") pick --in $scores --min-score $FillMin `
                --max-score $MinGrain --limit $extra --out $fill
            if ($LASTEXITCODE -ne 0) { throw "grain fill pick failed ($from..$to); python = $pyExe" }
            $fillSeeds = @()
            if (Test-Path $fill) {
                $fillSeeds = @(Get-Content $fill -Encoding UTF8 | Where-Object { $_.Trim() })
            }
            if ($fillSeeds.Count -gt 0) {
                [System.IO.File]::AppendAllText($picked, (($fillSeeds -join "`n") + "`n"),
                    (New-Object System.Text.UTF8Encoding($false)))
                Write-Output ("[$from .. $to] GPU idle {0:N0}s -> +{1} filler seed(s) [{2}, {3})" -f `
                    $idle, $fillSeeds.Count, $FillMin, $MinGrain)
                $pickedCount += $fillSeeds.Count
            }
            Remove-Item $fill -ErrorAction SilentlyContinue
        }
    }
    if ($pickedCount -eq 0) {
        Write-Output "[$from .. $to] no seed above threshold, skip scanning"
        $top = $null
    } else {
        Write-Output "[$from .. $to] scanning $pickedCount seed(s) ... $(Get-Date -Format 'HH:mm:ss')"
        $tScan = Get-Date
        $gpuBefore = Get-GpuStat
        & $pyExe (Join-Path $root "gpu\gpu_scan.py") --seeds-file $picked --radius $Radius `
            --coarse $Coarse --refine-step $RefineStep --csv $csv
        if ($LASTEXITCODE -ne 0) { throw "gpu_scan failed ($from..$to); python = $pyExe" }
        $gpuAfter = Get-GpuStat
        # 记录实测单颗耗时，下一轮据此决定补扫多少颗
        $scanSec = ((Get-Date) - $tScan).TotalSeconds
        if ($pickedCount -gt 0) { $perSeedSec = $scanSec / $pickedCount }
        Write-Output ("[$from .. $to] scanned {0} in {1:N0}s ({2:N2}s/seed)" -f $pickedCount, $scanSec, $perSeedSec)

        # 统计本轮最大岛并更新状态
        $rows = Import-Csv $csv
        $top = $rows | Sort-Object { [long]$_.largest_area } -Descending | Select-Object -First 1
    }
    if ($top) {
        $area = [long]$top.largest_area; $s = [long]$top.seed
        $bestA = $area; $bestS = $s
        if ($area -gt [long]$state.best) {
            $state.best = $area; $state.best_seed = $s
            Write-Output "NEW RECORD: $area @ seed $s"
        }
        # 本轮最高没超过历史最高时，展示的历史最高保持不变（不回落）
        Write-Output ("chunk best: {0:N0} @ seed {1} | history best: {2:N0} @ seed {3}" -f $area, $s, [long]$state.best, [long]$state.best_seed)

        # 历史最佳写进 records.csv（与 auto_scan 共用同一份，列顺序保持一致）
        $recordFile = Join-Path $root 'records.csv'
        if (-not (Test-Path $recordFile)) {
            # 便携包首次运行时没有 records.csv，先补表头，否则之后 Import-Csv 会把数据行当表头而报「成员已存在」
            [System.IO.File]::AppendAllText($recordFile, "time,seed,area,span,center_x,center_z,batch_from,batch_to,radius,coarse,refine`r`n", (New-Object System.Text.UTF8Encoding($true)))
        }
        $bestArea = [long]0
        if (Test-Path $recordFile) {
            foreach ($r in (Import-Csv $recordFile)) {
                if ([long]$r.area -gt $bestArea) { $bestArea = [long]$r.area }
            }
        }
        if ($area -gt $bestArea) {
            $line = ("{0},{1},{2},{3},{4},{5},{6},{7},{8},{9},{10}" -f `
                (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $s, $area, [long]$top.span, [long]$top.center_x, [long]$top.center_z, $from, $to, $Radius, $Coarse, $RefineStep) + "`r`n"
            [System.IO.File]::AppendAllText($recordFile, $line, (New-Object System.Text.UTF8Encoding($false)))
            Write-Output "RECORD saved to records.csv: $area @ seed $s"
        }

        # 每轮把 500 万以上的岛累积下来，用于统计大岛的真实出现频率（不只记录历史最高）
        $highFile = Join-Path $root 'grain_runs\high_islands.csv'
        $highs = @($rows | Where-Object { [long]$_.largest_area -ge 5000000 })
        if ($highs.Count -gt 0) {
            if (-not (Test-Path $highFile)) {
                [System.IO.File]::AppendAllText($highFile, "time,from,to,seed,area,span,center_x,center_z`r`n", (New-Object System.Text.UTF8Encoding($false)))
            }
            foreach ($h in $highs) {
                $line = ("{0},{1},{2},{3},{4},{5},{6},{7}" -f `
                    (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $from, $to, [long]$h.seed, [long]$h.largest_area, [long]$h.span, [long]$h.center_x, [long]$h.center_z) + "`r`n"
                [System.IO.File]::AppendAllText($highFile, $line, (New-Object System.Text.UTF8Encoding($false)))
            }
            Write-Output "high islands (>=5M) appended: $($highs.Count)"
        }
    }
    # 每轮一行诊断日志：打分/扫描分别耗时 + GPU 频率温度，出现「跑久了变慢」时可直接归因
    $roundSec = ((Get-Date) - $tRound).TotalSeconds
    $roundLog = Join-Path $logDir 'rounds.log'
    if (-not (Test-Path $roundLog)) {
        [System.IO.File]::AppendAllText($roundLog,
            "time,round,from,to,candidates,score_sec,scan_sec,per_seed_sec,gpu_before_mhz_w_c_pct,gpu_after_mhz_w_c_pct,round_sec,best_area,best_seed`r`n",
            (New-Object System.Text.UTF8Encoding($false)))
    }
    $logLine = ("{0},{1},{2},{3},{4},{5:N1},{6:N1},{7:N2},{8},{9},{10:N1},{11},{12}" -f `
        (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $round, $from, $to, $pickedCount,
        $scoreSec, $scanSec, $perSeedSec, $gpuBefore, $gpuAfter, $roundSec, $bestA, $bestS) + "`r`n"
    [System.IO.File]::AppendAllText($roundLog, $logLine, (New-Object System.Text.UTF8Encoding($false)))

    $state.next = $to + 1
    # 单 BOM 状态文件（多 BOM 会让 PowerShell 解析失败）
    # 直接拼 JSON：ConvertTo-Json 遇到空对象会静默返回空串，写出 3 字节的空状态
    # 注意：-f 格式串里的花括号必须写成 {{ }}，否则 { 会被当成格式项，整条语句抛 FormatError
    $json = '{{"next":{0},"best":{1},"best_seed":{2}}}' -f ([long]$state.next), ([long]$state.best), ([long]$state.best_seed)
    [System.IO.File]::WriteAllText($StatePath, $json, (New-Object System.Text.UTF8Encoding($true)))
    # 回读校验：写坏了立刻报错，绝不静默留下空状态（否则下次会从默认起点重来）
    $back = [System.IO.File]::ReadAllText($StatePath, [System.Text.Encoding]::UTF8)
    if ($back.Trim([char]0xFEFF) -ne $json) {
        throw "状态文件写入校验失败：期望 '$json'，实际 '$back'"
    }

    Remove-Item $scores -ErrorAction SilentlyContinue

    if ($MaxRounds -gt 0 -and $round -ge $MaxRounds) {
        if ($scoreJob) { Stop-Job $scoreJob -ErrorAction SilentlyContinue; Remove-Job $scoreJob -Force -ErrorAction SilentlyContinue }
        Write-Output "round limit $MaxRounds reached, stop. next = $($state.next)"
        break
    }
}
