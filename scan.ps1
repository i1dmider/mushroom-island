$ErrorActionPreference = 'Stop'

$proj = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $proj
$Host.UI.RawUI.WindowTitle = '蘑菇岛查找器'

# 有 jar 就用 jar（便携包只带运行时不带编译器）；开发目录里没 jar 时退回源码模式
$jarPath = Join-Path $proj 'MushroomFinder.jar'
if (Test-Path $jarPath) { $javaTarget = @('-jar', $jarPath) } else { $javaTarget = @((Join-Path $proj 'MushroomFinder.java')) }

# 便携包自带解释器和依赖，优先用它；没有再退回系统里的 python
$bundledPy = Join-Path $proj 'python\python.exe'
if (Test-Path $bundledPy) { $pythonExe = $bundledPy } else { $pythonExe = 'python' }

function Pause-Any {
    Write-Host ''
    Read-Host '按回车返回菜单' | Out-Null
}

function Show-Top {
    param([string]$csv)

    if (-not (Test-Path $csv)) {
        Write-Host '没有找到结果文件。' -ForegroundColor Red
        return
    }

    $rows = Import-Csv $csv | Where-Object { $_.found -eq 'true' }
    if (-not $rows) {
        Write-Host ''
        Write-Host '这个范围里没有发现蘑菇岛。' -ForegroundColor Yellow
        Write-Host '建议：把半径调大（比如 4000），或者换一段种子。' -ForegroundColor Yellow
        return
    }

    $all = Import-Csv $csv
    $top = $rows | Sort-Object { [long]$_.largest_area } -Descending | Select-Object -First 10

    Write-Host ''
    Write-Host '================ 结果排行（面积从大到小） ================' -ForegroundColor Green

    $i = 0
    foreach ($r in $top) {
        $i++
        $area = [long]$r.largest_area
        $span = [int]$r.span
        $width = 0
        if ($span -gt 0) { $width = [int]([double]$area / [double]$span) }
        Write-Host ''
        Write-Host "第 $i 名   种子 $($r.seed)" -ForegroundColor Yellow
        Write-Host "  面积：$('{0:N0}' -f $area) 格²（大约 $span × $width 格）"
        Write-Host "  中心：x = $($r.center_x)，z = $($r.center_z)"
        Write-Host "  传送：/tp @s $($r.center_x) 100 $($r.center_z)" -ForegroundColor Cyan
    }

    Write-Host ''
    Write-Host '怎么用这些结果：' -ForegroundColor Cyan
    Write-Host '  面积：群系覆盖面积，1 格² = 1 个方块，含浅水部分'
    Write-Host '  传送：进游戏按 T，粘贴整条 /tp 指令，就会落在岛上空 100 格'
    Write-Host '  想先看形状：在桌面打开 cubiomes-viewer，输入种子、版本选 1.18'
    Write-Host ''
    Write-Host "本次共扫描 $(@($all).Count) 个种子，其中 $(@($rows).Count) 个窗口里至少有一块蘑菇岛。" -ForegroundColor Green
    Write-Host "完整数据：$((Resolve-Path $csv).Path)" -ForegroundColor Green
    Write-Host '  CSV 用 Excel 打开，largest_area 那列就是最大单块面积。'
}

function Run-Scan {
    param([long]$from, [long]$to, [int]$radius)

    $gpuScript = Join-Path $proj 'gpu\gpu_scan.py'
    $useGpu = $false
    if ((Test-Path $gpuScript) -and (Test-Path $bundledPy -ErrorAction SilentlyContinue)) {
        # 便携包自带的解释器，依赖已装好
        & $pythonExe -c "import numpy, pyopencl" *> $null
        $useGpu = ($LASTEXITCODE -eq 0)
    }
    elseif ((Test-Path $gpuScript) -and (Get-Command python -ErrorAction SilentlyContinue)) {
        # 只装了 python 还不够，必须能 import numpy + pyopencl 才能跑 GPU 版
        python -c "import numpy, pyopencl" *> $null
        $useGpu = ($LASTEXITCODE -eq 0)
    }

    if (-not $useGpu) {
        if (-not (Get-Command java -ErrorAction SilentlyContinue)) {
            Write-Host ''
            Write-Host '找不到 java。请先安装 Java 17 或更高版本，再回来运行。' -ForegroundColor Red
            return
        }
        if (-not (Test-Path (Join-Path $proj 'mushroom_scan.exe'))) {
            Write-Host ''
            Write-Host '找不到 mushroom_scan.exe，请确认它和本脚本在同一个文件夹。' -ForegroundColor Red
            return
        }
    }

    $stamp = Get-Date -Format 'MMdd_HHmm'
    $csv = "result_${from}_${to}_r${radius}_$stamp.csv"

    Write-Host ''
    Write-Host "开始扫描：种子 $from ~ $to，窗口半径 $radius 格（约 $($radius * 2) × $($radius * 2) 格）" -ForegroundColor Cyan
    Write-Host '下面每个种子一行进度，扫完自动给出中文排行。' -ForegroundColor DarkGray
    Write-Host ''

    if ($useGpu) {
        if ($radius -gt 20000) {
            $cells = [math]::Pow(2.0 * $radius / 256.0, 2)
            $secs = $cells / 1.94e7 * 1.2
            if ($secs -lt 1) { $est = '不到 1 秒' }
            elseif ($secs -lt 60) { $est = "约 $([math]::Round($secs)) 秒" }
            else { $est = "约 $([math]::Ceiling($secs / 60)) 分钟" }
            Write-Host "引擎：GPU 粗筛（步长 256，精扫 16 格，每个种子 $est）" -ForegroundColor Green
            & $pythonExe $gpuScript --seeds "${from}:${to}" --radius $radius --csv $csv --coarse 256 --refine-step 16
        }
        else {
            Write-Host '引擎：GPU（OpenCL）' -ForegroundColor Green
            & $pythonExe $gpuScript --seeds "${from}:${to}" --radius $radius --csv $csv
        }
    }
    else {
        Write-Host '引擎：CPU（没有找到 GPU 脚本）' -ForegroundColor Yellow
        java @javaTarget --seeds "${from}:${to}" --radius $radius --csv $csv
    }

    if ($LASTEXITCODE -ne 0) {
        Write-Host ''
        Write-Host '扫描失败，请检查上面报错。' -ForegroundColor Red
        return
    }

    Show-Top $csv
}

function Run-ScanCoarse {
    param([long]$from, [long]$to, [int]$radius, [int]$coarse, [int]$refineStep)

    $gpuScript = Join-Path $proj 'gpu\gpu_scan.py'
    if (-not (Test-Path $gpuScript)) {
        Write-Host '找不到 gpu\gpu_scan.py。' -ForegroundColor Red
        return
    }
    & $pythonExe -c "import numpy, pyopencl" *> $null
    if ($LASTEXITCODE -ne 0) {
        Write-Host '找不到可用的 Python（numpy / pyopencl），无法使用 GPU 粗筛。' -ForegroundColor Red
        return
    }
    if (($refineStep -ne 4) -and ($refineStep -ne 8) -and ($refineStep -ne 16) -and ($refineStep -ne 32)) {
        Write-Host '精扫步长只能是 4 / 8 / 16 / 32。' -ForegroundColor Red
        return
    }
    if ($coarse -lt 32) {
        Write-Host '粗扫步长至少 32。' -ForegroundColor Red
        return
    }

    $cells = [math]::Pow(2.0 * $radius / $coarse, 2)
    $secs = $cells / 1.94e7 * 1.2
    if ($secs -lt 1) { $est = '不到 1 秒' }
    elseif ($secs -lt 60) { $est = "约 $([math]::Round($secs)) 秒" }
    else { $est = "约 $([math]::Ceiling($secs / 60)) 分钟" }

    $stamp = Get-Date -Format 'MMdd_HHmm'
    $csv = "result_${from}_${to}_r${radius}_c${coarse}_s${refineStep}_$stamp.csv"

    Write-Host ''
    Write-Host "开始粗筛：种子 $from ~ $to，半径 $radius，粗扫 $coarse 格，精扫 $refineStep 格" -ForegroundColor Cyan
    Write-Host "估算：每个种子 $est（精扫另计）" -ForegroundColor DarkGray
    Write-Host ''

    & $pythonExe $gpuScript --seeds "${from}:${to}" --radius $radius --coarse $coarse --refine-step $refineStep --csv $csv

    if ($LASTEXITCODE -ne 0) {
        Write-Host ''
        Write-Host '扫描失败，请检查上面报错。' -ForegroundColor Red
        return
    }
    Show-Top $csv
}

function Run-GrainSearch {
    # 颗粒感预筛 + GPU 扫描：先给整段种子打颗粒感分数（全 CPU，约 200 颗/秒），
    # 只把分数最高的 Pct% 交给 GPU 扫。进度直接在本窗口输出，Ctrl+C 可中断。
    $grainScript = Join-Path $proj 'run_grain_search.ps1'
    if (-not (Test-Path $grainScript)) {
        Write-Host '找不到 run_grain_search.ps1。' -ForegroundColor Red
        return
    }

    $busy = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match 'gpu_scan\.py|grain\.py' }
    if ($busy) {
        Write-Host ''
        Write-Host "注意：已经有一个扫描进程在跑（PID $(($busy.ProcessId) -join ', ')），再开一个会抢同一块 GPU。" -ForegroundColor Yellow
        $go = Read-Host '仍然继续？(y/N)'
        if ($go -ne 'y') { return }
    }

    $ap = @('-File', $grainScript)
    $a = Read-Host '起始种子（直接回车 = 从上次进度继续）'
    if (-not [string]::IsNullOrWhiteSpace($a)) { $ap += @('-StartSeed', $a) }
    $m = Read-Host '模式 A / B（A = g_sq>=0.95 稳 / B = g_sq>=0.97 精，直接回车 = A）'
    if ($m -match '^[Bb]') { $ap += @('-MinGrain', '0.97') } else { $ap += @('-MinGrain', '0.95') }
    $c = Read-Host '每轮种子数（直接回车 = 1000000）'
    if ([string]::IsNullOrWhiteSpace($c)) { $c = '1000000' }
    $ap += @('-Chunk', $c)
    $rn = Read-Host '跑几轮（直接回车 = 一直跑，Ctrl+C 可中断）'
    if (-not [string]::IsNullOrWhiteSpace($rn)) { $ap += @('-MaxRounds', $rn) }

    Write-Host ''
    Write-Host '颗粒度步频扫描：先打颗粒感分数，只扫分数达标的种子（r=1千万 / 粗 1024 / 精 16）。' -ForegroundColor Cyan
    Write-Host '进度会实时显示；按 Ctrl+C 中断，下次会从这一轮开头重来。' -ForegroundColor DarkGray
    Write-Host ''

    try {
        & powershell.exe -NoProfile -ExecutionPolicy Bypass @ap
    }
    catch {
        Write-Host "启动失败：$($_.Exception.Message)" -ForegroundColor Red
    }
    $Host.UI.RawUI.WindowTitle = '蘑菇岛查找器'
}

function Show-Menu {
    Clear-Host
    Write-Host '==========================================' -ForegroundColor Cyan
    Write-Host '       Minecraft 蘑菇岛查找器 (1.18+)' -ForegroundColor Cyan
    Write-Host '==========================================' -ForegroundColor Cyan
    Write-Host '  1. 快速试跑    种子 1~50，半径 2500（GPU）'
    Write-Host '  2. 自定义扫描  自填种子范围和半径（>2 万自动粗筛）'
    Write-Host '  3. 查看上次结果'
    Write-Host '  4. 随机起点    生成大号随机种子，避开别人扫过的老种子'
    Write-Host '  5. 颗粒度步频扫描  A=0.95 稳 / B=0.97 精，颗粒感预筛 + GPU 扫描'
    Write-Host '  6. 自定义步频  自填粗扫/精扫步长（大范围用）'
    Write-Host '  7. 自动接力    r=1千万 / 1024 / 16，50 个一轮，自动续跑并记纪录'
    Write-Host '  8. 自动接力    r=3千万 / 1024 / 16，50 个一轮，进度单独存'
    Write-Host '  9. CPU 精测    单种子，窗口自动放大，面积最准'
    Write-Host '  0. 退出'
    Write-Host ''
}

while ($true) {
    Show-Menu
    $choice = Read-Host '请选择 1 / 2 / 3 / 4 / 5 / 6 / 7 / 8 / 9 / 0'
    if ($null -eq $choice) { return }

    switch ($choice.Trim()) {
        '1' {
            Run-Scan -from 1 -to 50 -radius 2500
            Pause-Any
        }
        '2' {
            $a = Read-Host '起始种子（直接回车 = 1）'
            if ([string]::IsNullOrWhiteSpace($a)) { $a = '1' }
            $b = Read-Host '结束种子（直接回车 = 200）'
            if ([string]::IsNullOrWhiteSpace($b)) { $b = '200' }
            $r = Read-Host '窗口半径（直接回车 = 2500，越大越慢）'
            if ([string]::IsNullOrWhiteSpace($r)) { $r = '2500' }

            try {
                Run-Scan -from ([long]$a) -to ([long]$b) -radius ([int]$r)
            }
            catch {
                Write-Host "输入不合法：$($_.Exception.Message)" -ForegroundColor Red
            }
            Pause-Any
        }
        '4' {
            $cntText = Read-Host '扫描多少个种子（直接回车 = 50）'
            if ([string]::IsNullOrWhiteSpace($cntText)) { $cntText = '50' }
            $rText = Read-Host '窗口半径（直接回车 = 2500）'
            if ([string]::IsNullOrWhiteSpace($rText)) { $rText = '2500' }

            try {
                $cnt = [int]$cntText
                $rnd = New-Object System.Random
                $start = ([long]$rnd.Next(1, 1000000000)) * 1000000000 + $rnd.Next(1000000000)
                Write-Host ''
                Write-Host "本次起点种子：$start （记下来，可以复现）" -ForegroundColor Yellow
                Run-Scan -from $start -to ($start + $cnt - 1) -radius ([int]$rText)
            }
            catch {
                Write-Host "输入不合法：$($_.Exception.Message)" -ForegroundColor Red
            }
            Pause-Any
        }
        '5' {
            Run-GrainSearch
            Pause-Any
        }
        '9' {
            $sText = Read-Host '种子'
            $xText = Read-Host '中心 X（直接回车 = 0）'
            if ([string]::IsNullOrWhiteSpace($xText)) { $xText = '0' }
            $zText = Read-Host '中心 Z（直接回车 = 0）'
            if ([string]::IsNullOrWhiteSpace($zText)) { $zText = '0' }
            $rText = Read-Host '半径（直接回车 = 4000，岛贴边会自动放大）'
            if ([string]::IsNullOrWhiteSpace($rText)) { $rText = '4000' }

            try {
                $s = [long]$sText
                $csv = "precise_${s}_$(Get-Date -Format 'MMdd_HHmm').csv"
                Write-Host ''
                Write-Host '引擎：CPU（精测）' -ForegroundColor Yellow
                java @javaTarget --seeds "${s}:${s}" --cx ([int]$xText) --cz ([int]$zText) --radius ([int]$rText) --csv $csv
                if ($LASTEXITCODE -ne 0) {
                    Write-Host '扫描失败，请检查上面报错。' -ForegroundColor Red
                }
                else {
                    Show-Top $csv
                }
            }
            catch {
                Write-Host "输入不合法：$($_.Exception.Message)" -ForegroundColor Red
            }
            Pause-Any
        }
        '6' {
            $a = Read-Host '起始种子（直接回车 = 1）'
            if ([string]::IsNullOrWhiteSpace($a)) { $a = '1' }
            $b = Read-Host '结束种子（直接回车 = 起始 + 49）'
            if ([string]::IsNullOrWhiteSpace($b)) { $b = ([long]$a + 49).ToString() }
            $r = Read-Host '窗口半径（直接回车 = 1000000）'
            if ([string]::IsNullOrWhiteSpace($r)) { $r = '1000000' }
            $cs = Read-Host '粗扫步长（直接回车 = 512；256 更稳更慢，1024 更快易漏）'
            if ([string]::IsNullOrWhiteSpace($cs)) { $cs = '512' }
            $rs = Read-Host '精扫步长（直接回车 = 16；4 最准）'
            if ([string]::IsNullOrWhiteSpace($rs)) { $rs = '16' }

            try {
                Run-ScanCoarse -from ([long]$a) -to ([long]$b) -radius ([int]$r) -coarse ([int]$cs) -refineStep ([int]$rs)
            }
            catch {
                Write-Host "输入不合法：$($_.Exception.Message)" -ForegroundColor Red
            }
            Pause-Any
        }
        '7' {
            $ap = @('-File', (Join-Path $proj 'auto_scan.ps1'))
            $a = Read-Host '起始种子（直接回车 = 从上次进度继续）'
            if (-not [string]::IsNullOrWhiteSpace($a)) { $ap += @('-StartSeed', $a) }
            try {
                & powershell.exe -NoProfile -ExecutionPolicy Bypass @ap
            }
            catch {
                Write-Host "启动失败：$($_.Exception.Message)" -ForegroundColor Red
            }
            $Host.UI.RawUI.WindowTitle = '蘑菇岛查找器'
            Pause-Any
        }
        '8' {
            $ap = @('-File', (Join-Path $proj 'auto_scan.ps1'), '-Radius', '30000000', '-Coarse', '1024', '-RefineStep', '16', '-BatchSize', '50')
            $a = Read-Host '起始种子（直接回车 = 从上次进度继续，首次从 300000000 起）'
            if (-not [string]::IsNullOrWhiteSpace($a)) { $ap += @('-StartSeed', $a) }
            try {
                & powershell.exe -NoProfile -ExecutionPolicy Bypass @ap
            }
            catch {
                Write-Host "启动失败：$($_.Exception.Message)" -ForegroundColor Red
            }
            $Host.UI.RawUI.WindowTitle = '蘑菇岛查找器'
            Pause-Any
        }
        '3' {
            $last = Get-ChildItem -Filter 'result_*.csv' |
                Sort-Object LastWriteTime -Descending |
                Select-Object -First 1
            if ($null -eq $last) {
                Write-Host ''
                Write-Host '还没有结果文件，先跑一次扫描。' -ForegroundColor Yellow
            }
            else {
                Show-Top $last.FullName
            }
            Pause-Any
        }
        '0' { return }
        default { }
    }
}
