@echo off
cd /d "%~dp0"
rem 编辑器保存时可能给 .ps1 叠加多个 UTF-8 BOM，多个 BOM 会让 param 段解析失败。
rem 启动前统一规范成单个 BOM，避免「脚本突然起不来」。
powershell -NoProfile -Command "foreach($p in @('scan.ps1','run_grain_search.ps1','auto_scan.ps1')){$f=Join-Path '%~dp0' $p; if(Test-Path $f){$b=[IO.File]::ReadAllBytes($f);$i=0;while($b.Length-$i -ge 3 -and $b[$i] -eq 0xEF -and $b[$i+1] -eq 0xBB -and $b[$i+2] -eq 0xBF){$i+=3};if($i -gt 3){$o=New-Object byte[] ($b.Length-$i+3);$o[0]=0xEF;$o[1]=0xBB;$o[2]=0xBF;[Array]::Copy($b,$i,$o,3,$b.Length-$i);[IO.File]::WriteAllBytes($f,$o)}}}"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scan.ps1"
exit /b
