# MushroomFinder

Minecraft 1.18+ 蘑菇岛（Mushroom Fields）种子搜索器。GPU 粗筛 + 精扫，配合「颗粒感」预筛，把算力集中在更容易生成大岛的种子上。

## 原理

蘑菇岛由大陆性噪声（continentalness）决定：`C < -1.05` 的区域会生成蘑菇岛。噪声由 18 个 perlin 倍频（2 组 × 9 层）叠加而成，每个倍频初始化时抽到的偏移 `d2` 决定该层的插值起伏强度。

- **颗粒感 `g_sq`**：把 `phi(d2) = 4·d2·(1−d2)` 按振幅平方加权求和，作为「该种子地形起伏是否剧烈」的代理指标。实测 `g_sq ≥ 0.97` 时，≥400 万格² 大岛的命中率从基线 0.10% 提升到 13.3%。
- **GPU 扫描**：先在 `r` 半径窗口内按 `coarse` 步长粗筛，命中的簇再用 `refine_step` 精扫，最后做连通域分析（CCL）得到最大单块面积。

## 目录结构

```
scan.ps1                 菜单入口（1-9 项：试跑 / 自定义 / 颗粒度扫描 / 自动接力 …）
run_grain_search.ps1     颗粒感流水线：打分 → 挑选 → GPU 扫描 → 记录落盘，可断点续跑
run_grain_foreground.bat 一键前台连跑（B 模式 g_sq≥0.97，每轮 10 万颗）
auto_scan.ps1            自动接力扫描（固定半径/步长，按块推进）
run.bat / 启动.bat        启动菜单
gpu/gpu_scan.py          GPU 扫描引擎（OpenCL）
gpu/grain.py             颗粒感打分与候选挑选（批量调用 dump_noise）
gpu/dump_noise.c         噪声表导出工具源码（依赖 cubiomes）
gpu/lattice_probe.py     噪声结构验证脚本
MushroomFinder.java      CPU 版扫描器（单文件实现）
charts/make_chart.py     把扫描结果汇总成 Excel 报表
records.csv              历史最高记录
```

## 依赖

- Windows + PowerShell 5.1
- Python 3.10+，`numpy`、`pyopencl`（需要可用的 OpenCL 驱动）
- gcc（MinGW-w64）用于编译 `dump_noise.exe`
- [cubiomes](https://github.com/Cubitect/cubiomes)（MIT）源码，编译 `dump_noise.c` 时需要
- JDK 17（仅 CPU 版 / 便携包 jar 需要）

## 构建

```bat
gcc gpu\dump_noise.c cubiomes\*.c -o gpu\dump_noise.exe
```

## 使用

```bat
run.bat
```

菜单第 5 项「颗粒度步频扫描」是主用法：默认 `r=1000 万 / 粗扫 1024 / 精扫 32`，A 模式 `g_sq≥0.95`（稳）、B 模式 `g_sq≥0.97`（精）。也可以用 `run_grain_foreground.bat` 直接开始 B 模式长跑。

进度写入 `grain_state.json`，中断后从上次位置继续；结果写入 `grain_runs\results\`，每条 ≥500 万格² 的岛都会追加到 `grain_runs\high_islands.csv`。

## 口径与性能

- 面积单位是**方块²**，扫描网格每格 4×4 方块
- 单颗种子（r=1000 万 / 粗 1024 / 精 32）：约 1.45 秒
- 颗粒感打分：约 2,000 颗/秒（批量导出噪声表）
- 流水线实测：每轮 10 万颗，约 63 秒（打分与 GPU 扫描重叠）
- 粗扫步长不能大于 1024：实测 2048 会漏掉窄边约 1,400 格的 600 万级大岛

## 备注

- 菜单里只有第 5–9 项走 GPU，其余是 CPU 路径；颗粒感打分本身是 CPU 并行。
- 0.95 / 0.97 两个阈值参考了社区数据。社区口径称「800 万以上的大岛约 80% 落在 g_sq > 0.98」，但本机 12 小时实测（15,645 颗候选）中，580 万以上的 4 颗 g_sq 都在 0.9718–0.9734，与社区说法不一致，待进一步核实。
- 长时间连跑会产生大量小文件写入/删除（24 小时约 1 TB 写 + 1 TB 读），对 SSD 有损耗，建议把项目目录加入杀毒软件排除项。
- 冲大岛建议用第 5 项：r=1000 万、B 模式（g_sq ≥ 0.97）。

## 致谢

噪声计算基于 [cubiomes](https://github.com/Cubitect/cubiomes)（MIT License）。
