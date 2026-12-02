1. 依赖：gcc（编译 dump_noise）、cubiomes（MIT，需自行放置）、
   Python 3 + numpy + pyopencl（OpenCL 驱动）、JDK 17
2. 构建：gcc gpu\dump_noise.c cubiomes 源码 -o gpu\dump_noise.exe
3. 用法：双击 run.bat 走菜单；或 run_grain_foreground.bat 直接连跑
4. 口径：面积单位是方块²；r=1千万、粗扫 1024、精扫 32/16；
5.  g_sq 是 18 个倍频的振幅加权插值幅度（颗粒感）
6.  只有5-9采用了gpu，cpu并行打分，搜索
7.  0.95，0.97引用了社区的数据，即80%的八百万以上的大岛落在gsv>0.98
8.  长久连跑io大量写入删除对磁盘有损伤(24h约1tb写入删除而且大部分是小文件)
9.  建议采用第五种,r=1kw,0.97(b)搜索大型岛屿
