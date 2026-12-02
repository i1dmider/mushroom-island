"""
gpu_scan.py —— Minecraft 1.18.2 蘑菇岛 (mushroom_fields) 扫描器的 OpenCL(GPU) 实现

语义与 CPU 版一致:
    size = (radius*2) & ~3
    x0   = cx - size//2, z0 = cz - size//2
    n    = size // 4          (每格 = 4x4 方块)
    掩码 mask[j*n + i] = 1 表示方块坐标 (x0+4i, z0+4j) 处的群系是 mushroom_fields

流程:
    1. 调用 dump_noise.exe (cubiomes) 按种子导出 NP_SHIFT / NP_CONTINENTALNESS
       两组 DoublePerlinNoise 的全部 PerlinNoise 表 (perm/a/c/amplitude/lacunarity/...)
    2. 把噪声表作为 __constant 参数送入 OpenCL kernel，一次 kernel 启动扫描整个窗口
    3. 读回掩码，在 CPU 上用行程(run)并查集求连通域，输出与 MushroomFinder.java
       相同口径的统计量

用法:
    python gpu_scan.py <seed> [cx cz radius]
    选项:
      --diff-cpu          用 ../mushroom_scan.exe 生成参考掩码并逐字节比对
      --dump-mask FILE    把掩码写成与 mushroom_scan.exe 相同格式（用于外部比对）
      --bench N           重复 N 次 kernel 只测吞吐（默认仍做一次完整扫描）
      --max-shift 0|1      1 = 不做 voronoi 抖动（仅供调试对比）
"""
import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np
import pyopencl as cl

HERE = os.path.dirname(os.path.abspath(__file__))
DUMP_EXE = os.path.join(HERE, "dump_noise.exe")
CPU_EXE = os.path.join(HERE, "..", "mushroom_scan.exe")

MAXOCT = 9
NP_SHIFT = 4
NP_CONT = 2
OCT_SHIFT = 3      # 1.18: shift 噪声 octA/octB 各 3 个八度
OCT_CONT = 9       # 1.18: continentalness octA/octB 各 9 个八度

# --------------------------------------------------------------------------- 噪声表

def load_noise(path):
    """解析 dump_noise.exe 的输出（格式见 dump_noise.c）"""
    with open(path, "rb") as f:
        blob = f.read()
    if blob[:4] != b"MNGP":
        raise ValueError("bad magic in %s" % path)
    off = 4
    (ver,) = struct.unpack_from("<I", blob, off); off += 4
    if ver != 1:
        raise ValueError("unsupported version %d" % ver)
    (seed,) = struct.unpack_from("<Q", blob, off); off += 8
    (sha,) = struct.unpack_from("<Q", blob, off); off += 8
    (npcount,) = struct.unpack_from("<I", blob, off); off += 4

    permA = np.zeros((2, 2, MAXOCT, 257), dtype=np.uint8)   # [dpn][set][oct][257]
    meta = np.zeros((2, 2, MAXOCT, 8), dtype=np.float64)    # h2,a,c,amp,lac,d2,t2
    amps = np.zeros(2, dtype=np.float64)
    cnts = np.zeros((2, 2), dtype=np.int32)

    for _ in range(npcount):
        (nptype,) = struct.unpack_from("<I", blob, off); off += 4
        (amp,) = struct.unpack_from("<d", blob, off); off += 8
        (ca,) = struct.unpack_from("<I", blob, off); off += 4
        (cb,) = struct.unpack_from("<I", blob, off); off += 4
        dpn = 0 if nptype == NP_SHIFT else 1
        amps[dpn] = amp
        cnts[dpn, 0] = ca
        cnts[dpn, 1] = cb
        for s, cnt in ((0, ca), (1, cb)):
            if cnt > MAXOCT:
                raise ValueError("too many octaves %d" % cnt)
            for k in range(cnt):
                permA[dpn, s, k] = np.frombuffer(blob, np.uint8, 257, off); off += 257
                (h2,) = struct.unpack_from("<B", blob, off); off += 1
                vals = struct.unpack_from("<7d", blob, off); off += 56
                meta[dpn, s, k, 0] = h2
                meta[dpn, s, k, 1:8] = vals      # a,c,amp,lac,d2,t2,b
    if off != len(blob):
        raise ValueError("trailing bytes in %s" % path)
    return dict(seed=seed, sha=sha, perm=np.ascontiguousarray(permA.reshape(-1)),
                meta=np.ascontiguousarray(meta.reshape(-1)),
                amps=np.ascontiguousarray(amps), cnts=np.ascontiguousarray(cnts.reshape(-1)))


# ----------------------------------------------------------------------------- kernel

KERNEL_SRC = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

#define MAXOCT 9

/* ---- cubiomes: getVoronoiCell / voronoiAccess3D (layers.c) ---- */
static inline ulong mc_step(ulong s, ulong salt)
{
    return s * (s * (ulong)6364136223846793005UL + (ulong)1442695040888963407UL) + salt;
}

static inline int fdiv4(int a)
{
    return (a >= 0) ? (a >> 2) : -(((-a) + 3) >> 2);
}

static void voronoi_cell(ulong sha, int a, int b, int c, int *rx, int *ry, int *rz)
{
    ulong s = sha;
    s = mc_step(s, (ulong)(long)a);
    s = mc_step(s, (ulong)(long)b);
    s = mc_step(s, (ulong)(long)c);
    s = mc_step(s, (ulong)(long)a);
    s = mc_step(s, (ulong)(long)b);
    s = mc_step(s, (ulong)(long)c);

    *rx = ((int)((s >> 24) & 1023) - 512) * 36;
    s = mc_step(s, sha);
    *ry = ((int)((s >> 24) & 1023) - 512) * 36;
    s = mc_step(s, sha);
    *rz = ((int)((s >> 24) & 1023) - 512) * 36;
}

/* x,z 为方块坐标(1:1)，返回对应的 1:4 单元格坐标 (x4,z4) */
static void voronoi_xz(ulong sha, int x, int y, int z, int *ox, int *oz)
{
    x -= 2;
    y -= 2;
    z -= 2;
    int pX = fdiv4(x), pY = fdiv4(y), pZ = fdiv4(z);
    int dx = (x & 3) * 10240;
    int dy = (y & 3) * 10240;
    int dz = (z & 3) * 10240;
    ulong dmin = (ulong)-1;
    int ax = 0, az = 0;

    for (int i = 0; i < 8; i++)
    {
        int bx = (i & 4) != 0;
        int by = (i & 2) != 0;
        int bz = (i & 1) != 0;
        int cx = pX + bx, cy = pY + by, cz = pZ + bz;
        int rx, ry, rz;
        voronoi_cell(sha, cx, cy, cz, &rx, &ry, &rz);
        rx += dx - 40 * 1024 * bx;
        ry += dy - 40 * 1024 * by;
        rz += dz - 40 * 1024 * bz;
        ulong d = (ulong)rx * (ulong)rx + (ulong)ry * (ulong)ry + (ulong)rz * (ulong)rz;
        if (d < dmin) { dmin = d; ax = cx; az = cz; }
    }
    *ox = ax;
    *oz = az;
}

/* ---- cubiomes: indexedLerp (noise.c) ---- */
static inline double indexedLerp(uchar idx, double a, double b, double c)
{
    switch (idx & 0xf)
    {
    case 0:  return  a + b;
    case 1:  return -a + b;
    case 2:  return  a - b;
    case 3:  return -a - b;
    case 4:  return  a + c;
    case 5:  return -a + c;
    case 6:  return  a - c;
    case 7:  return -a - c;
    case 8:  return  b + c;
    case 9:  return -b + c;
    case 10: return  b - c;
    case 11: return -b - c;
    case 12: return  a + b;
    case 13: return -b + c;
    case 14: return -a + b;
    case 15: return -b - c;
    }
    return 0.0;
}

static inline double lerp(double part, double from, double to)
{
    return from + part * (to - from);
}

/* ---- cubiomes: samplePerlin (noise.c) ---- */
/* meta: [0]=h2 [1]=a [2]=c [3]=amplitude [4]=lacunarity [5]=d2 [6]=t2 [7]=b */
static inline double samplePerlin(__constant const uchar *perm,
                                  __constant const double *meta,
                                  double d1, double d2, double d3)
{
    uchar h1, h2, h3;
    double t1, t2, t3;

    if (d2 == 0.0)
    {
        d2 = meta[5];
        h2 = (uchar)meta[0];
        t2 = meta[6];
    }
    else
    {
        d2 += meta[7];
        double i2 = floor(d2);
        d2 -= i2;
        h2 = (uchar)((int)i2);
        t2 = d2*d2*d2 * (d2 * (d2*6.0-15.0) + 10.0);
    }

    d1 += meta[1];
    d3 += meta[2];

    double i1 = floor(d1);
    double i3 = floor(d3);
    d1 -= i1;
    d3 -= i3;

    h1 = (uchar)((int)i1);
    h3 = (uchar)((int)i3);

    t1 = d1*d1*d1 * (d1 * (d1*6.0-15.0) + 10.0);
    t3 = d3*d3*d3 * (d3 * (d3*6.0-15.0) + 10.0);

    uchar v1a = perm[h1];
    uchar v1b = perm[h1+1];
    v1a += h2;
    v1b += h2;

    uchar v2a = perm[v1a], v2b = perm[v1a+1];
    uchar v3a = perm[v1b], v3b = perm[v1b+1];
    v2a += h3; v2b += h3;
    v3a += h3; v3b += h3;

    uchar v4a = perm[v2a], v4b = perm[v2a+1];
    uchar v5a = perm[v2b], v5b = perm[v2b+1];
    uchar v6a = perm[v3a], v6b = perm[v3a+1];
    uchar v7a = perm[v3b], v7b = perm[v3b+1];

    double l1 = indexedLerp(v4a, d1,   d2,   d3);
    double l5 = indexedLerp(v4b, d1,   d2,   d3-1);
    double l2 = indexedLerp(v6a, d1-1, d2,   d3);
    double l6 = indexedLerp(v6b, d1-1, d2,   d3-1);
    double l3 = indexedLerp(v5a, d1,   d2-1, d3);
    double l7 = indexedLerp(v5b, d1,   d2-1, d3-1);
    double l4 = indexedLerp(v7a, d1-1, d2-1, d3);
    double l8 = indexedLerp(v7b, d1-1, d2-1, d3-1);

    l1 = lerp(t1, l1, l2);
    l3 = lerp(t1, l3, l4);
    l5 = lerp(t1, l5, l6);
    l7 = lerp(t1, l7, l8);

    l1 = lerp(t2, l1, l3);
    l5 = lerp(t2, l5, l7);

    return lerp(t3, l1, l5);
}

/* ---- cubiomes: sampleDoublePerlin ----
   1.18 的八度数固定为 shift=3, continentalness=9（host 侧已校验），
   写成编译期常量后编译器可以把八度循环完全展开、指令级并行明显更好 */
#define OCT_SHIFT 3
#define OCT_CONT  9

static double sampleOctave(__constant const uchar *permTab,
                           __constant const double *metaTab,
                           int base, int cnt, double x, double y, double z)
{
    double v = 0.0;
    #pragma unroll
    for (int k = 0; k < cnt; k++)
    {
        __constant const double *m = metaTab + (base + k) * 8;
        double lf = m[4];
        double amp = m[3];
        double pv = samplePerlin(permTab + (base + k) * 257, m,
                                 x * lf, y * lf, z * lf);
        v += amp * pv;
    }
    return v;
}

static double sampleDoublePerlin(__constant const uchar *permTab,
                                 __constant const double *metaTab,
                                 __constant const double *dpnAmp,
                                 int dpn, double x, double y, double z)
{
    const double f = 337.0 / 331.0;
    int baseA = (dpn * 2 + 0) * MAXOCT;
    int baseB = (dpn * 2 + 1) * MAXOCT;
    int cnt = (dpn == 0) ? OCT_SHIFT : OCT_CONT;
    double v = 0.0;
    v += sampleOctave(permTab, metaTab, baseA, cnt, x, y, z);
    v += sampleOctave(permTab, metaTab, baseB, cnt, x * f, y * f, z * f);
    return v * dpnAmp[dpn];
}

/* ---- 主 kernel：每个工作项 = 一个 4x4 方块格 ---- */
__kernel void mushroom_mask(
    __constant const uchar *permTab,
    __constant const double *metaTab,
    __constant const double *dpnAmp,
    const ulong sha,
    const int x0,
    const int z0,
    const int n,
    const int use_voronoi,
    __global uchar *out)
{
    int i = get_global_id(0);
    int j = get_global_id(1);
    if (i >= n || j >= n)
        return;

    int x = x0 + 4 * i;
    int z = z0 + 4 * j;

    int x4 = x, z4 = z;
    if (use_voronoi)
        voronoi_xz(sha, x, 63, z, &x4, &z4);

    /* sampleBiomeNoise: px/pz 带局部偏移，然后取 continentalness
       注意 cubiomes 的 pz 偏移是对 (z, x, 0) 采样的（y 参数 = x） */
    double sx = sampleDoublePerlin(permTab, metaTab, dpnAmp, 0, (double)x4, 0.0, (double)z4);
    double sz = sampleDoublePerlin(permTab, metaTab, dpnAmp, 0, (double)z4, (double)x4, 0.0);
    double px = (double)x4 + sx * 4.0;
    double pz = (double)z4 + sz * 4.0;

    double c = sampleDoublePerlin(permTab, metaTab, dpnAmp, 1, px, 0.0, pz);

    long np2 = (long)(10000.0f * (float)c);   /* 与 cubiomes 的 (int64_t)(10000.0F*c) 一致 */
    /* 树里 mushroom_fields 的 continentalness 区间是 [-12000,-10500]，deep_ocean 是
       [-10500,-4550]；恰好等于 -10500 时谁赢取决于其余参数，属于极少数情况（<1e-4），
       这里标记为 2，由 host 用 cubiomes 精确判定 */
    out[(long)j * n + i] = (np2 < -10500) ? (uchar)1 : (np2 == -10500) ? (uchar)2 : (uchar)0;
}

/* ---- 精扫 kernel：每个工作项 = 一个 step x step 方块格（step = 4/8/16/32）----
   仅供 --coarse 模式的精扫阶段使用；精确全窗模式仍走上面 4 格版本的 mushroom_mask，
   数学完全相同，只是取样步长由参数 step 决定 */
__kernel void mushroom_mask_step(
    __constant const uchar *permTab,
    __constant const double *metaTab,
    __constant const double *dpnAmp,
    const ulong sha,
    const int x0,
    const int z0,
    const int n,
    const int use_voronoi,
    const int step,
    __global uchar *out)
{
    int i = get_global_id(0);
    int j = get_global_id(1);
    if (i >= n || j >= n)
        return;

    int x = x0 + step * i;
    int z = z0 + step * j;

    int x4 = x, z4 = z;
    if (use_voronoi)
        voronoi_xz(sha, x, 63, z, &x4, &z4);

    double sx = sampleDoublePerlin(permTab, metaTab, dpnAmp, 0, (double)x4, 0.0, (double)z4);
    double sz = sampleDoublePerlin(permTab, metaTab, dpnAmp, 0, (double)z4, (double)x4, 0.0);
    double px = (double)x4 + sx * 4.0;
    double pz = (double)z4 + sz * 4.0;

    double c = sampleDoublePerlin(permTab, metaTab, dpnAmp, 1, px, 0.0, pz);

    long np2 = (long)(10000.0f * (float)c);
    out[(long)j * n + i] = (np2 < -10500) ? (uchar)1 : (np2 == -10500) ? (uchar)2 : (uchar)0;
}

/* ---- 粗筛 kernel：每个工作项 = 一个粗格（步长 step 方块），只输出 C<=阈值的标记 ----
   每 tile 输出 tile*tile 字节，host 逐块读回后立即回收，显存与总窗口无关 */
__kernel void coarse_probe(
    __constant const uchar *permTab,
    __constant const double *metaTab,
    __constant const double *dpnAmp,
    const ulong sha,
    const int x0,
    const int z0,
    const int step,
    const int tile,
    const int i0,
    const int j0,
    const int nx,
    const int ny,
    const int npThresh,
    __global uchar *out,
    __global uchar *outQ)
{
    int a = get_global_id(0);
    int b = get_global_id(1);
    if (a >= tile || b >= tile)
        return;
    long idx = (long)b * tile + a;
    if (a >= nx || b >= ny)
    {
        out[idx] = 0;
        outQ[idx] = 0;
        return;
    }

    int x = x0 + (i0 + a) * step;
    int z = z0 + (j0 + b) * step;

    int x4, z4;
    voronoi_xz(sha, x, 63, z, &x4, &z4);

    double sx = sampleDoublePerlin(permTab, metaTab, dpnAmp, 0, (double)x4, 0.0, (double)z4);
    double sz = sampleDoublePerlin(permTab, metaTab, dpnAmp, 0, (double)z4, (double)x4, 0.0);
    double px = (double)x4 + sx * 4.0;
    double pz = (double)z4 + sz * 4.0;
    double c = sampleDoublePerlin(permTab, metaTab, dpnAmp, 1, px, 0.0, pz);

    long np2 = (long)(10000.0f * (float)c);
    out[idx] = (np2 <= npThresh) ? (uchar)1 : (uchar)0;
    int q = (int)round((-(double)np2 - 9500.0) * 0.04);
    outQ[idx] = (uchar)((q < 0) ? 0 : ((q > 255) ? 255 : q));
}

/* =====================================================================
   fp32 快算路径（粗筛用）

   思路：90% 的浮点预算花在 fp64 上，而这块卡 fp64 只有 fp32 的 1/64 吞吐。
   把「插值」整体降到 fp32，只把「晶格归约」用 double-float 精确做，结果与
   double 版的偏差约 1e-6；离判定阈值（10000*C = -9500）在 band 以内的格子
   标成 2，交给 coarse_fix_f64 用原 double 实现逐点复算 —— 掩码与 fp64 版逐位一致。

   关键事实（由 dump_noise 的噪声表验证）：每个八度的 lacunarity 都是 2 的整数
   次幂（continentalness 为 2^-9..2^-1，shift 为 2^-1..2^-3），所以 x*lf 是精确
   缩放，不会引入误差；坐标里唯一的舍入点是与偏移 a 相加，用 two_sum 把舍入
   残差保留成第二个 float（hi/lo），小数部分即可精确到 ~1e-7。

   metaF 每项 11 个 float：
     [0]=h2 [1]=a [2]=c [3]=amp [4]=lac [5]=d2 [6]=t2 [7]=b
     [8]=c 的小数部分 [9]=floor(c) [10]=c 的 smoothstep(t3)
   其中 [5][6][0] 是 y=0 时的常量分支（cubiomes samplePerlin 的 d2==0 快路径），
   [8][9][10] 是第三次采样里 d3 = 0*lf + c 的常量归约结果。
   ===================================================================== */

static inline float sc_f(float u)
{
    return u * u * u * (u * (u * 6.0f - 15.0f) + 10.0f);
}

static inline void two_sum_f(float a, float b, float *s, float *e)
{
    float t = a + b;
    float z = t - a;
    *s = t;
    *e = (a - (t - z)) + (b - z);
}

/* 坐标归约：hi0+lo0 是「整数坐标」（精确的 double-float），再乘 f（可能是
   337/331，用 fh+fl 表示）与 lf，最后加偏移 a，得到 (frac, cell)。
   等价于 double 版的 i = floor(X*f*lf + a); frac = X*f*lf + a - i */
static inline void reduce_f(float hi0, float lo0, float fh, float fl, float lf,
                            float a, float *u, int *cell)
{
    float hi, lo;
    if (fh == 1.0f && fl == 0.0f)
    {
        hi = hi0;
        lo = lo0;
    }
    else
    {
        hi = hi0 * fh;
        lo = fma(hi0, fh, -hi) + hi0 * fl + lo0 * fh;
    }
    hi *= lf;
    lo *= lf;

    float s, e;
    two_sum_f(a, hi, &s, &e);
    float nf = floor(s);
    float uu = s - nf;              /* 精确：s 与 nf 同阶 */
    uu += e + lo;
    if (uu >= 1.0f)      { uu -= 1.0f; nf += 1.0f; }
    else if (uu < 0.0f)  { uu += 1.0f; nf -= 1.0f; }
    *u = uu;
    *cell = (int)nf;
}

static inline void reduce_i(int X, float fh, float fl, float lf, float a,
                            float *u, int *cell)
{
    float xh = (float)X;
    reduce_f(xh, (float)(X - (int)xh), fh, fl, lf, a, u, cell);
}

/* cubiomes indexedLerp 的 16 个分支全部等价于「取三坐标里的两个，各自带 ±1 符号」：
     0..11 : pair = idx>>2（ab / ac / bc），符号来自 idx&1、idx&2
     12..15: pair = idx&1 ? bc : ab，符号同样来自 idx&1、idx&2；只有 14 号整体取负
   展开成无分支形式后编译器不再为 16 路 switch 生成选择链，实测快 5 倍以上；
   系数只有 ±1，乘法是精确的，结果与 switch 版本逐位相同。 */
static inline float ilerp_f(uchar idx, float a, float b, float c)
{
    int i = idx & 0xf;
    int p = i >> 2;
    if (p == 3)
        p = (i & 1) ? 2 : 0;
    int lo = i & 3;
    float x = (p == 2) ? b : a;          /* pair 的第一个 */
    float y = (p == 0) ? b : c;          /* pair 的第二个 */
    float s0 = (lo & 1) ? -1.0f : 1.0f;
    float s1 = (lo & 2) ? -1.0f : 1.0f;
    float r = fma(s0, x, s1 * y);
    return (i == 14) ? -r : r;
}

static inline float lerp_f(float part, float from, float to)
{
    return from + part * (to - from);
}

/* 与 cubiomes samplePerlin 的插值部分一一对应（d 均为小数部分，t 为 smoothstep） */
static inline float perlin_core(PERMSPACE const uchar *perm,
                                float d1, uchar h1, float d2, uchar h2, float d3, uchar h3,
                                float t1, float t2, float t3)
{
    uchar v1a = perm[h1] + h2;
    uchar v1b = perm[h1 + 1] + h2;

    uchar v2a = perm[v1a], v2b = perm[v1a + 1];
    uchar v3a = perm[v1b], v3b = perm[v1b + 1];
    v2a += h3; v2b += h3;
    v3a += h3; v3b += h3;

    uchar v4a = perm[v2a], v4b = perm[v2a + 1];
    uchar v5a = perm[v2b], v5b = perm[v2b + 1];
    uchar v6a = perm[v3a], v6b = perm[v3a + 1];
    uchar v7a = perm[v3b], v7b = perm[v3b + 1];

    float l1 = ilerp_f(v4a, d1,        d2,        d3);
    float l5 = ilerp_f(v4b, d1,        d2,        d3 - 1.0f);
    float l2 = ilerp_f(v6a, d1 - 1.0f, d2,        d3);
    float l6 = ilerp_f(v6b, d1 - 1.0f, d2,        d3 - 1.0f);
    float l3 = ilerp_f(v5a, d1,        d2 - 1.0f, d3);
    float l7 = ilerp_f(v5b, d1,        d2 - 1.0f, d3 - 1.0f);
    float l4 = ilerp_f(v7a, d1 - 1.0f, d2 - 1.0f, d3);
    float l8 = ilerp_f(v7b, d1 - 1.0f, d2 - 1.0f, d3 - 1.0f);

    l1 = lerp_f(t1, l1, l2);
    l3 = lerp_f(t1, l3, l4);
    l5 = lerp_f(t1, l5, l6);
    l7 = lerp_f(t1, l7, l8);

    l1 = lerp_f(t2, l1, l3);
    l5 = lerp_f(t2, l5, l7);

    return lerp_f(t3, l1, l5);
}

/* y == 0 的八度：d2/h2/t2 都是该八度的常量（对应 samplePerlin 的 d2==0 分支） */
static inline float oct_y0(PERMSPACE const uchar *perm, __constant const float *m,
                           int X, int Z, float fh, float fl)
{
    float lf = m[4];
    float u1, u3;
    int h1, h3;
    reduce_i(X, fh, fl, lf, m[1], &u1, &h1);
    reduce_i(Z, fh, fl, lf, m[2], &u3, &h3);
    return m[3] * perlin_core(perm, u1, (uchar)h1, m[5], (uchar)(int)m[0], u3, (uchar)h3,
                              sc_f(u1), m[6], sc_f(u3));
}

/* 采样 (X, X, 0) 形式的八度：d2 来自整数坐标 X（走完整 hash 分支），d3 是常量 c */
static inline float oct_zx(PERMSPACE const uchar *perm, __constant const float *m,
                           int X, int Z, float fh, float fl)
{
    float lf = m[4];
    float u1, u2;
    int h1, h2;
    reduce_i(Z, fh, fl, lf, m[1], &u1, &h1);
    reduce_i(X, fh, fl, lf, m[7], &u2, &h2);          /* 偏移是 b = h2 + d2 */
    return m[3] * perlin_core(perm, u1, (uchar)h1, u2, (uchar)h2, m[8], (uchar)(int)m[9],
                              sc_f(u1), sc_f(u2), m[10]);
}

/* 2D（y=0）八度，坐标是 double-float 的 px/pz */
static inline float oct_px(PERMSPACE const uchar *perm, __constant const float *m,
                           float pxh, float pxl, float pzh, float pzl, float fh, float fl)
{
    float lf = m[4];
    float u1, u3;
    int h1, h3;
    reduce_f(pxh, pxl, fh, fl, lf, m[1], &u1, &h1);
    reduce_f(pzh, pzl, fh, fl, lf, m[2], &u3, &h3);
    return m[3] * perlin_core(perm, u1, (uchar)h1, m[5], (uchar)(int)m[0], u3, (uchar)h3,
                              sc_f(u1), m[6], sc_f(u3));
}

/* DPNSHIFT：3 个八度 × 2 组，采样 (X,0,Z) = 1，采样 (Z,X,0) = 2
   第二组坐标乘 337/331（fh+fl 表示），与 double 版一致 */
static inline float shift_at(PERMSPACE const uchar *perm, __constant const float *mf,
                             int X, int Z, int transposed, float fmh, float fml)
{
    float v = 0.0f;
    #pragma unroll
    for (int set = 0; set < 2; set++)
    {
        int base = set * MAXOCT;
        float fh = (set == 0) ? 1.0f : fmh;
        float fl = (set == 0) ? 0.0f : fml;
        #pragma unroll
        for (int k = 0; k < 3; k++)
        {
            __constant const float *m = mf + (base + k) * 11;
            PERMSPACE const uchar *p = perm + (base + k) * 257;
            v += transposed ? oct_zx(p, m, X, Z, fh, fl)
                            : oct_y0(p, m, X, Z, fh, fl);
        }
    }
    return v * 1.25f;    /* shift 的 dpnAmp 固定为 1.25，见 host 侧校验 */
}

/* DPNCONT：9 个八度 × 2 组，第二组坐标乘 337/331。
   boundK[j] = 「第 j..8 个八度（两组合计、含 dpnAmp、|perlin| <= 2）」能贡献的最大幅度
   （单位 10000*C）。部分和一旦离开阈值带就提前结束：
     state = 1  确定低（真值 < npThresh）
     state = 2  确定不低（真值 > npThresh）
     state = 0  未定（交给 fp64 复核）
   低值格只占 0.6%，绝大多数采样点在第 4~5 个八度就能判掉，省掉后面一半的哈希查表。 */
static inline float cont_at(PERMSPACE const uchar *perm, __constant const float *mf,
                            __constant const float *boundK,
                            float amp, float fh, float fl,
                            float pxh, float pxl, float pzh, float pzl,
                            float loP, float hiP, int *state)
{
    float v = 0.0f;
    #pragma unroll
    for (int k = 0; k < 9; k++)
    {
        #pragma unroll
        for (int set = 0; set < 2; set++)
        {
            int base = (2 + set) * MAXOCT + k;
            float sfh = (set == 0) ? 1.0f : fh;
            float sfl = (set == 0) ? 0.0f : fl;
            v += oct_px(perm + base * 257, mf + base * 11, pxh, pxl, pzh, pzl, sfh, sfl);
        }
        if (k >= 3 && k < 8)
        {
            float vs = v * amp;
            float vv = 10000.0f * vs;          /* 与 boundK/loP/hiP 同单位（10000*C） */
            float bk = boundK[k + 1];
            if (vv + bk <= loP) { *state = 1; return vs; }
            if (vv - bk >= hiP) { *state = 2; return vs; }
        }
    }
    *state = 0;
    return v * amp;
}

/* fp32 粗筛：把「低值格」和「band 内待复核格」的编号用原子计数压进紧凑数组，
   省掉每 tile 回拷 1MB 掩码 + 主机 np.nonzero（窗口大时这是仅次于 kernel 的开销）。
   id 打包成 (b << 16) | a（tile 内行列号，tile <= 65536） */
#define PACK_ID(a, b) (((uint)(b) << 16) | (uint)(a))

__kernel void coarse_probe_f32(
    __constant const uchar *permG,
    __constant const float *metaF,
    __constant const float *boundK,
    const float contAmp,
    const float fmulH,
    const float fmulL,
    const ulong sha,
    const int x0,
    const int z0,
    const int step,
    const int tile,
    const int i0,
    const int j0,
    const int nx,
    const int ny,
    const float npThresh,
    const float band,
    const int use_voronoi,
    __global uint2 *lowOut,
    __global uint *uncOut,
    __global uint *counts)
{
PERM_PREP

    int a = get_global_id(0);
    int b = get_global_id(1);
    if (a >= nx || b >= ny)
        return;

    int x = x0 + (i0 + a) * step;
    int z = z0 + (j0 + b) * step;

    int x4 = x, z4 = z;
    if (use_voronoi)
        voronoi_xz(sha, x, 63, z, &x4, &z4);

    float sx = shift_at(perm, metaF, x4, z4, 0, fmulH, fmulL);
    float sz = shift_at(perm, metaF, x4, z4, 1, fmulH, fmulL);

    float xh = (float)x4;
    float pxh, pxl, pzh, pzl;
    two_sum_f(xh, (float)(x4 - (int)xh) + 4.0f * sx, &pxh, &pxl);
    float zh = (float)z4;
    two_sum_f(zh, (float)(z4 - (int)zh) + 4.0f * sz, &pzh, &pzl);

    int state;
    /* 早退判据比 band 再放宽一个 band，留足 fp32 累加误差余量 */
    float c = cont_at(perm, metaF, boundK, contAmp, fmulH, fmulL,
                      pxh, pxl, pzh, pzl, npThresh - 2.0f * band, npThresh + 2.0f * band,
                      &state);

    float v = 10000.0f * c;
    if (state == 0)
        state = (v < npThresh - band) ? 1 : ((v > npThresh + band) ? 2 : 0);

    if (state == 1)
    {
        /* 顺便把 10000*C 量化成 1 字节（步长 0.0025，即 q = (-v-9500)/25）：
           主机只用它统计「带内格」[-1.25,-1.00] 的占比（输出用），
           候选排序仍是按全部低值格，不参与筛选 */
        int q = (int)round((-v - 9500.0f) * 0.04f);
        q = (q < 0) ? 0 : ((q > 255) ? 255 : q);
        uint k = atomic_inc(&counts[0]);
        lowOut[k] = (uint2)(PACK_ID(a, b), (uint)q);
    }
    else if (state == 0)
    {
        uint k = atomic_inc(&counts[1]);
        uncOut[k] = PACK_ID(a, b);
    }
}

/* 复核：对 fp32 标成 2 的格子用原 double 实现逐点复算（与 fp64 版逐位一致）。
   threeWay = 0：np2 <= npThresh -> 1（粗筛口径）
   threeWay = 1：np2 < npThresh -> 1、np2 == npThresh -> 2、否则 0（精扫口径，
                 == 的格子留给 resolve_ties 用 cubiomes 判定） */
__kernel void coarse_fix_f64(
    __constant const uchar *permTab,
    __constant const double *metaTab,
    __constant const double *dpnAmp,
    const ulong sha,
    const int x0,
    const int z0,
    const int step,
    const int n,
    const int count,
    const int npThresh,
    const int use_voronoi,
    const int threeWay,
    __global const uint *idxs,
    __global uchar *out)
{
    int k = get_global_id(0);
    if (k >= count)
        return;

    uint id = idxs[k];
    int i = (int)(id % (uint)n);
    int j = (int)(id / (uint)n);

    int x = x0 + i * step;
    int z = z0 + j * step;

    int x4 = x, z4 = z;
    if (use_voronoi)
        voronoi_xz(sha, x, 63, z, &x4, &z4);

    double sx = sampleDoublePerlin(permTab, metaTab, dpnAmp, 0, (double)x4, 0.0, (double)z4);
    double sz = sampleDoublePerlin(permTab, metaTab, dpnAmp, 0, (double)z4, (double)x4, 0.0);
    double px = (double)x4 + sx * 4.0;
    double pz = (double)z4 + sz * 4.0;
    double c = sampleDoublePerlin(permTab, metaTab, dpnAmp, 1, px, 0.0, pz);

    long np2 = (long)(10000.0f * (float)c);
    if (threeWay)
        out[k] = (np2 < npThresh) ? (uchar)1 : (np2 == npThresh) ? (uchar)2 : (uchar)0;
    else
        out[k] = (np2 <= npThresh) ? (uchar)1 : (uchar)0;
}

/* 复核采样：对任意方块坐标点采样 continentalness，写回 0（不低）或 256+q。
   host 用它把候选连通块周围按更细的步长重采一遍，得到接近真实面积的打分。
   q 与 coarse_probe_f32 同口径：q = clamp(round((-10000*C-9500)/25), 0, 255) */
__kernel void coarse_points_f32(
    __constant const uchar *permG,
    __constant const float *metaF,
    __constant const float *boundK,
    const float contAmp,
    const float fmulH,
    const float fmulL,
    const ulong sha,
    const int use_voronoi,
    const int npThresh,
    const float band,
    const int count,
    __global const int2 *pts,
    __global ushort *out)
{
PERM_PREP

    int k = get_global_id(0);
    if (k >= count)
        return;

    int x = pts[k].x;
    int z = pts[k].y;

    int x4 = x, z4 = z;
    if (use_voronoi)
        voronoi_xz(sha, x, 63, z, &x4, &z4);

    float sx = shift_at(perm, metaF, x4, z4, 0, fmulH, fmulL);
    float sz = shift_at(perm, metaF, x4, z4, 1, fmulH, fmulL);

    float xh = (float)x4;
    float zh = (float)z4;
    float pxh, pxl, pzh, pzl;
    two_sum_f(xh, (float)(x4 - (int)xh) + 4.0f * sx, &pxh, &pxl);
    two_sum_f(zh, (float)(z4 - (int)zh) + 4.0f * sz, &pzh, &pzl);

    int state;
    float c = cont_at(perm, metaF, boundK, contAmp, fmulH, fmulL,
                      pxh, pxl, pzh, pzl, (float)npThresh - 2.0f * band,
                      (float)npThresh + 2.0f * band, &state);

    float v = 10000.0f * c;
    if (state == 0)
        state = (v < (float)npThresh) ? 1 : 2;
    if (state != 1)
    {
        out[k] = (ushort)0;
        return;
    }
    int q = (int)round((-v - 9500.0f) * 0.04f);
    q = (q < 0) ? 0 : ((q > 255) ? 255 : q);
    out[k] = (ushort)(256 + q);
}

/* 诊断：把 10000*C 的 fp32 与 fp64 值都写出来，用于标定 band（--dump-diff） */
__kernel void probe_cmp(
    __constant const uchar *permG,
    __constant const float *metaF,
    __constant const float *boundK,
    __constant const uchar *permTab,
    __constant const double *metaTab,
    __constant const double *dpnAmp,
    const float contAmp,
    const float fmulH,
    const float fmulL,
    const ulong sha,
    const int x0,
    const int z0,
    const int step,
    const int tile,
    const int i0,
    const int j0,
    const int nx,
    const int ny,
    __global float *out32,
    __global float *out64)
{
PERM_PREP

    int a = get_global_id(0);
    int b = get_global_id(1);
    if (a >= tile || b >= tile)
        return;
    long idx = (long)b * tile + a;
    if (a >= nx || b >= ny)
        return;

    int x = x0 + (i0 + a) * step;
    int z = z0 + (j0 + b) * step;

    int x4, z4;
    voronoi_xz(sha, x, 63, z, &x4, &z4);

    if (out64)
    {
        double sx = sampleDoublePerlin(permTab, metaTab, dpnAmp, 0, (double)x4, 0.0, (double)z4);
        double sz = sampleDoublePerlin(permTab, metaTab, dpnAmp, 0, (double)z4, (double)x4, 0.0);
        double px = (double)x4 + sx * 4.0;
        double pz = (double)z4 + sz * 4.0;
        double c = sampleDoublePerlin(permTab, metaTab, dpnAmp, 1, px, 0.0, pz);
        out64[idx] = 10000.0f * (float)c;
    }
    if (out32)
    {
        int state;
        float sx = shift_at(perm, metaF, x4, z4, 0, fmulH, fmulL);
        float sz = shift_at(perm, metaF, x4, z4, 1, fmulH, fmulL);
        float xh = (float)x4, zh = (float)z4;
        float pxh, pxl, pzh, pzl;
        two_sum_f(xh, (float)(x4 - (int)xh) + 4.0f * sx, &pxh, &pxl);
        two_sum_f(zh, (float)(z4 - (int)zh) + 4.0f * sz, &pzh, &pzl);
        float c = cont_at(perm, metaF, boundK, contAmp, fmulH, fmulL,
                          pxh, pxl, pzh, pzl, -1e9f, 1e9f, &state);
        out32[idx] = 10000.0f * c;
    }
}
"""


# ------------------------------------------------------------------ 内核源码模板

def kernel_source(perm_local=True):
    """把源码里的 PERMSPACE / PERM_PREP 占位符替换成具体实现。

    perm 表有 9252 字节：放在 __constant 时，warp 内分散寻址会被串行化（很慢）；
    放到 __local 后每个工作组自己拷一份（几百字节/线程），寻址走 local 通道。"""
    if perm_local:
        prep = """    __local uchar perm_buf[4 * MAXOCT * 257];
    {
        int lid = get_local_id(1) * get_local_size(0) + get_local_id(0);
        int lszz = get_local_size(0) * get_local_size(1);
        for (int t = lid; t < 4 * MAXOCT * 257; t += lszz)
            perm_buf[t] = permG[t];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    PERMSPACE const uchar *perm = perm_buf;"""
    else:
        prep = "    PERMSPACE const uchar *perm = permG;"
    src = KERNEL_SRC.replace("PERM_PREP", prep)
    return src.replace("PERMSPACE", "__local" if perm_local else "__constant")


def fp32_meta(meta_double):
    """double 噪声表 -> kernel 用的 11-float/项 fp32 表（布局见内核注释）"""
    m = meta_double.reshape(2, 2, MAXOCT, 8)
    out = np.zeros((2, 2, MAXOCT, 11), dtype=np.float32)
    out[:, :, :, 0:8] = m
    c = m[:, :, :, 2]
    fl = np.floor(c)
    frac = c - fl
    u = frac
    out[:, :, :, 8] = frac
    out[:, :, :, 9] = fl
    out[:, :, :, 10] = u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
    return np.ascontiguousarray(out.reshape(-1))


# ------------------------------------------------------------------ 连通域 (CPU)

def find_islands(mask, n, cell=4):
    """行程(run) + 并查集求四邻域连通块，返回 [(area_blocks^2, minI, minJ, maxI, maxJ)] 降序。
    cell = 每格边长（方块），面积 = 格数 * cell^2；精确模式 cell=4。"""
    padded = np.zeros((n, n + 2), dtype=np.int8)
    padded[:, 1:-1] = (mask.reshape(n, n) != 0)
    d = np.diff(padded, axis=1)
    sr, sc = np.nonzero(d == 1)
    er, ec = np.nonzero(d == -1)
    R = sr.size
    if R == 0:
        return []

    rows = sr.astype(np.int64)
    c0 = sc.astype(np.int64)
    c1 = ec.astype(np.int64)

    parent = list(range(R))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    row_start = np.searchsorted(rows, np.arange(n + 1, dtype=np.int64))
    for j in range(1, n):
        a = int(row_start[j - 1]); aend = int(row_start[j])
        b = int(row_start[j]);     bend = int(row_start[j + 1])
        while a < aend and b < bend:
            if min(c1[a], c1[b]) > max(c0[a], c0[b]):
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra
            if c1[a] < c1[b]:
                a += 1
            else:
                b += 1

    roots = np.fromiter((find(k) for k in range(R)), dtype=np.int64, count=R)
    areas = np.bincount(roots, weights=(c1 - c0).astype(np.float64), minlength=R)

    big = np.int64(1 << 40)
    minI = np.full(R, big, dtype=np.int64)
    maxI = np.full(R, -big, dtype=np.int64)
    minJ = np.full(R, big, dtype=np.int64)
    maxJ = np.full(R, -big, dtype=np.int64)
    np.minimum.at(minI, roots, c0)
    np.maximum.at(maxI, roots, c1 - 1)
    np.minimum.at(minJ, roots, rows)
    np.maximum.at(maxJ, roots, rows)

    out = []
    for r in np.unique(roots):
        out.append((int(round(areas[r])) * cell * cell, int(minI[r]), int(minJ[r]),
                    int(maxI[r]), int(maxJ[r])))
    out.sort(key=lambda t: -t[0])
    return out


def mask_bytes(mask_file, n):
    with open(mask_file, "rb") as f:
        while True:
            b = f.read(1)
            if not b or b == b"\n":
                break
        return f.read(n * n)


MUSHROOM_FIELDS = 14


def resolve_ties(seed, mask, n, x0, z0, step=4):
    """把 kernel 标记为 2（c 恰好等于 -1.05）的格子用 cubiomes 精确判定。

    step=4 时按该格采样点坐标 x0+4i 判定（与精确模式一致）；step>4 时该格代表
    step x step 方块，改用格中心坐标 x0+step*i+(step-1)//2 判定 —— 这是近似。"""
    return resolve_ties_batch(seed, [(mask, np.nonzero(mask == 2)[0], x0, z0, n)], step)


def resolve_ties_batch(seed, items, step=4):
    """批量版 resolve_ties：items = [(mask, tie_idx, x0, z0, n), ...]。

    每个窗口单独起一次 dump_noise.exe 约 12ms（几乎全是进程启动），窗口多时
    合并成一次调用能省掉大部分开销。"""
    off = 0 if step <= 4 else (step - 1) // 2
    coords = []
    for (_mask, idx, x0, z0, n) in items:
        for k in idx:
            coords.append((x0 + step * int(k % n) + off, z0 + step * int(k // n) + off))
    if not coords:
        return 0
    ids = []
    for s in range(0, len(coords), 500):
        chunk = coords[s:s + 500]
        argv = [DUMP_EXE, str(seed), "probe"]
        for (px, pz) in chunk:
            argv += [str(px), str(pz)]
        res = subprocess.run(argv, capture_output=True, text=True, check=True)
        got = re.findall(r"getBiomeAt=(-?\d+)", res.stdout)
        if len(got) != len(chunk):
            raise RuntimeError("probe parse failure")
        ids += [int(v) for v in got]
    q = 0
    total = 0
    for (mask, idx, _x0, _z0, _n) in items:
        m = int(idx.size)
        if not m:
            continue
        mask[idx] = np.array([1 if b == MUSHROOM_FIELDS else 0 for b in ids[q:q + m]],
                             dtype=np.uint8)
        q += m
        total += m
    return total


# ------------------------------------------------------------- 窗口 / 几何 / 粗筛连通域

WORLD_BORDER = 29999984          # MC 世界方块边界 ±29,999,984
REFINE_MAX_SIDE = 32768          # 单个精扫窗口的最长边（方块），防止 bbox 过大时爆显存
REFINE_AUTO_K = 3000000          # 自动候选数：每个精扫候选约对应这么多粗格
REFINE_K_MAX = 1024              # 自动候选数的上限
# 粗筛后的细一级复核：对低值粗格最密的 RERANK_N 个 8x8 块，用 RERANK_FINE 步长、
# RERANK_SIDE 见方的窗口重采样，按估计的真实面积取前 RERANK_K2 个窗口追加进精扫
RERANK_N = 4096
RERANK_K2 = 24
RERANK_FINE = 256
RERANK_SIDE = 16384
# kernel 把低值格的 10000*C 量化成 q=(int)round((-10000*C-9500)/25)，带内区间
# [-1.25,-1.00] 对应 q ∈ [20,120]。注意 C < -1.25 同样是蘑菇岛，所以这只用来
# 统计输出里的「带内格占比」，不参与候选筛选
Q_BAND_LO = 20
Q_BAND_HI = 120
_border_warned = [False]


def centered_window(cx, cz, radius, quiet=False):
    """与 Java 版完全一致: size = (radius*2) & ~3, x0 = cx - size//2。

    若窗口越出世界边界 ±29,999,984，打印一次警告并把窗口裁进边界内（仍按 4 对齐）。"""
    size = (radius * 2) & ~3
    if size < 4:
        size = 4
    x0 = cx - size // 2
    z0 = cz - size // 2
    x1 = x0 + size - 1
    z1 = z0 + size - 1
    lo, hi = -WORLD_BORDER, WORLD_BORDER
    if x0 < lo or x1 > hi or z0 < lo or z1 > hi:
        if not quiet and not _border_warned[0]:
            _border_warned[0] = True
            print("WARNING: window x %d..%d z %d..%d exceeds world border +/-%d -> clipping"
                  % (x0, x1, z0, z1, WORLD_BORDER), flush=True)
        x0 = max(x0, lo)
        z0 = max(z0, lo)
        x1 = min(x1, hi)
        z1 = min(z1, hi)
        x0 = (x0 // 4) * 4
        z0 = (z0 // 4) * 4
        size = (min(x1 - x0 + 1, z1 - z0 + 1) // 4) * 4
        if size < 4:
            size = 4
    return x0, z0, size


def abs_islands(x0, z0, islands, cell=4):
    """(area, minI, minJ, maxI, maxJ) 的格索引 -> (area, bx0, bx1, bz0, bz1) 方块坐标"""
    out = []
    for area, minI, minJ, maxI, maxJ in islands:
        out.append((area, x0 + minI * cell, x0 + maxI * cell + cell - 1,
                    z0 + minJ * cell, z0 + maxJ * cell + cell - 1))
    return out


def label_coarse(ii, jj, stride, iso_need=0, w=None):
    """粗格（稀疏坐标列表）上的四邻域连通域。

    ii/jj 为粗格索引，key = ii*stride + jj（stride > 最大 jj 即可保证不串行）。
    只把「有邻居」的格子送进并查集；低值格很稀疏（约 0.6%），绝大多数是孤立格，
    直接作为单格连通块，代价只与低值格数量成正比，与窗口面积无关。

    w 为每个格子的权重（默认全 1）。连通性仍按全部格子算（深海格负责把岛周围的
    采样点连成一块），但打分用权重和 —— 用来实现「区间内格数」打分。

    返回 (comps, n_comp, iso_pick)：
      comps    = (minI, maxI, minJ, maxJ, cells, wsum) 只含「多格」连通块，
                 顺序与旧实现一致（cells 降序，同 cells 按组内最小 key 升序）
      n_comp   = 连通块总数（含孤立格）
      iso_pick = 前 iso_need 个孤立格的 (i, j, w)（按 key 升序；多格块不足时才用）"""
    z = np.zeros(0, dtype=np.int64)
    n = int(ii.size)
    if n == 0:
        return ((z, z.copy(), z.copy(), z.copy(), z.copy(), z.copy()), 0,
                (z, z.copy(), z.copy()))
    # key 只在排序/查找里用；能塞进 uint32 就用 uint32（基数排序少一半遍数）
    imax = int(ii.max())
    jmax = int(jj.max())
    tmax = max(imax, jmax) + 2
    dt = np.uint32 if (tmax * tmax < (1 << 32)) else np.int64
    ds = dt(stride)
    ds2 = dt(max(stride, tmax))               # 转置键的 stride（不小于 i 的最大值）
    keys = ii.astype(dt) * ds + jj.astype(dt)
    # 带权（w=1）的格单独排一份 key，后面用二分判断每个连通块里有几个带权格
    if w is None:
        kw = None
    else:
        wm = np.asarray(w).astype(bool)
        kw = np.sort(keys[wm]) if wm.any() else np.zeros(0, dt)
        del wm
    keys_s = np.sort(keys)                     # key 唯一，不需要稳定排序
    del keys

    def _members(keys_):
        if kw is None:
            return np.ones(keys_.size, dtype=bool)
        if kw.size == 0:
            return np.zeros(keys_.size, dtype=bool)
        posw = np.searchsorted(kw, keys_)
        ok = posw < kw.size
        p2 = np.where(ok, posw, 0)
        return ok & (kw[p2] == keys_)

    # ---- 四邻域边：key 唯一且有序，所以「右邻存在」等价于「排序后紧邻且差 1」
    #      竖直方向对转置键 kt = j*ds2 + i 做同样判断（ds2 > max(nx,ny) 时不跨行）
    ea_l, eb_l = [], []
    if n > 1:
        hp = np.flatnonzero(keys_s[1:] - keys_s[:-1] == dt(1))
        if hp.size:
            ea_l.append(keys_s[hp])
            eb_l.append(keys_s[hp] + dt(1))
        kt = np.sort(jj.astype(dt) * ds2 + ii.astype(dt))
        vp = np.flatnonzero(kt[1:] - kt[:-1] == dt(1))
        if vp.size:
            k0 = kt[vp]
            k1 = k0 + dt(1)
            ea_l.append((k0 % ds2) * ds + k0 // ds2)   # 转置键还原成主键
            eb_l.append((k1 % ds2) * ds + k1 // ds2)
        del kt, hp, vp

    if not ea_l:                               # 全部孤立
        m = max(0, iso_need)
        kk = keys_s[:m].astype(np.int64)
        pi = kk // stride
        return ((z, z.copy(), z.copy(), z.copy(), z.copy(), z.copy()), n,
                (pi, kk - pi * stride, _members(kk.astype(dt)).astype(np.int64)))

    ea = np.concatenate(ea_l)
    eb = np.concatenate(eb_l)
    del ea_l, eb_l
    # ---- 端点去重（排序 + 相邻不等）
    E = np.sort(np.concatenate((ea, eb)))
    msk = np.empty(E.size, dtype=bool)
    msk[0] = True
    np.not_equal(E[1:], E[:-1], out=msk[1:])
    nodes = E[msk]
    del E, msk
    n_iso = n - int(nodes.size)
    ea_i = np.searchsorted(nodes, ea).astype(np.int32)   # 双向边（与旧实现一致）
    eb_i = np.searchsorted(nodes, eb).astype(np.int32)
    del ea, eb
    src = np.concatenate((ea_i, eb_i))
    dst = np.concatenate((eb_i, ea_i))
    del ea_i, eb_i

    lab = np.arange(nodes.size, dtype=np.int32)
    while True:
        cur = lab.copy()
        np.minimum.at(cur, src, lab[dst])
        while True:                            # 指针跳跃：log 级收敛
            nxt = cur[cur]
            if np.array_equal(nxt, cur):
                break
            cur = nxt
        if np.array_equal(cur, lab):
            break
        lab = cur
    del src, dst

    # ---- 多格连通块：按标号分组，reduceat 求 bbox / 权重和
    o2 = np.argsort(lab, kind="stable")
    lab_s = lab[o2]
    keys_c = nodes[o2]
    # 孤立格 = keys_s 里不属于 nodes 的位置；nodes 已有序，直接给出去重后的位置表
    npos = np.searchsorted(keys_s, nodes)
    w_nodes = _members(nodes).astype(np.int32)
    del lab, nodes
    starts = np.flatnonzero(np.empty(0, bool)) if lab_s.size == 0 else \
        np.concatenate((np.array([0], np.int64),
                        np.flatnonzero(lab_s[1:] != lab_s[:-1]) + 1))
    counts = np.diff(np.concatenate((starts, np.array([lab_s.size], np.int64))))
    ii_c = (keys_c // ds).astype(np.int64)
    jj_c = (keys_c - (keys_c // ds) * ds).astype(np.int64)
    minI = np.minimum.reduceat(ii_c, starts)
    maxI = np.maximum.reduceat(ii_c, starts)
    minJ = np.minimum.reduceat(jj_c, starts)
    maxJ = np.maximum.reduceat(jj_c, starts)
    wsum = np.add.reduceat(w_nodes[o2], starts).astype(np.int64)
    ordr = np.lexsort((keys_c[starts], -counts))
    comps = (minI[ordr], maxI[ordr], minJ[ordr], maxJ[ordr], counts[ordr], wsum[ordr])
    n_comp = int(counts.size) + n_iso

    # ---- 孤立格（单格块，按 key 升序）：多格块不足 topk 时补位
    pick_i = np.zeros(0, np.int64)
    pick_j = np.zeros(0, np.int64)
    pick_w = np.zeros(0, np.int64)
    if iso_need > 0 and n_iso > 0:
        got = []
        for s in range(0, n, 1 << 22):
            e = min(s + (1 << 22), n)
            lo = np.searchsorted(npos, s)
            hi = np.searchsorted(npos, e)
            m = np.ones(e - s, dtype=bool)
            if hi > lo:
                m[npos[lo:hi] - s] = False
            q = np.flatnonzero(m)
            if q.size:
                got.append(q + s)
                if sum(g.size for g in got) >= iso_need:
                    break
        pos = np.concatenate(got)[:iso_need]
        kk = keys_s[pos].astype(np.int64)
        pick_i = kk // stride
        pick_j = kk - pick_i * stride
        pick_w = _members(keys_s[pos]).astype(np.int64)
    return (comps, n_comp, (pick_i, pick_j, pick_w))


def merge_rects(rects):
    """把相互重叠的矩形合并（迭代到稳定），减少重复精扫"""
    rs = [list(r) for r in rects]
    changed = True
    while changed and len(rs) > 1:
        changed = False
        out = []
        for r in rs:
            for o in out:
                if r[0] <= o[1] and o[0] <= r[1] and r[2] <= o[3] and o[2] <= r[3]:
                    o[0] = min(o[0], r[0]); o[1] = max(o[1], r[1])
                    o[2] = min(o[2], r[2]); o[3] = max(o[3], r[3])
                    changed = True
                    break
            else:
                out.append(r)
        rs = out
    return [tuple(r) for r in rs]


def refine_window(cx, cz, side, lx, lz, step=4):
    """精扫窗口：边长 side（step 对齐），原点与主窗口同一个采样栅格（否则掩码会和
    精确模式的 4 格栅格错位），再平移进世界边界内。返回 (x0, z0, size)。"""
    w = min(((side + step - 1) // step) * step, REFINE_MAX_SIDE)
    wx0 = cx - w // 2
    wz0 = cz - w // 2
    wx0 -= (wx0 - lx) % step
    wz0 -= (wz0 - lz) % step
    if wx0 < -WORLD_BORDER:
        k = (-WORLD_BORDER - wx0 + step - 1) // step
        wx0 += step * k
        w -= step * k
    if wz0 < -WORLD_BORDER:
        k = (-WORLD_BORDER - wz0 + step - 1) // step
        wz0 += step * k
        w -= step * k
    if wx0 + w - 1 > WORLD_BORDER:
        w -= ((wx0 + w - 1 - WORLD_BORDER + step - 1) // step) * step
    if wz0 + w - 1 > WORLD_BORDER:
        w -= ((wz0 + w - 1 - WORLD_BORDER + step - 1) // step) * step
    w = max(step, (w // step) * step)
    return wx0, wz0, w


# ---------------------------------------------------------------------- 扫描核心

class Scanner:
    """一个进程内复用的 OpenCL 上下文；每次 scan() 只换种子相关的噪声表"""

    def __init__(self, no_voronoi=False, bench=1, prec="fast", band=20.0):
        platforms = cl.get_platforms()
        if not platforms:
            sys.exit("no OpenCL platform found")
        self.dev = platforms[0].get_devices()[0]
        self.ctx = cl.Context([self.dev])
        self.queue = cl.CommandQueue(self.ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
        perm_local = os.environ.get("MUSH_PERM", "local").lower() != "const"
        self.prog = cl.Program(self.ctx, kernel_source(perm_local)).build()
        self.kern = self.prog.mushroom_mask
        self.kern_step = self.prog.mushroom_mask_step
        self.kern_coarse = self.prog.coarse_probe
        self.kern_coarse_f32 = self.prog.coarse_probe_f32
        self.kern_fix = self.prog.coarse_fix_f64
        self.kern_points = self.prog.coarse_points_f32
        self.kern_cmp = self.prog.probe_cmp
        self.no_voronoi = no_voronoi
        self.bench = max(1, bench)
        self.prec = prec
        self.band = float(band)
        self.coarse_info = dict(uncertain=0, t_fix=0.0)
        self.peak_gpu = 0          # 峰值显存（字节），只统计我们自己申请的缓冲
        self.lsz = (8, 32)
        env_lsz = os.environ.get("MUSH_LSZ")
        if env_lsz:
            w, h = env_lsz.lower().split("x")
            self.lsz = (int(w), int(h))

    # ---- 种子相关：噪声表 + 显存缓冲（一次生成，多个窗口复用）----
    def seed_ctx(self, seed):
        t0 = time.perf_counter()
        noise_path = os.path.join(tempfile.gettempdir(), "mush_noise_%d.bin" % seed)
        subprocess.run([DUMP_EXE, str(seed), noise_path], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        nz = load_noise(noise_path)
        os.remove(noise_path)
        t_dump = time.perf_counter() - t0
        # kernel 里把八度数当编译期常量用（1.18 固定 shift=3, continentalness=9）
        if nz["cnts"].tolist() != [OCT_SHIFT, OCT_SHIFT, OCT_CONT, OCT_CONT]:
            sys.exit("unexpected octave counts %s" % nz["cnts"].tolist())
        # fp32 kernel 里把这两个幅度写成常量（1.18 固定值），先确认
        if abs(nz["amps"][0] - 1.25) > 1e-9 or abs(nz["amps"][1] - 1.5) > 1e-9:
            sys.exit("unexpected double-perlin amplitudes %s" % nz["amps"].tolist())
        ctx = self.ctx
        metaF = fp32_meta(nz["meta"])
        fm = 337.0 / 331.0
        fmh = float(np.float32(fm))
        # fp32 早退判据：boundK[j] = 第 j..8 个八度（两组合计、含 dpnAmp、
        # |perlin| <= 2 的保守界）能贡献的最大幅度，单位 10000*C
        m4 = nz["meta"].reshape(2, 2, 9, 8)
        amp_sum = np.zeros(9, dtype=np.float64)
        for s in range(2):
            a_s = m4[1, s, :, 3]
            amp_sum += np.cumsum(a_s[::-1])[::-1]
        bnd = np.zeros(10, dtype=np.float32)
        bnd[:9] = 10000.0 * 2.0 * float(nz["amps"][1]) * amp_sum
        return dict(seed=seed, sha=nz["sha"], t_dump=t_dump,
                    bytes=int(nz["perm"].nbytes + nz["meta"].nbytes + nz["amps"].nbytes
                              + metaF.nbytes + bnd.nbytes),
                    cont_amp=float(nz["amps"][1]),
                    fmul_h=fmh, fmul_l=float(np.float32(fm - fmh)),
                    perm=cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                                   hostbuf=nz["perm"]),
                    metaF=cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                                    hostbuf=metaF),
                    bnd=cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                                  hostbuf=bnd),
                    meta=cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                                   hostbuf=nz["meta"]),
                    amp=cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                                  hostbuf=nz["amps"]))

    # ---- fp64 掩码（--prec exact / 大窗口回退路径）----
    def _mask_f64(self, sc, x0, z0, n, step, bench):
        ctx = self.ctx
        out_host = np.zeros(n * n, dtype=np.uint8)
        out_buf = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, size=n * n)
        self.peak_gpu = max(self.peak_gpu, sc["bytes"] + n * n)

        head = (sc["perm"], sc["meta"], sc["amp"], np.uint64(sc["sha"]),
                np.int32(x0), np.int32(z0), np.int32(n),
                np.int32(0 if self.no_voronoi else 1))
        if step == 4:
            kern = self.kern
            kargs = head + (out_buf,)
        else:
            kern = self.kern_step
            kargs = head + (np.int32(step), out_buf)

        lsz = self.lsz
        gsz = (((n + lsz[0] - 1) // lsz[0]) * lsz[0], ((n + lsz[1] - 1) // lsz[1]) * lsz[1])

        t_kernel = None
        for r in range(bench):
            ev = kern(self.queue, gsz, lsz, *kargs)
            ev.wait()
            if r == bench - 1:
                t_kernel = (ev.profile.end - ev.profile.start) * 1e-9

        cl.enqueue_copy(self.queue, out_host, out_buf).wait()
        return out_host, t_kernel, 0

    # ---- fp32 快扫一个 n x n 窗口（精扫用），掩码与 fp64 版逐位一致 ----
    def probe_mask_f32(self, sc, x0, z0, n, step, bench=1, np_thresh=-10500):
        """kernel 只压出「确定低」与「band 内待复核」的格子，后者用原 double 逐点复算。

        返回 (mask, kernel 秒, 复核格数)；-10500 的并列格仍标 2，交给 resolve_ties。"""
        ctx = self.ctx
        cap = n * n
        low_b = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, size=cap * 8)   # uint2: key + 量化 C
        unc_b = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, size=cap * 4)
        cnt_b = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=8)
        cnt_h = np.empty(2, np.uint32)
        zero = np.zeros(2, np.uint32)
        self.peak_gpu = max(self.peak_gpu, sc["bytes"] + 12 * cap + 8)

        lsz = (32, 16)
        gsz = (((n + lsz[0] - 1) // lsz[0]) * lsz[0],
               ((n + lsz[1] - 1) // lsz[1]) * lsz[1])
        args = (sc["perm"], sc["metaF"], sc["bnd"], np.float32(sc["cont_amp"]),
                np.float32(sc["fmul_h"]), np.float32(sc["fmul_l"]),
                np.uint64(sc["sha"]), np.int32(x0), np.int32(z0),
                np.int32(step), np.int32(n), np.int32(0), np.int32(0),
                np.int32(n), np.int32(n), np.float32(np_thresh), np.float32(self.band),
                np.int32(0 if self.no_voronoi else 1))
        t_kernel = None
        for r in range(bench):
            cl.enqueue_copy(self.queue, cnt_b, zero, is_blocking=False)
            ev = self.kern_coarse_f32(self.queue, gsz, lsz, *(args + (low_b, unc_b, cnt_b)))
            ev.wait()
            if r == bench - 1:
                t_kernel = (ev.profile.end - ev.profile.start) * 1e-9
        cl.enqueue_copy(self.queue, cnt_h, cnt_b, is_blocking=True)

        nl = int(cnt_h[0])
        nu = int(cnt_h[1])
        mask = np.zeros(cap, dtype=np.uint8)
        if nl:
            ph2 = np.empty((nl, 2), np.uint32)
            cl.enqueue_copy(self.queue, ph2, low_b, is_blocking=True)
            ph = ph2[:, 0]
            mask[(ph >> 16).astype(np.int64) * n + (ph & 0xffff)] = 1
        if nu:
            uh = np.empty(nu, np.uint32)
            cl.enqueue_copy(self.queue, uh, unc_b, is_blocking=True)
            unc = (uh >> 16).astype(np.int64) * n + (uh & 0xffff)
            res = np.zeros(nu, dtype=np.uint8)
            CH = 1 << 22
            for s in range(0, nu, CH):
                part = np.ascontiguousarray(unc[s:s + CH], dtype=np.uint32)
                ib = cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                               hostbuf=part)
                ob = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, size=part.size)
                self.kern_fix(self.queue, (part.size,), None,
                              sc["perm"], sc["meta"], sc["amp"], np.uint64(sc["sha"]),
                              np.int32(x0), np.int32(z0), np.int32(step), np.int32(n),
                              np.int32(part.size), np.int32(np_thresh),
                              np.int32(0 if self.no_voronoi else 1), np.int32(1),
                              ib, ob).wait()
                cl.enqueue_copy(self.queue, res[s:s + part.size], ob).wait()
            mask[unc] = res
        return mask, t_kernel, nu

    # ---- 精确扫描：任意矩形窗口，步长 step 格（默认 4；step>4 只用于粗筛模式精扫）----
    def scan_rect(self, sc, x0, z0, size, bench=None, step=4):
        size = (size // step) * step
        if size < step:
            size = step
        n = size // step
        bench = self.bench if bench is None else max(1, bench)

        if self.prec != "exact" and n * n <= (1 << 24):
            out_host, t_kernel, n_unc = self.probe_mask_f32(sc, x0, z0, n, step, bench)
        else:
            out_host, t_kernel, n_unc = self._mask_f64(sc, x0, z0, n, step, bench)
        self.rect_info = dict(uncertain=n_unc)
        n_ties = resolve_ties(sc["seed"], out_host, n, x0, z0, step)
        return self._rect_result(sc, out_host, n, x0, z0, size, step, n_ties, t_kernel)

    def _rect_result(self, sc, mask, n, x0, z0, size, step, n_ties, t_kernel):
        t_cc = time.perf_counter()
        islands = find_islands(mask, n, step)
        t_cc = time.perf_counter() - t_cc
        return dict(seed=sc["seed"], size=size, x0=x0, z0=z0, n=n, islands=islands,
                    abs=abs_islands(x0, z0, islands, step), total=sum(i[0] for i in islands),
                    mask=mask, ties=n_ties, t_dump=sc["t_dump"], t_kernel=t_kernel,
                    t_cc=t_cc, t_total=0.0, step=step)

    def scan(self, seed, cx, cz, radius):
        t0 = time.perf_counter()
        sc = self.seed_ctx(seed)
        x0, z0, size = centered_window(cx, cz, radius)
        res = self.scan_rect(sc, x0, z0, size)
        res["t_total"] = time.perf_counter() - t0
        return res

    # ---- 粗筛：按 step 采样 C，逐 tile 处理并立即回收 tile 缓冲 ----
    def coarse_low(self, sc, x0, z0, nx, ny, step, tile=256, np_thresh=-9500, seed=0):
        fast = (self.prec != "exact")
        use_voronoi = np.int32(0 if self.no_voronoi else 1)
        ctx = self.ctx
        lsz = (32, 16)
        gsz = (tile, tile)
        cap = tile * tile
        ii_list, jj_list, q_list, id_list = [], [], [], []
        n_tx = (nx + tile - 1) // tile
        n_ty = (ny + tile - 1) // tile
        total_tiles = n_tx * n_ty
        done = 0
        show = total_tiles > 64
        t_begin = time.perf_counter()
        last = t_begin

        if fast:
            # fp32 路径：kernel 直接把低值格/待复核格的 tile 内编号压进紧凑数组，
            # 主机每 tile 只回拷「有内容的那些」，不再扫 1MB 掩码
            low_b = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, size=cap * 8)   # uint2: key + 量化 C
            unc_b = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, size=cap * 4)
            cnt_b = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=8)
            low_h = np.empty((cap, 2), np.uint32)
            unc_h = np.empty(cap, np.uint32)
            cnt_h = np.empty(2, np.uint32)
            zero = np.zeros(2, np.uint32)
            self.peak_gpu = max(self.peak_gpu, sc["bytes"] + 12 * cap + 8)
            args = (sc["perm"], sc["metaF"], sc["bnd"], np.float32(sc["cont_amp"]),
                    np.float32(sc["fmul_h"]), np.float32(sc["fmul_l"]),
                    np.uint64(sc["sha"]), np.int32(x0), np.int32(z0),
                    np.int32(step), np.int32(tile))
            for j0 in range(0, ny, tile):
                for i0 in range(0, nx, tile):
                    nxt = min(tile, nx - i0)
                    nyt = min(tile, ny - j0)
                    cl.enqueue_copy(self.queue, cnt_b, zero, is_blocking=False)
                    self.kern_coarse_f32(self.queue, gsz, lsz, *(args + (
                        np.int32(i0), np.int32(j0), np.int32(nxt), np.int32(nyt),
                        np.float32(np_thresh), np.float32(self.band), use_voronoi,
                        low_b, unc_b, cnt_b)))
                    cl.enqueue_copy(self.queue, cnt_h, cnt_b, is_blocking=True)
                    nl = int(cnt_h[0])
                    nu = int(cnt_h[1])
                    if nl:
                        cl.enqueue_copy(self.queue, low_h[:nl], low_b, is_blocking=True)
                        p = low_h[:nl, 0]
                        ii_list.append((p & 0xffff).astype(np.int32) + i0)
                        jj_list.append((p >> 16).astype(np.int32) + j0)
                        q_list.append(low_h[:nl, 1].astype(np.uint8))
                    if nu:
                        cl.enqueue_copy(self.queue, unc_h[:nu], unc_b, is_blocking=True)
                        p = unc_h[:nu]
                        id_list.append(((p >> 16).astype(np.int64) + j0) * nx
                                       + (p & 0xffff).astype(np.int64) + i0)
                    done += 1
                    now = time.perf_counter()
                    if show and (now - last >= 1.0):
                        last = now
                        pct = 100.0 * done / total_tiles
                        el = now - t_begin
                        eta = el * (total_tiles - done) / done if done else 0.0
                        print("\r  seed %d 粗扫 %5.1f%% (%d/%d tiles, 剩余约 %.0f 秒)          "
                              % (seed, pct, done, total_tiles, eta), end="", flush=True)
            if show:
                print("\r  seed %d 粗扫 100.0%% (%d tiles)                    "
                      % (seed, total_tiles), flush=True)
        else:
            # fp64 路径（--prec exact）：保持原来的 1MB 掩码 + 环形异步回拷
            nbuf = 3
            out_bufs = [cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, size=cap)
                        for _ in range(nbuf)]
            q_bufs = [cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, size=cap)
                      for _ in range(nbuf)]
            host_bufs = [np.empty(cap, dtype=np.uint8) for _ in range(nbuf)]
            q_hosts = [np.empty(cap, dtype=np.uint8) for _ in range(nbuf)]
            slot = 0
            pending = []                    # [(ev, host, qhost, i0, j0, nxt, nyt)]

            def drain(force):
                while pending and (force or len(pending) >= nbuf):
                    ev, host, qhost, ti0, tj0, tnx, tny = pending.pop(0)
                    ev.wait()
                    m = host.reshape(tile, tile)[:tny, :tnx]
                    qq = qhost.reshape(tile, tile)[:tny, :tnx]
                    rr, cc = np.nonzero(m)
                    if rr.size:
                        ii_list.append(cc.astype(np.int32) + ti0)
                        jj_list.append(rr.astype(np.int32) + tj0)
                        q_list.append(qq[rr, cc].copy())

            for j0 in range(0, ny, tile):
                for i0 in range(0, nx, tile):
                    nxt = min(tile, nx - i0)
                    nyt = min(tile, ny - j0)
                    ob = out_bufs[slot]
                    qb = q_bufs[slot]
                    self.kern_coarse(self.queue, gsz, lsz, sc["perm"], sc["meta"], sc["amp"],
                                     np.uint64(sc["sha"]), np.int32(x0), np.int32(z0),
                                     np.int32(step), np.int32(tile), np.int32(i0), np.int32(j0),
                                     np.int32(nxt), np.int32(nyt), np.int32(np_thresh),
                                     ob, qb)
                    host = host_bufs[slot]
                    qhost = q_hosts[slot]
                    cl.enqueue_copy(self.queue, host, ob, is_blocking=False)
                    ev = cl.enqueue_copy(self.queue, qhost, qb, is_blocking=False)
                    pending.append((ev, host, qhost, i0, j0, nxt, nyt))
                    slot = (slot + 1) % nbuf
                    drain(False)
                    done += 1
                    now = time.perf_counter()
                    if show and (now - last >= 1.0):
                        last = now
                        pct = 100.0 * done / total_tiles
                        el = now - t_begin
                        eta = el * (total_tiles - done) / done if done else 0.0
                        print("\r  seed %d 粗扫 %5.1f%% (%d/%d tiles, 剩余约 %.0f 秒)          "
                              % (seed, pct, done, total_tiles, eta), end="", flush=True)
            drain(True)
            if show:
                print("\r  seed %d 粗扫 100.0%% (%d tiles)                    "
                      % (seed, total_tiles), flush=True)

        # ---- fp32 判不准的格子（band 内）用 double 逐点复算，保证掩码与 fp64 版一致
        n_unc = 0
        t_fix = 0.0
        if id_list:
            ids = np.concatenate(id_list)
            n_unc = int(ids.size)
            t0 = time.perf_counter()
            res = np.zeros(n_unc, dtype=np.uint8)
            CH = 1 << 22
            for s in range(0, n_unc, CH):
                part = np.ascontiguousarray(ids[s:s + CH], dtype=np.uint32)
                ib = cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                               hostbuf=part)
                ob = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, size=part.size)
                self.kern_fix(self.queue, (part.size,), None,
                              sc["perm"], sc["meta"], sc["amp"], np.uint64(sc["sha"]),
                              np.int32(x0), np.int32(z0), np.int32(step), np.int32(nx),
                              np.int32(part.size), np.int32(np_thresh), use_voronoi,
                              np.int32(0), ib, ob).wait()
                cl.enqueue_copy(self.queue, res[s:s + part.size], ob).wait()
            k = np.nonzero(res)[0]
            t_fix = time.perf_counter() - t0
            if k.size:
                sel = ids[k]
                ii_list.append((sel % nx).astype(np.int32))
                jj_list.append((sel // nx).astype(np.int32))
                # 这些格子离 -0.95 阈值不到一个 band，量化后 q 恒为 0（不可能是带内格）
                q_list.append(np.zeros(k.size, np.uint8))
        self.coarse_info = dict(uncertain=n_unc, t_fix=t_fix)

        if ii_list:
            return (np.concatenate(ii_list), np.concatenate(jj_list),
                    np.concatenate(q_list))
        return (np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.uint8))

    # ---- 细一级复核：用更细步长估计候选区块的真实蘑菇面积 ----
    def coarse_rerank(self, sc, x0, z0, step, nx, ny, bi, bj,
                      topn=RERANK_N, K2=RERANK_K2, fine=RERANK_FINE,
                      side=RERANK_SIDE, np_thresh=-10500):
        """粗筛 1024 步长下，细长/大岛只占几个粗格（甚至孤立单格），和噪声块同分，
        排序不可靠。这里在粗格平面按 DB x DB 分块统计低值格密度，取最密的 topn 个块，
        每块用 fine 步长、side 见方的窗口重采样，统计 C <= np_thresh 的点数（≈ 真实
        面积），返回面积最大的 K2 个窗口 [(bx0, bx1, bz0, bz1, area)]。窗口只用于排序
        和追加候选，最终面积仍由 --refine-step 精扫给出。"""
        if K2 <= 0 or bi.size == 0:
            return []
        # 窗口自适应：小窗口（如 r=2500）不能再用 16384 见方的复核窗，否则会扫到
        # 请求范围之外、且 24 个窗口全是同一块；这里把边长压到窗口的一半以内，
        # 采样步长按 64 点/边保持（大窗口仍是 256 步长 / 16384 边长）
        size = nx * step
        side = min(int(side), max(1024, size // 2))
        fine = max(64, min(int(fine), side // 64))
        DB = 8
        nby = (ny + DB - 1) // DB
        bidx = (bi.astype(np.int64) // DB) * nby + (bj.astype(np.int64) // DB)
        cnt = np.bincount(bidx)
        del bidx
        nz = np.flatnonzero(cnt)
        if nz.size == 0:
            return []
        if nz.size > topn:
            nz = nz[np.argpartition(-cnt[nz], topn - 1)[:topn]]
        nz = nz[np.argsort(-cnt[nz], kind="stable")]
        del cnt
        f = max(4, int(fine))
        qn = max(1, int(side) // f)
        cx = x0 + ((nz // nby) * DB + DB // 2) * step
        cz = z0 + ((nz % nby) * DB + DB // 2) * step
        del nz
        n = int(cx.size)
        g = (np.arange(qn, dtype=np.int64) * f - (qn * f) // 2)
        XX = (cx[:, None] + g[None, :]).astype(np.int32)
        ZZ = (cz[:, None] + g[None, :]).astype(np.int32)
        px = np.broadcast_to(XX[:, None, :], (n, qn, qn)).reshape(-1)
        pz = np.broadcast_to(ZZ[:, :, None], (n, qn, qn)).reshape(-1)
        pts = np.ascontiguousarray(np.stack((px, pz), axis=1), dtype=np.int32)
        del px, pz
        N = int(pts.shape[0])
        ctx = self.ctx
        pts_b = cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                          hostbuf=pts)
        out_b = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, size=N * 2)
        self.peak_gpu = max(self.peak_gpu, sc["bytes"] + pts.nbytes + N * 2)
        gsz = (((N + 63) // 64) * 64,)
        self.kern_points(self.queue, gsz, (64,),
                         sc["perm"], sc["metaF"], sc["bnd"], np.float32(sc["cont_amp"]),
                         np.float32(sc["fmul_h"]), np.float32(sc["fmul_l"]),
                         np.uint64(sc["sha"]), np.int32(0 if self.no_voronoi else 1),
                         np.int32(np_thresh), np.float32(self.band), np.int32(N),
                         pts_b, out_b).wait()
        res = np.empty(N, dtype=np.uint16)
        cl.enqueue_copy(self.queue, res, out_b, is_blocking=True).wait()
        del pts_b, out_b, pts
        cnt = np.count_nonzero(res.reshape(n, qn * qn), axis=1)
        del res
        area = cnt.astype(np.int64) * (f * f)
        kk = np.flatnonzero(area > 0)
        if kk.size == 0:
            return []
        if kk.size > K2:
            kk = kk[np.argpartition(-area[kk], K2 - 1)[:K2]]
        kk = kk[np.argsort(-area[kk], kind="stable")]
        half = (qn * f) // 2
        rects = []
        for t in kk:
            rcx = int(cx[t])
            rcz = int(cz[t])
            rects.append((rcx - half, rcx + half - 1, rcz - half, rcz + half - 1,
                          int(area[t])))
        return rects

    def scan_coarse(self, seed, cx, cz, radius, step, topk=64, tile=1024,
                    np_thresh=-9500, verbose=False, refine_step=4,
                    density_top=8, density_block=16, rerank_top=24):
        t_start = time.perf_counter()
        sc = self.seed_ctx(seed)
        t_dump = sc["t_dump"]
        x0, z0, size = centered_window(cx, cz, radius)
        step = max(4, step)
        nx = max(1, size // step)
        ny = max(1, size // step)

        # ---- 1) 粗采样（同时回拷每个低值格的量化 C）
        t0 = time.perf_counter()
        ii, jj, qq = self.coarse_low(sc, x0, z0, nx, ny, step, tile, np_thresh, seed=seed)
        t_coarse = time.perf_counter() - t0
        M = int(ii.size)

        # ---- 2) 粗格连通域（稀疏并查集：只有带邻居的格子进并查集）
        #        连通性与打分都按「所有低值格」：岛周围的深海/浅海低值格负责把 1024
        #        步长下稀疏的岛体采样点串成一块。曾经试过按带内格 C ∈ [-1.25,-1.00]
        #        打分，但 C < -1.25 同样是蘑菇岛，按带内格排序会让 11% 的种子丢掉
        #        原来的大岛窗口（实测退化 2.6M -> 2.1M），已回退。
        #        细长/孤立岛漏检改用 3c) 的真实面积复核解决，不依赖粗格打分。
        #        候选数 K：连通块的数量与窗口面积成正比，固定 64 只在 r=1e7 够用
        #        （r=3e7 时连通块多 8 倍，11M 的大岛要 ~576 个候选才排得进前 K），
        #        所以 topk<=0 时按窗口大小自动取，小窗口仍然是 64，不增加开销。
        bsel = (qq >= Q_BAND_LO) & (qq <= Q_BAND_HI)
        M_band = int(np.count_nonzero(bsel))        # 仅用于统计输出
        del bsel, qq
        if topk is None or topk <= 0:
            K = int(min(REFINE_K_MAX, max(64, -(-(nx * ny) // REFINE_AUTO_K))))
        else:
            K = max(1, int(topk))
        if self.prec == "exact":
            # exact 模式下每个精扫窗口都是全程 fp64，放大候选数代价太高，
            # 这里保持旧配置（64 个候选、不追加密度块），exact 只用于校验
            K = min(K, 64)
            density_top = 0
        t0 = time.perf_counter()
        stride = ny + 2
        (cminI, cmaxI, cminJ, cmaxJ, ccells, cw), n_comp, (iso_i, iso_j, iso_w) = \
            label_coarse(ii, jj, stride, iso_need=K)
        t_ccl = time.perf_counter() - t0
        t_dens = 0.0
        n_dens = 0

        # ---- 3) 候选窗口：外扩 2*step，按「连通块内低值格数量」从大到小取前 K，
        #        同分再按 bbox 面积降序，最后按左上角顺序，合并重叠。
        #        这里不能用 bbox 面积排序：破碎的连通块 bbox 很大但岛很小，
        #        旧版按 bbox 面积降序，会让大岛被这类候选挤出 top K（实测 9.2M 的
        #        岛只能框出 4.0M）。精扫窗口边长上限由 REFINE_MAX_SIDE 兜住。
        #        多格连通块不足 K 时，用孤立格补位（孤立格按 key 升序 = 旧实现顺序）
        npc = int(ccells.size)
        if npc >= K:
            mi_ = cminI
            ma_ = cmaxI
            mj_ = cminJ
            mz_ = cmaxJ
            cs_ = cw
        else:
            need = K - npc
            pad_i = iso_i[:need]
            pad_j = iso_j[:need]
            mi_ = np.concatenate((cminI, pad_i))
            ma_ = np.concatenate((cmaxI, pad_i))
            mj_ = np.concatenate((cminJ, pad_j))
            mz_ = np.concatenate((cmaxJ, pad_j))
            cs_ = np.concatenate((cw, iso_w[:need]))
        st = np.int64(step)
        bx0 = np.maximum(x0 + mi_ * st - 2 * st, x0).astype(np.int64)
        bx1 = np.minimum(x0 + (ma_ + 1) * st - 1 + 2 * st, x0 + size - 1)
        bz0 = np.maximum(z0 + mj_ * st - 2 * st, z0).astype(np.int64)
        bz1 = np.minimum(z0 + (mz_ + 1) * st - 1 + 2 * st, z0 + size - 1)
        area = (bx1 - bx0 + 1) * (bz1 - bz0 + 1)
        # ---- 排序键：cells 降序 -> bbox 面积降序 -> 数组下标（label_coarse 已按组内
        #      最小 key 升序，所以下标顺序就是「左上优先」）
        if cs_.size > K:
            # 与「整体按 (-cells, -area, idx) 排序后取前 K」等价：先按 cells 截断，
            # 只有 cells 恰好等于第 K 名的那些需要再看 bbox 面积
            part = np.argpartition(-cs_, K - 1)[:K]
            thr = int(cs_[part].min())
            hi = np.flatnonzero(cs_ > thr)
            eq = np.flatnonzero(cs_ == thr)[:K - hi.size]
            # cells 相同的一批里按 bbox 面积降序（稳定，并列仍按下标）
            eq = eq[np.argsort(-area[eq], kind="stable")]
            sel = np.concatenate((hi, eq))
        else:
            sel = np.arange(cs_.size)
        cand = [[int(bx0[s]), int(bx1[s]), int(bz0[s]), int(bz1[s]), int(cs_[s])]
                for s in sel]
        cand.sort(key=lambda r: -r[4])          # 精扫顺序也按 cells 降序（预算先给大块）

        # ---- 3b) 密度热力图：把粗格按 DB x DB 分块统计低值格数量，密度最高的若干块
        #        也追加成候选。连通域只看「连在一起」的低值区，如果一片大平台被地形
        #        切成了很多互不相连的小块，单看每块的 cells 会整体偏小；按块累计密度
        #        可以跨块把这种碎片区捞回来。这里只追加，不挤掉 3) 选出的候选；
        #        和已有候选重合（交集 >= 该块一半面积）的块直接跳过，避免白扫。
        if density_top > 0 and ii.size:
            t0 = time.perf_counter()
            DB = max(1, int(density_block))
            nby = (ny + DB - 1) // DB
            # 用全部低值粗格统计密度：带内格只用于候选打分，细长/大岛的核心区
            # 在 C < -1.25 也可能没有带内格，按带内统计会把它整块漏掉
            bidx = (ii.astype(np.int64) // DB) * nby + (jj.astype(np.int64) // DB)
            cnt = np.bincount(bidx)
            del bidx
            n_dens = 0
            nz = np.flatnonzero(cnt)
            if nz.size > density_top:
                selb = nz[np.argpartition(-cnt[nz], density_top - 1)[:density_top]]
            else:
                selb = nz
            selb = selb[np.argsort(-cnt[selb], kind="stable")]
            for b in selb:
                bv = int(cnt[b])
                if bv < 2:                       # 单格块算不上「密集区」
                    break
                bi0 = int(b) // nby * DB
                bj0 = int(b) % nby * DB
                bi1 = min(bi0 + DB, nx) - 1
                bj1 = min(bj0 + DB, ny) - 1
                r0 = max(x0 + bi0 * step - 2 * step, x0)
                r1 = min(x0 + (bi1 + 1) * step - 1 + 2 * step, x0 + size - 1)
                s0 = max(z0 + bj0 * step - 2 * step, z0)
                s1 = min(z0 + (bj1 + 1) * step - 1 + 2 * step, z0 + size - 1)
                barea = (r1 - r0 + 1) * (s1 - s0 + 1)
                covered = False
                for c in cand:
                    ow = min(r1, c[1]) - max(r0, c[0]) + 1
                    oh = min(s1, c[3]) - max(s0, c[2]) + 1
                    if ow > 0 and oh > 0 and ow * oh * 2 >= barea:
                        covered = True
                        break
                if not covered:
                    cand.append([int(r0), int(r1), int(s0), int(s1), -bv])
                    n_dens += 1
            del cnt
            t_dens = time.perf_counter() - t0
        rects = merge_rects([[c[0], c[1], c[2], c[3]] for c in cand])

        # ---- 3c) 细一级复核：1024 步长下细长/大岛只占几个粗格、和噪声块同分，
        #         排序不可靠（实测 5.15M 的岛在 r=3e7 下只占 4 格、同分块数以万计）。
        #         对粗格数最多的 RERANK_N 个连通块，用 256 步长、RERANK_SIDE 见方的窗口
        #         重采样，按真实蘑菇面积取前 rerank_top 个窗口，直接追加成精扫窗口
        #         （不参与合并，否则会被相邻小块的并集把中心带偏、把大岛切掉一半）。
        n_rerank = 0
        t_rer = 0.0
        if rerank_top > 0 and self.prec != "exact" and ccells.size:
            t0 = time.perf_counter()
            try:
                extra = self.coarse_rerank(sc, x0, z0, step, nx, ny, ii, jj,
                                           K2=int(rerank_top))
            except Exception as e:                    # 复核失败不影响主流程
                extra = []
                if verbose:
                    print("rerank skipped:", e)
            seen = set(tuple(r) for r in rects)
            n_rerank = 0
            for (ex0, ex1, ez0, ez1, _ea) in extra:
                ex0 = max(int(ex0), x0)
                ex1 = min(int(ex1), x0 + size - 1)
                ez0 = max(int(ez0), z0)
                ez1 = min(int(ez1), z0 + size - 1)
                if ex1 < ex0 or ez1 < ez0:
                    continue
                key = (ex0, ex1, ez0, ez1)
                if key in seen:                 # 小窗口时多个块会落到同一个复核窗
                    continue
                seen.add(key)
                rects.append([ex0, ex1, ez0, ez1])
                n_rerank += 1
            t_rer = time.perf_counter() - t0
        del ii, jj

        # ---- 4) 精扫（refine_step 格精度，默认 4）
        t0 = time.perf_counter()
        found = []
        n_windows = 0
        n_grow = 0
        n_clamp = 0
        # 先把每个候选的第一轮掩码都算出来（fp32 kernel 很快），再把所有「恰好 -10500」
        # 的并列格合并成一次 dump_noise 调用判定：单独起进程约 12ms，窗口多时很贵
        pre = {}
        pend = []
        budget = 512 << 20
        for (rx0, rx1, rz0, rz1) in rects:
            side = max(rx1 - rx0 + 1, rz1 - rz0 + 1) + 8
            cx = (rx0 + rx1) // 2
            cz = (rz0 + rz1) // 2
            wx0, wz0, wsize = refine_window(cx, cz, side, x0, z0, refine_step)
            nw = wsize // refine_step
            sz = nw * nw
            if self.prec == "exact" or sz > (1 << 24) or sz > budget:
                continue
            budget -= sz
            mask, _, _ = self.probe_mask_f32(sc, wx0, wz0, nw, refine_step)
            pre[(wx0, wz0, wsize)] = mask
            idx = np.nonzero(mask == 2)[0]
            if idx.size:
                pend.append((mask, idx, wx0, wz0, nw))
        if pend:
            resolve_ties_batch(sc["seed"], pend, refine_step)
            del pend
        for (rx0, rx1, rz0, rz1) in rects:
            res, grew, clamped = self.refine_rect(sc, rx0, rx1, rz0, rz1, x0, z0,
                                                  step=refine_step, pre=pre)
            n_windows += 1
            n_grow += grew
            n_clamp += int(clamped)
            found.extend(res["abs"])
        del pre
        t_refine = time.perf_counter() - t0

        # 去重（不同窗口可能覆盖同一块岛）
        seen = set()
        uniq = []
        for isl in found:
            if isl in seen:
                continue
            seen.add(isl)
            uniq.append(isl)
        uniq.sort(key=lambda t: -t[0])

        cb = (2 * tile * tile * 4 + 8) if self.prec != "exact" else (tile * tile)
        stats = dict(coarse_cells=nx * ny, low_cells=M, band_cells=M_band, components=n_comp,
                     candidates=len(cand), windows=n_windows, grows=n_grow,
                     clamps=n_clamp, refine_step=refine_step, k=K,
                     dens=n_dens, t_dens=t_dens, rerank=n_rerank, t_rerank=t_rer,
                     t_dump=t_dump, t_coarse=t_coarse, t_ccl=t_ccl, t_refine=t_refine,
                     uncertain=self.coarse_info["uncertain"], t_fix=self.coarse_info["t_fix"],
                     prec=self.prec, band=self.band,
                     gpu_bytes=cb + sc["bytes"], step=step, nx=nx, ny=ny,
                     tile=tile, coarse_bytes=cb + sc["bytes"],
                     refine_bytes=max(0, self.peak_gpu - sc["bytes"]),
                     gpu_peak=sc["bytes"] + max(cb,
                                                max(0, self.peak_gpu - sc["bytes"])))
        return dict(seed=seed, size=size, x0=x0, z0=z0, n=nx, islands=[],
                    abs=uniq, total=sum(i[0] for i in uniq), mask=None, ties=0,
                    t_dump=t_dump, t_kernel=None, t_cc=t_ccl,
                    t_total=time.perf_counter() - t_start, stats=stats)

    def refine_rect(self, sc, rx0, rx1, rz0, rz1, lx=0, lz=0, max_grow=2, step=4, pre=None):
        """把候选矩形变成正方形窗口精扫；最大岛贴边就把边长翻倍重扫（最多 2 次）。
        pre 为预计算好的第一轮掩码 {(wx0, wz0, wsize): mask}（并列格已判定）。
        返回 (res, 放大次数, 是否被 REFINE_MAX_SIDE 截断)"""
        side = max(rx1 - rx0 + 1, rz1 - rz0 + 1) + 8      # 再留 2 格余量
        cx = (rx0 + rx1) // 2
        cz = (rz0 + rz1) // 2
        res = None
        grew = 0
        clamped = side > REFINE_MAX_SIDE
        for attempt in range(max_grow + 1):
            w = min(((side + step - 1) // step) * step, REFINE_MAX_SIDE)
            wx0, wz0, wsize = refine_window(cx, cz, side, lx, lz, step)
            mask = pre.pop((wx0, wz0, wsize), None) if pre else None
            if mask is None:
                res = self.scan_rect(sc, wx0, wz0, wsize, step=step)
            else:
                res = self._rect_result(sc, mask, wsize // step, wx0, wz0, wsize,
                                        step, 0, None)
            if not res["abs"] or attempt >= max_grow or w >= REFINE_MAX_SIDE:
                break
            area, bx0, bx1, bz0, bz1 = res["abs"][0]
            ex = wx0 + wsize - 1
            ez = wz0 + wsize - 1
            if (bx0 - wx0 <= step or ex - bx1 <= step
                    or bz0 - wz0 <= step or ez - bz1 <= step):
                side = w * 2
                grew += 1
                continue
            break
        return res, grew, clamped


def top_island(res):
    """返回 (area, span, mx, mz, bx0, bx1, bz0, bz1)，无岛时全 0（与 Java 口径一致）"""
    if not res["abs"]:
        return 0, 0, 0, 0, 0, 0, 0, 0
    area, bx0, bx1, bz0, bz1 = res["abs"][0]
    span = max(bx1 - bx0 + 1, bz1 - bz0 + 1)
    mx = int((bx0 + bx1) / 2)          # 与 Java 的截断除法一致
    mz = int((bz0 + bz1) / 2)
    return area, span, mx, mz, bx0, bx1, bz0, bz1


CSV_HEADER = ("seed,found,island_count,total_area,largest_area,span,"
              "center_x,center_z,bbox_x0,bbox_x1,bbox_z0,bbox_z1")


def batch(scanner, frm, to, cx, cz, radius, csv_path, coarse=None, topk=None, refine_step=4,
          density_top=8, density_block=16, rerank_top=24, seed_list=None):
    if seed_list is not None:
        seeds_iter = seed_list
        total_seeds = len(seed_list)
    else:
        if to < frm:
            frm, to = to, frm
        seeds_iter = range(frm, to + 1)
        total_seeds = to - frm + 1
    t0 = time.perf_counter()

    csv = None
    if csv_path:
        d = os.path.dirname(os.path.abspath(csv_path))
        if d and not os.path.isdir(d):
            os.makedirs(d, exist_ok=True)
        csv = open(csv_path, "w", encoding="utf-8", newline="\r\n")
        csv.write(CSV_HEADER + "\n")
        csv.flush()

    try:
        for i, seed in enumerate(seeds_iter, 1):
            if coarse:
                res = scanner.scan_coarse(seed, cx, cz, radius, coarse, topk=topk,
                                          refine_step=refine_step,
                                          density_top=density_top,
                                          density_block=density_block,
                                          rerank_top=rerank_top)
            else:
                res = scanner.scan(seed, cx, cz, radius)
            area, span, mx, mz, bx0, bx1, bz0, bz1 = top_island(res)
            found = bool(res["abs"])
            if found:
                desc = "%d blocks^2 @ (%d, %d), span %d" % (area, mx, mz, span)
            else:
                desc = "no island"
            print("[%d/%d] seed %d: %s" % (i, total_seeds, seed, desc), flush=True)
            if csv:
                csv.write("%d,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n"
                          % (seed, "true" if found else "false", len(res["abs"]),
                             res["total"], area, span, mx, mz, bx0, bx1, bz0, bz1))
                csv.flush()
    finally:
        if csv:
            csv.close()

    dt = time.perf_counter() - t0
    print()
    print("Total: %d seed%s in %.2f s -> %.3f s/seed (avg)"
          % (total_seeds, "" if total_seeds == 1 else "s", dt, dt / total_seeds))
    if csv_path:
        print("CSV written to %s" % csv_path)


# ---------------------------------------------------------------------- 主程序

def main():
    ap = argparse.ArgumentParser(description="GPU mushroom island scanner (MC 1.18.2)")
    ap.add_argument("seed", type=int, nargs="?", help="单个种子（批量模式请用 --seeds）")
    ap.add_argument("pcx", type=int, nargs="?", default=None)
    ap.add_argument("pcz", type=int, nargs="?", default=None)
    ap.add_argument("pradius", type=int, nargs="?", default=None)
    ap.add_argument("--seeds", metavar="A:B", help="批量扫描种子区间 A:B（含两端）")
    ap.add_argument("--seeds-file", metavar="FILE",
                    help="批量扫描文件里的种子（每行一个，可用于颗粒感筛选后的名单）")
    ap.add_argument("--cx", type=int, default=None, help="窗口中心 x（默认 0）")
    ap.add_argument("--cz", type=int, default=None, help="窗口中心 z（默认 0）")
    ap.add_argument("--radius", type=int, default=None, help="扫描半径（默认 3000）")
    ap.add_argument("--csv", metavar="FILE", help="批量模式 CSV 输出（列与 MushroomFinder.java 一致）")
    ap.add_argument("--diff-cpu", action="store_true", help="与 ../mushroom_scan.exe 逐字节比对掩码")
    ap.add_argument("--dump-mask", metavar="FILE", help="按 mushroom_scan.exe 格式输出掩码")
    ap.add_argument("--bench", type=int, default=1, help="kernel 重复次数（测吞吐）")
    ap.add_argument("--no-voronoi", action="store_true", help="跳过 1:1 voronoi 抖动（调试用）")
    ap.add_argument("--coarse", type=int, default=None, metavar="STEP",
                    help="粗筛+精扫模式：粗扫步长（方块），如 256")
    ap.add_argument("--refine-top", type=int, default=None, metavar="K",
                    help="精扫候选个数上限（默认按窗口自动：r=1e7 为 64，r=3e7 约 576）")
    ap.add_argument("--refine-step", type=int, default=4, metavar="N",
                    help="精扫采样步长 4/8/16/32（只影响 --coarse 模式，默认 4）")
    ap.add_argument("--density-top", type=int, default=8, metavar="M",
                    help="密度热力图追加的候选块数（默认 8，0 = 关闭该功能）")
    ap.add_argument("--density-block", type=int, default=16, metavar="DB",
                    help="密度热力图的分块边长，单位是粗格（默认 16）")
    ap.add_argument("--rerank-top", type=int, default=24, metavar="K2",
                    help="粗筛后用 256 步长复核候选、按真实面积追加的窗口数（默认 24，0 = 关闭）")
    ap.add_argument("--prec", choices=("fast", "exact"), default="fast",
                    help="粗筛精度：fast = fp32 快算 + fp64 复核边界格（默认，结果与 exact 逐位一致）；"
                         "exact = 全程 fp64")
    ap.add_argument("--band", type=float, default=20.0, metavar="N",
                    help="fast 模式的复核带宽（单位 10000*C，默认 20 = 0.002；实测 fp32 误差约 0.01）")
    args = ap.parse_args()

    cx = args.cx if args.cx is not None else (args.pcx or 0)
    cz = args.cz if args.cz is not None else (args.pcz or 0)
    radius = args.radius if args.radius is not None else (args.pradius or 3000)
    coarse = args.coarse
    if coarse is not None and coarse < 4:
        sys.exit("--coarse 步长至少为 4")
    if args.refine_step not in (4, 8, 16, 32):
        sys.exit("--refine-step 只支持 4/8/16/32")
    if args.refine_step != 4 and coarse is None:
        print("WARNING: --refine-step 只作用于 --coarse 的精扫阶段，精确全窗模式已忽略",
              flush=True)

    if args.seeds_file:
        with open(args.seeds_file, "r", encoding="utf-8-sig") as fh:
            seed_list = [int(x) for x in (ln.strip() for ln in fh) if x and not x.startswith("#")]
        if not seed_list:
            sys.exit("--seeds-file 里没有种子")
        scanner = Scanner(args.no_voronoi, args.bench, args.prec, args.band)
        print("Device: %s | %d seeds from file | window r=%d @ (%d, %d)%s"
              % (scanner.dev.name, len(seed_list), radius, cx, cz,
                 "" if coarse is None else " | coarse %d | refine step %d"
                 % (coarse, args.refine_step)))
        batch(scanner, seed_list[0], seed_list[-1], cx, cz, radius, args.csv, coarse,
              args.refine_top, args.refine_step, args.density_top, args.density_block,
              args.rerank_top, seed_list=seed_list)
        return

    if args.seeds:
        parts = args.seeds.split(":")
        if len(parts) != 2:
            sys.exit("--seeds 需要 A:B 形式")
        frm, to = int(parts[0]), int(parts[1])
        scanner = Scanner(args.no_voronoi, args.bench, args.prec, args.band)
        print("Device: %s | %d seed%s | window r=%d @ (%d, %d)%s"
              % (scanner.dev.name, abs(to - frm) + 1, "" if frm == to else "s",
                 radius, cx, cz,
                 "" if coarse is None else " | coarse %d | refine step %d"
                 % (coarse, args.refine_step)))
        batch(scanner, frm, to, cx, cz, radius, args.csv, coarse, args.refine_top,
              args.refine_step, args.density_top, args.density_block, args.rerank_top)
        return

    if args.seed is None:
        sys.exit("需要种子参数，或用 --seeds A:B 批量扫描")

    seed = args.seed
    scanner = Scanner(args.no_voronoi, args.bench, args.prec, args.band)
    if coarse:
        res = scanner.scan_coarse(seed, cx, cz, radius, coarse, topk=args.refine_top,
                                  refine_step=args.refine_step,
                                  density_top=args.density_top,
                                  density_block=args.density_block,
                                  rerank_top=args.rerank_top)
    else:
        res = scanner.scan(seed, cx, cz, radius)
    size, x0, z0, n = res["size"], res["x0"], res["z0"], res["n"]
    islands, total_area, out_host = res["abs"], res["total"], res["mask"]
    cells = n * n
    blocks = size * size

    print()
    if coarse:
        st = res["stats"]
        print(f"Seed {seed} | coarse step {st['step']} + refine step {st['refine_step']} "
              f"| window {size}x{size} blocks | origin ({x0}, {z0})")
    else:
        print(f"Seed {seed} | scan {size}x{size} blocks (4-block grid) | origin ({x0}, {z0})")
    print("Device: %s" % scanner.dev.name)
    if coarse:
        st = res["stats"]
        print("Coarse screen: %d cells (%dx%d) | %d low cells (C <= -0.95, %.1f%%) | "
              "%d in-band cells (-1.25 <= C <= -1.00, %.1f%%) | %d component(s)"
              % (st["coarse_cells"], st["nx"], st["ny"], st["low_cells"],
                 100.0 * st["low_cells"] / max(1, st["coarse_cells"]),
                 st["band_cells"],
                 100.0 * st["band_cells"] / max(1, st["coarse_cells"]),
                 st["components"]))
        print("Refine: %d candidate(s) (top %d by low-cell count desc + %d density block(s) "
              "+ %d rerank window(s)) -> %d window(s), %d grow, %d clamped | "
              "refine step %d (%.0f blocks^2/cell)"
              % (st["candidates"], st["k"], st["dens"], st["rerank"], st["windows"],
                 st["grows"], st["clamps"], st["refine_step"],
                 float(st["refine_step"]) ** 2))
    print(f"Islands: {len(islands)} | total mushroom area: {total_area:,} blocks^2")
    if coarse and res["stats"]["refine_step"] != 4:
        print("(area is the biome footprint on a %d-block grid; approximate, see README)"
              % res["stats"]["refine_step"])
    else:
        print("(area is the biome footprint, includes shallow water; 4-block quantized)")

    if not islands:
        print("No mushroom island in this area.")
    else:
        print()
        print("%-5s %16s %11s  %-16s %s"
              % ("Rank", "Area(blocks^2)", "Span(blk)", "Center (x, z)", "BBox x / z"))
        print("-" * 80)
        for k, (area, bx0, bx1, bz0, bz1) in enumerate(islands[:10]):
            span = max(bx1 - bx0 + 1, bz1 - bz0 + 1)
            mx = int((bx0 + bx1) / 2)      # 与 Java 的截断除法一致
            mz = int((bz0 + bz1) / 2)
            print("%-5d %16s %11d  (%-7d, %-7d)  x:%d..%d  z:%d..%d"
                  % (k + 1, f"{area:,}", span, mx, mz, bx0, bx1, bz0, bz1))

    if coarse:
        st = res["stats"]
        print()
        print("Timing: noise dump %.1f ms | coarse screen %.1f ms | coarse CCL %.1f ms | "
              "density %.1f ms | rerank %.1f ms | refine %.1f ms | wall %.1f ms"
              % (st["t_dump"] * 1e3, st["t_coarse"] * 1e3, st["t_ccl"] * 1e3,
                 st["t_dens"] * 1e3, st["t_rerank"] * 1e3, st["t_refine"] * 1e3,
                 res["t_total"] * 1e3))
        if st["prec"] == "fast":
            print("FP32 screen: band %.1f | %d cell(s) rechecked in fp64 (%.2f%%, %.0f ms)"
                  % (st["band"], st["uncertain"],
                     100.0 * st["uncertain"] / max(1, st["coarse_cells"]), st["t_fix"] * 1e3))
        print("Peak VRAM: coarse stage %.1f KB (tile %dx%d + noise tables) | "
              "refine stage %.1f KB (largest window) | peak %.1f KB"
              % (st["coarse_bytes"] / 1e3, st["tile"], st["tile"],
                 st["refine_bytes"] / 1e3, st["gpu_peak"] / 1e3))
        print("Coarse throughput: %d samples in %.1f ms -> %.2f M samples/s"
              % (st["coarse_cells"], st["t_coarse"] * 1e3,
                 st["coarse_cells"] / max(1e-9, st["t_coarse"]) / 1e6))
        return

    # ---- 吞吐
    tk = res["t_kernel"] or 1e-9
    reps = max(1, args.bench)
    print()
    print("Timing: noise dump %.1f ms | kernel %.2f ms | connected components %.1f ms | wall %.1f ms"
          % (res["t_dump"] * 1e3, tk * 1e3, res["t_cc"] * 1e3, res["t_total"] * 1e3))
    print("Tie cells (continentalness == -1.05 exactly) resolved by cubiomes: %d" % res["ties"])
    print("Throughput: %d cells in %.3f ms -> %.2f M cells/s (kernel only, %d rep%s)"
          % (cells, tk * 1e3, cells / tk / 1e6, reps, "" if reps == 1 else "s"))
    print("            %d blocks^2 -> %.2f M blocks^2/s" % (blocks, blocks / tk / 1e6))

    # ---- 掩码落盘 / 与 CPU 比对
    if args.dump_mask:
        with open(args.dump_mask, "wb") as f:
            f.write(("%d %d %d %d\n" % (n, n, x0, z0)).encode("ascii"))
            f.write(out_host.tobytes())
        print("mask written to %s" % args.dump_mask)

    if args.diff_cpu:
        tmp = os.path.join(tempfile.gettempdir(), "mush_cpu_%d.bin" % seed)
        subprocess.run([CPU_EXE, str(seed), str(x0), str(z0), str(size), tmp], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        cpu = np.frombuffer(mask_bytes(tmp, n), dtype=np.uint8, count=n * n)
        os.remove(tmp)
        diff = np.count_nonzero(cpu != out_host)
        print("CPU reference mask: %d mushroom cells | GPU: %d | mismatch: %d (%.6f%%)"
              % (int(cpu.sum()), int(out_host.sum()), diff, 100.0 * diff / cells))
        if diff:
            idx = np.nonzero(cpu != out_host)[0]
            print("  first mismatches (i, j, cpu, gpu):",
                  [(int(k % n), int(k // n), int(cpu[k]), int(out_host[k])) for k in idx[:10]])


if __name__ == "__main__":
    main()
