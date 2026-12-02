/*
 * dump_noise.c —— 用 cubiomes 初始化 MC 1.18 的生物群系噪声，并把蘑菇岛判定
 * 需要的两个 DoublePerlinNoise（NP_SHIFT、NP_CONTINENTALNESS）逐个字段序列化。
 *
 * 用法: dump_noise <seed> <out.bin>
 *
 * 输出格式（小端，逐字段显式写出，不含结构体 padding）:
 *   char[4] magic  = "MNGP"
 *   u32     version= 1
 *   u64     seed
 *   u64     sha            (getVoronoiSHA(seed)，1:1 尺度 voronoi 采样要用)
 *   u32     npcount        (= 2)
 *   重复 npcount 次:
 *     u32   nptype           (4 = NP_SHIFT, 2 = NP_CONTINENTALNESS)
 *     f64   amplitude        (DoublePerlinNoise.amplitude)
 *     u32   cntA             (octA.octcnt)
 *     u32   cntB             (octB.octcnt)
 *     cntA 个（然后 cntB 个）PerlinNoise 记录:
 *       u8   perm[257]
 *       u8   h2
 *       f64  a, c, amplitude, lacunarity, d2, t2, b
 *
 * 说明: 本工具只跑在 CPU 上，仅负责“按种子生成噪声表”，采样在 GPU 上完成。
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#include "generator.h"
#include "biomes.h"
#include "biomenoise.h"
#include "noise.h"

static int wr(FILE *f, const void *p, size_t n)
{
    return fwrite(p, 1, n, f) == n;
}

static int wr_u32(FILE *f, uint32_t v) { return wr(f, &v, 4); }
static int wr_u64(FILE *f, uint64_t v) { return wr(f, &v, 8); }
static int wr_f64(FILE *f, double v)   { return wr(f, &v, 8); }
static int wr_u8(FILE *f, uint8_t v)   { return wr(f, &v, 1); }

static int dump_octaves(FILE *f, const OctaveNoise *on)
{
    int k;
    for (k = 0; k < on->octcnt; k++)
    {
        const PerlinNoise *p = on->octaves + k;
        if (!wr(f, p->d, 257)) return 0;      /* perm[257] */
        if (!wr_u8(f, p->h2)) return 0;
        if (!wr_f64(f, p->a)) return 0;
        if (!wr_f64(f, p->c)) return 0;
        if (!wr_f64(f, p->amplitude)) return 0;
        if (!wr_f64(f, p->lacunarity)) return 0;
        if (!wr_f64(f, p->d2)) return 0;
        if (!wr_f64(f, p->t2)) return 0;
        if (!wr_f64(f, p->b)) return 0;
    }
    return 1;
}

static int dump_dpn(FILE *f, const DoublePerlinNoise *dpn, int nptype)
{
    if (!wr_u32(f, (uint32_t)nptype)) return 0;
    if (!wr_f64(f, dpn->amplitude)) return 0;
    if (!wr_u32(f, (uint32_t)dpn->octA.octcnt)) return 0;
    if (!wr_u32(f, (uint32_t)dpn->octB.octcnt)) return 0;
    if (!dump_octaves(f, &dpn->octA)) return 0;
    if (!dump_octaves(f, &dpn->octB)) return 0;
    return 1;
}

static int write_one(Generator *g, uint64_t seed, const char *outPath)
{
    applySeed(g, DIM_OVERWORLD, seed);
    if (g->bn.nptype != -1)
    {
        fprintf(stderr, "unexpected nptype for seed %llu\n", (unsigned long long)seed);
        return 0;
    }
    const DoublePerlinNoise *shift = &g->bn.climate[NP_SHIFT];
    const DoublePerlinNoise *cont  = &g->bn.climate[NP_CONTINENTALNESS];
    FILE *f = fopen(outPath, "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", outPath); return 0; }
    int ok = 1;
    ok &= wr(f, "MNGP", 4);
    ok &= wr_u32(f, 1u);
    ok &= wr_u64(f, seed);
    ok &= wr_u64(f, g->sha);
    ok &= wr_u32(f, 2u);
    ok &= dump_dpn(f, shift, NP_SHIFT);
    ok &= dump_dpn(f, cont, NP_CONTINENTALNESS);
    if (fclose(f) != 0) ok = 0;
    return ok;
}

/* 批量模式: 一个进程吃一整段种子，setupGenerator 只做一次 */
static int run_batch(const char *listPath, const char *outDir)
{
    FILE *lf = fopen(listPath, "r");
    if (!lf) { fprintf(stderr, "cannot open %s\n", listPath); return 1; }

    Generator g;
    setupGenerator(&g, MC_1_18, 0);

    char line[128], path[1024];
    long n = 0, bad = 0;
    while (fgets(line, sizeof line, lf))
    {
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '\0' || *p == '\n' || *p == '\r' || *p == '#') continue;
        uint64_t seed = strtoull(p, NULL, 10);
        snprintf(path, sizeof path, "%s\\%llu.bin", outDir, (unsigned long long)seed);
        if (write_one(&g, seed, path)) n++;
        else bad++;
    }
    fclose(lf);
    fprintf(stderr, "batch: %ld ok, %ld failed\n", n, bad);
    return bad ? 1 : 0;
}

int main(int argc, char **argv)
{
    if (argc >= 4 && strcmp(argv[1], "--batch") == 0)
        return run_batch(argv[2], argv[3]);

    if (argc < 3)
    {
        fprintf(stderr, "usage: %s <seed> <out.bin>\n", argv[0]);
        fprintf(stderr, "       %s <seed> probe <x> <z> [<x> <z> ...]\n", argv[0]);
        fprintf(stderr, "       %s --batch <seeds.txt> <out_dir>\n", argv[0]);
        return 1;
    }

    uint64_t seed = strtoull(argv[1], NULL, 10);
    const char *outPath = argv[2];

    Generator g;
    setupGenerator(&g, MC_1_18, 0);          /* 1.18.2 群系生成 */
    applySeed(&g, DIM_OVERWORLD, seed);

    /* 调试用: 打印指定方块坐标的 climate 参数与群系 id */
    if (strcmp(outPath, "probe") == 0)
    {
        int a;
        for (a = 3; a + 1 < argc; a += 2)
        {
            int x = atoi(argv[a]), z = atoi(argv[a+1]);
            int64_t np[6] = {0};
            int x4, y4, z4;
            voronoiAccess3D(g.sha, x, 63, z, &x4, &y4, &z4);
            int id = sampleBiomeNoise(&g.bn, np, x4, y4, z4, NULL, 0);
            int idAt = getBiomeAt(&g, 1, x, 63, z);
            printf("(%d,%d) cell=(%d,%d,%d) np=[%lld,%lld,%lld,%lld,%lld,%lld] "
                   "biomeNoise=%d getBiomeAt=%d\n",
                   x, z, x4, y4, z4,
                   (long long)np[0], (long long)np[1], (long long)np[2],
                   (long long)np[3], (long long)np[4], (long long)np[5],
                   id, idAt);
        }
        return 0;
    }

    if (g.bn.nptype != -1)
    {
        fprintf(stderr, "unexpected: BiomeNoise is initialized for a single climate\n");
        return 1;
    }

    const DoublePerlinNoise *shift = &g.bn.climate[NP_SHIFT];
    const DoublePerlinNoise *cont  = &g.bn.climate[NP_CONTINENTALNESS];

    FILE *f = fopen(outPath, "wb");
    if (!f)
    {
        fprintf(stderr, "cannot write %s\n", outPath);
        return 1;
    }

    int ok = 1;
    ok &= wr(f, "MNGP", 4);
    ok &= wr_u32(f, 1u);
    ok &= wr_u64(f, seed);
    ok &= wr_u64(f, g.sha);
    ok &= wr_u32(f, 2u);
    ok &= dump_dpn(f, shift, NP_SHIFT);
    ok &= dump_dpn(f, cont, NP_CONTINENTALNESS);
    if (fclose(f) != 0) ok = 0;

    if (!ok)
    {
        fprintf(stderr, "write error on %s\n", outPath);
        return 1;
    }

    fprintf(stderr,
        "seed=%llu sha=0x%016llx shift(amp=%.17g octA=%d octB=%d) "
        "cont(amp=%.17g octA=%d octB=%d)\n",
        (unsigned long long)seed, (unsigned long long)g.sha,
        shift->amplitude, shift->octA.octcnt, shift->octB.octcnt,
        cont->amplitude, cont->octA.octcnt, cont->octB.octcnt);
    return 0;
}
