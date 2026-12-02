/*
 * mushroom_scan.c —— 基于 cubiomes 的 1.18+ 蘑菇岛掩码采样器
 *
 * 用法: mushroom_scan <seed> <x0> <z0> <sizeBlocks> <out.bin>
 * 输出: 文本头 "n x0 z0\n"，随后 n*n 字节掩码（1=蘑菇岛，0=其它）
 * 网格步长 4 格，与游戏原生群系分辨率一致。
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "generator.h"
#include "biomes.h"

int main(int argc, char **argv)
{
    if (argc != 6)
    {
        fprintf(stderr, "usage: %s <seed> <x0> <z0> <size> <out.bin>\n", argv[0]);
        return 1;
    }

    uint64_t seed = strtoull(argv[1], NULL, 10);
    int x0 = atoi(argv[2]);
    int z0 = atoi(argv[3]);
    int size = atoi(argv[4]) & ~3; /* 对齐到 4 格 */
    const char *outPath = argv[5];

    if (size < 4)
    {
        fprintf(stderr, "size must be >= 4\n");
        return 1;
    }

    int n = size / 4;
    unsigned char *mask = (unsigned char *)calloc((size_t)n * n, 1);
    if (!mask)
    {
        fprintf(stderr, "out of memory\n");
        return 1;
    }

    Generator g;
    setupGenerator(&g, MC_1_18, 0); /* 1.18.2 群系生成 */
    applySeed(&g, DIM_OVERWORLD, seed);

    long hits = 0;
    for (int j = 0; j < n; j++)
    {
        for (int i = 0; i < n; i++)
        {
            int x = x0 + 4 * i;
            int z = z0 + 4 * j;
            /* y=63 是海平面，取该列的群系；蘑菇岛由二维参数决定，任意 y 结果一致 */
            int id = getBiomeAt(&g, 1, x, 63, z);
            if (id == mushroom_fields)
            {
                mask[(size_t)j * n + i] = 1;
                hits++;
            }
        }
    }

    FILE *f = fopen(outPath, "wb");
    if (!f)
    {
        fprintf(stderr, "cannot write %s\n", outPath);
        free(mask);
        return 1;
    }
    fprintf(f, "%d %d %d %d\n", n, n, x0, z0);
    fwrite(mask, 1, (size_t)n * n, f);
    fclose(f);

    fprintf(stderr, "grid=%dx%d step=4 blocks, mushroom cells=%ld\n", n, n, hits);
    free(mask);
    return 0;
}
