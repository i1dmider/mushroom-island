"""
lattice_probe.py —— 验证「低倍频格点约束」能否预测大蘑菇岛

原理：大陆性 C 由 2 组 × 9 个倍频叠加，最低倍频决定大尺度结构；格点值全为
强负时，Perlin 插值出来的整片区域也会偏低。这里从 dump_noise 的噪声表逐位
复刻 cubiomes 的 samplePerlin / sampleDoublePerlin，算出任意坐标的 C。

用法：
    python gpu\\lattice_probe.py one <seed> <cx> <cz> [--half 3]
    python gpu\\lattice_probe.py batch <csv> [--limit N] [--jobs N]
"""
import argparse
import csv
import math
import os
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DUMP = os.path.join(HERE, "dump_noise.exe")

NP_CONT = 2          # 大陆性噪声的 nptype
MUSH = -1.05         # 蘑菇岛判据：C < -1.05


def read_full(path):
    """解析完整噪声表，返回 {nptype: (dpamp, [octA, octB])}，每个 oct 是元组列表"""
    with open(path, "rb") as f:
        blob = f.read()
    if blob[:4] != b"MNGP":
        raise ValueError("bad magic")
    (npcount,) = struct.unpack_from("<I", blob, 4 + 4 + 8 + 8)
    off = 4 + 4 + 8 + 8 + 4
    out = {}
    for _ in range(npcount):
        (nptype,) = struct.unpack_from("<I", blob, off); off += 4
        (dpamp,) = struct.unpack_from("<d", blob, off); off += 8
        (ca,) = struct.unpack_from("<I", blob, off); off += 4
        (cb,) = struct.unpack_from("<I", blob, off); off += 4
        sets = []
        for cnt in (ca, cb):
            lst = []
            for _k in range(cnt):
                perm = blob[off:off + 257]; off += 257
                (h2,) = struct.unpack_from("<b", blob, off); off += 1
                a, c, amp, lac, d2, t2, b = struct.unpack_from("<7d", blob, off); off += 56
                lst.append((perm, h2, a, c, amp, lac, d2, t2, b))
            sets.append(lst)
        out[nptype] = (dpamp, sets)
    return out


def indexed_lerp(idx, a, b, c):
    """cubiomes noise.c 的 indexedLerp（16 个梯度方向）"""
    i = idx & 15
    if i == 0:  return a + b
    if i == 1:  return -a + b
    if i == 2:  return a - b
    if i == 3:  return -a - b
    if i == 4:  return a + c
    if i == 5:  return -a + c
    if i == 6:  return a - c
    if i == 7:  return -a - c
    if i == 8:  return b + c
    if i == 9:  return -b + c
    if i == 10: return b - c
    if i == 11: return -b - c
    if i == 12: return a + b
    if i == 13: return -b + c
    if i == 14: return -a + b
    return -b - c


def sample_perlin(p, d1, d2, d3):
    """对应 cubiomes samplePerlin(noise, d1, d2, d3, 0, 0)；y=0 时走预存的 d2/h2/t2"""
    perm, h2s, a, c, _amp, _lac, pd2, pt2, _b = p
    if d2 == 0.0:
        d2 = pd2
        h2 = h2s & 255
        t2 = pt2
    else:
        d2 += p[8]
        i2 = math.floor(d2)
        d2 -= i2
        h2 = int(i2) & 255
        t2 = d2 * d2 * d2 * (d2 * (d2 * 6.0 - 15.0) + 10.0)

    d1 += a
    d3 += c
    i1 = math.floor(d1); d1 -= i1
    i3 = math.floor(d3); d3 -= i3
    h1 = int(i1) & 255
    h3 = int(i3) & 255
    t1 = d1 * d1 * d1 * (d1 * (d1 * 6.0 - 15.0) + 10.0)
    t3 = d3 * d3 * d3 * (d3 * (d3 * 6.0 - 15.0) + 10.0)

    idx = perm
    a1 = (idx[h1] + h2) & 255
    b1 = (idx[h1 + 1] + h2) & 255
    a2 = (idx[a1] + h3) & 255
    b2 = (idx[b1] + h3) & 255
    a3 = (idx[a1 + 1] + h3) & 255
    b3 = (idx[b1 + 1] + h3) & 255

    l1 = indexed_lerp(idx[a2], d1, d2, d3)
    l2 = indexed_lerp(idx[b2], d1 - 1, d2, d3)
    l3 = indexed_lerp(idx[a3], d1, d2 - 1, d3)
    l4 = indexed_lerp(idx[b3], d1 - 1, d2 - 1, d3)
    l5 = indexed_lerp(idx[a2 + 1], d1, d2, d3 - 1)
    l6 = indexed_lerp(idx[b2 + 1], d1 - 1, d2, d3 - 1)
    l7 = indexed_lerp(idx[a3 + 1], d1, d2 - 1, d3 - 1)
    l8 = indexed_lerp(idx[b3 + 1], d1 - 1, d2 - 1, d3 - 1)

    l1 = l1 + t1 * (l2 - l1)
    l3 = l3 + t1 * (l4 - l3)
    l5 = l5 + t1 * (l6 - l5)
    l7 = l7 + t1 * (l8 - l7)
    l1 = l1 + t2 * (l3 - l1)
    l5 = l5 + t2 * (l7 - l5)
    return l1 + t3 * (l5 - l1)


def sample_octave(lst, x, y, z):
    v = 0.0
    for p in lst:
        lf = p[5]
        v += p[4] * sample_perlin(p, x * lf, y * lf, z * lf)
    return v


def sample_dpn(dpn, x, y, z, nmax=None):
    """nmax 只累加前 nmax 个（最低频）倍频，用于隔离大尺度结构"""
    dpamp, sets = dpn
    f = 337.0 / 331.0
    a = sample_octave(sets[0] if nmax is None else sets[0][:nmax], x, y, z)
    b = sample_octave(sets[1] if nmax is None else sets[1][:nmax], x * f, y * f, z * f)
    return (a + b) * dpamp


def load_noise(seed):
    path = os.path.join(tempfile.gettempdir(), "lat_%d_%d.bin" % (seed, os.getpid()))
    try:
        subprocess.run([DUMP, str(seed), path], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        d = read_full(path)
    finally:
        if os.path.exists(path):
            os.remove(path)
    return d


def c_at4(d, x4, z4, nmax=None):
    """1:4 坐标下的 C（与内核一致，忽略 ±1 单元格的 voronoi 抖动）"""
    shift = d[4]
    cont = d[NP_CONT]
    sx = sample_dpn(shift, x4, 0.0, z4)
    sz = sample_dpn(shift, z4, x4, 0.0)
    return sample_dpn(cont, x4 + sx * 4.0, 0.0, z4 + sz * 4.0, nmax)


def c_at(d, x, z):
    """方块坐标入口：降到 1:4 单元格后采样"""
    return c_at4(d, math.floor((x - 2) / 4.0), math.floor((z - 2) / 4.0))


def cmd_one(args):
    d = load_noise(args.seed)
    dpamp, sets = d[NP_CONT]
    print("seed %d  dpn.amp=%.6f  octA=%d octB=%d" % (args.seed, dpamp, len(sets[0]), len(sets[1])))
    print("octave lacunarity / amplitude:")
    for si, st in enumerate(sets):
        for k, p in enumerate(st):
            print("  set%d[%d] lac=%-12.6f amp=%+.6f d2=%.6f" % (si, k, p[5], p[4], p[6]))
    # 最低倍频的格距 = 1 / lacunarity（方块）
    lac0 = sets[0][0][5]
    step = 1.0 / lac0 if lac0 else 512.0
    print("\nlowest-octave lattice step = %.1f blocks" % step)

    half = args.half
    cx, cz = args.cx, args.cz
    gx0 = math.floor(cx / step) * step        # 对齐到格点
    gz0 = math.floor(cz / step) * step
    print("\nC at lattice nodes (rows = x, cols = z), mushroom if < %.2f" % MUSH)
    vals = []
    for i in range(-half, half + 1):
        row = []
        for j in range(-half, half + 1):
            x = gx0 + i * step
            z = gz0 + j * step
            row.append(c_at(d, x, z))
        vals.append(row)
        print("  " + " ".join("%+7.3f" % v for v in row))
    flat = [v for r in vals for v in r]
    print("\nmin=%+.3f max=%+.3f mean=%+.3f  all_mush=%s"
          % (min(flat), max(flat), sum(flat) / len(flat), all(v < MUSH for v in flat)))

    # 中心点采样，用于核对 GPU 扫描器的判定
    print("C at exact center (%.0f, %.0f) = %+.4f" % (cx, cz, c_at(d, cx, cz)))


def probe_row(t):
    """给 batch 用：在 bbox 内找真实最低 C 点，再看该点的低倍频格点"""
    seed, area, cx, cz, bx0, bx1, bz0, bz1 = t
    d = load_noise(seed)
    lac0 = d[NP_CONT][1][0][0][5]
    step = 1.0 / lac0 if lac0 else 512.0

    # 先在 bbox 内粗找最低点（步长 256 方块）
    best_v, best_x, best_z = 1e9, cx, cz
    for x in range(int(bx0), int(bx1) + 1, 256):
        for z in range(int(bz0), int(bz1) + 1, 256):
            v = c_at(d, x, z)
            if v < best_v:
                best_v, best_x, best_z = v, x, z

    # 以最低点为中心取 3x3 低倍频格点
    x4 = (best_x - 2) / 4.0
    z4 = (best_z - 2) / 4.0
    gx4 = math.floor(x4 / step) * step
    gz4 = math.floor(z4 / step) * step
    lo1, lo3 = [], []
    for i in range(-1, 2):
        for j in range(-1, 2):
            lo1.append(c_at4(d, gx4 + i * step, gz4 + j * step, 1))
            lo3.append(c_at4(d, gx4 + i * step, gz4 + j * step, 3))
    m = lambda v: sum(v) / len(v)
    return (seed, area, m(lo1), m(lo3), min(lo3), max(lo3),
            sum(1 for v in lo3 if v < MUSH), best_v)


def cmd_batch(args):
    rows = []
    with open(args.csv, "r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                rows.append((int(r["seed"]), int(r["largest_area"]),
                             float(r["center_x"]), float(r["center_z"]),
                             float(r["bbox_x0"]), float(r["bbox_x1"]),
                             float(r["bbox_z0"]), float(r["bbox_z1"])))
            except (KeyError, ValueError):
                continue
    if args.limit:
        rows = rows[:args.limit]
    print("probe %d seeds ..." % len(rows))
    out = []
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for k, res in enumerate(ex.map(probe_row, rows, chunksize=32), 1):
            out.append(res)
            if k % 500 == 0:
                print("  %d/%d" % (k, len(rows)))
    out.sort(key=lambda t: -t[1])
    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seed", "area", "lo1_mean", "lo3_mean", "lo3_min", "lo3_max", "lo3_hits", "full_mean"])
        w.writerows(out)
    print("wrote %s" % args.out)
    print("\n%-10s %7s %8s %8s %8s %8s %8s"
          % ("area band", "n", "lo1", "lo3", "lo3min", "lo3max", "hits"))
    bands = [(4500000, 1 << 60, ">=4.5M"), (4000000, 4500000, "4.0-4.5"),
             (3500000, 4000000, "3.5-4.0"), (3000000, 3500000, "3.0-3.5"),
             (0, 3000000, "<3.0")]
    for lo, hi, name in bands:
        sel = [r for r in out if lo <= r[1] < hi]
        if not sel:
            continue
        n = len(sel)
        print("%-10s %7d %+8.3f %+8.3f %+8.3f %+8.3f %8.2f"
              % (name, n,
                 sum(r[2] for r in sel) / n,
                 sum(r[3] for r in sel) / n,
                 sum(r[4] for r in sel) / n,
                 sum(r[5] for r in sel) / n,
                 sum(r[6] for r in sel) / n))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("one")
    p1.add_argument("seed", type=int)
    p1.add_argument("cx", type=float)
    p1.add_argument("cz", type=float)
    p1.add_argument("--half", type=int, default=2)
    p1.set_defaults(fn=cmd_one)
    p2 = sub.add_parser("batch")
    p2.add_argument("csv")
    p2.add_argument("--limit", type=int, default=0)
    p2.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p2.add_argument("--out", default="lattice_probe.csv")
    p2.set_defaults(fn=cmd_batch)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
