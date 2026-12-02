"""
grain.py —— 种子级「颗粒感」打分与富集分析（不采样世界，每种子约 11 ms）

原理（对应 cubiomes noise.c 的 perlinInit / samplePerlin）：
    每个 perlin 倍频初始化时抽 3 个随机偏移 a,b,c ∈ [0,256)；
    大陆性噪声采样时 y 恒为 0，于是真正决定"切到 3D 立方体哪一层"的是
        d2 = frac(b)
    d2 越接近 0.5（立方体中间）插值起伏越剧烈 —— 颗粒感强；
    d2 越接近 0 / 1（切在格点平面上）越平滑。
    把 phi(d2) = 4*d*(1-d) 按倍频振幅加权求和，即种子级颗粒感分数。

用法：
    python gpu\\grain.py score   [--out grain_scores.csv] [--jobs N] [--limit N]
    python gpu\\grain.py analyze [--in grain_scores.csv]

score 从当前目录所有 result_*.csv 里收集种子（去重），逐颗 dump 噪声表算分。
analyze 把分数和已测的最大岛面积对齐，输出按颗粒感取前若干百分位时的覆盖率。
"""
import argparse
import csv
import glob
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DUMP_EXE = os.path.join(HERE, "dump_noise.exe")

MAXOCT = 9
NP_SHIFT = 4
NP_CONT = 2
PHI_COLS = 18          # 大陆性 2 组 × 9 个倍频


def read_meta(path):
    """只解析 meta（h2,a,c,amp,lac,d2,t2,b），perm 表只跳过"""
    with open(path, "rb") as f:
        blob = f.read()
    if blob[:4] != b"MNGP":
        raise ValueError("bad magic")
    # 布局：magic(4) ver(4) seed(8) sha(8) npcount(4)
    off = 4 + 4 + 8 + 8 + 4
    (npcount,) = struct.unpack_from("<I", blob, 4 + 4 + 8 + 8)
    meta = [[[[0.0] * 8 for _ in range(MAXOCT)] for _ in range(2)] for _ in range(2)]
    for _ in range(npcount):
        (nptype,) = struct.unpack_from("<I", blob, off); off += 4
        off += 8                                      # amp
        (ca,) = struct.unpack_from("<I", blob, off); off += 4
        (cb,) = struct.unpack_from("<I", blob, off); off += 4
        dpn = 0 if nptype == NP_SHIFT else 1
        for s, cnt in ((0, ca), (1, cb)):
            for k in range(cnt):
                off += 257                            # perm 表
                meta[dpn][s][k][0] = struct.unpack_from("<B", blob, off)[0]; off += 1
                meta[dpn][s][k][1:8] = struct.unpack_from("<7d", blob, off); off += 56
    return meta


def _score_from_meta(seed, meta):
    """由噪声 meta 计算 (seed, g_amp, g_sq, phi_min, n_strong, phi0..phi17)"""
    phis, weights = [], []
    for s in range(2):
        for k in range(9):
            d2 = meta[1][s][k][5]          # 1 = continentalness（0 是 shift）
            amp = meta[1][s][k][3]
            phis.append(4.0 * d2 * (1.0 - d2))
            weights.append(amp)

    wsum = sum(weights) or 1.0
    g_amp = sum(w * p for w, p in zip(weights, phis)) / wsum
    w2 = sum(w * w for w in weights) or 1.0
    g_sq = sum(w * w * p for w, p in zip(weights, phis)) / w2
    n_strong = sum(1 for p in phis if p >= 0.6)
    return [seed, g_amp, g_sq, min(phis), n_strong] + phis


def score_seed(seed):
    """单颗打分（保留给调试/兼容用）"""
    path = os.path.join(tempfile.gettempdir(), "grain_%d_%d.bin" % (seed, os.getpid()))
    try:
        subprocess.run([DUMP_EXE, str(seed), path], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        meta = read_meta(path)
    finally:
        if os.path.exists(path):
            os.remove(path)
    return _score_from_meta(seed, meta)


def score_batch(seeds):
    """批量打分：一次 dump_noise --batch 处理一批种子（setupGenerator 只做一次）。

    返回与 seeds 顺序一致的分数行列表。实测单进程约 1.8k 颗/秒（旧逐颗方式约 70 颗/秒/进程）。
    """
    if not seeds:
        return []
    tmpdir = tempfile.mkdtemp(prefix="grainb_")
    try:
        list_path = os.path.join(tmpdir, "seeds.txt")
        with open(list_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(str(s) for s in seeds))
        subprocess.run([DUMP_EXE, "--batch", list_path, tmpdir], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        rows = []
        for seed in seeds:
            name = "%d.bin" % (seed & 0xFFFFFFFFFFFFFFFF)
            path = os.path.join(tmpdir, name)
            meta = read_meta(path)
            os.remove(path)
            rows.append(_score_from_meta(seed, meta))
        return rows
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def collect_seed_results():
    """所有 result_*.csv 里的种子 -> 最大岛面积（取各文件最大值）

    结果文件统一放在 grain_runs\\results，根目录也扫一遍以兼容旧文件。
    """
    best = {}
    patterns = [os.path.join(ROOT, "result_*_r*_c*_s*.csv"),
                os.path.join(ROOT, "grain_runs", "results", "result_*_r*_c*_s*.csv")]
    for g in [p for pat in patterns for p in glob.glob(pat)]:
        try:
            with open(g, "r", encoding="utf-8-sig", newline="") as fh:
                for r in csv.DictReader(fh):
                    try:
                        s = int(r["seed"]); a = int(r["largest_area"])
                    except (KeyError, ValueError):
                        continue
                    if a > best.get(s, 0):
                        best[s] = a
        except OSError:
            continue
    return best


def cmd_score(args):
    if args.frm is not None:
        if args.to is None or args.to < args.frm:
            sys.exit("--from 需要配合 --to，且 to >= from")
        seeds = list(range(args.frm, args.to + 1))
    else:
        best = collect_seed_results()
        seeds = sorted(best)
    if args.limit:
        seeds = seeds[:args.limit]
    print("seeds to score: %d" % len(seeds), flush=True)

    header = ["seed", "g_amp", "g_sq", "phi_min", "n_strong"] + \
             ["phi%d" % i for i in range(PHI_COLS)]
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    done = 0
    batch = max(1, args.batch)
    chunks = [seeds[i:i + batch] for i in range(0, len(seeds), batch)]
    with open(out, "w", encoding="utf-8", newline="\r\n") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            for rows in ex.map(score_batch, chunks):
                for row in rows:
                    w.writerow(["%d" % row[0]] + ["%.6f" % v if isinstance(v, float) else str(v)
                                                  for v in row[1:]])
                done += len(rows)
                if done // 20000 > (done - len(rows)) // 20000:
                    fh.flush()
                    print("  %d/%d" % (done, len(seeds)), flush=True)
    print("wrote", out, done)


def cmd_analyze(args):
    src = args.inp if os.path.isabs(args.inp) else os.path.join(ROOT, args.inp)
    best = collect_seed_results()
    rows = []
    with open(src, "r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            s = int(r["seed"])
            if s not in best:
                continue
            rows.append((float(r["g_sq"]), float(r["g_amp"]), int(r["n_strong"]),
                         best[s], s))
    rows.sort(key=lambda x: -x[0])
    n = len(rows)
    print("joined seeds: %d" % n)
    print("base rates:", " ".join(
        ">=%.1fM %d" % (t / 1e6, sum(1 for r in rows if r[3] >= t))
        for t in (3e6, 3.5e6, 4e6, 4.5e6, 5e6)))

    for pct in (5, 8, 10, 15, 20, 30, 50):
        m = max(1, int(round(n * pct / 100.0)))
        top = rows[:m]
        parts = []
        for t in (3e6, 3.5e6, 4e6, 4.5e6, 5e6):
            tot = sum(1 for r in rows if r[3] >= t)
            got = sum(1 for r in top if r[3] >= t)
            parts.append(">=%.1fM %d/%d(%.0f%%)" % (t / 1e6, got, tot,
                                                    100.0 * got / max(tot, 1)))
        print("top %2d%% (n=%6d): %s" % (pct, m, "  ".join(parts)))


def cmd_pick(args):
    src = args.inp if os.path.isabs(args.inp) else os.path.join(ROOT, args.inp)
    rows = []
    with open(src, "r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append((float(r[args.metric]), int(r["seed"])))
    rows.sort(key=lambda x: -x[0])
    if args.min_score > 0:
        # 固定阈值模式：只保留分数 >= min_score 的种子（可能为空）
        # max_score > 0 时只取 [min_score, max_score) 这一段，用于给 GPU 填空的补扫池
        sel = [(v, s) for v, s in rows
               if v >= args.min_score and (args.max_score <= 0 or v < args.max_score)]
        desc = "%s >= %.4f" % (args.metric, args.min_score)
        if args.max_score > 0:
            desc = "%.4f <= %s < %.4f" % (args.min_score, args.metric, args.max_score)
        if args.limit > 0:
            sel = sel[:args.limit]
            desc += ", top %d" % args.limit
    else:
        n = max(1, int(round(len(rows) * args.pct / 100.0)))
        sel = rows[:n]
        desc = "top %.1f%% by %s" % (args.pct, args.metric)
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    with open(out, "w", encoding="utf-8", newline="\r\n") as fh:
        for _, s in sel:
            fh.write("%d\n" % s)
    print("picked %d/%d (%s) -> %s" % (len(sel), len(rows), desc, out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("score")
    p1.add_argument("--out", default="grain_scores.csv")
    p1.add_argument("--jobs", type=int, default=max(2, (os.cpu_count() or 4) // 2))
    p1.add_argument("--limit", type=int, default=0)
    p1.add_argument("--batch", type=int, default=512,
                    help="每个 dump_noise --batch 子进程处理的种子数（默认 512）")
    p1.add_argument("--from", dest="frm", type=int, default=None,
                    help="种子区间起点（不填则用 result_*.csv 里已扫过的种子）")
    p1.add_argument("--to", type=int, default=None)
    p1.set_defaults(func=cmd_score)

    p2 = sub.add_parser("analyze")
    p2.add_argument("--in", dest="inp", default="grain_scores.csv")
    p2.set_defaults(func=cmd_analyze)

    p3 = sub.add_parser("pick")
    p3.add_argument("--in", dest="inp", default="grain_scores.csv")
    p3.add_argument("--pct", type=float, default=10.0)
    p3.add_argument("--min-score", dest="min_score", type=float, default=0.0,
                    help=">0 时改用固定阈值（替代 --pct），0 表示按百分比取")
    p3.add_argument("--max-score", dest="max_score", type=float, default=0.0,
                    help=">0 时只取 [min-score, max-score) 区间，给 GPU 填空用")
    p3.add_argument("--limit", type=int, default=0,
                    help="最多取多少颗（0 = 不限）")
    p3.add_argument("--metric", default="g_sq")
    p3.add_argument("--out", default="seeds_pick.txt")
    p3.set_defaults(func=cmd_pick)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
