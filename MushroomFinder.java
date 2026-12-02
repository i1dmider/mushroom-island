import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;

/**
 * 蘑菇岛连通域查找器（1.18.2）
 *
 * 单个种子:
 *   java MushroomFinder.java <seed> [centerX centerZ radius]
 *
 * 批量扫描 + CSV:
 *   java MushroomFinder.java --seeds <from>:<to> [--cx X] [--cz Z] [--radius R]
 *                            [--csv out.csv] [--no-grow]
 *
 * 示例:
 *   java MushroomFinder.java 888880641529027638 -7643 -22 4000
 *   java MushroomFinder.java --seeds 1:100 --radius 3000 --csv scan_1_100.csv
 *
 * 依赖同目录下的 mushroom_scan(.exe)（由 mushroom_scan.c + cubiomes 编译）。
 * 可用 -Dmush.exe=路径 指定可执行文件。
 */
public class MushroomFinder {

    static final class Island {
        final long area;      // 格^2（每格 4x4 = 16 格^2）
        final int minI, minJ, maxI, maxJ;

        Island(long area, int minI, int minJ, int maxI, int maxJ) {
            this.area = area;
            this.minI = minI;
            this.minJ = minJ;
            this.maxI = maxI;
            this.maxJ = maxJ;
        }
    }

    static final class Scan {
        final int n, originX, originZ;
        final List<Island> islands;
        final long total;

        Scan(int n, int originX, int originZ, List<Island> islands, long total) {
            this.n = n;
            this.originX = originX;
            this.originZ = originZ;
            this.islands = islands;
            this.total = total;
        }
    }

    static final class Best {
        final long seed, area;
        final int cx, cz;

        Best(long seed, long area, int cx, int cz) {
            this.seed = seed;
            this.area = area;
            this.cx = cx;
            this.cz = cz;
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length == 0) {
            printUsage();
            return;
        }

        String exe = System.getProperty("mush.exe");
        if (exe == null) {
            exe = Files.exists(Path.of("mushroom_scan.exe")) ? "mushroom_scan.exe" : "mushroom_scan";
        }

        if (args[0].equals("--seeds")) {
            batch(args, exe);
        } else {
            single(args, exe);
        }
    }

    private static void printUsage() {
        System.out.println("Single seed:");
        System.out.println("  java MushroomFinder.java <seed> [centerX centerZ radius]");
        System.out.println("Batch + CSV:");
        System.out.println("  java MushroomFinder.java --seeds <from>:<to> [--cx X] [--cz Z] [--radius R]");
        System.out.println("                           [--csv out.csv] [--no-grow]");
        System.out.println();
        System.out.println("Examples:");
        System.out.println("  java MushroomFinder.java 888880641529027638 -7643 -22 4000");
        System.out.println("  java MushroomFinder.java --seeds 1:100 --radius 3000 --csv scan_1_100.csv");
    }

    // ------------------------------------------------------------------ single

    private static void single(String[] args, String exe) throws Exception {
        long seed = Long.parseLong(args[0]);
        int cx = args.length > 1 ? Integer.parseInt(args[1]) : 0;
        int cz = args.length > 2 ? Integer.parseInt(args[2]) : 0;
        int radius = args.length > 3 ? Integer.parseInt(args[3]) : 3000;

        Scan sc = scan(seed, cx, cz, radius, exe, true);

        System.out.printf("%nSeed %d | scan %dx%d blocks (4-block grid) | origin (%d, %d)%n",
                seed, sc.n * 4, sc.n * 4, sc.originX, sc.originZ);
        System.out.printf("Islands: %d | total mushroom area: %,d blocks^2%n",
                sc.islands.size(), sc.total);
        System.out.println("(area is the biome footprint, includes shallow water; 4-block quantized)");

        if (sc.islands.isEmpty()) {
            System.out.println("No mushroom island in this area.");
            return;
        }

        System.out.printf("%n%-5s %16s %11s  %-16s %s%n",
                "Rank", "Area(blocks^2)", "Span(blk)", "Center (x, z)", "BBox x / z");
        System.out.println("--------------------------------------------------------------------------------");

        int top = Math.min(10, sc.islands.size());
        for (int k = 0; k < top; k++) {
            Island is = sc.islands.get(k);
            int bx0 = sc.originX + is.minI * 4;
            int bx1 = sc.originX + is.maxI * 4 + 3;
            int bz0 = sc.originZ + is.minJ * 4;
            int bz1 = sc.originZ + is.maxJ * 4 + 3;
            int span = Math.max(bx1 - bx0 + 1, bz1 - bz0 + 1);
            int mx = (bx0 + bx1) / 2;
            int mz = (bz0 + bz1) / 2;
            System.out.printf("%-5d %,16d %11d  (%-7d, %-7d)  x:%d..%d  z:%d..%d%n",
                    k + 1, is.area, span, mx, mz, bx0, bx1, bz0, bz1);
        }
    }

    // ------------------------------------------------------------------- batch

    private static void batch(String[] args, String exe) throws Exception {
        long from = 0, to = 0;
        boolean hasRange = false;
        int cx = 0, cz = 0, radius = 3000;
        String csvPath = null;
        boolean grow = true;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--seeds": {
                    String[] t = args[++i].split(":");
                    if (t.length != 2) throw new IllegalArgumentException("--seeds 需要 from:to");
                    from = Long.parseLong(t[0].trim());
                    to = Long.parseLong(t[1].trim());
                    hasRange = true;
                    break;
                }
                case "--cx": cx = Integer.parseInt(args[++i]); break;
                case "--cz": cz = Integer.parseInt(args[++i]); break;
                case "--radius": radius = Integer.parseInt(args[++i]); break;
                case "--csv": csvPath = args[++i]; break;
                case "--no-grow": grow = false; break;
                default:
                    System.err.println("unknown option: " + args[i]);
                    printUsage();
                    return;
            }
        }

        if (!hasRange) {
            System.err.println("missing --seeds <from>:<to>");
            return;
        }
        if (to < from) {
            long t = from;
            from = to;
            to = t;
        }
        if (radius < 1) radius = 1;

        long totalSeeds = to - from + 1;
        List<Best> bests = new ArrayList<>();

        BufferedWriter csv = null;
        try {
            if (csvPath != null) {
                csv = Files.newBufferedWriter(Path.of(csvPath), StandardCharsets.UTF_8);
                csv.write("seed,found,island_count,total_area,largest_area,span,center_x,center_z,bbox_x0,bbox_x1,bbox_z0,bbox_z1");
                csv.newLine();
                csv.flush();
            }

            long done = 0;
            for (long seed = from; ; seed++) {
                done++;

                // 窗口被岛切到边缘时自动放大，最多放两次
                int r = radius;
                Scan sc = scan(seed, cx, cz, r, exe, false);
                for (int g = 0; g < 2; g++) {
                    Island top = sc.islands.isEmpty() ? null : sc.islands.get(0);
                    if (!grow || top == null || r >= 32000 || !touchesEdge(top, sc.n)) break;
                    r *= 2;
                    sc = scan(seed, cx, cz, r, exe, false);
                }

                Island top = sc.islands.isEmpty() ? null : sc.islands.get(0);
                String desc;
                long largest = 0;
                int span = 0, mx = 0, mz = 0;
                int bx0 = 0, bx1 = 0, bz0 = 0, bz1 = 0;

                if (top == null) {
                    desc = "no island";
                } else {
                    bx0 = sc.originX + top.minI * 4;
                    bx1 = sc.originX + top.maxI * 4 + 3;
                    bz0 = sc.originZ + top.minJ * 4;
                    bz1 = sc.originZ + top.maxJ * 4 + 3;
                    span = Math.max(bx1 - bx0 + 1, bz1 - bz0 + 1);
                    mx = (bx0 + bx1) / 2;
                    mz = (bz0 + bz1) / 2;
                    largest = top.area;
                    desc = String.format("%,d blocks^2 @ (%d, %d), span %d", largest, mx, mz, span);
                    bests.add(new Best(seed, largest, mx, mz));
                }

                System.out.printf("[%d/%d] seed %d: %s%n", done, totalSeeds, seed, desc);

                if (csv != null) {
                    csv.write(String.format(Locale.ROOT, "%d,%b,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d",
                            seed, top != null, sc.islands.size(), sc.total,
                            largest, span, mx, mz, bx0, bx1, bz0, bz1));
                    csv.newLine();
                    csv.flush();
                }

                if (seed == to || seed == Long.MAX_VALUE) break;
            }
        } finally {
            if (csv != null) csv.close();
        }

        if (csvPath == null) {
            bests.sort((a, b) -> Long.compare(b.area, a.area));
            System.out.printf("%nTop %d seeds by largest island:%n", Math.min(10, bests.size()));
            System.out.printf("%-6s %16s  %-18s%n", "Seed", "Area(blocks^2)", "Center (x, z)");
            int topN = Math.min(10, bests.size());
            for (int i = 0; i < topN; i++) {
                Best b = bests.get(i);
                System.out.printf("%-6d %,16d  (%d, %d)%n", b.seed, b.area, b.cx, b.cz);
            }
        } else {
            System.out.println("\nCSV written to: " + Path.of(csvPath).toAbsolutePath());
        }
    }

    private static boolean touchesEdge(Island is, int n) {
        return is.minI == 0 || is.minJ == 0 || is.maxI == n - 1 || is.maxJ == n - 1;
    }

    // -------------------------------------------------------------------- scan

    private static Scan scan(long seed, int cx, int cz, int radius, String exe, boolean verbose) throws Exception {
        int size = (radius * 2) & ~3;
        if (size < 4) size = 4;
        int x0 = cx - size / 2;
        int z0 = cz - size / 2;

        Path tmp = Files.createTempFile("mush_", ".bin");
        try {
            ProcessBuilder pb = new ProcessBuilder(
                    exe,
                    Long.toString(seed),
                    Integer.toString(x0),
                    Integer.toString(z0),
                    Integer.toString(size),
                    tmp.toString());
            pb.redirectErrorStream(true);
            Process p = pb.start();

            StringBuilder out = new StringBuilder();
            try (BufferedReader r = new BufferedReader(new InputStreamReader(p.getInputStream()))) {
                String line;
                while ((line = r.readLine()) != null) {
                    if (verbose) System.out.println("[scan] " + line);
                    else out.append(line).append('\n');
                }
            }
            int code = p.waitFor();
            if (code != 0) {
                System.err.println("scan failed (exit " + code + ") for seed " + seed + ": " + out);
                throw new IOException("scanner failed");
            }

            int[] hdr = readHeader(tmp);   // {n, x0, z0}
            int n = hdr[0];
            byte[] mask = readMask(tmp, n);

            List<Island> islands = findIslands(mask, n);
            long total = 0;
            for (Island is : islands) total += is.area;

            return new Scan(n, hdr[1], hdr[2], islands, total);
        } finally {
            Files.deleteIfExists(tmp);
        }
    }

    /** 读取文本头 "n x0 z0"，返回 {n, x0, z0} */
    private static int[] readHeader(Path p) throws IOException {
        try (InputStream in = Files.newInputStream(p)) {
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            int b;
            while ((b = in.read()) != -1 && b != '\n') bos.write(b);
            String[] t = new String(bos.toByteArray(), StandardCharsets.UTF_8).trim().split("\\s+");
            return new int[]{
                    Integer.parseInt(t[0]),
                    Integer.parseInt(t[2]),
                    Integer.parseInt(t[3])
            };
        }
    }

    /** 跳过文本头，读取 n*n 字节掩码 */
    private static byte[] readMask(Path p, int n) throws IOException {
        try (InputStream in = Files.newInputStream(p)) {
            while (true) {
                int b = in.read();
                if (b == -1) throw new EOFException("mask file truncated");
                if (b == '\n') break;
            }
            byte[] mask = new byte[n * n];
            int off = 0;
            while (off < mask.length) {
                int r = in.read(mask, off, mask.length - off);
                if (r < 0) throw new EOFException("mask file truncated");
                off += r;
            }
            return mask;
        }
    }

    /** 四邻域 flood fill，返回按面积降序的连通块列表 */
    private static List<Island> findIslands(byte[] mask, int n) {
        int cells = n * n;
        boolean[] seen = new boolean[cells];
        int[] stack = new int[cells];
        List<Island> list = new ArrayList<>();

        for (int s = 0; s < cells; s++) {
            if (mask[s] != 1 || seen[s]) continue;

            int sp = 0;
            stack[sp++] = s;
            seen[s] = true;

            long count = 0;
            int minI = n, maxI = -1, minJ = n, maxJ = -1;

            while (sp > 0) {
                int cur = stack[--sp];
                count++;
                int i = cur % n;
                int j = cur / n;

                if (i < minI) minI = i;
                if (i > maxI) maxI = i;
                if (j < minJ) minJ = j;
                if (j > maxJ) maxJ = j;

                if (i > 0 && !seen[cur - 1] && mask[cur - 1] == 1) {
                    seen[cur - 1] = true;
                    stack[sp++] = cur - 1;
                }
                if (i < n - 1 && !seen[cur + 1] && mask[cur + 1] == 1) {
                    seen[cur + 1] = true;
                    stack[sp++] = cur + 1;
                }
                if (j > 0 && !seen[cur - n] && mask[cur - n] == 1) {
                    seen[cur - n] = true;
                    stack[sp++] = cur - n;
                }
                if (j < n - 1 && !seen[cur + n] && mask[cur + n] == 1) {
                    seen[cur + n] = true;
                    stack[sp++] = cur + n;
                }
            }

            list.add(new Island(count * 16L, minI, minJ, maxI, maxJ));
        }

        list.sort((a, b) -> Long.compare(b.area, a.area));
        return list;
    }
}
