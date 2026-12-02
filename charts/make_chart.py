import csv, os, glob, datetime, re, shutil, sys
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.chart.marker import Marker
from openpyxl.chart.label import DataLabelList
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
OUT = os.path.join(HERE, "蘑菇岛记录.xlsx")
DESKTOP = os.path.join(os.path.expanduser("~"), "Desktop", "蘑菇岛记录.xlsx")

files = []
# 结果 csv 现在统一放在 grain_runs\results，根目录也扫一遍以兼容旧文件
for d in (SRC, os.path.join(SRC, "grain_runs", "results")):
    for p in glob.glob(os.path.join(d, "result_*.csv")):
        if os.path.getsize(p) > 0:
            files.append((os.path.getmtime(p), p))
files.sort()

detail, batches = [], []
cum_seeds = 0
hist_area, hist_seed = 0, 0     # 历史最高记录（跨批次累计）
for idx, (mt, path) in enumerate(files, 1):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("found") == "true":
                rows.append(r)
    if not rows:
        continue
    n_seeds = sum(1 for _ in open(path, encoding="utf-8-sig")) - 1
    cum_seeds += n_seeds
    rows.sort(key=lambda r: int(r["largest_area"]), reverse=True)
    t = datetime.datetime.fromtimestamp(mt)
    m = re.search(r"_r(\d+)_", os.path.basename(path))
    radius = int(m.group(1)) if m else 0
    for rank, r in enumerate(rows[:10], 1):
        detail.append([t, idx, rank, int(r["seed"]), int(r["largest_area"]),
                       int(r["span"]), int(r["center_x"]), int(r["center_z"]),
                       cum_seeds, radius])
    best = rows[0]
    # 历史最高记录：本轮最高没超过历史最高时，沿用历史最高的面积与种子
    if int(best["largest_area"]) > hist_area:
        hist_area, hist_seed = int(best["largest_area"]), int(best["seed"])
    batches.append([t, idx, hist_area, cum_seeds, hist_seed, radius])

# 只保留刷新纪录的点
records = []
best = 0
for b in batches:
    if b[2] > best:
        best = b[2]
        records.append([len(records) + 1, b[0], b[2], b[4], b[3], b[5]])

wb = Workbook()

# ---- 刷新记录（图表数据源）
ws = wb.active
ws.title = "刷新记录"
h = ["第几次刷新", "扫描时间", "面积(格²)", "种子", "累计种子数", "窗口半径"]
ws.append(h)
for c in range(1, len(h) + 1):
    ws.cell(row=1, column=c).font = Font(bold=True, color="FFFFFF")
    ws.cell(row=1, column=c).fill = PatternFill("solid", fgColor="C00000")
for row in records:
    ws.append(row)
for r in range(2, ws.max_row + 1):
    ws.cell(row=r, column=2).number_format = "mm-dd hh:mm"
    ws.cell(row=r, column=3).number_format = "#,##0"
    ws.cell(row=r, column=5).number_format = "#,##0"
for i, w in enumerate([12, 16, 15, 20, 13, 12], 1):
    ws.column_dimensions[get_column_letter(i)].width = w
ws.freeze_panes = "A2"

# ---- 前十明细
wd = wb.create_sheet("前十明细")
h1 = ["扫描时间", "批次", "排名", "种子", "最大面积(格²)", "跨度(格)", "中心X", "中心Z", "累计种子数", "窗口半径"]
wd.append(h1)
for c in range(1, len(h1) + 1):
    wd.cell(row=1, column=c).font = Font(bold=True, color="FFFFFF")
    wd.cell(row=1, column=c).fill = PatternFill("solid", fgColor="4472C4")
for row in detail:
    wd.append(row)
for r in range(2, wd.max_row + 1):
    wd.cell(row=r, column=1).number_format = "mm-dd hh:mm"
    wd.cell(row=r, column=5).number_format = "#,##0"
    wd.cell(row=r, column=9).number_format = "#,##0"
    wd.cell(row=r, column=10).number_format = "#,##0"
for i, w in enumerate([16, 6, 6, 20, 15, 10, 11, 11, 12, 12], 1):
    wd.column_dimensions[get_column_letter(i)].width = w
wd.freeze_panes = "A2"

# ---- 每批最佳（面积/种子为历史最高记录：本轮没破纪录就沿用旧纪录）
wb2 = wb.create_sheet("每批最佳")
h2 = ["扫描时间", "批次", "历史最高记录(格²)", "累计种子数", "记录种子", "窗口半径"]
wb2.append(h2)
for c in range(1, len(h2) + 1):
    wb2.cell(row=1, column=c).font = Font(bold=True, color="FFFFFF")
    wb2.cell(row=1, column=c).fill = PatternFill("solid", fgColor="70AD47")
for row in batches:
    wb2.append(row)
for r in range(2, wb2.max_row + 1):
    wb2.cell(row=r, column=1).number_format = "mm-dd hh:mm"
    wb2.cell(row=r, column=3).number_format = "#,##0"
    wb2.cell(row=r, column=4).number_format = "#,##0"
for i, w in enumerate([16, 6, 19, 12, 20, 12], 1):
    wb2.column_dimensions[get_column_letter(i)].width = w
wb2.freeze_panes = "A2"

# ---- 图表
wc = wb.create_sheet("图表")
wc.sheet_view.showGridLines = False
wc["B2"] = "蘑菇岛纪录刷新曲线"
wc["B2"].font = Font(size=16, bold=True)
wc["B3"] = "只统计刷新纪录的那几次，横轴为第几次刷新，纵轴为当时的最大面积（格²）"
wc["B3"].font = Font(size=10, color="808080")
wc.column_dimensions["A"].width = 2

n = ws.max_row
c = LineChart()
c.title = "纪录刷新：第几次 → 最大面积"
c.style = 12
c.x_axis.title = "第几次刷新纪录"
c.y_axis.title = "面积（格²）"
c.y_axis.number_format = "#,##0"
c.height = 12
c.width = 26
c.x_axis.delete = False
c.y_axis.delete = False
c.legend = None

c.add_data(Reference(ws, min_col=3, min_row=1, max_row=n), titles_from_data=True)
c.set_categories(Reference(ws, min_col=1, min_row=2, max_row=n))

s = c.series[0]
s.marker = Marker(symbol="circle", size=9)
s.marker.graphicalProperties.solidFill = "C00000"
s.marker.graphicalProperties.line.solidFill = "7F0000"
s.graphicalProperties.line.solidFill = "C00000"
s.graphicalProperties.line.width = 22000
s.smooth = False
s.dLbls = DataLabelList()
s.dLbls.showVal = True
s.dLbls.showSerName = False
s.dLbls.showCatName = False
s.dLbls.showLeaderLines = False      # 去掉数据标签旁边的引线（会被画成一条点线）

wc.add_chart(c, "B5")

wb.active = wb.sheetnames.index("图表")
os.makedirs(HERE, exist_ok=True)
wb.save(OUT)

if os.path.isdir(os.path.dirname(DESKTOP)):
    try:
        shutil.copyfile(OUT, DESKTOP)
    except Exception as e:
        print("WARN: 桌面副本没更新（可能被 Excel 占用）:", e)

print("saved:", OUT, "| records:", len(records), "| detail:", len(detail),
      "| best:", records[-1][2] if records else 0)
