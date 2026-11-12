import openpyxl, sys

path = r"docs/0/01-文献对照表.xlsx"
wb = openpyxl.load_workbook(path, data_only=False)
print("sheets:", wb.sheetnames)
for ws in wb.worksheets:
    print("=" * 80)
    print("SHEET:", ws.title, "dims:", ws.dimensions, "max_row", ws.max_row, "max_col", ws.max_column)
    print("merged:", [str(r) for r in ws.merged_cells.ranges])
    print("col widths:", {k: v.width for k, v in ws.column_dimensions.items()})
    print("freeze:", ws.freeze_panes)
    for row in ws.iter_rows():
        vals = []
        for c in row:
            if c.value is not None:
                vals.append(f"{c.coordinate}={c.value!r}")
        if vals:
            print(" | ".join(vals))
