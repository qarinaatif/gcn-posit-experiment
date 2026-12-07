import csv
import subprocess
from reportlab.lib.pagesizes import letter, landscape
from reportlab.pdfgen import canvas
from reportlab.lib import colors

width, height = landscape(letter)  # 792 x 612 pt

FORMAT_SPECS = [
    ("cfloat16-NoSub",         "cfloat16-NoSub",  "#ef4444"),
    ("cfloat16-WithSub",       "cfloat16-Sub",    "#f97316"),
    ("BFloat16",               "BFloat16",        "#eab308"),
    ("Posit16 (es=1)",         "Posit16 (es=1)",  "#2563eb"),
    ("Posit16 (es=2)",         "Posit16 (es=2)",  "#7c3aed"),
    ("Posit16 (es=1) + Quire", "Posit16 + Quire", "#059669"),
]

def read_data(filename):
    data = []
    with open(filename, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            data.append({
                'mode': row['mode'],
                'format': row['format'],
                'test_acc': float(row['test_acc']),
                'val_loss': float(row['val_loss']),
                'mae': float(row['mae']),
                'rmse': float(row['rmse']),
                'max_err': float(row['max_err']),
                'disagreements': int(row['disagreements'])
            })
    return data

def get_mode_rows(data, mode_substr):
    mode_rows = [r for r in data if mode_substr in r['mode']]
    result = []
    for fmt_name, short_label, hex_col in FORMAT_SPECS:
        match = next((r for r in mode_rows if r['format'] == fmt_name), None)
        if match is not None:
            result.append((match, short_label, hex_col))
    return result

def draw_rotated_value(c, x, y, text, font_size=6.0):
    c.saveState()
    c.translate(x, y)
    c.rotate(60)
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont("Helvetica-Bold", font_size)
    c.drawString(0, 0, text)
    c.restoreState()

def draw_compiled_dashboard():
    data = read_data("results/logs/numerical_accuracy_3modes.csv")
    modes_items = [
        get_mode_rows(data, "Mode 1"),
        get_mode_rows(data, "Mode 2"),
        get_mode_rows(data, "Mode 3"),
    ]

    pdf_path = "results/plots/master_summary/master_compiled_dashboard.pdf"
    png_path = "results/plots/master_summary/master_compiled_dashboard.png"

    c = canvas.Canvas(pdf_path, pagesize=landscape(letter))

    c.setFont("Helvetica-Bold", 16)
    c.setFillColor(colors.HexColor("#0f172a"))
    c.drawString(40, height - 36, "Comprehensive GCN Study: Performance & Numerical Accuracy (200 Epochs)")

    c.setFont("Helvetica", 9.5)
    c.setFillColor(colors.HexColor("#64748b"))
    c.drawString(40, height - 50, "Cora Citation Network | 2-Layer GCN (1433 -> 16 -> 7) | Seed 2026 | Pure sw::universal vs 80-Bit Long Double Ground Truth")

    col_w = 345
    row_h = 205
    left_x1 = 45
    left_x2 = 405
    top_y1 = height - 270
    top_y2 = 55

    mode_labels = ["Mode 1\n(Vanilla GD)", "Mode 2\n(Pure 16b Adam)", "Mode 3\n(Double Adam)"]
    group_spacing = col_w / 3.0

    def draw_panel_box(px, py, title, y_label):
        c.setFillColor(colors.HexColor("#ffffff"))
        c.rect(px, py, col_w, row_h, fill=1, stroke=0)
        c.setStrokeColor(colors.HexColor("#cbd5e1"))
        c.setLineWidth(1)
        c.rect(px, py, col_w, row_h, fill=0, stroke=1)

        c.setFillColor(colors.HexColor("#f1f5f9"))
        c.rect(px, py + row_h - 26, col_w, 26, fill=1, stroke=0)
        c.setStrokeColor(colors.HexColor("#cbd5e1"))
        c.line(px, py + row_h - 26, px + col_w, py + row_h - 26)

        c.setFont("Helvetica-Bold", 10.5)
        c.setFillColor(colors.HexColor("#1e293b"))
        c.drawString(px + 12, py + row_h - 18, title)

        c.saveState()
        c.setFont("Helvetica-Bold", 8)
        c.setFillColor(colors.HexColor("#64748b"))
        c.translate(px - 28, py + row_h / 2)
        c.rotate(90)
        c.drawCentredString(0, 0, y_label)
        c.restoreState()

    def draw_grouped_bars(px, py, key, max_fixed, fmt_fn, bar_max_h=135, base_y_off=25, per_group_scale=False):
        for i, items in enumerate(modes_items):
            gx = px + i * group_spacing + group_spacing / 2.0
            n_bars = max(len(items), 1)
            gap = 2
            bar_w = min(14, (group_spacing - 20 - gap * (n_bars - 1)) / n_bars)
            total_w = n_bars * bar_w + (n_bars - 1) * gap
            start_x = gx - total_w / 2.0

            if per_group_scale:
                vals = [r[key] for r, _, _ in items]
                mv = max(vals) if vals else 1.0
                scale = bar_max_h / ((mv if mv > 0 else 1.0) * 1.38)
            else:
                scale = bar_max_h / max_fixed

            for bi, (row, _, hex_col) in enumerate(items):
                val = row[key]
                bh = min(max(val * scale, 2.5), bar_max_h)
                bx = start_x + bi * (bar_w + gap)
                c.setFillColor(colors.HexColor(hex_col))
                c.rect(bx, py + base_y_off, bar_w, bh, fill=1, stroke=0)
                draw_rotated_value(c, bx + bar_w * 0.6, py + base_y_off + bh + 3, fmt_fn(val))

            c.setFont("Helvetica-Bold", 8)
            c.setFillColor(colors.HexColor("#334155"))
            for li, line in enumerate(mode_labels[i].split('\n')):
                c.drawCentredString(gx, py + 13 - li * 9, line)

    # Panel 1: Test Accuracy
    draw_panel_box(left_x1, top_y1, "1. Classification Test Accuracy (%)", "Test Accuracy (%)")
    c.setFont("Helvetica", 7.5)
    c.setFillColor(colors.HexColor("#94a3b8"))
    for val in [0, 20, 40, 60, 80, 100]:
        y_pt = top_y1 + 25 + (val / 100.0) * 135
        c.setStrokeColor(colors.HexColor("#f1f5f9"))
        c.setLineWidth(0.8)
        c.line(left_x1, y_pt, left_x1 + col_w, y_pt)
        c.drawString(left_x1 + 5, y_pt - 2, f"{val}%")
    draw_grouped_bars(left_x1, top_y1, "test_acc", 100.0, lambda v: f"{v:.1f}%")

    # Panel 2: Validation Loss
    draw_panel_box(left_x2, top_y1, "2. Cross-Entropy Validation Loss", "Validation Loss")
    max_loss_scale = 8.0
    for val in [0.0, 2.0, 4.0, 6.0, 8.0]:
        y_pt = top_y1 + 25 + (val / max_loss_scale) * 135
        c.setStrokeColor(colors.HexColor("#f1f5f9"))
        c.setLineWidth(0.8)
        c.line(left_x2, y_pt, left_x2 + col_w, y_pt)
        c.setFont("Helvetica", 7.5)
        c.setFillColor(colors.HexColor("#94a3b8"))
        c.drawString(left_x2 + 5, y_pt - 2, f"{val:.1f}")
    draw_grouped_bars(left_x2, top_y1, "val_loss", max_loss_scale, lambda v: f"{v:.2f}")

    # Panel 3: MAE
    draw_panel_box(left_x1, top_y2, "3. Logit Mean Absolute Error (MAE vs Long Double)", "MAE (Per-Mode Scale)")
    draw_grouped_bars(left_x1, top_y2, "mae", 1.0, lambda v: f"{v:.1e}", bar_max_h=125, base_y_off=28, per_group_scale=True)

    # Panel 4: Max Error
    draw_panel_box(left_x2, top_y2, "4. Maximum Absolute Error (vs Long Double)", "Max Error (Per-Mode Scale)")
    draw_grouped_bars(left_x2, top_y2, "max_err", 1.0, lambda v: f"{v:.1e}", bar_max_h=125, base_y_off=28, per_group_scale=True)

    # Bottom Legend
    active_specs = modes_items[0] if modes_items[0] else []
    leg_y = 18
    total_leg_w = len(active_specs) * 112
    leg_x = (width - total_leg_w) / 2.0
    c.setFillColor(colors.HexColor("#ffffff"))
    c.setStrokeColor(colors.HexColor("#cbd5e1"))
    c.rect(leg_x - 10, leg_y - 6, total_leg_w + 15, 22, fill=1, stroke=1)
    for idx, (_, short_label, hex_col) in enumerate(active_specs):
        lx = leg_x + idx * 112
        c.setFillColor(colors.HexColor(hex_col))
        c.rect(lx, leg_y, 11, 9, fill=1, stroke=0)
        c.setFillColor(colors.HexColor("#0f172a"))
        c.setFont("Helvetica-Bold", 8)
        c.drawString(lx + 15, leg_y + 1, short_label)

    c.save()
    base_png = png_path[:-4]
    subprocess.run(["pdftoppm", "-png", "-r", "150", pdf_path, base_png], check=True)
    subprocess.run(["mv", f"{base_png}-1.png", png_path], check=True)
    print(f"Generated Compiled Dashboard: {png_path}")

if __name__ == "__main__":
    draw_compiled_dashboard()
