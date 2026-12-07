import csv
import subprocess
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib import colors

width, height = letter
px = 70
py = 125
panel_w = 470
panel_h = 280

FORMAT_SPECS = [
    ("cfloat16-NoSub",         "cfloat16-NoSub",  "#ef4444"),
    ("cfloat16-WithSub",       "cfloat16-Sub",    "#f97316"),
    ("BFloat16",               "BFloat16",        "#eab308"),
    ("Posit16 (es=1)",         "Posit16 (es=1)",  "#2563eb"),
    ("Posit16 (es=2)",         "Posit16 (es=2)",  "#7c3aed"),
    ("Posit16 (es=1) + Quire", "Posit16 + Quire", "#059669"),
]

def read_3mode_csv(filename):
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

def get_mode_rows(rows, mode_substr):
    """Return ordered list of (row, short_label, hex_color) for a given mode."""
    mode_rows = [r for r in rows if mode_substr in r['mode']]
    result = []
    for fmt_name, short_label, hex_col in FORMAT_SPECS:
        match = next((r for r in mode_rows if r['format'] == fmt_name), None)
        if match is not None:
            result.append((match, short_label, hex_col))
    return result

def draw_legend(c, start_x, start_y, active_specs):
    """Draw a 2-row x 3-col legend strictly below the plot area."""
    col_step = 158
    row_step = 18
    for idx, (_, short_label, hex_col) in enumerate(active_specs):
        col = idx % 3
        row = idx // 3
        lx = start_x + col * col_step
        ly = start_y - row * row_step
        c.setFillColor(colors.HexColor(hex_col))
        c.rect(lx, ly, 12, 9, fill=1, stroke=0)
        c.setFillColor(colors.HexColor("#0f172a"))
        c.setFont("Helvetica-Bold", 8.5)
        c.drawString(lx + 16, ly + 1, short_label)

def draw_rotated_value(c, x, y, text, font_size=6.5):
    c.saveState()
    c.translate(x, y)
    c.rotate(60)
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont("Helvetica-Bold", font_size)
    c.drawString(0, 0, text)
    c.restoreState()

def plot_single_mode_accuracy(pdf_path, png_path, title, subtitle, mode_items):
    c = canvas.Canvas(pdf_path, pagesize=letter)

    c.setFont("Helvetica-Bold", 14)
    c.setFillColor(colors.HexColor("#0f172a"))
    c.drawString(px, height - 55, title)
    c.setFont("Helvetica", 9.5)
    c.setFillColor(colors.HexColor("#64748b"))
    c.drawString(px, height - 72, subtitle)

    c.setFillColor(colors.HexColor("#f8fafc"))
    c.rect(px, py, panel_w, panel_h, fill=1, stroke=0)
    c.setStrokeColor(colors.HexColor("#cbd5e1"))
    c.setLineWidth(1)
    c.rect(px, py, panel_w, panel_h, fill=0, stroke=1)

    metrics = [
        ("Mean Absolute Error\n(MAE)", "mae"),
        ("Root Mean Square Error\n(RMSE)", "rmse"),
        ("Maximum Absolute Error\n(Max Err)", "max_err"),
    ]

    group_w = panel_w / 3.0
    n_bars = max(len(mode_items), 1)
    gap = 3
    bar_w = min(20, (group_w - 28 - gap * (n_bars - 1)) / n_bars)
    total_w = n_bars * bar_w + (n_bars - 1) * gap
    bar_base_y = py + 35
    bar_max_h = 185

    for gi, (label, key) in enumerate(metrics):
        center_x = px + gi * group_w + group_w / 2.0
        vals = [item[0][key] for item in mode_items]
        max_val = max(vals) if vals else 1.0
        if max_val <= 0:
            max_val = 1.0
        scale = bar_max_h / (max_val * 1.38)

        start_x = center_x - total_w / 2.0
        for bi, (row, _, hex_col) in enumerate(mode_items):
            val = row[key]
            bh = max(val * scale, 2.5)
            bx = start_x + bi * (bar_w + gap)
            c.setFillColor(colors.HexColor(hex_col))
            c.rect(bx, bar_base_y, bar_w, bh, fill=1, stroke=0)
            draw_rotated_value(c, bx + bar_w * 0.6, bar_base_y + bh + 3, f"{val:.1e}")

        c.setFillColor(colors.HexColor("#334155"))
        c.setFont("Helvetica-Bold", 8.5)
        for li, line in enumerate(label.split('\n')):
            c.drawCentredString(center_x, bar_base_y - 14 - li * 11, line)

    active_specs = [(r['format'], lbl, col) for r, lbl, col in mode_items]
    draw_legend(c, px + 5, py - 48, active_specs)

    c.save()
    base_png = png_path[:-4]
    subprocess.run(["pdftoppm", "-png", "-r", "150", pdf_path, base_png], check=True)
    subprocess.run(["mv", f"{base_png}-1.png", png_path], check=True)
    print(f"Generated: {png_path}")

def plot_master_numerical_accuracy(pdf_path, png_path, rows):
    c = canvas.Canvas(pdf_path, pagesize=letter)

    c.setFont("Helvetica-Bold", 14)
    c.setFillColor(colors.HexColor("#0f172a"))
    c.drawString(px, height - 52, "Master Numerical Accuracy Comparison Across All 3 Modes")
    c.setFont("Helvetica", 9)
    c.setFillColor(colors.HexColor("#64748b"))
    c.drawString(px, height - 68, "Logits MAE vs 80-Bit Long Double Ground Truth (Converged Weights at Epoch 200, 2708 Nodes)")

    c.setFillColor(colors.HexColor("#f8fafc"))
    c.rect(px, py, panel_w, panel_h, fill=1, stroke=0)
    c.setStrokeColor(colors.HexColor("#cbd5e1"))
    c.setLineWidth(1)
    c.rect(px, py, panel_w, panel_h, fill=0, stroke=1)

    modes_data = [
        ("Mode 1\n(Vanilla GD)", get_mode_rows(rows, "Mode 1")),
        ("Mode 2\n(Pure 16-bit Adam)", get_mode_rows(rows, "Mode 2")),
        ("Mode 3\n(Double Adam)", get_mode_rows(rows, "Mode 3")),
    ]

    group_w = panel_w / 3.0
    bar_base_y = py + 40
    bar_max_h = 180

    for gi, (label, mode_items) in enumerate(modes_data):
        center_x = px + gi * group_w + group_w / 2.0
        n_bars = max(len(mode_items), 1)
        gap = 3
        bar_w = min(20, (group_w - 28 - gap * (n_bars - 1)) / n_bars)
        total_w = n_bars * bar_w + (n_bars - 1) * gap

        vals = [item[0]['mae'] for item in mode_items]
        max_val = max(vals) if vals else 1.0
        if max_val <= 0:
            max_val = 1.0
        scale = bar_max_h / (max_val * 1.38)

        start_x = center_x - total_w / 2.0
        for bi, (row, _, hex_col) in enumerate(mode_items):
            val = row['mae']
            bh = max(val * scale, 2.5)
            bx = start_x + bi * (bar_w + gap)
            c.setFillColor(colors.HexColor(hex_col))
            c.rect(bx, bar_base_y, bar_w, bh, fill=1, stroke=0)
            draw_rotated_value(c, bx + bar_w * 0.6, bar_base_y + bh + 3, f"{val:.1e}")

        c.setFillColor(colors.HexColor("#334155"))
        c.setFont("Helvetica-Bold", 9)
        for li, line in enumerate(label.split('\n')):
            c.drawCentredString(center_x, bar_base_y - 15 - li * 12, line)

    first_items = modes_data[0][1]
    active_specs = [(r['format'], lbl, col) for r, lbl, col in first_items]
    draw_legend(c, px + 5, py - 48, active_specs)

    c.save()
    base_png = png_path[:-4]
    subprocess.run(["pdftoppm", "-png", "-r", "150", pdf_path, base_png], check=True)
    subprocess.run(["mv", f"{base_png}-1.png", png_path], check=True)
    print(f"Generated Master Plot: {png_path}")

if __name__ == "__main__":
    rows = read_3mode_csv("results/logs/numerical_accuracy_3modes.csv")
    r1 = get_mode_rows(rows, "Mode 1")
    r2 = get_mode_rows(rows, "Mode 2")
    r3 = get_mode_rows(rows, "Mode 3")

    plot_single_mode_accuracy(
        "results/plots/mode1_without_optimizer/numerical_accuracy.pdf",
        "results/plots/mode1_without_optimizer/numerical_accuracy.png",
        "Mode 1 (Vanilla GD): Numerical Accuracy vs Long Double",
        "Evaluated on Converged Epoch 200 Weights (2708 Nodes x 7 Classes)",
        r1
    )

    plot_single_mode_accuracy(
        "results/plots/mode2_pure16_optimizer/numerical_accuracy.pdf",
        "results/plots/mode2_pure16_optimizer/numerical_accuracy.png",
        "Mode 2 (Pure 16-Bit Adam): Numerical Accuracy vs Long Double",
        "Underflow & Precision Comparison at Epoch 200",
        r2
    )

    plot_single_mode_accuracy(
        "results/plots/mode3_double_optimizer/numerical_accuracy.pdf",
        "results/plots/mode3_double_optimizer/numerical_accuracy.png",
        "Mode 3 (Double Adam States): Numerical Accuracy vs Long Double",
        "Evaluated with 64-Bit Optimizer Assistance (Epoch 200)",
        r3
    )

    plot_master_numerical_accuracy(
        "results/plots/master_summary/numerical_accuracy_all_3modes.pdf",
        "results/plots/master_summary/numerical_accuracy_all_3modes.png",
        rows
    )
    print("All numerical accuracy plots generated successfully!")
