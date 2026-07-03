from __future__ import annotations

from pathlib import Path
import math

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(r"D:\ML\ppe-project")
OUT = ROOT / "paper_assets" / "architecture" / "yolov8s_caa_p2_report_v2.png"
ASSETS = ROOT / "report" / "assets"
INPUT_IMG = ASSETS / "final_model_sample_original.jpg"
OUTPUT_IMG = ASSETS / "final_model_sample_result.jpg"


W, H = 2200, 1250
COLORS = {
    "bg": "#F8FAFC",
    "panel": "#FFFFFF",
    "stroke": "#CBD5E1",
    "text": "#0F172A",
    "muted": "#475569",
    "yolo": "#DBEAFE",
    "yolo_stroke": "#3B82F6",
    "caa": "#EDE9FE",
    "caa_stroke": "#7C3AED",
    "p2": "#FFE4E6",
    "p2_stroke": "#E11D48",
    "neck": "#EEF2FF",
    "neck_stroke": "#6366F1",
    "output": "#DCFCE7",
    "output_stroke": "#16A34A",
    "arrow": "#334155",
    "orange": "#FEF3C7",
    "orange_stroke": "#F59E0B",
}


def font(size: int, bold: bool = False):
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\arial.ttf",
    ]
    for p in candidates:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


F_TITLE = font(42, True)
F_H1 = font(28, True)
F_H2 = font(22, True)
F_BODY = font(20)
F_SMALL = font(17)
F_TINY = font(15)


def text_size(draw: ImageDraw.ImageDraw, text: str, fnt) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=fnt)
    return box[2] - box[0], box[3] - box[1]


def center_text(draw: ImageDraw.ImageDraw, box, text: str, fnt, fill=COLORS["text"], line_gap=4):
    x1, y1, x2, y2 = box
    lines = text.split("\n")
    total_h = sum(text_size(draw, line, fnt)[1] for line in lines) + line_gap * (len(lines) - 1)
    y = y1 + (y2 - y1 - total_h) / 2
    for line in lines:
        tw, th = text_size(draw, line, fnt)
        draw.text((x1 + (x2 - x1 - tw) / 2, y), line, font=fnt, fill=fill)
        y += th + line_gap


def round_box(draw, xy, fill, outline, width=3, radius=18):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def arrow(draw, start, end, color=COLORS["arrow"], width=4):
    x1, y1 = start
    x2, y2 = end
    draw.line((x1, y1, x2, y2), fill=color, width=width)
    angle = math.atan2(y2 - y1, x2 - x1)
    length = 15
    wing = 0.55
    p1 = (x2 - length * math.cos(angle - wing), y2 - length * math.sin(angle - wing))
    p2 = (x2 - length * math.cos(angle + wing), y2 - length * math.sin(angle + wing))
    draw.polygon([end, p1, p2], fill=color)


def polyline_arrow(draw, points, color=COLORS["arrow"], width=4):
    for a, b in zip(points[:-1], points[1:]):
        draw.line((a[0], a[1], b[0], b[1]), fill=color, width=width)
    arrow(draw, points[-2], points[-1], color=color, width=width)


def feature_stack(draw, x, y, w, h, layers, fill, outline, label, sublabel="", accent=None):
    dx, dy = 10, -8
    for i in range(layers - 1, -1, -1):
        xx = x + i * dx
        yy = y + i * dy
        shade = fill if i == 0 else "#EFF6FF"
        if accent == "caa":
            shade = fill if i == 0 else "#F5F3FF"
        if accent == "p2":
            shade = fill if i == 0 else "#FFF1F2"
        draw.rounded_rectangle((xx, yy, xx + w, yy + h), radius=8, fill=shade, outline=outline, width=2)
    center_text(draw, (x, y, x + w, y + h), label, F_H2, fill=COLORS["text"])
    if sublabel:
        tw, th = text_size(draw, sublabel, F_TINY)
        center_text(draw, (x - 10, y + h + 12, x + w + 30, y + h + 74), sublabel, F_TINY, fill=COLORS["muted"])


def block(draw, x, y, w, h, label, fill, outline, fnt=F_BODY, radius=14):
    round_box(draw, (x, y, x + w, y + h), fill, outline, radius=radius)
    center_text(draw, (x, y, x + w, y + h), label, fnt)


def paste_cropped(im: Image.Image, path: Path, box, radius=18):
    x1, y1, x2, y2 = box
    if not path.exists():
        return
    src = Image.open(path).convert("RGB")
    src.thumbnail((x2 - x1, y2 - y1))
    canvas = Image.new("RGB", (x2 - x1, y2 - y1), "white")
    canvas.paste(src, ((x2 - x1 - src.width) // 2, (y2 - y1 - src.height) // 2))
    mask = Image.new("L", canvas.size, 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle((0, 0, canvas.width, canvas.height), radius=radius, fill=255)
    im.paste(canvas, (x1, y1), mask)


def main():
    im = Image.new("RGB", (W, H), COLORS["bg"])
    draw = ImageDraw.Draw(im)

    center_text(draw, (0, 24, W, 82), "YOLOv8s-CAA-P2 网络结构", F_TITLE)
    center_text(
        draw,
        (0, 82, W, 118),
        "浅蓝为原 YOLOv8s 模块，紫色为 CAA 上下文注意力，红色为新增 P2 小目标检测路径",
        F_BODY,
        fill=COLORS["muted"],
    )

    panels = {
        "input": (45, 170, 275, 1030),
        "backbone": (330, 145, 825, 1110),
        "neck": (875, 145, 1580, 1110),
        "head": (1630, 145, 2145, 1110),
    }
    for name, xy in panels.items():
        round_box(draw, xy, COLORS["panel"], COLORS["stroke"], width=3, radius=26)

    center_text(draw, (45, 178, 275, 220), "输入图像\n640 x 640", F_H2)
    paste_cropped(im, INPUT_IMG, (78, 250, 242, 480), radius=12)
    center_text(draw, (70, 520, 250, 620), "施工现场图像\n经过缩放和归一化\n送入检测网络", F_SMALL, fill=COLORS["muted"])

    center_text(draw, (330, 155, 825, 205), "Backbone 主干网络", F_H1)
    y_positions = [240, 375, 525, 700, 895]
    stages = [
        ("P1", "1/2\n320 x 320\n32通道", 230, 40, 2, "Conv s=2"),
        ("P2", "1/4\n160 x 160\n64通道", 205, 48, 3, "Conv + C2f"),
        ("P3", "1/8\n80 x 80\n128通道", 175, 56, 4, "Conv + C2f"),
        ("P4 + CAA", "1/16\n40 x 40\n256通道", 145, 66, 5, "Conv + C2f + CAA"),
        ("P5 + CAA", "1/32\n20 x 20\n512通道\nSPPF", 112, 76, 6, "Conv + C2f + CAA + SPPF"),
    ]
    bx = 435
    prev_center = None
    stage_centers = {}
    for idx, (name, sub, fw, fh, layers, op) in enumerate(stages):
        y = y_positions[idx]
        acc = "caa" if "CAA" in name else None
        fill = COLORS["caa"] if acc else COLORS["yolo"]
        outline = COLORS["caa_stroke"] if acc else COLORS["yolo_stroke"]
        feature_stack(draw, bx, y, fw, fh, layers, fill, outline, name, sub, accent=acc)
        block(draw, 620, y + 6, 155, 48, op, fill, outline, fnt=F_TINY)
        stage_centers[name.split()[0]] = (bx + fw / 2, y + fh / 2)
        if prev_center:
            arrow(draw, prev_center, (bx + fw / 2, y - 8))
        prev_center = (bx + fw / 2, y + fh + 14)

    arrow(draw, (275, 600), (330, 600))

    center_text(draw, (875, 155, 1580, 205), "Neck 特征融合", F_H1)
    center_text(draw, (910, 218, 1220, 250), "自顶向下融合", F_H2, fill=COLORS["muted"])
    center_text(draw, (1250, 218, 1550, 250), "自底向上融合", F_H2, fill=COLORS["muted"])

    # Top-down path
    td_x = 990
    td = [
        ("P5", 300, COLORS["caa"], COLORS["caa_stroke"]),
        ("上采样", 390, COLORS["orange"], COLORS["orange_stroke"]),
        ("Concat P4", 480, COLORS["neck"], COLORS["neck_stroke"]),
        ("C2f", 570, COLORS["neck"], COLORS["neck_stroke"]),
        ("上采样", 660, COLORS["orange"], COLORS["orange_stroke"]),
        ("Concat P3", 750, COLORS["neck"], COLORS["neck_stroke"]),
        ("C2f", 840, COLORS["neck"], COLORS["neck_stroke"]),
        ("上采样", 930, COLORS["orange"], COLORS["orange_stroke"]),
        ("Concat P2", 1020, COLORS["p2"], COLORS["p2_stroke"]),
    ]
    for i, (label, y, fill, outline) in enumerate(td):
        block(draw, td_x, y, 180, 48, label, fill, outline, fnt=F_SMALL)
        if i:
            arrow(draw, (td_x + 90, td[i - 1][1] + 48), (td_x + 90, y - 4))

    # Lateral connections
    polyline_arrow(draw, [(760, 925), (930, 925), (930, 324), (td_x, 324)], color=COLORS["caa_stroke"])
    polyline_arrow(draw, [(720, 734), (930, 734), (930, 504), (td_x, 504)], color=COLORS["caa_stroke"])
    polyline_arrow(draw, [(700, 553), (930, 553), (930, 774), (td_x, 774)], color=COLORS["yolo_stroke"])
    polyline_arrow(draw, [(680, 402), (930, 402), (930, 1044), (td_x, 1044)], color=COLORS["p2_stroke"])

    # Bottom-up path
    bu_x = 1300
    bu = [
        ("P2 融合特征", 330, COLORS["p2"], COLORS["p2_stroke"]),
        ("Conv s=2", 450, COLORS["yolo"], COLORS["yolo_stroke"]),
        ("Concat P3", 570, COLORS["neck"], COLORS["neck_stroke"]),
        ("C2f", 690, COLORS["neck"], COLORS["neck_stroke"]),
        ("Conv s=2", 810, COLORS["yolo"], COLORS["yolo_stroke"]),
        ("Concat P4", 930, COLORS["neck"], COLORS["neck_stroke"]),
        ("C2f", 1050, COLORS["neck"], COLORS["neck_stroke"]),
    ]
    for i, (label, y, fill, outline) in enumerate(bu):
        block(draw, bu_x, y, 190, 50, label, fill, outline, fnt=F_SMALL)
        if i:
            arrow(draw, (bu_x + 95, bu[i - 1][1] + 50), (bu_x + 95, y - 4))
    # simplified bridge from top-down to bottom-up
    polyline_arrow(draw, [(1170, 1044), (1235, 1044), (1235, 355), (1300, 355)], color=COLORS["p2_stroke"])

    center_text(draw, (1630, 155, 2145, 205), "Head 四尺度检测头", F_H1)
    head_items = [
        ("P2/4\n小目标检测", 250, COLORS["p2"], COLORS["p2_stroke"]),
        ("P3/8\n中小目标检测", 440, COLORS["yolo"], COLORS["yolo_stroke"]),
        ("P4/16\n中大目标检测", 630, COLORS["yolo"], COLORS["yolo_stroke"]),
        ("P5/32\n大目标检测", 820, COLORS["caa"], COLORS["caa_stroke"]),
    ]
    merge_x = 2095
    for label, y, fill, outline in head_items:
        feature_stack(draw, 1665, y, 130, 54, 4, fill, outline, label.split("\n")[0], label.split("\n")[1], accent="p2" if fill == COLORS["p2"] else None)
        block(draw, 1855, y + 2, 185, 60, label, fill, outline, fnt=F_SMALL)
        arrow(draw, (1795, y + 27), (1855, y + 32), color=outline)
        polyline_arrow(draw, [(2040, y + 32), (merge_x, y + 32), (merge_x, 935)], color=outline, width=3)

    paste_cropped(im, OUTPUT_IMG, (1830, 935, 2075, 1075), radius=12)
    arrow(draw, (merge_x, 935), (2075, 990), color=COLORS["output_stroke"], width=4)
    center_text(draw, (1815, 1080, 2090, 1118), "输出检测框、类别和置信度", F_SMALL, fill=COLORS["muted"])

    # Legend
    legend_y = 1160
    legend = [
        ("原 YOLOv8s 模块", COLORS["yolo"], COLORS["yolo_stroke"]),
        ("CAA 改进模块", COLORS["caa"], COLORS["caa_stroke"]),
        ("新增 P2 路径", COLORS["p2"], COLORS["p2_stroke"]),
        ("最终检测输出", COLORS["output"], COLORS["output_stroke"]),
    ]
    lx = 470
    for text, fill, outline in legend:
        block(draw, lx, legend_y, 42, 28, "", fill, outline, fnt=F_TINY, radius=8)
        draw.text((lx + 55, legend_y + 2), text, font=F_SMALL, fill=COLORS["muted"])
        lx += 330

    OUT.parent.mkdir(parents=True, exist_ok=True)
    im.save(OUT, quality=95)
    print(OUT)


if __name__ == "__main__":
    main()
