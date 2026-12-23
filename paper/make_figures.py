from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def font(size, bold=False):
    candidates = [
        Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf" if bold else "C:/Windows/Fonts/simsun.ttc"),
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


TITLE = font(34, True)
SUBTITLE = font(22, False)
BODY = font(24, False)
SMALL = font(18, False)
SMALL_BOLD = font(18, True)
WHITE = "#f7fbff"
INK = "#17263a"
MUTED = "#526477"
BLUE = "#2f6fed"
TEAL = "#0d9488"
ORANGE = "#e9862d"
RED = "#d9485f"
GREEN = "#2f9e68"
PANEL = "#eef4fb"
GRID = "#c9d7e8"


def rounded(draw, box, fill, outline=GRID, radius=18, width=2):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def centered(draw, xy, text, f, fill=INK):
    box = draw.textbbox((0, 0), text, font=f)
    draw.text((xy[0] - (box[2] - box[0]) / 2, xy[1] - (box[3] - box[1]) / 2), text, font=f, fill=fill)


def arrow(draw, start, end, fill=BLUE, width=5):
    draw.line([start, end], fill=fill, width=width)
    import math
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    size = 13
    left = (end[0] - size * math.cos(angle - math.pi / 6), end[1] - size * math.sin(angle - math.pi / 6))
    right = (end[0] - size * math.cos(angle + math.pi / 6), end[1] - size * math.sin(angle + math.pi / 6))
    draw.polygon([end, left, right], fill=fill)


def save(name, image):
    image.save(OUT / name, dpi=(180, 180))


def architecture():
    image = Image.new("RGB", (1800, 1050), "white")
    draw = ImageDraw.Draw(image)
    draw.text((70, 45), "图 1  RecallLab M4 的外部记忆定位架构", font=TITLE, fill=INK)
    draw.text((72, 95), "主体模型负责思维与总体调度；记忆模块只负责可回溯资料的定位，不替主体模型做事实判断。", font=SUBTITLE, fill=MUTED)
    rounded(draw, (80, 210, 515, 735), "#f7faff", BLUE, 24, 3)
    centered(draw, (297, 265), "Agent / 主体模型", TITLE, BLUE)
    centered(draw, (297, 330), "任务理解 · 规划 · 工具调用", BODY)
    centered(draw, (297, 380), "答案生成 · 结果验证", BODY)
    rounded(draw, (145, 465, 450, 620), "#e8f0ff", BLUE, 18, 2)
    centered(draw, (297, 510), "查询请求 q", BODY, BLUE)
    centered(draw, (297, 555), "只包含当前任务语境", SMALL, MUTED)
    rounded(draw, (145, 640, 450, 700), "#fff7ed", ORANGE, 12, 2)
    centered(draw, (297, 670), "不把全库记忆注入上下文", SMALL_BOLD, ORANGE)

    rounded(draw, (650, 170, 1160, 795), "#f7fbff", TEAL, 24, 3)
    centered(draw, (905, 225), "外部记忆定位模块", TITLE, TEAL)
    rounded(draw, (710, 285, 1100, 365), "#e7faf7", TEAL, 16, 2)
    centered(draw, (905, 325), "项目隔离 + SQLite 来源库", BODY)
    rounded(draw, (710, 405, 885, 555), "#eef4fb", BLUE, 16, 2)
    centered(draw, (797, 435), "语义读头", BODY, BLUE)
    centered(draw, (797, 480), "ONNX 编码", SMALL)
    centered(draw, (797, 515), "质心 / 余弦", SMALL)
    rounded(draw, (925, 405, 1100, 555), "#eefbf3", GREEN, 16, 2)
    centered(draw, (1012, 435), "词项读头", BODY, GREEN)
    centered(draw, (1012, 480), "TF-IDF / BM25", SMALL)
    centered(draw, (1012, 515), "来源聚合", SMALL)
    rounded(draw, (710, 600, 1100, 710), "#fff7ed", ORANGE, 16, 2)
    centered(draw, (905, 635), "融合与可训练排序", BODY, ORANGE)
    centered(draw, (905, 675), "equal · affine · pin_affine · retention", SMALL)

    rounded(draw, (1295, 210, 1710, 735), "#fffafb", RED, 24, 3)
    centered(draw, (1502, 265), "控制边界", TITLE, RED)
    centered(draw, (1502, 330), "来源标题 / 原件位置", BODY)
    centered(draw, (1502, 380), "可撤销反馈", BODY)
    centered(draw, (1502, 430), "弃用 / 恢复 / 删除", BODY)
    rounded(draw, (1360, 520, 1645, 650), "#fff0f2", RED, 16, 2)
    centered(draw, (1502, 565), "候选证据", BODY, RED)
    centered(draw, (1502, 610), "交还给主体模型", SMALL, MUTED)

    arrow(draw, (515, 520), (650, 520), BLUE)
    arrow(draw, (1160, 520), (1295, 520), TEAL)
    arrow(draw, (1295, 700), (515, 700), RED)
    draw.text((720, 835), "输出是“去哪查”的候选集合，而不是自动注入的事实或行动指令。", font=BODY, fill=INK)
    save("architecture.png", image)


def retrieval():
    image = Image.new("RGB", (1800, 980), "white")
    draw = ImageDraw.Draw(image)
    draw.text((70, 45), "图 2  查询、召回与排序流程", font=TITLE, fill=INK)
    draw.text((72, 95), "同一查询保留语义、词项、历史教导和来源结构四类信号；排序器不接收原件正文。", font=SUBTITLE, fill=MUTED)
    boxes = [
        (90, 260, 360, 500, "当前查询 q", "清洗 / 分词 / 编码", BLUE),
        (475, 180, 760, 420, "语义读头", "多问法向量\n来源质心\n余弦相似度", TEAL),
        (475, 530, 760, 770, "词项读头", "TF-IDF / BM25\n词项与二元组\n来源聚合", GREEN),
        (880, 260, 1165, 500, "特征融合", "语义分数\n词项分数\n键数 / 入口保留\n历史反馈", ORANGE),
        (1285, 260, 1580, 500, "读头选择", "等权\n轻量线性\n多候选神经\n保位约束", RED),
        (1630, 260, 1740, 500, "Top-k", "来源\n标题\n原件位置", BLUE),
    ]
    for x1, y1, x2, y2, title, body, color in boxes:
        rounded(draw, (x1, y1, x2, y2), "#f8fbff", color, 18, 3)
        centered(draw, ((x1+x2)//2, y1+48), title, BODY, color)
        lines = body.split("\n")
        for n, line in enumerate(lines):
            centered(draw, ((x1+x2)//2, y1+108+n*42), line, SMALL)
    arrow(draw, (360, 380), (475, 300), BLUE)
    arrow(draw, (360, 380), (475, 650), BLUE)
    arrow(draw, (760, 300), (880, 380), TEAL)
    arrow(draw, (760, 650), (880, 380), GREEN)
    arrow(draw, (1165, 380), (1285, 380), ORANGE)
    arrow(draw, (1580, 380), (1630, 380), RED)
    draw.text((105, 825), "约束：项目隔离；原件内容、标题、真值标签不进入相似度模型；检索结果保留 provenance。", font=BODY, fill=INK)
    save("retrieval.png", image)


def lifecycle():
    image = Image.new("RGB", (1800, 980), "white")
    draw = ImageDraw.Draw(image)
    draw.text((70, 45), "图 3  记忆条目的生命周期与可撤销反馈", font=TITLE, fill=INK)
    draw.text((72, 95), "系统把“记忆”定义为可定位、可复核的来源入口，而不是不可撤销的模型内部信念。", font=SUBTITLE, fill=MUTED)
    states = [
        (100, 300, 390, 500, "写入", "会话标题\n原件位置\n原始问法\n可选教导", BLUE),
        (520, 300, 810, 500, "可见", "参与当前项目\n语义 + 词项索引\n展示来源证据", TEAL),
        (940, 300, 1230, 500, "反馈", "有用\n不相关\n无用\n已弃用", ORANGE),
        (1360, 300, 1650, 500, "维护", "新增确认问法\n撤销绑定\n弃用 / 恢复\n永久删除", RED),
    ]
    for x1, y1, x2, y2, title, body, color in states:
        rounded(draw, (x1, y1, x2, y2), "#f8fbff", color, 18, 3)
        centered(draw, ((x1+x2)//2, y1+48), title, BODY, color)
        for n, line in enumerate(body.split("\n")):
            centered(draw, ((x1+x2)//2, y1+108+n*42), line, SMALL)
    arrow(draw, (390, 400), (520, 400), BLUE)
    arrow(draw, (810, 400), (940, 400), TEAL)
    arrow(draw, (1230, 400), (1360, 400), ORANGE)
    arrow(draw, (1505, 520), (675, 660), RED)
    draw.text((520, 650), "可撤销正向绑定：只改变“问法 → 来源”的可见集合，不把非正向标签当作负例训练。", font=BODY, fill=RED)
    rounded(draw, (230, 760, 1570, 865), "#eef4fb", GRID, 14, 2)
    centered(draw, (900, 812), "数据层保存来源与反馈；模型层只学习排序证据；控制层决定是否展示、是否可继续使用。", BODY, INK)
    save("lifecycle.png", image)


def results():
    image = Image.new("RGB", (1800, 1050), "white")
    draw = ImageDraw.Draw(image)
    draw.text((70, 45), "图 4  M4 主比较：整体命中与冷门来源保护的张力", font=TITLE, fill=INK)
    draw.text((72, 95), "D 组同域新会话，三次种子平均；百分比来自已封存结果，不是对未来任务的保证。", font=SUBTITLE, fill=MUTED)
    left = 110
    base_y = 860
    chart_w = 760
    chart_h = 570
    draw.line((left, base_y-chart_h, left, base_y), fill=INK, width=3)
    draw.line((left, base_y, left+chart_w, base_y), fill=INK, width=3)
    for value in range(0, 71, 10):
        y = base_y - int(value/70*chart_h)
        draw.line((left, y, left+chart_w, y), fill=GRID, width=1)
        draw.text((left-50, y-10), str(value), font=SMALL, fill=MUTED)
    methods = [("等权", 27.87, 57.29, BLUE), ("轻量", 34.67, 65.53, TEAL), ("保位", 30.32, 60.87, ORANGE), ("稀疏保护", 29.71, 60.25, RED)]
    group_x = [180, 355, 530, 705]
    for x, (name, top1, top4, color) in zip(group_x, methods):
        bar_w = 42
        h1 = int(top1/70*chart_h)
        h4 = int(top4/70*chart_h)
        draw.rectangle((x, base_y-h1, x+bar_w, base_y), fill=color)
        draw.rectangle((x+bar_w+10, base_y-h4, x+2*bar_w+10, base_y), fill="#a9c4ed")
        draw.text((x-5, base_y+20), name, font=SMALL_BOLD, fill=INK)
        draw.text((x, base_y-h1-28), f"{top1:.2f}", font=SMALL, fill=color)
        draw.text((x+bar_w+6, base_y-h4-28), f"{top4:.2f}", font=SMALL, fill=INK)
    draw.text((left+250, base_y+65), "深色：首位命中    浅色：前四命中", font=SMALL, fill=MUTED)

    x0 = 1030
    rounded(draw, (x0, 210, 1690, 845), "#f8fbff", GRID, 20, 2)
    draw.text((x0+40, 255), "证据解读", font=BODY, fill=INK)
    bullets = [
        (TEAL, "轻量排序最好：首位 34.67%，前四 65.53%。"),
        (RED, "稀疏保护把单键首位提高到 20.45%，但整体较低。"),
        (ORANGE, "保位是工程约束，不是神经网络学到的公平。"),
        (BLUE, "默认仍用语义＋词项；反馈积累后再启用学习读头。"),
    ]
    for i, (color, text) in enumerate(bullets):
        y = 340 + i*105
        draw.ellipse((x0+45, y+5, x0+65, y+25), fill=color)
        draw.text((x0+85, y), text, font=BODY, fill=INK)
    draw.text((x0+40, 760), "边界：Top-k 命中是来源定位指标，不等于答案正确率，也不证明自动注入安全。", font=SMALL_BOLD, fill=RED)
    save("results.png", image)


if __name__ == "__main__":
    architecture()
    retrieval()
    lifecycle()
    results()
