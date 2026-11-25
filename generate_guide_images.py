import os
from PIL import Image, ImageDraw, ImageFont

IMG_DIR = os.path.join(os.path.dirname(__file__), "docs", "images")
os.makedirs(IMG_DIR, exist_ok=True)

# Colors matching Orange3 Web Studio
BG_CANVAS = (24, 24, 31)
BG_PRIMARY = (30, 30, 36)
BG_SECONDARY = (40, 40, 50)
BG_TERTIARY = (50, 50, 64)
BORDER_COLOR = (62, 62, 80)
ORANGE = (255, 119, 0)
GREEN = (76, 175, 80)
BLUE = (33, 150, 243)
PURPLE = (156, 39, 176)
WHITE = (240, 240, 245)
GRAY = (150, 150, 170)
CALLOUT_BG = (255, 235, 59)
CALLOUT_TEXT = (20, 20, 20)

def get_font(size=14, bold=False):
    # Try system fonts on Windows
    win_fonts = ["C:\\Windows\\Fonts\\arial.ttf", "C:\\Windows\\Fonts\\segoeui.ttf", "C:\\Windows\\Fonts\\tahoma.ttf"]
    if bold:
        win_fonts = ["C:\\Windows\\Fonts\\arialbd.ttf", "C:\\Windows\\Fonts\\segoeuib.ttf", "C:\\Windows\\Fonts\\tahomabd.ttf"]
    for f in win_fonts:
        if os.path.exists(f):
            try:
                return ImageFont.truetype(f, size)
            except Exception:
                pass
    return ImageFont.load_default()

font_title = get_font(20, True)
font_head = get_font(15, True)
font_bold = get_font(13, True)
font_regular = get_font(12, False)
font_small = get_font(10, False)
font_callout = get_font(12, True)

def draw_callout(draw, x, y, text, point_dir="left"):
    padding = 6
    bbox = draw.textbbox((0, 0), text, font=font_callout)
    w = bbox[2] - bbox[0] + padding * 2
    h = bbox[3] - bbox[1] + padding * 2
    
    if point_dir == "left":
        box_x = x + 15
        box_y = y - h // 2
        draw.polygon([(x, y), (box_x, y - 5), (box_x, y + 5)], fill=(255, 193, 7))
        draw.rounded_rectangle([box_x, box_y, box_x + w, box_y + h], radius=5, fill=(255, 193, 7), outline=(0,0,0))
        draw.text((box_x + padding, box_y + padding - 2), text, font=font_callout, fill=CALLOUT_TEXT)
    elif point_dir == "down":
        box_x = x - w // 2
        box_y = y - h - 15
        draw.polygon([(x, y), (x - 5, box_y + h), (x + 5, box_y + h)], fill=(255, 193, 7))
        draw.rounded_rectangle([box_x, box_y, box_x + w, box_y + h], radius=5, fill=(255, 193, 7), outline=(0,0,0))
        draw.text((box_x + padding, box_y + padding - 2), text, font=font_callout, fill=CALLOUT_TEXT)
    else:
        box_x = x - w - 15
        box_y = y - h // 2
        draw.polygon([(x, y), (box_x + w, y - 5), (box_x + w, y + 5)], fill=(255, 193, 7))
        draw.rounded_rectangle([box_x, box_y, box_x + w, box_y + h], radius=5, fill=(255, 193, 7), outline=(0,0,0))
        draw.text((box_x + padding, box_y + padding - 2), text, font=font_callout, fill=CALLOUT_TEXT)

# -------------------------------------------------------------
# IMAGE 1: MAIN CANVAS OVERVIEW
# -------------------------------------------------------------
def make_img1_main_canvas():
    W, H = 1000, 600
    img = Image.new("RGB", (W, H), BG_CANVAS)
    draw = ImageDraw.Draw(img)

    # Grid dots
    for x in range(0, W, 24):
        for y in range(50, H, 24):
            draw.point((x, y), fill=(45, 45, 60))

    # Top Navbar
    draw.rectangle([0, 0, W, 50], fill=BG_PRIMARY, outline=BORDER_COLOR)
    draw.rectangle([15, 10, 45, 40], fill=ORANGE)
    draw.text((22, 12), "TS", font=font_bold, fill=(255,255,255))
    draw.text((55, 14), "TNSPARK DataFlow", font=font_title, fill=WHITE)

    # Navbar Buttons
    draw.rounded_rectangle([320, 10, 520, 40], radius=5, fill=BG_SECONDARY, outline=BORDER_COLOR)
    draw.text((330, 16), "Workflow: Iris Classification", font=font_regular, fill=WHITE)

    # RUN WORKFLOW BUTTON (Highlighted)
    draw.rounded_rectangle([540, 10, 670, 40], radius=5, fill=ORANGE)
    draw.text((555, 16), "▶ Run Workflow", font=font_bold, fill=(255,255,255))

    # Other buttons
    draw.rounded_rectangle([685, 10, 755, 40], radius=5, fill=BG_SECONDARY, outline=BORDER_COLOR)
    draw.text((695, 16), "💾 Save", font=font_regular, fill=WHITE)
    draw.rounded_rectangle([765, 10, 835, 40], radius=5, fill=BG_SECONDARY, outline=BORDER_COLOR)
    draw.text((775, 16), "📂 Load", font=font_regular, fill=WHITE)

    # Status Pill
    draw.rounded_rectangle([860, 12, 980, 38], radius=12, fill=BG_SECONDARY, outline=BORDER_COLOR)
    draw.ellipse([870, 21, 878, 29], fill=GREEN)
    draw.text((885, 16), "Ready (8050)", font=font_regular, fill=GRAY)

    # Left Palette
    draw.rectangle([0, 50, 220, H], fill=BG_PRIMARY, outline=BORDER_COLOR)
    draw.rounded_rectangle([10, 60, 210, 90], radius=5, fill=BG_SECONDARY, outline=BORDER_COLOR)
    draw.text((20, 68), "🔍 Search widgets...", font=font_regular, fill=GRAY)

    # Palette Categories
    cats = [
        ("DATA", BLUE, ["File", "Data Table", "Preprocess", "Feature Stats"]),
        ("VISUALIZE", GREEN, ["Scatter Plot", "Distributions", "Correlation"]),
        ("MODEL", ORANGE, ["Decision Tree", "Logistic Reg", "Random Forest", "k-NN"]),
        ("EVALUATE", PURPLE, ["Test & Score", "Confusion Matrix", "Predictions"])
    ]
    cur_y = 105
    for cname, ccolor, items in cats:
        draw.ellipse([15, cur_y + 3, 23, cur_y + 11], fill=ccolor)
        draw.text((30, cur_y), cname, font=font_bold, fill=GRAY)
        cur_y += 24
        for i, item in enumerate(items[:3]):
            x_box = 15 if i % 2 == 0 else 115
            y_box = cur_y + (i // 2) * 36
            draw.rounded_rectangle([x_box, y_box, x_box + 90, y_box + 30], radius=5, fill=BG_SECONDARY, outline=BORDER_COLOR)
            draw.text((x_box + 8, y_box + 7), item, font=font_small, fill=WHITE)
        cur_y += 75

    # Canvas Nodes (Iris Pipeline)
    def draw_node(x, y, title, icon, color, badge=""):
        draw.ellipse([x - 30, y - 30, x + 30, y + 30], fill=BG_SECONDARY, outline=color, width=3)
        draw.text((x - 8, y - 10), icon, font=font_head, fill=WHITE)
        # Port In
        draw.ellipse([x - 34, y - 5, x - 26, y + 5], fill=WHITE, outline=color, width=2)
        # Port Out
        draw.ellipse([x + 26, y - 5, x + 34, y + 5], fill=WHITE, outline=color, width=2)
        # Title
        bbox = draw.textbbox((0, 0), title, font=font_bold)
        tw = bbox[2] - bbox[0]
        draw.text((x - tw // 2, y + 36), title, font=font_bold, fill=WHITE)
        if badge:
            b_bbox = draw.textbbox((0, 0), badge, font=font_small)
            bw = b_bbox[2] - b_bbox[0]
            draw.rounded_rectangle([x - bw // 2 - 4, y + 54, x + bw // 2 + 4, y + 68], radius=6, fill=(0,0,0,160))
            draw.text((x - bw // 2, y + 55), badge, font=font_small, fill=GRAY)

    # Nodes
    draw_node(320, 160, "File (Iris)", "📁", BLUE, "150 samples")
    draw_node(500, 110, "Data Table", "📋", BLUE, "150 rows")
    draw_node(500, 200, "Decision Tree", "🌲", ORANGE, "depth=3")
    draw_node(500, 300, "Logistic Reg", "⚡", ORANGE, "C=1.0")
    draw_node(500, 400, "Random Forest", "🌳", ORANGE, "20 trees")
    draw_node(720, 250, "Test & Score", "🏆", PURPLE, "Acc: 96.7%")
    draw_node(900, 250, "Confusion Matrix", "🔲", PURPLE, "3 Classes")
    draw_node(500, 500, "Scatter Plot", "📈", GREEN, "Sepal W vs L")

    # Wires (Bézier curves simulated with lines)
    def draw_wire(x1, y1, x2, y2, color):
        cx1 = x1 + (x2 - x1) * 0.5
        cx2 = x2 - (x2 - x1) * 0.5
        steps = 20
        points = []
        for i in range(steps + 1):
            t = i / steps
            x = (1-t)**3 * x1 + 3*(1-t)**2*t * cx1 + 3*(1-t)*t**2 * cx2 + t**3 * x2
            y = (1-t)**3 * y1 + 3*(1-t)**2*t * y1 + 3*(1-t)*t**2 * y2 + t**3 * y2
            points.append((x, y))
        draw.line(points, fill=color, width=3)

    draw_wire(354, 160, 466, 110, BLUE)
    draw_wire(354, 160, 466, 500, BLUE)
    draw_wire(354, 160, 686, 250, BLUE)
    draw_wire(534, 200, 686, 250, ORANGE)
    draw_wire(534, 300, 686, 250, ORANGE)
    draw_wire(534, 400, 686, 250, ORANGE)
    draw_wire(754, 250, 866, 250, PURPLE)

    # Bottom Results Drawer
    draw.rounded_rectangle([240, H - 48, W - 20, H - 10], radius=8, fill=BG_PRIMARY, outline=BORDER_COLOR)
    draw.rounded_rectangle([250, H - 40, 390, H - 18], radius=10, fill=(46, 125, 50))
    draw.text((258, H - 36), "✓ Execution Complete", font=font_bold, fill=WHITE)
    draw.text((405, H - 36), "🏆 Best Model: Logistic Regression (96.7% Accuracy)", font=font_bold, fill=WHITE)
    draw.rounded_rectangle([W - 190, H - 42, W - 30, H - 16], radius=5, fill=ORANGE)
    draw.text((W - 180, H - 37), "📊 View Test & Score", font=font_bold, fill=WHITE)

    # Annotated Callouts
    draw_callout(draw, 110, 200, "1. விட்ஜெட்களை இழுத்து வைக்கவும் (Drag from palette)", "left")
    draw_callout(draw, 605, 45, "2. 'Run Workflow' கிளிக் செய்து பயிற்றுவிக்கவும்", "down")
    draw_callout(draw, 720, 200, "3. இரட்டை கிளிக் செய்து முடிவுகளைப் பார்க்கவும் (Double-click)", "right")

    img.save(os.path.join(IMG_DIR, "1_main_interface.png"))
    print("Saved 1_main_interface.png")

# -------------------------------------------------------------
# IMAGE 2: HOW TO CONNECT NODES (DRAG & CONNECT PORTS)
# -------------------------------------------------------------
def make_img2_drag_connect():
    W, H = 800, 360
    img = Image.new("RGB", (W, H), BG_CANVAS)
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 0, W, 40], fill=BG_PRIMARY, outline=BORDER_COLOR)
    draw.text((20, 10), "விட்ஜெட்களை கம்பிகள் மூலம் இணைப்பது எப்படி? (Connecting Widgets)", font=font_head, fill=WHITE)

    # Source Node (Left)
    x1, y1 = 180, 180
    draw.ellipse([x1-40, y1-40, x1+40, y1+40], fill=BG_SECONDARY, outline=BLUE, width=4)
    draw.text((x1-15, y1-15), "📁", font=font_title, fill=WHITE)
    draw.text((x1-30, y1+50), "File (Data)", font=font_bold, fill=WHITE)

    # Right output port with pulsating highlight
    draw.ellipse([x1+30, y1-10, x1+50, y1+10], fill=ORANGE, outline=WHITE, width=2)

    # Target Node (Right)
    x2, y2 = 600, 180
    draw.ellipse([x2-40, y2-40, x2+40, y2+40], fill=BG_SECONDARY, outline=PURPLE, width=4)
    draw.text((x2-15, y2-15), "🏆", font=font_title, fill=WHITE)
    draw.text((x2-45, y2+50), "Test & Score", font=font_bold, fill=WHITE)

    # Left input port
    draw.ellipse([x2-50, y2-10, x2-30, y2+10], fill=WHITE, outline=PURPLE, width=2)

    # Connecting curve (dragging in progress)
    cx1 = x1 + 40 + 150
    cx2 = x2 - 40 - 150
    steps = 25
    points = []
    for i in range(steps + 1):
        t = i / steps
        x = (1-t)**3 * (x1+40) + 3*(1-t)**2*t * cx1 + 3*(1-t)*t**2 * cx2 + t**3 * (x2-40)
        y = (1-t)**3 * y1 + 3*(1-t)**2*t * y1 + 3*(1-t)*t**2 * y2 + t**3 * y2
        points.append((x, y))
    draw.line(points, fill=ORANGE, width=4)

    # Drag cursor indicator
    draw.polygon([(420, 160), (420, 190), (430, 180), (440, 195), (445, 190), (435, 175), (445, 175)], fill=(255, 255, 255), outline=(0,0,0))

    # Explanations in Tamil and English
    draw_callout(draw, x1 + 50, y1, "1. இந்த வலதுபுற Port-ல் கிளிக் செய்து அழுத்தவும் (Click & Hold)", "left")
    draw_callout(draw, 430, 160, "2. மவுஸை அடுத்த விட்ஜெட்டுக்கு இழுக்கவும் (Drag Wire)", "down")
    draw_callout(draw, x2 - 50, y2, "3. இடதுபுற Port-ல் விடவும் (Drop on Target Port)", "right")

    img.save(os.path.join(IMG_DIR, "2_drag_connect.png"))
    print("Saved 2_drag_connect.png")

# -------------------------------------------------------------
# IMAGE 3: FILE WIDGET MODAL
# -------------------------------------------------------------
def make_img3_file_widget():
    W, H = 840, 500
    img = Image.new("RGB", (W, H), BG_CANVAS)
    draw = ImageDraw.Draw(img)

    # Window Box
    draw.rounded_rectangle([30, 20, W-30, H-20], radius=8, fill=BG_PRIMARY, outline=BORDER_COLOR, width=2)
    # Header
    draw.rectangle([30, 20, W-30, 65], fill=BG_SECONDARY)
    draw.text((50, 32), "📁 File (Dataset Settings & Data Preview)", font=font_title, fill=WHITE)
    draw.text((W-65, 30), "✕", font=font_title, fill=GRAY)

    # Split: Left Controls (260px)
    draw.rectangle([30, 65, 280, H-20], fill=BG_SECONDARY, outline=BORDER_COLOR)

    draw.text((50, 85), "DATASET FILE", font=font_bold, fill=GRAY)
    draw.rounded_rectangle([50, 110, 260, 145], radius=5, fill=BG_TERTIARY, outline=BORDER_COLOR)
    draw.text((60, 120), "Iris (150 rows, 5 cols)  ▼", font=font_regular, fill=WHITE)

    # Upload Button
    draw.rounded_rectangle([50, 165, 260, 205], radius=5, fill=ORANGE)
    draw.text((65, 177), "📤 Upload Custom CSV", font=font_bold, fill=WHITE)

    # Summary Info
    draw.text((50, 230), "DATA SUMMARY", font=font_bold, fill=GRAY)
    draw.text((50, 260), "• Total Rows: 150", font=font_regular, fill=WHITE)
    draw.text((50, 285), "• Total Features: 4 numeric", font=font_regular, fill=WHITE)
    draw.text((50, 310), "• Target: species (3 classes)", font=font_regular, fill=WHITE)
    draw.text((50, 335), "• Missing Values: 0 (clean)", font=font_regular, fill=GREEN)

    # Right: Data Table
    table_x = 295
    draw.text((table_x + 15, 85), "Data Table Preview (First 8 Rows)", font=font_head, fill=WHITE)

    headers = ["#", "sepal length", "sepal width", "petal length", "petal width", "target"]
    col_w = [40, 95, 95, 95, 95, 90]
    
    # Table Header
    cur_x = table_x + 15
    y_row = 115
    for h_txt, w_col in zip(headers, col_w):
        draw.rectangle([cur_x, y_row, cur_x + w_col, y_row + 28], fill=BG_TERTIARY, outline=BORDER_COLOR)
        draw.text((cur_x + 6, y_row + 6), h_txt, font=font_bold, fill=WHITE)
        cur_x += w_col

    # Rows
    rows_data = [
        ("1", "5.1", "3.5", "1.4", "0.2", "setosa"),
        ("2", "4.9", "3.0", "1.4", "0.2", "setosa"),
        ("3", "4.7", "3.2", "1.3", "0.2", "setosa"),
        ("4", "7.0", "3.2", "4.7", "1.4", "versicolor"),
        ("5", "6.4", "3.2", "4.5", "1.5", "versicolor"),
        ("6", "6.3", "3.3", "6.0", "2.5", "virginica"),
        ("7", "5.8", "2.7", "5.1", "1.9", "virginica"),
        ("8", "7.1", "3.0", "5.9", "2.1", "virginica"),
    ]
    for r in rows_data:
        y_row += 28
        cur_x = table_x + 15
        for val, w_col in zip(r, col_w):
            draw.rectangle([cur_x, y_row, cur_x + w_col, y_row + 28], fill=BG_PRIMARY, outline=BORDER_COLOR)
            c_fill = ORANGE if val in ["setosa", "versicolor", "virginica"] else WHITE
            draw.text((cur_x + 6, y_row + 6), val, font=font_regular, fill=c_fill)

    # Callouts
    draw_callout(draw, 260, 125, "டேட்டாவை தேர்ந்தெடுக்கவும் (Select Dataset)", "left")
    draw_callout(draw, 260, 185, "சொந்த CSV கோப்பை பதிவேற்றலாம் (Upload your CSV)", "left")
    draw_callout(draw, 650, 140, "உள்ளீடு செய்யப்பட்ட டேட்டா அட்டவணை", "down")

    img.save(os.path.join(IMG_DIR, "3_file_widget.png"))
    print("Saved 3_file_widget.png")

# -------------------------------------------------------------
# IMAGE 4: MODEL HYPERPARAMETERS & FEATURE IMPORTANCE
# -------------------------------------------------------------
def make_img4_model_settings():
    W, H = 840, 480
    img = Image.new("RGB", (W, H), BG_CANVAS)
    draw = ImageDraw.Draw(img)

    # Window
    draw.rounded_rectangle([30, 20, W-30, H-20], radius=8, fill=BG_PRIMARY, outline=BORDER_COLOR, width=2)
    # Header
    draw.rectangle([30, 20, W-30, 65], fill=BG_SECONDARY)
    draw.text((50, 32), "🌲 Decision Tree (Model Hyperparameters & Feature Importance)", font=font_title, fill=WHITE)
    draw.text((W-65, 30), "✕", font=font_title, fill=GRAY)

    # Left: Sliders & Settings
    draw.rectangle([30, 65, 300, H-20], fill=BG_SECONDARY, outline=BORDER_COLOR)
    draw.text((50, 85), "MAX TREE DEPTH", font=font_bold, fill=GRAY)
    
    # Slider
    draw.line([(50, 125), (250, 125)], fill=BORDER_COLOR, width=6)
    draw.line([(50, 125), (130, 125)], fill=ORANGE, width=6)
    draw.ellipse([125, 118, 137, 132], fill=WHITE, outline=ORANGE, width=2)
    draw.text((260, 117), "3", font=font_bold, fill=ORANGE)

    draw.text((50, 160), "SPLIT CRITERION", font=font_bold, fill=GRAY)
    draw.rounded_rectangle([50, 185, 270, 220], radius=5, fill=BG_TERTIARY, outline=BORDER_COLOR)
    draw.text((60, 195), "Gini Impurity  ▼", font=font_regular, fill=WHITE)

    draw.text((50, 250), "MIN SAMPLES SPLIT", font=font_bold, fill=GRAY)
    draw.rounded_rectangle([50, 275, 270, 310], radius=5, fill=BG_TERTIARY, outline=BORDER_COLOR)
    draw.text((60, 285), "2", font=font_regular, fill=WHITE)

    # Right: Feature Importances
    r_x = 320
    draw.text((r_x + 15, 85), "Calculated Feature Importances (முக்கியமான காரணிகள்)", font=font_head, fill=WHITE)

    feats = [
        ("petal length (cm)", 0.546, "54.6%"),
        ("petal width (cm)", 0.421, "42.1%"),
        ("sepal length (cm)", 0.033, "3.3%"),
        ("sepal width (cm)", 0.000, "0.0%")
    ]
    cur_y = 130
    for name, imp, pct in feats:
        draw.text((r_x + 15, cur_y), name, font=font_bold, fill=GRAY)
        draw.text((r_x + 420, cur_y), pct, font=font_bold, fill=WHITE)
        # Bar track
        draw.rounded_rectangle([r_x + 15, cur_y + 22, r_x + 460, cur_y + 36], radius=7, fill=BG_TERTIARY)
        fill_w = int(445 * imp)
        if fill_w > 0:
            draw.rounded_rectangle([r_x + 15, cur_y + 22, r_x + 15 + fill_w, cur_y + 36], radius=7, fill=ORANGE)
        cur_y += 65

    draw_callout(draw, 140, 125, "மரத்தின் ஆழத்தை மாற்றலாம் (Adjust Depth)", "left")
    draw_callout(draw, r_x + 250, 145, "எந்த காரணி கணிப்புக்கு அதிக முக்கியம் என்பதை அறியலாம்", "down")

    img.save(os.path.join(IMG_DIR, "4_model_settings.png"))
    print("Saved 4_model_settings.png")

# -------------------------------------------------------------
# IMAGE 5: TEST & SCORE EVALUATION COMPARISON
# -------------------------------------------------------------
def make_img5_test_and_score():
    W, H = 860, 480
    img = Image.new("RGB", (W, H), BG_CANVAS)
    draw = ImageDraw.Draw(img)

    draw.rounded_rectangle([30, 20, W-30, H-20], radius=8, fill=BG_PRIMARY, outline=BORDER_COLOR, width=2)
    draw.rectangle([30, 20, W-30, 65], fill=BG_SECONDARY)
    draw.text((50, 32), "🏆 Test & Score (5-Fold Cross Validation Model Performance)", font=font_title, fill=WHITE)
    draw.text((W-65, 30), "✕", font=font_title, fill=GRAY)

    # Left pane
    draw.rectangle([30, 65, 270, H-20], fill=BG_SECONDARY, outline=BORDER_COLOR)
    draw.text((50, 85), "VALIDATION METHOD", font=font_bold, fill=GRAY)
    draw.rounded_rectangle([50, 110, 250, 145], radius=5, fill=BG_TERTIARY, outline=BORDER_COLOR)
    draw.text((60, 120), "5-Fold Cross Validation  ▼", font=font_regular, fill=WHITE)

    draw.text((50, 175), "TARGET VARIABLE", font=font_bold, fill=GRAY)
    draw.rounded_rectangle([50, 200, 250, 235], radius=5, fill=BG_TERTIARY, outline=BORDER_COLOR)
    draw.text((60, 210), "species (Classification)", font=font_regular, fill=WHITE)

    draw.text((50, 265), "EVALUATION SUMMARY", font=font_bold, fill=GRAY)
    draw.text((50, 295), "• 150 instances tested", font=font_regular, fill=WHITE)
    draw.text((50, 320), "• 3 models compared", font=font_regular, fill=WHITE)
    draw.text((50, 345), "• Winner: Logistic Reg", font=font_bold, fill=GREEN)

    # Right pane: Scores Table
    r_x = 290
    draw.text((r_x + 15, 85), "Model Performance Comparison (துல்லிய ஒப்பீட்டு அட்டவணை)", font=font_head, fill=WHITE)

    headers = ["Model Name", "Type", "Accuracy", "F1 Score", "Precision", "Recall"]
    col_w = [140, 100, 75, 75, 75, 75]
    cur_x = r_x + 15
    y_row = 120
    for h_txt, w_col in zip(headers, col_w):
        draw.rectangle([cur_x, y_row, cur_x + w_col, y_row + 32], fill=BG_TERTIARY, outline=BORDER_COLOR)
        draw.text((cur_x + 8, y_row + 8), h_txt, font=font_bold, fill=WHITE)
        cur_x += w_col

    models_data = [
        ("Logistic Regression", "Classification", "96.67%", "0.9665", "0.9695", "0.9667", True),
        ("Decision Tree", "Classification", "96.00%", "0.9598", "0.9634", "0.9600", False),
        ("Random Forest", "Classification", "96.00%", "0.9600", "0.9610", "0.9600", False),
    ]
    for m in models_data:
        y_row += 32
        cur_x = r_x + 15
        bg_col = (35, 55, 40) if m[6] else BG_PRIMARY
        for idx, (val, w_col) in enumerate(zip(m[:6], col_w)):
            draw.rectangle([cur_x, y_row, cur_x + w_col, y_row + 36], fill=bg_col, outline=BORDER_COLOR)
            txt_col = ORANGE if idx == 0 else (GREEN if idx == 2 and m[6] else WHITE)
            f_style = font_bold if idx in [0, 2] else font_regular
            draw.text((cur_x + 8, y_row + 10), val, font=f_style, fill=txt_col)
            cur_x += w_col

    # Callouts
    draw_callout(draw, r_x + 360, 170, "முதல் இடம் பிடித்த மாடல் (Top Accuracy: 96.67%)", "left")

    img.save(os.path.join(IMG_DIR, "5_test_and_score.png"))
    print("Saved 5_test_and_score.png")

# -------------------------------------------------------------
# IMAGE 6: CONFUSION MATRIX
# -------------------------------------------------------------
def make_img6_confusion_matrix():
    W, H = 840, 480
    img = Image.new("RGB", (W, H), BG_CANVAS)
    draw = ImageDraw.Draw(img)

    draw.rounded_rectangle([30, 20, W-30, H-20], radius=8, fill=BG_PRIMARY, outline=BORDER_COLOR, width=2)
    draw.rectangle([30, 20, W-30, 65], fill=BG_SECONDARY)
    draw.text((50, 32), "🔲 Confusion Matrix (Multi-Class Error Analysis)", font=font_title, fill=WHITE)
    draw.text((W-65, 30), "✕", font=font_title, fill=GRAY)

    # Controls
    draw.text((60, 85), "Selected Model: Logistic Regression", font=font_head, fill=WHITE)

    # CM Grid
    grid_x = 240
    grid_y = 140
    cell_w, cell_h = 130, 70

    # Top header (Predicted)
    draw.text((grid_x + 120, grid_y - 45), "PREDICTED CLASS (கணிக்கப்பட்ட வகுப்பு)", font=font_bold, fill=ORANGE)
    classes = ["setosa", "versicolor", "virginica"]
    for i, c in enumerate(classes):
        draw.text((grid_x + (i + 1) * cell_w + 30, grid_y - 20), c, font=font_bold, fill=WHITE)

    # Left header (Actual)
    draw.text((grid_x - 170, grid_y + 100), "ACTUAL CLASS\n(உண்மையான வகுப்பு)", font=font_bold, fill=BLUE)

    cm_values = [
        [50, 0, 0],
        [0, 47, 3],
        [0, 2, 48]
    ]

    for r in range(3):
        # Row label
        draw.text((grid_x + 15, grid_y + r * cell_h + 25), classes[r], font=font_bold, fill=WHITE)
        for c in range(3):
            val = cm_values[r][c]
            bx = grid_x + (c + 1) * cell_w
            by = grid_y + r * cell_h
            if r == c:
                cell_bg = (46, 125, 50, 200) # Green correct
                txt_c = (200, 255, 200)
            elif val > 0:
                cell_bg = (183, 28, 28, 200) # Red error
                txt_c = (255, 200, 200)
            else:
                cell_bg = BG_TERTIARY
                txt_c = GRAY

            draw.rectangle([bx, by, bx + cell_w, by + cell_h], fill=cell_bg, outline=BORDER_COLOR)
            draw.text((bx + cell_w // 2 - 12, by + cell_h // 2 - 12), str(val), font=font_title, fill=txt_c)

    # Bottom notes
    draw.text((grid_x, grid_y + 3 * cell_h + 25), "• பச்சை கட்டங்கள் (Green Cells): 145 மாதிரிகள் சரியாக கணிக்கப்பட்டன (Correct)", font=font_bold, fill=GREEN)
    draw.text((grid_x, grid_y + 3 * cell_h + 50), "• சிவப்பு கட்டங்கள் (Red Cells): 5 மாதிரிகள் மட்டுமே தவறாக கணிக்கப்பட்டன (Errors)", font=font_bold, fill=(244, 67, 54))

    img.save(os.path.join(IMG_DIR, "6_confusion_matrix.png"))
    print("Saved 6_confusion_matrix.png")

# -------------------------------------------------------------
# IMAGE 7: SCATTER PLOT
# -------------------------------------------------------------
def make_img7_scatter_plot():
    W, H = 840, 500
    img = Image.new("RGB", (W, H), BG_CANVAS)
    draw = ImageDraw.Draw(img)

    draw.rounded_rectangle([30, 20, W-30, H-20], radius=8, fill=BG_PRIMARY, outline=BORDER_COLOR, width=2)
    draw.rectangle([30, 20, W-30, 65], fill=BG_SECONDARY)
    draw.text((50, 32), "📈 Scatter Plot (2D Visual Clusters with Plotly)", font=font_title, fill=WHITE)
    draw.text((W-65, 30), "✕", font=font_title, fill=GRAY)

    # Left controls
    draw.rectangle([30, 65, 260, H-20], fill=BG_SECONDARY, outline=BORDER_COLOR)
    draw.text((50, 85), "X-AXIS VARIABLE", font=font_bold, fill=GRAY)
    draw.rounded_rectangle([50, 110, 240, 145], radius=5, fill=BG_TERTIARY, outline=BORDER_COLOR)
    draw.text((60, 120), "sepal length (cm)  ▼", font=font_regular, fill=WHITE)

    draw.text((50, 165), "Y-AXIS VARIABLE", font=font_bold, fill=GRAY)
    draw.rounded_rectangle([50, 190, 240, 225], radius=5, fill=BG_TERTIARY, outline=BORDER_COLOR)
    draw.text((60, 200), "sepal width (cm)  ▼", font=font_regular, fill=WHITE)

    draw.text((50, 245), "COLOR (CATEGORY)", font=font_bold, fill=GRAY)
    draw.rounded_rectangle([50, 270, 240, 305], radius=5, fill=BG_TERTIARY, outline=BORDER_COLOR)
    draw.text((60, 280), "target (species)  ▼", font=font_regular, fill=WHITE)

    # Legend
    draw.text((50, 335), "CLASS LEGEND", font=font_bold, fill=GRAY)
    classes = [("setosa", BLUE), ("versicolor", ORANGE), ("virginica", GREEN)]
    for i, (cn, cc) in enumerate(classes):
        draw.ellipse([50, 365 + i * 26, 62, 377 + i * 26], fill=cc)
        draw.text((72, 365 + i * 26), cn, font=font_bold, fill=WHITE)

    # Right plot area
    px, py, pw, ph = 285, 85, 510, 380
    draw.rectangle([px, py, px + pw, py + ph], fill=BG_SECONDARY, outline=BORDER_COLOR)
    
    # Grid lines
    for gx in range(px + 40, px + pw, 80):
        draw.line([(gx, py), (gx, py + ph)], fill=(50, 50, 65))
    for gy in range(py + 40, py + ph, 60):
        draw.line([(px, gy), (px + pw, gy)], fill=(50, 50, 65))

    # Points cluster simulation
    import random
    random.seed(42)
    # Setosa cluster (left-high)
    for _ in range(35):
        cx = px + 80 + int(random.gauss(0, 25))
        cy = py + 120 + int(random.gauss(0, 30))
        draw.ellipse([cx-5, cy-5, cx+5, cy+5], fill=BLUE, outline=(255,255,255,180))

    # Versicolor cluster (middle)
    for _ in range(35):
        cx = px + 240 + int(random.gauss(0, 35))
        cy = py + 230 + int(random.gauss(0, 30))
        draw.ellipse([cx-5, cy-5, cx+5, cy+5], fill=ORANGE, outline=(255,255,255,180))

    # Virginica cluster (right-middle)
    for _ in range(35):
        cx = px + 360 + int(random.gauss(0, 40))
        cy = py + 210 + int(random.gauss(0, 35))
        draw.ellipse([cx-5, cy-5, cx+5, cy+5], fill=GREEN, outline=(255,255,255,180))

    draw_callout(draw, px + 80, py + 120, "Setosa மலர்களின் தனித்துவமான க்ளஸ்டர்", "right")

    img.save(os.path.join(IMG_DIR, "7_scatter_plot.png"))
    print("Saved 7_scatter_plot.png")

if __name__ == "__main__":
    make_img1_main_canvas()
    make_img2_drag_connect()
    make_img3_file_widget()
    make_img4_model_settings()
    make_img5_test_and_score()
    make_img6_confusion_matrix()
    make_img7_scatter_plot()
    print("All 7 guide images generated successfully!")
