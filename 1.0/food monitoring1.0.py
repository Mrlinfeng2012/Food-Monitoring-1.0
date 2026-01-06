import torch
import cv2
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import os
os.environ["YOLOv5_VERBOSE"] = "False"


# ===============================
# 1. 加载 YOLOv5 模型
# ===============================
model = torch.hub.load(
    'ultralytics/yolov5',
    'yolov5s',
    pretrained=True
)

model.conf = 0.4  # 置信度阈值

# ===============================
# 2. 食物热量数据库
# ===============================
nutrition_db = {
    "apple": 52, "orange": 43, "banana": 89, "grapes": 69,
    "carrot": 41, "broccoli": 34, "rice": 130, "bread": 265,
    "chicken": 165, "beef": 250, "pork": 242,
    "cheese": 402, "donut": 452, "cake": 389, "ice cream": 207,
    "pizza": 266, "lettuce": 15, "cucumber": 16,
    "bowl": 0, "dining table": 0, "cookie": 502,
    "egg": 12, "corn": 96
}

# ===============================
# 3. 打开摄像头
# ===============================
cap = cv2.VideoCapture(0)

# 字体（中文）
try:
    font = ImageFont.truetype("simhei.ttf", 20)
except:
    font = ImageFont.load_default()

# ===============================
# 4. 实时检测循环
# ===============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLOv5 推理（BGR 可直接用）
    results = model(frame)

    # 转为 PIL
    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)

    # 解析 YOLOv5 结果
    for *box, conf, cls in results.xyxy[0]:
        cls_id = int(cls)
        name = model.names[cls_id]

        x1, y1, x2, y2 = map(int, box)

        calories = nutrition_db.get(name, "未知")
        label = f"{name} 热量: {calories} kcal"

        # 画框
        draw.rectangle(
            [(x1, y1), (x2, y2)],
            outline=(255, 0, 0),
            width=3
        )

        # 画文字
        draw.text(
            (x1, y1 - 22),
            label,
            fill=(0, 255, 0),
            font=font
        )

    # 转回 OpenCV
    frame = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    cv2.imshow("YOLOv5 实时检测（热量标注）", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ===============================
# 5. 释放资源
# ===============================
cap.release()
cv2.destroyAllWindows()
