import os
import uuid
from typing import List
from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import cv2
import numpy as np

# FastAPI app
app = FastAPI()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Static folders
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
GENERATED_DIR = os.path.join(BASE_DIR, "static", "generated")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(GENERATED_DIR, exist_ok=True)

# Mount static + templates
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

# ---------------- OMR Processing ----------------
def preprocess_image(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV, 15, 8
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

def detect_answers(image_bgr, answer_key):
    thresh = preprocess_image(image_bgr)
    h, w = thresh.shape
    n_cols = 4
    col_w = w // n_cols
    all_contours = []
    for i in range(n_cols):
        x0 = i * col_w
        x1 = (i + 1) * col_w if i < n_cols - 1 else w
        col = thresh[:, x0:x1]
        cnts, _ = cv2.findContours(col, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = cv2.contourArea(c)
            if 200 < area < 5000:
                x, y, cw, ch = cv2.boundingRect(c)
                ar = cw / float(ch) if ch > 0 else 0
                if 0.6 <= ar <= 1.4:
                    c_shift = c.copy()
                    c_shift[:, 0, 0] += x0
                    all_contours.append(c_shift)

    all_contours = sorted(all_contours, key=lambda c: (cv2.boundingRect(c)[1], cv2.boundingRect(c)[0]))
    rows = []
    if all_contours:
        current_row = [all_contours[0]]
        prev_y = cv2.boundingRect(all_contours[0])[1]
        for c in all_contours[1:]:
            y = cv2.boundingRect(c)[1]
            if abs(y - prev_y) <= 20:
                current_row.append(c)
                prev_y = int((prev_y + y) / 2)
            else:
                if len(current_row) >= 4:
                    rows.append(current_row)
                current_row = [c]
                prev_y = y
        if len(current_row) >= 4:
            rows.append(current_row)

    student_answers = []
    vis = image_bgr.copy()
    for q_index, row in enumerate(rows):
        row_sorted = sorted(row, key=lambda c: cv2.boundingRect(c)[0])[:4]
        filled_idx = -1
        max_black = -1
        for idx, c in enumerate(row_sorted):
            mask = np.zeros(thresh.shape, dtype=np.uint8)
            cv2.drawContours(mask, [c], -1, 255, -1)
            filled = cv2.countNonZero(cv2.bitwise_and(thresh, thresh, mask=mask))
            if filled > max_black:
                max_black = filled
                filled_idx = idx
        if max_black < 30:
            student_answers.append('')
        else:
            student_answers.append(['A', 'B', 'C', 'D'][filled_idx])

    return student_answers, vis

def score_answers(student_answers: List[str], answer_key: List[str]):
    correct = wrong = unattempted = 0
    for s, a in zip(student_answers, answer_key):
        if s == '':
            unattempted += 1
        elif s == a:
            correct += 1
        else:
            wrong += 1
    score = correct * 4 - wrong
    return {
        "total_questions": len(answer_key),
        "correct": correct,
        "wrong": wrong,
        "unattempted": unattempted,
        "score": score,
        "percentage": round((score / (len(answer_key) * 4)) * 100, 2)
    }

# ---------------- Routes ----------------
@app.get("/")
def home(request: Request):
    return templates.TemplateResponse("upload.html", {"request": request})

@app.post("/process")
async def process(request: Request, file: UploadFile = File(...), answer_key_text: str = Form(...)):
    ext = os.path.splitext(file.filename)[1].lower()
    uid = uuid.uuid4().hex[:8]
    filename = f"{uid}{ext}"
    save_path = os.path.join(UPLOAD_DIR, filename)
    with open(save_path, "wb") as f:
        f.write(await file.read())

    img_bgr = cv2.imread(save_path)
    if img_bgr is None:
        return templates.TemplateResponse("upload.html", {"request": request, "error": "Could not read uploaded image."})

    key_tokens = [tok.strip().upper() for tok in answer_key_text.replace(',', ' ').split() if tok.strip()]
    student_answers, vis = detect_answers(img_bgr, key_tokens)
    scoring = score_answers(student_answers, key_tokens)

    out_name = f"vis_{uid}.jpg"
    out_path = os.path.join(GENERATED_DIR, out_name)
    cv2.imwrite(out_path, vis)

    return templates.TemplateResponse("result.html", {
        "request": request,
        "detected_answers": ", ".join(student_answers),
        "score": scoring,
        "vis_path": f"/static/generated/{out_name}"
    })
