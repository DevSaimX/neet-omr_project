# omr_robust_detect.py (fixed preprocessing)
import cv2
import numpy as np
import math

# ---------- SETTINGS ----------
image_path = r"C:\CodeShell_Core\GitHub_Repository\neet-omr_project\answer.jpg"  # <-- change to your file
DISPLAY_WIDTH = 1100
EXPECTED_COLUMNS = 4
fill_ratio_thresh = 0.20
row_tol_factor = 0.6

# ---------- UTILS ----------
def resize_for_display(img, target_w):
    h, w = img.shape[:2]
    scale = target_w / float(w)
    return cv2.resize(img, (int(w*scale), int(h*scale)))

def circularity(c):
    area = cv2.contourArea(c)
    peri = cv2.arcLength(c, True)
    if peri == 0:
        return 0
    return 4 * math.pi * area / (peri * peri)

# ---------- 1. LOAD & PREPROCESS ----------
img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError(f"Image not found: {image_path}")

orig = img.copy()
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# ✅ Otsu threshold (more stable)
_, thresh = cv2.threshold(
    blur, 0, 255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

# ✅ Close → Open to keep bubbles intact & remove small noise
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)

# ---------- DEBUG: SHOW threshold image ----------
cv2.imshow("DEBUG - Thresholded", resize_for_display(thresh, 900))
cv2.waitKey(0)

# ---------- 2. FIND ALL CANDIDATE CONTOURS ----------
cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print(f"Total raw contours: {len(cnts)}")

# Debug: draw all contours
debug_all = orig.copy()
cv2.drawContours(debug_all, cnts, -1, (0, 0, 255), 1)
cv2.imshow("DEBUG - Raw Contours", resize_for_display(debug_all, 900))
cv2.waitKey(0)

if not cnts:
    raise RuntimeError("No contours found — check thresholding or image quality")

# Adaptive area filtering
areas = np.array([cv2.contourArea(c) for c in cnts])
median_area = np.median(areas)
min_area = max(50, 0.25 * median_area)
max_area = max(500, 5.0 * median_area)

candidates = []
for c in cnts:
    a = cv2.contourArea(c)
    if a < min_area or a > max_area:
        continue
    x, y, w, h = cv2.boundingRect(c)
    ar = w / float(h) if h > 0 else 0
    circ = circularity(c)
    if 0.6 <= ar <= 1.6 and circ > 0.35:
        candidates.append({
            'contour': c, 'area': a, 'x': x, 'y': y, 'w': w, 'h': h,
            'cx': x + w // 2, 'cy': y + h // 2
        })

if not candidates:
    raise RuntimeError("No bubble-like candidates — adjust thresholds.")

# ---------- 3. COLUMN SPLITTING ----------
H, W = thresh.shape
col_width = W // EXPECTED_COLUMNS
columns = [(i * col_width, (i + 1) * col_width if i < EXPECTED_COLUMNS - 1 else W) for i in range(EXPECTED_COLUMNS)]
col_buckets = [[] for _ in range(EXPECTED_COLUMNS)]
for cb in candidates:
    for idx, (x0, x1) in enumerate(columns):
        if x0 <= cb['cx'] < x1:
            col_buckets[idx].append(cb)
            break

# ---------- 4. ROW GROUPING ----------
all_questions = []
vis = orig.copy()

for col_idx, bucket in enumerate(col_buckets):
    if not bucket:
        continue
    bucket.sort(key=lambda c: c['cy'])
    median_h = int(np.median([c['h'] for c in bucket])) if bucket else 15
    row_tol = max(8, int(median_h * row_tol_factor))

    rows, current_row = [], [bucket[0]]
    current_mean_y = bucket[0]['cy']
    for cand in bucket[1:]:
        if abs(cand['cy'] - current_mean_y) <= row_tol:
            current_row.append(cand)
            current_mean_y = int((current_mean_y * (len(current_row)-1) + cand['cy']) / len(current_row))
        else:
            rows.append(current_row)
            current_row = [cand]
            current_mean_y = cand['cy']
    if current_row:
        rows.append(current_row)

    for r_idx, row in enumerate(rows):
        row_sorted = sorted(row, key=lambda c: c['x'])[:4]
        all_questions.append({'col': col_idx, 'row': r_idx, 'items': row_sorted})

# ---------- 5. CHOOSE ANSWERS ----------
answers = []
ACTIONS = ['A', 'B', 'C', 'D']
for q_idx, q in enumerate(all_questions):
    ratios = []
    for it in q['items']:
        mask = np.zeros(thresh.shape, dtype=np.uint8)
        cv2.drawContours(mask, [it['contour']], -1, 255, -1)
        filled = cv2.countNonZero(cv2.bitwise_and(thresh, thresh, mask=mask))
        rect_area = max(1, it['w'] * it['h'])
        ratios.append(filled / rect_area)
    max_i = int(np.argmax(ratios)) if ratios else -1
    chosen = '' if max_i == -1 or ratios[max_i] < fill_ratio_thresh else ACTIONS[max_i]
    answers.append(chosen)

# ---------- 6. VISUALIZE ----------
for q in all_questions:
    for it in q['items']:
        cv2.rectangle(vis, (it['x'], it['y']), (it['x'] + it['w'], it['y'] + it['h']), (200, 200, 200), 1)
for q_idx, chosen in enumerate(answers):
    if chosen:
        it = all_questions[q_idx]['items'][ACTIONS.index(chosen)]
        cv2.circle(vis, (it['cx'], it['cy']), max(it['w'], it['h']) // 2, (0, 255, 0), 2)

left = resize_for_display(orig, DISPLAY_WIDTH // 2)
right = resize_for_display(vis, DISPLAY_WIDTH // 2)
combined = np.hstack((left, right))
cv2.imshow("Original (L) | Detected (R)", combined)
cv2.waitKey(0)
cv2.destroyAllWindows()

print("Detected answers:", answers)
