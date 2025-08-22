# omr_detect_improved_v2.py
import cv2
import numpy as np
import math

# --------- SETTINGS ----------
image_path = r"C:\CodeShell_Core\GitHub_Repository\neet-omr_project\omr_Dataset\test15.jpeg"
DISPLAY_WIDTH = 1100
EXPECTED_COLUMNS = 4
fill_ratio_thresh = 0.18
row_tol_factor = 0.55

# Hough circle parameters
HOUGH_DP = 1.2
HOUGH_MIN_DIST_FACTOR = 0.9
HOUGH_PARAM1 = 50
HOUGH_PARAM2 = 28
HOUGH_MIN_RADIUS = 8
HOUGH_MAX_RADIUS = 40

# contour area factors
MIN_AREA_FACTOR = 0.08
MAX_AREA_FACTOR = 10.0

# ---------- HELPERS ----------
def resize_for_display(img, target_w):
    h, w = img.shape[:2]
    scale = target_w / float(w)
    return cv2.resize(img, (int(w*scale), int(h*scale)))

def circularity(c):
    area = cv2.contourArea(c)
    peri = cv2.arcLength(c, True)
    return (4 * math.pi * area / (peri * peri)) if peri > 0 else 0

# ---------- 1. LOAD & PREPROCESS ----------
img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError(f"Image not found: {image_path}")

max_width = 1600
if img.shape[1] > max_width:
    scale = max_width / img.shape[1]
    img = cv2.resize(img, (int(img.shape[1]*scale), int(img.shape[0]*scale)))

orig = img.copy()
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5,5), 0)
_, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
thresh_closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_close, iterations=2)
kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
clean = cv2.morphologyEx(thresh_closed, cv2.MORPH_OPEN, kernel_open, iterations=1)

# ---------- 2. contour-based candidates ----------
cnts, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
areas = np.array([cv2.contourArea(c) for c in cnts]) if cnts else np.array([0])
median_area = np.median(areas) if len(areas)>0 else 0
min_area = max(20, MIN_AREA_FACTOR * median_area)
max_area = max(2000, MAX_AREA_FACTOR * median_area)

contour_candidates = []
for c in cnts:
    a = cv2.contourArea(c)
    if not (min_area <= a <= max_area):
        continue
    x,y,w,h = cv2.boundingRect(c)
    ar = w / float(h) if h>0 else 0
    circ = circularity(c)
    if 0.6 <= ar <= 1.4 and circ > 0.6:   # stricter filtering
        contour_candidates.append({'type':'cnt','contour':c,'x':x,'y':y,'w':w,'h':h,
                                   'cx':x+w//2,'cy':y+h//2,'area':a})

# ---------- 3. Hough circles (backup) ----------
if median_area > 0:
    est_r = int(math.sqrt(median_area / math.pi))
    min_r = max(HOUGH_MIN_RADIUS, int(est_r*0.5))
    max_r = min(HOUGH_MAX_RADIUS, max(HOUGH_MIN_RADIUS, int(est_r*2)))
else:
    min_r = HOUGH_MIN_RADIUS
    max_r = HOUGH_MAX_RADIUS

circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=HOUGH_DP,
                           minDist=(min_r*HOUGH_MIN_DIST_FACTOR if min_r>0 else 20),
                           param1=HOUGH_PARAM1, param2=HOUGH_PARAM2,
                           minRadius=min_r, maxRadius=max_r)
hough_candidates = []
if circles is not None:
    circles = np.round(circles[0]).astype(int)
    for (x,y,r) in circles:
        w = h = int(2*r)
        cx = x; cy = y
        x1 = max(0, cx - r); y1 = max(0, cy - r)
        hough_candidates.append({'type':'hough','x':x1,'y':y1,'w':w,'h':h,'cx':cx,'cy':cy,'r':r})

# ---------- 4. MERGE candidates ----------
candidates = contour_candidates.copy()
for h in hough_candidates:
    found = False
    for c in contour_candidates:
        dist = math.hypot(h['cx'] - c['cx'], h['cy'] - c['cy'])
        if dist < max(8, (c['w']+c['h'])/4):
            found = True
            break
    if not found:
        candidates.append({'type':'hough','contour':None,'x':h['x'],'y':h['y'],'w':h['w'],'h':h['h'],
                           'cx':h['cx'],'cy':h['cy'],'area':math.pi*h['r']*h['r']})

# ---------- 5. SPLIT INTO COLUMNS ----------
H, W = clean.shape
col_width = W // EXPECTED_COLUMNS
col_buckets = [[] for _ in range(EXPECTED_COLUMNS)]
for c in candidates:
    col_idx = min(int(c['cx'] // col_width), EXPECTED_COLUMNS-1)
    col_buckets[col_idx].append(c)

# ---------- 6. GROUP INTO ROWS ----------
all_questions = []
for col_idx, bucket in enumerate(col_buckets):
    if not bucket: continue
    bucket.sort(key=lambda k: k['cy'])
    heights = [b['h'] for b in bucket if b['h']>0]
    median_h = int(np.median(heights)) if heights else 16
    row_tol = max(8, int(median_h * row_tol_factor))

    rows, cur_row = [], [bucket[0]]
    cur_y = bucket[0]['cy']
    for cand in bucket[1:]:
        if abs(cand['cy'] - cur_y) <= row_tol:
            cur_row.append(cand)
            cur_y = int(np.mean([p['cy'] for p in cur_row]))
        else:
            rows.append(cur_row)
            cur_row = [cand]
            cur_y = cand['cy']
    if cur_row:
        rows.append(cur_row)

    for r_idx, row in enumerate(rows):
        row_sorted = sorted(row, key=lambda k: k['x'])
        dedup = []
        used = [False]*len(row_sorted)
        for i, item in enumerate(row_sorted):
            if used[i]: continue
            group = [item]
            for j in range(i+1, len(row_sorted)):
                if used[j]: continue
                if abs(row_sorted[j]['cx'] - item['cx']) <= median_h*0.45 and abs(row_sorted[j]['cy'] - item['cy']) <= median_h*0.45:
                    group.append(row_sorted[j]); used[j] = True
            chosen = max(group, key=lambda g: g.get('area', 0))
            dedup.append(chosen)
        dedup = sorted(dedup, key=lambda g: g['x'])[:4]
        if len(dedup) >= 1:
            all_questions.append({'col':col_idx,'row':r_idx,'items':dedup})

all_questions = sorted(all_questions, key=lambda q: (q['col'], q['row']))

# ---------- 7. compute fill ratios with edge handling ----------
ACTIONS = ['A','B','C','D']
answers = []
vis = orig.copy()

for q_idx, q in enumerate(all_questions):
    items = q['items']
    ratios, crossed_flags = [], []

    for it in items:
        mask = np.zeros(clean.shape, dtype=np.uint8)
        if it.get('contour') is not None:
            cv2.drawContours(mask, [it['contour']], -1, 255, -1)
        else:
            cx, cy = int(it['cx']), int(it['cy'])
            r = max(6, int(max(it['w'], it['h'])/2))
            cv2.circle(mask, (cx,cy), r, 255, -1)

        inside_filled = cv2.countNonZero(cv2.bitwise_and(clean, clean, mask=mask))
        total_area = cv2.countNonZero(mask)
        ink_density = inside_filled / float(total_area + 1)

        # Cross detection
        masked_region = cv2.bitwise_and(clean, clean, mask=mask)
        edges = cv2.Canny(masked_region, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 20, minLineLength=10, maxLineGap=5)
        crossed = lines is not None and len(lines) >= 2

        ratios.append(ink_density)
        crossed_flags.append(crossed)

    chosen_indices = [i for i, r in enumerate(ratios) if r > fill_ratio_thresh and not crossed_flags[i]]

    if len(chosen_indices) > 1:
        chosen = "MULTI"
    elif len(chosen_indices) == 1:
        chosen = ACTIONS[chosen_indices[0]]
    else:
        chosen = ""

    answers.append(chosen)

    # visualization
    for idx, it in enumerate(items):
        x,y,w,h = int(it['x']), int(it['y']), int(it['w']), int(it['h'])
        cv2.rectangle(vis, (x,y), (x+w,y+h), (200,200,200), 1)
    if chosen and chosen != "MULTI":
        idx_choice = ACTIONS.index(chosen)
        if idx_choice < len(items):
            it = items[idx_choice]
            cv2.circle(vis, (int(it['cx']), int(it['cy'])), max(int(it['w']//2), int(it['h']//2)), (0,255,0), 2)

# ---------- 8. SHOW RESULTS ----------
left = resize_for_display(orig, DISPLAY_WIDTH//2)
right = resize_for_display(vis, DISPLAY_WIDTH//2)
combined = np.hstack((left, right))
cv2.imshow("Original (L) | Detected (R)", combined)
cv2.waitKey(0)
cv2.destroyAllWindows()

print("Detected answers (count):", len(answers))
print(answers)