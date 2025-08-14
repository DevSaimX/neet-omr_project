# omr_detect_improved.py
import cv2
import numpy as np
import math

# --------- SETTINGS (tune these) ----------
image_path = r"C:\CodeShell_Core\GitHub_Repository\neet-omr_project\omr_Dataset\test15.jpeg"    # change to your file
DISPLAY_WIDTH = 1100
EXPECTED_COLUMNS = 4
fill_ratio_thresh = 0.18     # lower => more sensitive to light shading
row_tol_factor = 0.55

# Hough circle parameters (tune if missing many small/large circles)
HOUGH_DP = 1.2
HOUGH_MIN_DIST_FACTOR = 0.9
HOUGH_PARAM1 = 50   # Canny high threshold
HOUGH_PARAM2 = 28   # smaller => more circles (more false positives)
HOUGH_MIN_RADIUS = 8
HOUGH_MAX_RADIUS = 40

# contour area factors (adaptive)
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

# optional downscale (preserve detail)
max_width = 1600
if img.shape[1] > max_width:
    scale = max_width / img.shape[1]
    img = cv2.resize(img, (int(img.shape[1]*scale), int(img.shape[0]*scale)))

orig = img.copy()
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5,5), 0)

# Try Otsu first (usually stable). If result poor, consider adaptive.
_, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# fill holes inside shaded bubbles but don't over-close (smaller kernel)
kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
thresh_closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_close, iterations=2)
kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
clean = cv2.morphologyEx(thresh_closed, cv2.MORPH_OPEN, kernel_open, iterations=1)

# DEBUG: inspect threshold & clean
cv2.imshow("DEBUG - Thresholded", resize_for_display(thresh, 900))
cv2.imshow("DEBUG - Clean", resize_for_display(clean, 900))
cv2.waitKey(500)

# ---------- 2. contour-based candidates ----------
cnts, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print("Total raw contours:", len(cnts))
# debug draw all raw contours
dbg_all = orig.copy()
cv2.drawContours(dbg_all, cnts, -1, (0,0,255), 1)
cv2.imshow("DEBUG - Raw Contours", resize_for_display(dbg_all, 900))
cv2.waitKey(300)

areas = np.array([cv2.contourArea(c) for c in cnts]) if cnts else np.array([0])
median_area = np.median(areas) if len(areas)>0 else 0
min_area = max(20, MIN_AREA_FACTOR * median_area)
max_area = max(2000, MAX_AREA_FACTOR * median_area)
print(f"median_area={median_area:.1f}, min_area={min_area:.1f}, max_area={max_area:.1f}")

contour_candidates = []
for c in cnts:
    a = cv2.contourArea(c)
    if not (min_area <= a <= max_area):
        continue
    x,y,w,h = cv2.boundingRect(c)
    ar = w / float(h) if h>0 else 0
    circ = circularity(c)
    if 0.5 <= ar <= 1.6 and circ > 0.25:
        contour_candidates.append({'type':'cnt','contour':c,'x':x,'y':y,'w':w,'h':h,
                                   'cx':x+w//2,'cy':y+h//2,'area':a})
print("Contour candidates:", len(contour_candidates))

# ---------- 3. Hough circles (backup) ----------
# Estimate radius range from median_area if available
if median_area > 0:
    est_r = int(math.sqrt(median_area / math.pi))
    min_r = max(HOUGH_MIN_RADIUS, int(est_r*0.5))
    max_r = min(HOUGH_MAX_RADIUS, max(HOUGH_MIN_RADIUS, int(est_r*2)))
else:
    min_r = HOUGH_MIN_RADIUS
    max_r = HOUGH_MAX_RADIUS

print("Using Hough min_r,max_r:", min_r, max_r)
# Hough works on blurred grayscale
circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=HOUGH_DP,
                           minDist=(min_r*HOUGH_MIN_DIST_FACTOR if min_r>0 else 20),
                           param1=HOUGH_PARAM1, param2=HOUGH_PARAM2,
                           minRadius=min_r, maxRadius=max_r)
hough_candidates = []
if circles is not None:
    circles = np.round(circles[0]).astype(int)
    for (x,y,r) in circles:
        # create synthetic bounding box
        w = h = int(2*r)
        cx = x; cy = y
        x1 = max(0, cx - r); y1 = max(0, cy - r)
        hough_candidates.append({'type':'hough','x':x1,'y':y1,'w':w,'h':h,'cx':cx,'cy':cy,'r':r})
print("Hough candidates:", len(hough_candidates))

# debug draw hough
dbg_hough = orig.copy()
if hough_candidates:
    for h in hough_candidates:
        cv2.circle(dbg_hough, (h['cx'],h['cy']), h['r'], (255,0,0), 2)
cv2.imshow("DEBUG - Hough Circles (blue)", resize_for_display(dbg_hough, 900))
cv2.waitKey(300)

# ---------- 4. MERGE candidates (deduplicate close centers) ----------
candidates = contour_candidates.copy()
# add hough candidates if they are not near an existing contour candidate
for h in hough_candidates:
    found = False
    for c in contour_candidates:
        dist = math.hypot(h['cx'] - c['cx'], h['cy'] - c['cy'])
        # if near existing contour, prefer contour (keep it)
        if dist < max(8, (c['w']+c['h'])/4):
            found = True
            break
    if not found:
        # convert to same structure as contour candidates (make synthetic contour using circle)
        candidates.append({'type':'hough','contour':None,'x':h['x'],'y':h['y'],'w':h['w'],'h':h['h'],
                           'cx':h['cx'],'cy':h['cy'],'area':math.pi*h['r']*h['r']})

print("Total merged candidates:", len(candidates))
# visualize merged centers
dbg_merge = orig.copy()
for c in candidates:
    cv2.circle(dbg_merge, (int(c['cx']), int(c['cy'])), 6, (0,255,255), -1)
cv2.imshow("DEBUG - Merged Candidates (yellow centers)", resize_for_display(dbg_merge, 900))
cv2.waitKey(300)

# ---------- 5. SPLIT INTO COLUMNS BY X (robust) ----------
H, W = clean.shape
col_width = W // EXPECTED_COLUMNS
col_buckets = [[] for _ in range(EXPECTED_COLUMNS)]
for c in candidates:
    col_idx = min(int(c['cx'] // col_width), EXPECTED_COLUMNS-1)
    col_buckets[col_idx].append(c)

# ---------- 6. GROUP EACH COLUMN INTO ROWS (by Y proximity) ----------
all_questions = []
vis = orig.copy()
for col_idx, bucket in enumerate(col_buckets):
    if not bucket:
        continue
    bucket.sort(key=lambda k: k['cy'])
    heights = [b['h'] for b in bucket if b['h']>0]
    median_h = int(np.median(heights)) if heights else 16
    row_tol = max(8, int(median_h * row_tol_factor))

    rows = []
    cur_row = [bucket[0]]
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

    # for each row, sort left->right and deduplicate closish items keeping biggest area
    for r_idx, row in enumerate(rows):
        row_sorted = sorted(row, key=lambda k: k['x'])
        dedup = []
        used = [False]*len(row_sorted)
        for i, item in enumerate(row_sorted):
            if used[i]:
                continue
            group = [item]
            for j in range(i+1, len(row_sorted)):
                if used[j]:
                    continue
                if abs(row_sorted[j]['cx'] - item['cx']) <= median_h*0.45 and abs(row_sorted[j]['cy'] - item['cy']) <= median_h*0.45:
                    group.append(row_sorted[j])
                    used[j] = True
            chosen = max(group, key=lambda g: g.get('area', 0))
            dedup.append(chosen)
        # keep up to first 4 items (A-D); if less than 4, it's OK -- fill detection may be empty
        dedup = sorted(dedup, key=lambda g: g['x'])[:4]
        if len(dedup) >= 1:
            all_questions.append({'col':col_idx,'row':r_idx,'items':dedup})

# order questions in reading order
all_questions = sorted(all_questions, key=lambda q: (q['col'], q['row']))
print("Total question rows detected:", len(all_questions))

# ---------- 7. compute fill ratios and choose answer per row ----------
ACTIONS = ['A','B','C','D']
answers = []
for q_idx, q in enumerate(all_questions):
    items = q['items']
    ratios = []
    for it in items:
        # build mask: if contour exists, use it; else circular mask via center+size
        mask = np.zeros(clean.shape, dtype=np.uint8)
        if it.get('contour') is not None:
            cv2.drawContours(mask, [it['contour']], -1, 255, -1)
        else:
            # circular approx
            cx, cy = int(it['cx']), int(it['cy'])
            r = max(6, int(max(it['w'], it['h'])/2))
            cv2.circle(mask, (cx,cy), r, 255, -1)
        filled = cv2.countNonZero(cv2.bitwise_and(clean, clean, mask=mask))
        rect_area = max(1, it['w'] * it['h'])
        ratios.append(filled / rect_area)
    if len(ratios) == 0:
        answers.append('')
        continue
    max_i = int(np.argmax(ratios))
    max_ratio = ratios[max_i]
    chosen = '' if max_ratio < fill_ratio_thresh else (ACTIONS[max_i] if max_i < len(ACTIONS) else '')
    answers.append(chosen)
    # visualize each item box
    for idx, it in enumerate(items):
        color = (200,200,200)
        x,y,w,h = int(it['x']), int(it['y']), int(it['w']), int(it['h'])
        cv2.rectangle(vis, (x,y), (x+w,y+h), color, 1)
    # highlight chosen
    if chosen:
        idx_choice = max_i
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
