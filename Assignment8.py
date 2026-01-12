import cv2
import dlib
import numpy as np
import mediapipe as mp
import os
import math

# ===============================
# Initialization (dlib + mediapipe)
# ===============================
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

mp_face = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
face_mesh = mp_face.FaceMesh(refine_landmarks=True, max_num_faces=1)
hands = mp_hands.Hands(min_detection_confidence=0.6, min_tracking_confidence=0.6)

# ===============================
# Utility functions (kept familiar)
# ===============================
def overlay_transparent(background, overlay, x, y, scale=1.0):
    """Overlay RGBA overlay on BGR background (handles borders)."""
    if overlay is None:
        return background
    # optionally scale overlay
    h, w = overlay.shape[:2]
    if scale != 1.0:
        overlay = cv2.resize(overlay, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        h, w = overlay.shape[:2]

    # clip region
    y1, y2 = max(0, y), min(background.shape[0], y + h)
    x1, x2 = max(0, x), min(background.shape[1], x + w)
    if y1 >= y2 or x1 >= x2:
        return background

    ov_y1, ov_y2 = y1 - y, y2 - y
    ov_x1, ov_x2 = x1 - x, x2 - x

    overlay_crop = overlay[ov_y1:ov_y2, ov_x1:ov_x2]
    if overlay_crop.shape[2] == 4:
        alpha = overlay_crop[..., 3:] / 255.0
        rgb = overlay_crop[..., :3].astype(np.float32)
    else:
        alpha = np.ones((overlay_crop.shape[0], overlay_crop.shape[1], 1), dtype=np.float32)
        rgb = overlay_crop[..., :3].astype(np.float32)

    bg_region = background[y1:y2, x1:x2].astype(np.float32)
    blended = alpha * rgb + (1 - alpha) * bg_region
    background[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return background


def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


# ===============================
# Mask preprocessing (normalize)
# ===============================
def preprocess_mask(mask, target_size=(400, 400)):
    """Crop transparent borders and resize to uniform base size."""
    if mask is None:
        return None
    if mask.ndim < 3 or mask.shape[2] < 4:
        # no alpha -> just resize
        return cv2.resize(mask, target_size, interpolation=cv2.INTER_AREA)

    alpha = mask[:, :, 3]
    ys, xs = np.where(alpha > 0)
    if xs.size == 0 or ys.size == 0:
        # empty alpha -> resize original
        return cv2.resize(mask, target_size, interpolation=cv2.INTER_AREA)

    x1, x2 = np.min(xs), np.max(xs)
    y1, y2 = np.min(ys), np.max(ys)
    cropped = mask[y1:y2 + 1, x1:x2 + 1]
    standardized = cv2.resize(cropped, target_size, interpolation=cv2.INTER_AREA)
    return standardized


# Load masks reliably (list comprehension)
mask_folder = "masks"
mask_files = []
if os.path.isdir(mask_folder):
    mask_files = [f for f in sorted(os.listdir(mask_folder)) if f.lower().endswith(".png")]
masks = []
for f in mask_files:
    img = cv2.imread(os.path.join(mask_folder, f), cv2.IMREAD_UNCHANGED)
    masks.append(preprocess_mask(img))
if not masks:
    masks = [None]  # safe fallback

current_mask_index = 0
mask_switch_cooldown = 0

# Load sunglasses (RGBA preferred)
sunglasses = cv2.imread("sunglasses.png", cv2.IMREAD_UNCHANGED)
if sunglasses is not None:
    sunglasses = preprocess_mask(sunglasses, target_size=(300, 120))

# ===============================
# Warp function (dlib landmarks)
# Preserves behavior; fixed remap dtype/clipping
# ===============================
def warp_face(frame, shape, effect="extreme_shrink", blend="seamless"):
    h_img, w_img = frame.shape[:2]

    # shape: dlib shape (68)
    points = np.array([[p.x, p.y] for p in shape.parts()], dtype=np.int32)
    x, y, w, h = cv2.boundingRect(points)

    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(w_img, x + w), min(h_img, y + h)
    w_roi, h_roi = x2 - x1, y2 - y1

    if w_roi <= 1 or h_roi <= 1:
        return frame

    face_roi = frame[y1:y2, x1:x2].copy()

    grid_x, grid_y = np.meshgrid(np.arange(w_roi), np.arange(h_roi))
    # make float32 maps
    map_x = grid_x.astype(np.float32)
    map_y = grid_y.astype(np.float32)

    cx, cy = w_roi / 2.0, h_roi / 1.5
    dx = grid_x - cx
    dy = grid_y - cy
    r = np.sqrt(dx ** 2 + dy ** 2)
    rmax = np.max(r) if np.max(r) > 0 else 1.0
    r_norm = r / rmax

    if effect == "extreme_shrink":
        k = 0.99
        new_r = (r_norm ** 2) * rmax * k
        scale = np.ones_like(r_norm, dtype=np.float32)
        mask = r > 0
        scale[mask] = (new_r[mask] / r[mask]).astype(np.float32)
        map_x = cx + dx * scale
        map_y = cy + dy * scale

    elif effect == "extreme_bulge":
        k = 0.8
        new_r = np.sqrt(r_norm) * rmax * k
        scale = np.ones_like(r_norm, dtype=np.float32)
        mask = r > 0
        scale[mask] = (new_r[mask] / r[mask]).astype(np.float32)
        map_x = cx + dx * scale
        map_y = cy + dy * scale

    elif effect == "twist":
        angle = np.pi / 6
        theta = np.arctan2(dy, dx)
        radius = r / rmax
        theta_new = theta + angle * (1 - radius)
        map_x = cx + r * np.cos(theta_new)
        map_y = cy + r * np.sin(theta_new)

    # ensure float32 and valid range
    map_x = np.clip(map_x, 0, w_roi - 1).astype(np.float32)
    map_y = np.clip(map_y, 0, h_roi - 1).astype(np.float32)

    # remap (safe: maps are float32 and inside range)
    warped_roi = cv2.remap(face_roi, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    frame_out = frame.copy()
    try:
        # create binary mask for seamlessClone: same ROI size (single channel)
        mask_roi = np.zeros((h_roi, w_roi), dtype=np.uint8)
        center = (w_roi // 2, h_roi // 2)
        axes = (int(w_roi * 0.5), int(h_roi * 0.65))
        cv2.ellipse(mask_roi, center, axes, 0, 0, 360, 255, -1)

        center_dst = (x1 + w_roi // 2, y1 + h_roi // 2)
        output = cv2.seamlessClone(warped_roi, frame, mask_roi, center_dst, cv2.NORMAL_CLONE)
        return output
    except cv2.error:
        # fallback: paste ROI directly
        frame_out[y1:y2, x1:x2] = warped_roi
        return frame_out


# ===============================
# Glasses overlay using dlib landmarks
# (keeps original behavior)
# ===============================
def add_virtual_glasses(frame, shape, glasses_img):
    if glasses_img is None:
        return frame

    # Get eye region landmarks (dlib indices)
    left_eye = np.array([[shape.part(i).x, shape.part(i).y] for i in range(36, 42)])
    right_eye = np.array([[shape.part(i).x, shape.part(i).y] for i in range(42, 48)])

    all_eye_points = np.vstack([left_eye, right_eye])
    x, y, w, h = cv2.boundingRect(all_eye_points)

    # keep same original spacing logic
    y = int(y - 1 * h)
    h = int(h * 4)
    w = int(w * 1.5)
    x = int(x - 0.35 * w / 2)

    # ensure positive dims
    if w <= 0 or h <= 0:
        return frame

    try:
        glasses_resized = cv2.resize(glasses_img, (w, h), interpolation=cv2.INTER_AREA)
    except Exception:
        return frame

    if glasses_resized.shape[2] == 4:
        overlay = glasses_resized[:, :, :3]
        mask = glasses_resized[:, :, 3] / 255.0
    else:
        overlay = glasses_resized
        mask = np.ones((h, w), dtype=np.float32)

    y1, y2 = max(0, y), min(frame.shape[0], y + h)
    x1, x2 = max(0, x), min(frame.shape[1], x + w)
    if y1 >= y2 or x1 >= x2:
        return frame

    ov = overlay[y1 - y:y2 - y, x1 - x:x2 - x].astype(np.float32)
    m = mask[y1 - y:y2 - y, x1 - x:x2 - x].astype(np.float32)[..., None]
    roi = frame[y1:y2, x1:x2].astype(np.float32)
    blended = ov * m + roi * (1 - m)
    frame[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return frame


# ===============================
# Main loop: keep controls & windows same
# ===============================
ANGLE_OFFSET = 10
ANGLE_SMOOTH_ALPHA = 0.7
effect_type = "extreme_shrink"

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Cannot open webcam.")
    exit()

print("Press 1/2/3 to change warp effect. Press 'q' to quit.")

# smoothing buffers (same variables as earlier flows)
prev_center = None
angle_smoothed = None

while True:
    ret, frame_bgr = cap.read()
    if not ret:
        break

    # mirror as in your scripts
    frame_bgr = cv2.flip(frame_bgr, 1)
    h, w = frame_bgr.shape[:2]

    # single conversion for mediapipe + dlib compatibility
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    frame_rgb = np.ascontiguousarray(frame_rgb, dtype=np.uint8)

    # run detection once
    face_results = face_mesh.process(frame_rgb)
    hand_results = hands.process(frame_rgb)

    # Dlib needs and originally used RGB frames for predictor in your previous code
    dlib_faces = detector(frame_rgb, 1)  # same upsample=1 as your script

    # prepare windows content from same frame
    frame_warped_rgb = frame_rgb.copy()
    frame_augmented_rgb = frame_rgb.copy()
    frame_mask_bgr = frame_bgr.copy()  # mask overlay uses BGR overlay_transparent

    # === dlib warp & dlib glasses (keeps behavior identical) ===
    for dface in dlib_faces:
        dshape = predictor(frame_rgb, dface)
        frame_warped_rgb = warp_face(frame_warped_rgb, dshape, effect=effect_type)
        frame_augmented_rgb = add_virtual_glasses(frame_augmented_rgb, dshape, sunglasses)

    # === mediapipe mask swapping (hand-over-face) ===
    hand_over_face = False
    if face_results.multi_face_landmarks and hand_results.multi_hand_landmarks:
        # pick first face
        mp_face_lm = face_results.multi_face_landmarks[0]
        face_pts = [(int(l.x * w), int(l.y * h)) for l in mp_face_lm.landmark]
        face_center = np.mean(face_pts, axis=0).astype(int)

        for hand in hand_results.multi_hand_landmarks:
            for lm in hand.landmark:
                hx, hy = int(lm.x * w), int(lm.y * h)
                if distance((hx, hy), face_center) < 100:
                    hand_over_face = True
                    break
            if hand_over_face:
                break

    if hand_over_face and mask_switch_cooldown == 0:
        current_mask_index = (current_mask_index + 1) % len(masks)
        mask_switch_cooldown = 30
    if mask_switch_cooldown > 0:
        mask_switch_cooldown -= 1

    # apply mask when face present (keeps same landmarks & smoothing logic)
    if face_results.multi_face_landmarks:
        mp_face_lm = face_results.multi_face_landmarks[0]
        lm = mp_face_lm.landmark

        # compute left/right eye using same broad ranges you used earlier
        left_eye = np.mean([(lm[i].x * w, lm[i].y * h) for i in range(33, 133)], axis=0)
        right_eye = np.mean([(lm[i].x * w, lm[i].y * h) for i in range(362, 463)], axis=0)

        dx = (right_eye[0] - left_eye[0])
        dy = (right_eye[1] - left_eye[1])

        raw_angle = -math.degrees(math.atan2(dy, dx))
        corrected_angle = raw_angle + ANGLE_OFFSET

        if angle_smoothed is None:
            angle_smoothed = corrected_angle
        else:
            angle_smoothed = ANGLE_SMOOTH_ALPHA * angle_smoothed + (1 - ANGLE_SMOOTH_ALPHA) * corrected_angle

        eye_center = ((left_eye + right_eye) / 2).astype(int)
        eye_dist = distance(left_eye, right_eye)

        if prev_center is None:
            prev_center = eye_center
        else:
            prev_center = 0.7 * prev_center + 0.3 * eye_center
        eye_center = prev_center.astype(int)

        current_mask = masks[current_mask_index]
        if current_mask is not None:
            mask_w = int(eye_dist * 2.4)
            mask_h = int(mask_w * current_mask.shape[0] / current_mask.shape[1])
            if mask_w > 0 and mask_h > 0:
                mask_resized = cv2.resize(current_mask, (mask_w, mask_h), interpolation=cv2.INTER_AREA)
                M = cv2.getRotationMatrix2D((mask_w // 2, mask_h // 2), angle_smoothed, 1.0)
                mask_rotated = cv2.warpAffine(mask_resized, M, (mask_w, mask_h),
                                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                              borderValue=(0, 0, 0, 0))
                x = int(eye_center[0] - mask_w / 2)
                y = int(eye_center[1] - 0.8 * mask_h)
                # Use BGR mask_frame for consistency with your earlier overlay usage
                frame_mask_bgr = overlay_transparent(frame_mask_bgr, mask_rotated, x, y)

    # === convert warped/augmented to BGR for display (same windows as before) ===
    warped_bgr = cv2.cvtColor(frame_warped_rgb, cv2.COLOR_RGB2BGR)
    augmented_bgr = cv2.cvtColor(frame_augmented_rgb, cv2.COLOR_RGB2BGR)

    # Show three windows exactly like previous behavior:
    # "Warped Face" and "Augmented Face" from dlib pipeline, "Mask Swap" from mediapipe
    cv2.imshow("Warped Face", warped_bgr)
    cv2.imshow("Augmented Face", augmented_bgr)
    cv2.imshow("Mask Swap", frame_mask_bgr)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("1"):
        effect_type = "extreme_shrink"
    elif key == ord("2"):
        effect_type = "twist"
    elif key == ord("3"):
        effect_type = "extreme_bulge"

cap.release()
cv2.destroyAllWindows()
