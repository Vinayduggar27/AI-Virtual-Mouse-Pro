import cv2
import mediapipe as mp
import pyautogui
import math
import time

pyautogui.FAILSAFE = False

# Camera
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Screen Size
screen_w, screen_h = pyautogui.size()

# MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75,
    max_num_hands=1
)

mp_draw = mp.solutions.drawing_utils

# Smooth Cursor Settings
prev_x, prev_y = 0, 0
smoothening = 15
frame_reduction = 100

# Cooldowns
last_action_time = 0
ACTION_COOLDOWN = 1.0

SCROLL_COOLDOWN = 0.12
last_scroll_time = 0

# Gesture Timers
left_start = None
right_start = None
double_start = None

while True:

    success, img = cap.read()

    if not success:
        break

    img = cv2.flip(img, 1)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        hand = results.multi_hand_landmarks[0]

        mp_draw.draw_landmarks(
            img,
            hand,
            mp_hands.HAND_CONNECTIONS
        )

        lm = hand.landmark

        thumb = lm[4]
        index = lm[8]
        middle = lm[12]
        ring = lm[16]

        # -------------------------
        # DISTANCES
        # -------------------------

        thumb_index = math.hypot(
            thumb.x - index.x,
            thumb.y - index.y
        )

        thumb_middle = math.hypot(
            thumb.x - middle.x,
            thumb.y - middle.y
        )

        current_time = time.time()

        # Finger States
        index_up = index.y < lm[6].y
        middle_up = middle.y < lm[10].y
        ring_up = ring.y < lm[14].y

        # -------------------------
        # GESTURE DETECTION
        # -------------------------

        double_gesture = (
            thumb_index < 0.055 and
            thumb_middle < 0.055
        )

        left_gesture = (
            thumb_index < 0.045 and
            thumb_middle > 0.07
        )

        right_gesture = (
            thumb_middle < 0.045 and
            thumb_index > 0.07
        )

        scroll_gesture = (
            index_up and
            middle_up and
            ring_up
        )

        gesture_active = (
            double_gesture or
            left_gesture or
            right_gesture
        )

        # -------------------------
        # CURSOR MOVEMENT
        # -------------------------

        if not gesture_active:

            cam_x = index.x * 640
            cam_y = index.y * 480

            mapped_x = (
                (cam_x - frame_reduction)
                * screen_w
                / (640 - 2 * frame_reduction)
            )

            mapped_y = (
                (cam_y - frame_reduction)
                * screen_h
                / (480 - 2 * frame_reduction)
            )

            target_x = int(
                max(0, min(screen_w, mapped_x))
            )

            target_y = int(
                max(0, min(screen_h, mapped_y))
            )

            curr_x = prev_x + (
                target_x - prev_x
            ) / smoothening

            curr_y = prev_y + (
                target_y - prev_y
            ) / smoothening

            # Dead Zone Filter
            if (
                abs(curr_x - prev_x) > 3
                or
                abs(curr_y - prev_y) > 3
            ):
                pyautogui.moveTo(curr_x, curr_y)

            prev_x = curr_x
            prev_y = curr_y

        # -------------------------
        # DOUBLE CLICK
        # -------------------------

        if double_gesture:

            cv2.putText(
                img,
                "DOUBLE CLICK",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                3
            )

            if double_start is None:
                double_start = current_time

            elif (
                current_time - double_start > 0.35
                and
                current_time - last_action_time > ACTION_COOLDOWN
            ):

                pyautogui.doubleClick()

                last_action_time = current_time
                double_start = None

        else:
            double_start = None

        # -------------------------
        # LEFT CLICK
        # -------------------------

        if left_gesture:

            cv2.putText(
                img,
                "LEFT CLICK",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                3
            )

            if left_start is None:
                left_start = current_time

            elif (
                current_time - left_start > 0.25
                and
                current_time - last_action_time > ACTION_COOLDOWN
            ):

                pyautogui.click()

                last_action_time = current_time
                left_start = None

        else:
            left_start = None

        # -------------------------
        # RIGHT CLICK
        # -------------------------

        if right_gesture:

            cv2.putText(
                img,
                "RIGHT CLICK",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                3
            )

            if right_start is None:
                right_start = current_time

            elif (
                current_time - right_start > 0.25
                and
                current_time - last_action_time > ACTION_COOLDOWN
            ):

                pyautogui.rightClick()

                last_action_time = current_time
                right_start = None

        else:
            right_start = None

        # -------------------------
        # SCROLL MODE
        # -------------------------

        if scroll_gesture:

            cv2.putText(
                img,
                "SCROLL MODE",
                (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                3
            )

            if (
                current_time - last_scroll_time
                > SCROLL_COOLDOWN
            ):

                if index.y < 0.40:

                    pyautogui.scroll(120)

                    last_scroll_time = current_time

                elif index.y > 0.60:

                    pyautogui.scroll(-120)

                    last_scroll_time = current_time

    cv2.imshow("Virtual Mouse Pro", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()