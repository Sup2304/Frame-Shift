import os                               # lets us check for files
import time                             # lets us check the clock
import urllib.request                   # lets us download a file
from collections import deque           # a list that's quick to trim
import cv2                              # load OpenCV
import mediapipe as mp                  # load the hand finder
from mediapipe.tasks.python import BaseOptions, vision

DELAY = 3                               # how many seconds back to show
effect = "1"                            # which effect to start with


def cartoon(box):                       # flat colours with dark outlines
    h, w = box.shape[:2]
    small = cv2.resize(box, (w // 2, h // 2))        # smaller = faster
    for _ in range(3):
        small = cv2.bilateralFilter(small, 7, 40, 7) # smooth out the details
    colours = cv2.resize(small, (w, h))
    colours = colours // 32 * 32 + 16                # use fewer colours
    grey = cv2.medianBlur(cv2.cvtColor(box, cv2.COLOR_BGR2GRAY), 7)
    lines = cv2.adaptiveThreshold(grey, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                  cv2.THRESH_BINARY, 9, 4)       # find outlines
    return cv2.bitwise_and(colours, colours, mask=lines)


def sketch(box):                        # looks like a pencil drawing
    grey = cv2.cvtColor(box, cv2.COLOR_BGR2GRAY)
    blurry = cv2.GaussianBlur(grey, (21, 21), 0)
    drawing = cv2.divide(grey, blurry, scale=256)
    return cv2.cvtColor(drawing, cv2.COLOR_GRAY2BGR)


# The hand finder needs a "model" file. Download it the first time only.
MODEL = "hand_landmarker.task"
if not os.path.exists(MODEL):
    print("Downloading the hand model, please wait...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task", MODEL)

finder = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2))

camera = cv2.VideoCapture(0)            # turn on the webcam
memory = deque()                        # our saved photos go here
start = time.time()

while True:                             # repeat forever
    ok, photo = camera.read()           # take one photo
    if not ok:
        print("Could not read the camera")
        break
    photo = cv2.flip(photo, 1)          # flip it like a mirror

    now = time.time()                   # what time is it?
    memory.append((now, photo))         # remember this photo
    while len(memory) > 1 and memory[1][0] <= now - DELAY:
        memory.popleft()                # forget photos that are too old
    old_photo = memory[0][1]            # the photo from 3 seconds ago

    # Look for hands in the live photo
    rgb = cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)
    picture = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    hands = finder.detect_for_video(picture, int((now - start) * 1000)).hand_landmarks

    height, width = photo.shape[:2]     # size of the picture
    screen = photo.copy()               # start with the live picture

    if len(hands) == 2:                 # only when both hands are visible
        xs = []
        ys = []
        for hand in hands:
            for tip in (hand[4], hand[8]):   # 4 = thumb tip, 8 = index fingertip
                x = min(max(int(tip.x * width), 0), width - 1)
                y = min(max(int(tip.y * height), 0), height - 1)
                xs.append(x)
                ys.append(y)
                cv2.circle(screen, (x, y), 8, (0, 255, 0), -1)   # green dot

        left, right = min(xs), max(xs)  # the box around all four tips
        top, bottom = min(ys), max(ys)
        if right - left > 20 and bottom - top > 20:      # skip tiny boxes
            box = photo[top:bottom, left:right]          # the part in your frame
            if effect == "1":
                box = cartoon(box)
            elif effect == "2":
                box = sketch(box)
            else:
                box = old_photo[top:bottom, left:right]
            screen[top:bottom, left:right] = box
        cv2.rectangle(screen, (left, top), (right, bottom), (0, 255, 255), 2)

    cv2.imshow("Time window", screen)   # show it
    key = cv2.waitKey(1)                # was a key pressed?
    if key == ord("q"):                 # q = stop
        break
    if key in (ord("1"), ord("2"), ord("3")):
        effect = chr(key)               # 1, 2 or 3 = change effect

camera.release()                        # turn off the webcam
finder.close()                          # turn off the hand finder
cv2.destroyAllWindows()                 # close the window