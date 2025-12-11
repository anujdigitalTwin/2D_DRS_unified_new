###### Pre-Requirements ######
# pip install ultralytics opencv-python numpy
##############################

from ultralytics import YOLO
import cv2
import numpy as np
model = YOLO("stump_detection.pt")
img_path = "captured_image_for_stump.jpg"
image = cv2.imread(img_path)
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
results = model(img_path)
for r in results:
    im_bgr = r.plot()
    cv2.imshow(im_bgr)
    cv2.imwrite("stump_detections.jpg", im_bgr)