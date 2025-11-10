# Real-Time Object Detection using YOLOv4-Tiny

## Aim
To perform real-time object detection using a pretrained YOLOv4-Tiny model through the laptop camera and analyze the model’s performance in terms of detection accuracy and frame rate (FPS).

## Software Used
- Python 3.x  
- OpenCV (`cv2`)  
- NumPy  
- YOLOv4-Tiny configuration and weights files  
- COCO dataset class labels  
- VS Code / Jupyter Notebook  

## Algorithm
1. Import the required libraries (cv2, numpy, time).  
2. Load YOLOv4-Tiny configuration, weights, and COCO class names.  
3. Initialize the webcam using `cv2.VideoCapture(0)`.  
4. For each frame:
   - Convert the frame into a blob and feed it into the YOLOv4-Tiny network.  
   - Perform a forward pass to get predictions.  
   - Apply Non-Maximum Suppression (NMS) to remove overlapping boxes.  
   - Draw bounding boxes, class labels, and confidence scores.  
   - Display FPS and live detection results in a window.  
5. Stop the program when the user presses the key `q`. 

### Program

```python
import cv2
import numpy as np
import time
from pathlib import Path


CFG_PATH     = "yolov4-tiny.cfg"
WEIGHTS_PATH = "yolov4-tiny.weights"
NAMES_PATH   = "coco.names"

# -----------------------------
# PARAMETERS
# -----------------------------
CONF_THRESH = 0.30   # confidence threshold
NMS_THRESH  = 0.40   # Non-Maximum Suppression threshold
INPUT_SIZE  = 416    # 320/416/608 work; 416 is a good balance
CAM_INDEX   = 0      # 0 is default webcam; try 1 if you have multiple

# -----------------------------
# LOAD NAMES, NETWORK
# -----------------------------
with open(NAMES_PATH, "r") as f:
    CLASS_NAMES = [c.strip() for c in f.readlines()]

net = cv2.dnn.readNetFromDarknet(CFG_PATH, WEIGHTS_PATH)
# If you have CUDA-enabled OpenCV, uncomment the next line:
# net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA); net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
# Otherwise CPU:
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

ln = net.getLayerNames()
ln = [ln[i - 1] for i in net.getUnconnectedOutLayers().flatten()]

# -----------------------------
# OPEN CAMERA
# -----------------------------
cap = cv2.VideoCapture(CAM_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    raise RuntimeError("Cannot open camera. Try CAM_INDEX=1 or close other apps using the camera.")

# -----------------------------
# MAIN LOOP
# -----------------------------
prev_time = time.time()
while True:
    ok, frame = cap.read()
    if not ok:
        break

    (H, W) = frame.shape[:2]

    # 1) Preprocess
    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (INPUT_SIZE, INPUT_SIZE), swapRB=True, crop=False)
    net.setInput(blob)

    # 2) Forward pass
    layerOutputs = net.forward(ln)

    # 3) Parse detections
    boxes, confidences, classIDs = [], [], []
    for output in layerOutputs:
        for detection in output:
            scores = detection[5:]
            classID = int(np.argmax(scores))
            confidence = float(scores[classID])
            if confidence > CONF_THRESH:
                box = detection[0:4] * np.array([W, H, W, H])
                (centerX, centerY, width, height) = box.astype("int")
                x = int(centerX - (width / 2))
                y = int(centerY - (height / 2))
                boxes.append([x, y, int(width), int(height)])
                confidences.append(confidence)
                classIDs.append(classID)

    # 4) NMS to filter overlapping boxes
    idxs = cv2.dnn.NMSBoxes(boxes, confidences, CONF_THRESH, NMS_THRESH)

    # 5) Draw results
    if len(idxs) > 0:
        for i in idxs.flatten():
            x, y, w, h = boxes[i]
            x, y = max(0, x), max(0, y)
            w, h = max(0, w), max(0, h)
            color = (0, 255, 0)
            label = f"{CLASS_NAMES[classIDs[i]]}: {confidences[i]:.2f}"
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # 6) FPS overlay
    cur_time = time.time()
    fps = 1.0 / (cur_time - prev_time)
    prev_time = cur_time
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (50, 200, 255), 2)

    cv2.imshow("YOLOv4 – Webcam (press q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

```

### Output
<b> Detected “person” and “cellphone” with bounding boxes</b>
<br>
<b> FPS display during detection</b>
<br><br>
<img width="1596" height="932" alt="Screenshot 2025-11-10 233018" src="https://github.com/user-attachments/assets/e2756cce-b0d5-4124-9596-5c1994633000" />

### Result
Real-time object detection from the laptop camera was successfully implemented using YOLOv4-Tiny. The model detected common COCO objects with an average FPS of 15 on my machine. Increasing the confidence threshold reduced false positives; using YOLOv4-Tiny increased FPS while slightly reducing accuracy.

