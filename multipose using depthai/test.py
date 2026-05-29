import argparse
import threading
from pathlib import Path
import queue

from pose import getKeypoints, getValidPairs, getPersonwiseKeypoints
import cv2
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('-nd', '--no-debug', action="store_true", help="Prevent debug output")
args = parser.parse_args()

debug = not args.no_debug

colors = [
    [0, 100, 255], [0, 100, 255], [0, 255, 255], [0, 100, 255], [0, 255, 255], [0, 100, 255], [0, 255, 0],
    [255, 200, 100], [255, 0, 255], [0, 255, 0], [255, 200, 100], [255, 0, 255], [0, 0, 255], [255, 0, 0],
    [200, 200, 0], [255, 0, 0], [200, 200, 0], [0, 0, 0]
]
POSE_PAIRS = [
    [1, 2], [1, 5], [2, 3], [3, 4], [5, 6], [6, 7], [1, 8], [8, 9], [9, 10], [1, 11], [11, 12], [12, 13],
    [1, 0], [0, 14], [14, 16], [0, 15], [15, 17], [2, 17], [5, 16]
]

running = True
pose = None
keypoints_list = None
detected_keypoints = None
personwiseKeypoints = None

# Use OpenCV's built-in model for human pose estimation
protoFile = r"C:\Users\arafa\OneDrive\Desktop\multipose using depthai\models\deploy.prototxt"
weightsFile = r"C:\Users\arafa\OneDrive\Desktop\multipose using depthai\models\pose_iter_440000.caffemodel"

# Load the model
net = cv2.dnn.readNetFromCaffe(protoFile, weightsFile)

def decode_thread(in_queue):
    global keypoints_list, detected_keypoints, personwiseKeypoints

    while running:
        try:
            raw_in = in_queue.get()
        except RuntimeError:
            return
        heatmaps, pafs = raw_in
        outputs = np.concatenate((heatmaps, pafs), axis=1)

        new_keypoints = []
        new_keypoints_list = np.zeros((0, 3))
        keypoint_id = 0

        for row in range(18):
            probMap = outputs[0, row, :, :]
            probMap = cv2.resize(probMap, (456, 256))  # (456, 256)
            keypoints = getKeypoints(probMap, 0.3)
            new_keypoints_list = np.vstack([new_keypoints_list, *keypoints])
            keypoints_with_id = []

            for i in range(len(keypoints)):
                keypoints_with_id.append(keypoints[i] + (keypoint_id,))
                keypoint_id += 1

            new_keypoints.append(keypoints_with_id)

        valid_pairs, invalid_pairs = getValidPairs(outputs, w=456, h=256, detected_keypoints=new_keypoints)
        newPersonwiseKeypoints = getPersonwiseKeypoints(valid_pairs, invalid_pairs, new_keypoints_list)

        detected_keypoints, keypoints_list, personwiseKeypoints = (new_keypoints, new_keypoints_list, newPersonwiseKeypoints)

def show(frame):
    global keypoints_list, detected_keypoints, personwiseKeypoints

    if keypoints_list is not None and detected_keypoints is not None and personwiseKeypoints is not None:
        scale_factor = frame.shape[0] / 256
        offset_w = int(frame.shape[1] - 456 * scale_factor) // 2

        def scale(point):
            return int(point[0] * scale_factor) + offset_w, int(point[1] * scale_factor)

        for i in range(18):
            for j in range(len(detected_keypoints[i])):
                cv2.circle(frame, scale(detected_keypoints[i][j][0:2]), 5, colors[i], -1, cv2.LINE_AA)
        for i in range(17):
            for n in range(len(personwiseKeypoints)):
                index = personwiseKeypoints[n][np.array(POSE_PAIRS[i])]
                if -1 in index:
                    continue
                if index[0] >= len(keypoints_list) or index[1] >= len(keypoints_list):
                    continue
                B = np.int32(keypoints_list[index.astype(int), 0])
                A = np.int32(keypoints_list[index.astype(int), 1])
                cv2.line(frame, scale((B[0], A[0])), scale((B[1], A[1])), colors[i], 3, cv2.LINE_AA)

print("Starting real-time video capture...")
cap = cv2.VideoCapture(0)
in_queue = queue.Queue()

t = threading.Thread(target=decode_thread, args=(in_queue,))
t.start()

try:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Preprocess the frame
        blob = cv2.dnn.blobFromImage(frame, 1.0 / 255, (456, 256), (0, 0, 0), swapRB=False, crop=False)
        
        # Run the pose estimation model
        net.setInput(blob)
        output = net.forward()
        
        # Parse the outputs
        heatmaps = output[:, :19, :, :]
        pafs = output[:, 19:, :, :]
        in_queue.put((heatmaps, pafs))

        if debug:
            show(frame)
            cv2.imshow("Real-time Pose Estimation", frame)

        if cv2.waitKey(1) == ord('q'):
            break

except KeyboardInterrupt:
    pass

running = False
t.join()
cap.release()
cv2.destroyAllWindows()
