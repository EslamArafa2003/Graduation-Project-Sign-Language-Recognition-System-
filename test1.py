import cv2
import depthai as dai
from ultralytics import YOLO

# Load a model
model = YOLO("yolov8n-pose.pt")  # load a pretrained model

# Create pipeline
pipeline = dai.Pipeline()

# Define sources and outputs
cam_rgb = pipeline.create(dai.node.ColorCamera)
xout_video = pipeline.create(dai.node.XLinkOut)

xout_video.setStreamName("video")

# Properties
cam_rgb.setBoardSocket(dai.CameraBoardSocket.RGB)
cam_rgb.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
cam_rgb.setFps(30)

# Linking
cam_rgb.video.link(xout_video.input)

# Connect to the device and start the pipeline
with dai.Device(pipeline) as device:
    # Output queue will be used to get the rgb frames from the output defined above
    q_video = device.getOutputQueue(name="video", maxSize=4, blocking=False)

    while True:
        in_video = q_video.get()  # Get the frame from the camera
        frame = in_video.getCvFrame()

        # Resize the frame if necessary
        frame = cv2.resize(frame, (640, 480))

        # Use the model to predict the poses in the frame
        results = model.predict(frame, save=True)
        detection = results[0].plot()

        # Display the resulting image with the predicted poses
        cv2.imshow('YOLOv8 Pose Detection', detection)

        # Exit the program if the user presses the 'q' key
        if cv2.waitKey(1) == ord('q'):
            break

    # Release resources
    cv2.destroyAllWindows()
