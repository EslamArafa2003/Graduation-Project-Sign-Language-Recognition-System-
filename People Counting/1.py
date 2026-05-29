from depthai_sdk import OakCamera, DetectionPacket, Visualizer, TextPosition
import cv2

with OakCamera() as oak:  # Removed replay option for real-time detection
    color = oak.create_camera('color')
    nn = oak.create_nn('person-detection-retail-0013', color)

    def cb(packet: DetectionPacket, visualizer: Visualizer):
        num = len(packet.img_detections.detections)
        print('New msgs! Number of people detected:', num)

        visualizer.add_text(f"Number of people: {num}", position=TextPosition.TOP_MID)
        visualizer.draw(packet.frame)
        cv2.imshow(f'frame {packet.name}', packet.frame)
        if cv2.waitKey(1) == ord('q'):  # Press 'q' to exit the loop
            oak.stop()

    oak.visualize(nn, callback=cb)
    oak.start(blocking=True)
