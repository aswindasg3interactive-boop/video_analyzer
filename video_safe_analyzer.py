import cv2
import numpy as np
from ultralytics import YOLO
import torch


# use gpu if available else use cpu
DEVICE = 0 if torch.cuda.is_available() else "cpu"

if DEVICE == 0:
    print("GPU detected. Using GPU for inference.")
else:
    print("No GPU detected. Using CPU for inference.")


video = r"dataset/outside_cam_train.mp4"
# Load trained model
model = YOLO(r"runs/detect/train/weights/best.pt")


#  --------- Zone selector for restricted area ---------

class ZoneSelector:
    def __init__(self, video_path):
        self.video_path = video_path
        self.points = []
        self.frame = self.frame_puller()

    def frame_puller(self):
        cap = cv2.VideoCapture(self.video_path)

        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1

            if frame_count == 10:
                cap.release()
                self.frame = frame


    # access mouse events on the displayed frame
    def mouse_callback(self,event, x, y, flags, param):

        if event == cv2.EVENT_LBUTTONDOWN:
            self.points.append((x, y))
        
    def zone_drawer(self):
        
        frame = self.frame_puller()

        cv2.namedWindow("Frame")
        cv2.setMouseCallback("Frame", self.mouse_callback)

        while True:

            display = self.frame.copy()

            # Draw points
            for p in self.points:
                cv2.circle(display, p, 5, (0,255,0), -1)

            # Draw polygon
            if len(self.points) >= 2:
                cv2.polylines(
                    display,
                    [np.array(self.points)],
                    True,
                    (0,255,0),
                    2
                )

            cv2.imshow("Frame", display)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('z'):
                if self.points:
                    self.points.pop()

            elif key == ord('s'):
                print("\nSaved Zone:")
                print(self.points)
                break

            elif key == 27:  # ESC
                break

        cv2.destroyAllWindows()


zone = ZoneSelector(video)
zone.zone_drawer()
zone_polygon = np.array(zone.points, dtype=np.int32)



#  --------------  Video analyzer --------------

cap = cv2.VideoCapture(video)

# Output video settings
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

out = cv2.VideoWriter(
    "final_output.mp4",
    cv2.VideoWriter_fourcc(*'mp4v'),
    fps,
    (width, height)
)


# person bbox bottom center point calculator
def bbox_bottom_center(box):
    x1, y1, x2, y2 = box
    return int((x1 + x2) / 2), int(y2)


frame_count = 0
last_results = None

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_count += 1

    # Run detection every 3 frames
    if frame_count % 5 == 0:
        last_results = model.track(
            frame,
            persist=True,
            device=DEVICE,   # gpu or cpu
            verbose=False
        )


    # Use latest tracking results
    results = last_results

    people_count = 0
    zone_violations = 0

    if results is not None and results[0].boxes.id is not None:

        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy().astype(int)
        classes = results[0].boxes.cls.cpu().numpy().astype(int)
        confs = results[0].boxes.conf.cpu().numpy()

        for box, track_id, cls, conf in zip(boxes, ids, classes, confs):

            class_name = model.names[cls]

            if class_name.lower() == "person":
                people_count += 1

                x1, y1, x2, y2 = map(int, box)

                # detecting zone touching people
                foot_x, foot_y = bbox_bottom_center(box)
                inside = cv2.pointPolygonTest(zone_polygon,
                    (foot_x, foot_y),
                    False
                )

                # marking zone touched people
                if inside >= 0:
                    color = (0, 0, 255)
                    text = f"{class_name} ID:{track_id} : IN RESTRICTED ZONE"
                    zone_violations += 1



                else:
                    color = (0, 255, 0)
                    text = f"{class_name} ID:{track_id}"
                



                cv2.putText(
                frame,
                text,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )


    cv2.putText(
        frame,
        f"People: {people_count}",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"People in Restricted Area: {zone_violations}",
        (30, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )


    # --------------  Red Zone Overlay --------------
    overlay = frame.copy()

    # Fill polygon in red
    cv2.fillPoly(
        overlay,
        [zone_polygon],
        (0, 0, 255)   # Red (BGR)
    )

    # Blend with original frame
    alpha = 0.2  # transparency (0-1)

    frame = cv2.addWeighted(
        overlay,
        alpha,
        frame,
        1 - alpha,
        0
    )

    # --------- save or display the frame ---------
    out.write(frame)
    cv2.imshow("Safety Analyzer", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


out.release()
cv2.destroyAllWindows()
