import numpy as np
import cv2
import os
from ultralytics import YOLO

class HelmetDetectionPipeline:

    def __init__(self, model_path):
        self.class_names = ({0: "nohelmet", 1: "helmet"})

        self.model_path = model_path
        self.conf_threshold = 0.25
        self.model = self.load_model()

    def load_model(self):
        model = YOLO(self.model_path)
        return model
    
    def detect(self, image):
        raw_detections = self.model.predict(
            source = image,
            imgsz = 640,
            save = False,
            conf = self.conf_threshold,
            verbose = False
        )

        image, detected_classes = self.postprocess(raw_detections, image)

        return image, detected_classes
    
    def postprocess(self, raw_detections, image):
        
        detected_classes = []

        if not raw_detections:
            return image, detected_classes
        
        result = raw_detections[0]

        boxes = result.boxes.xyxy.tolist()
        scores = result.boxes.conf.tolist()
        class_ids = result.boxes.cls.tolist()

        for box, score, class_id in zip(boxes, scores, class_ids):
            
            if score < self.conf_threshold:
                continue

            x1, y1, x2, y2 = map(int, box)

            label = self.class_names[int(class_id)]
            detected_classes.append(label)
            confidence = f"{score:.2f}"

            color = (0, 255, 0) if label == "helmet" else (0, 0, 255)

            cv2.rectangle(image, (x1,y1), (x2,y2), color, 2)
    
            cv2.putText (image, text = f"{label}: {confidence}", org = (x1,y1 -10), fontFace = cv2.FONT_HERSHEY_SIMPLEX, fontScale = 0.6, color = color, thickness = 2)
            
        return image, detected_classes
    
 


        
        
