from flask import Flask, request, render_template, url_for
import joblib
import numpy as np
import os
import torch
import cv2

app = Flask(__name__)

# Load trained ML model
model = joblib.load("model/vehicle_count_model.pkl")

# Load YOLOv5 pretrained model (COCO dataset)
yolo_model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # ML prediction (optional if form has Location/Hour/Accidents)
        location = request.form.get('location', 'Intersection A')
        hour = float(request.form.get('hour', 12))
        accidents = float(request.form.get('accidents', 0))

        location_map = {'intersection a': 0, 'intersection b': 1, 'intersection c': 2}
        loc_val = location_map.get(location.lower(), 0)

        features = np.array([[loc_val, hour, accidents]])
        prediction = model.predict(features)[0]

        # Handle image upload
        image_file = request.files.get('image')
        image_url = None
        vehicle_count_from_image = None

        if image_file and image_file.filename != '':
            image_path = os.path.join(UPLOAD_FOLDER, image_file.filename)
            image_file.save(image_path)

            # Run YOLOv5 detection
            results = yolo_model(image_path)
            detections = results.pandas().xyxy[0]

            # Filter only vehicle classes
            vehicle_classes = ['car', 'truck', 'bus', 'motorbike']
            vehicle_detections = detections[detections['name'].isin(vehicle_classes)]
            vehicle_count_from_image = len(vehicle_detections)

            # Annotate image with bounding boxes
            annotated_path = os.path.join(UPLOAD_FOLDER, "annotated_" + image_file.filename)
            results.save(save_dir=UPLOAD_FOLDER)  # YOLO saves annotated images automatically
            image_url = url_for('static', filename='uploads/' + "annotated_" + image_file.filename)

        # Result text
        if vehicle_count_from_image is not None:
            result_text = f"Predicted Vehicle Count (ML): {int(prediction)} | Detected from Image (YOLO): {vehicle_count_from_image}"
        else:
            result_text = f"Predicted Vehicle Count (ML): {int(prediction)}"

        return render_template('index.html', prediction_text=result_text, image_url=image_url)

    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {e}")

if __name__ == "__main__":
    app.run(debug=True)
