#!/usr/bin/env python3
"""Local face blur - upload any image and blur faces.

Usage:
    python face_blur_local.py

The script will:
1. Load an image from the current directory (or use 'input.jpg' if present)
2. Detect faces using OpenCV Haar Cascade
3. Blur all detected faces
4. Save as 'output_blurred.jpg'

No MTCNN, no torch - just OpenCV built-in detector.
"""

import cv2
import numpy as np
import os
import sys

def main():
    # Try to find an image to process
    input_path = None
    
    # Check for input.jpg in current directory
    if os.path.exists("input.jpg"):
        input_path = "input.jpg"
    elif os.path.exists("test.jpg"):
        input_path = "test.jpg"
    elif len(sys.argv) > 1:
        input_path = sys.argv[1]
    
    if input_path is None or not os.path.exists(input_path):
        print("No input image found.")
        print("Place 'input.jpg' in this folder, or run: python face_blur_local.py your_image.jpg")
        # List available images
        for f in os.listdir(".") if os.path.exists(".") else []:
            if f.endswith((".jpg", ".jpeg", ".png", ".bmp")):
                print(f"  - {f}")
        return
    
    # Load image
    img = cv2.imread(input_path)
    if img is None:
        print(f"Error: Cannot load {input_path}")
        return
    
    # Convert to grayscale for face detection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Load built-in Haar cascade face detector
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    # Blur each face
    for (x, y, w, h) in faces:
        face_roi = img[y:y+h, x:x+w]
        blurred_face = cv2.GaussianBlur(face_roi, (99, 99), 0)
        img[y:y+h, x:x+w] = blurred_face
    
    # Save result
    output_path = "output_blurred.jpg"
    cv2.imwrite(output_path, img)
    
    # Report
    num_faces = len(faces)
    print(f"Processed: {input_path}")
    print(f"Faces detected: {num_faces}")
    print(f"Saved blurred result to: {output_path}")

if __name__ == "__main__":
    main()