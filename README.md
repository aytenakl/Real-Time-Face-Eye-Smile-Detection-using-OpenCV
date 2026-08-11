# Real-Time Face, Eye & Smile Detection using OpenCV

A real-time Computer Vision application built with **Python and OpenCV** that uses Haar Cascade Classifiers to detect faces, eyes, and smiles through a webcam.

## 🚀 Features

* Real-time face detection
* Real-time eye detection
* Real-time smile detection
* Live webcam processing
* Bounding boxes for detected features
* Grayscale image processing for detection
* Region of Interest (ROI) processing for eyes and smiles

## 🛠️ Technologies Used

* Python
* OpenCV
* NumPy
* Haar Cascade Classifiers
* Computer Vision

## ⚙️ How It Works

The application follows a simple Computer Vision pipeline:

```text
Webcam
   ↓
Capture Frame
   ↓
Convert to Grayscale
   ↓
Detect Face
   ↓
Extract Face Region (ROI)
   ↓
Detect Eyes & Smile
   ↓
Draw Bounding Boxes
   ↓
Display Real-Time Result
```

Face detection is performed on the full frame, while eye and smile detection are performed inside the detected face region to improve processing efficiency.

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/aytenakl/Real-Time-Face-Eye-Smile-Detection-using-OpenCV.git
```

Navigate to the project directory:

```bash
cd Real-Time-Face-Eye-Smile-Detection-using-OpenCV
```

Install the required libraries:

```bash
pip install opencv-python numpy
```

## ▶️ Run the Project

Run the Python script:

```bash
python main.py
```

Make sure your webcam is connected and accessible.

Press **Q** to exit the application.

## 🎥 Demo

The project includes a demo video showing real-time face, eye, and smile detection using a webcam.

## 📚 What I Learned

Through this project, I practiced:

* Working with OpenCV
* Real-time video processing
* Haar Cascade Classifiers
* Face detection
* Eye and smile detection
* Image preprocessing
* Region of Interest (ROI)
* Webcam handling
* Basic Computer Vision pipelines

## 🔮 Future Improvements

Possible improvements include:

* Adding FPS monitoring
* Improving smile detection accuracy
* Adding face recognition
* Using modern deep learning-based object detection models
* Adding more facial landmarks
* Improving detection under different lighting conditions

