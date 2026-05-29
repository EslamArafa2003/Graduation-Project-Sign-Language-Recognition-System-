# Real-Time Sign Language & Human Pose Recognition System

## 📌 Overview
This project focuses on real-time computer vision applications for human gesture and pose understanding. It combines deep learning and classical machine learning techniques to enable communication assistance and human activity analysis.

The system includes:
- Hand gesture recognition for predefined words
- American Sign Language (ASL) alphabet recognition
- Real-time single and multi-person pose estimation

---

## ✋ 1. Hand Gesture Recognition (Word-Level)
- Developed a real-time system to detect **10 different hand gestures**, each representing a specific word or phrase.
- Utilized **MediaPipe Hand Tracking** to extract 21 hand landmarks.
- Applied a **Random Forest Classifier** for gesture classification based on extracted features.

**Key Features:**
- Lightweight and real-time performance
- Robust hand landmark extraction
- Efficient classification pipeline

---

## 🔤 2. American Sign Language (ASL) Alphabet Recognition
- Built a computer vision system to recognize **26 ASL alphabet characters**.
- Combined **MediaPipe Hand Landmarks** with machine learning models for classification.
- Enabled real-time prediction from live video streams.

**Pipeline:**
MediaPipe Hand Detection → Landmark Extraction → Feature Engineering → ML Classifier

**Technologies:**
- MediaPipe (Hand Tracking)
- OpenCV (Video Processing)
- Random Forest / ML Classifiers

---

## 🧍 3. Human Pose Estimation (Single & Multi-Person)

### 📍 Single-Person Pose Estimation
- Implemented real-time pose detection using **MediaPipe Pose**.
- Detected **33 body landmarks** (shoulders, elbows, knees, etc.).
- Visualized skeletal structure using MediaPipe drawing utilities.

### 👥 Multi-Person Pose Estimation
- Used **YOLOv8-Pose** for detecting multiple human poses in real-time.
- Detected keypoints for multiple individuals in a single frame.
- Optimized for speed and accuracy in live video processing.

---

## 🧠 Models & Technologies Used
- MediaPipe (Hands & Pose Solutions)
- OpenCV (Video Capture & Processing)
- Random Forest Classifier (Gesture Classification)
- YOLOv8-Pose (Multi-Person Pose Estimation)

---

## 🚀 Applications
- Assistive communication for deaf or hard-of-hearing individuals
- Human-computer interaction systems
- Fitness and sports motion analysis
- Real-time gesture-based control systems

---

## 📊 Summary
This project demonstrates a complete pipeline for real-time human gesture and pose understanding using a combination of deep learning and classical machine learning techniques, optimized for real-world applications.
- Improve model accuracy using deep learning classifiers (CNNs)
- Expand dataset for more robust gesture recognition
- Deploy as a web or mobile applicati
