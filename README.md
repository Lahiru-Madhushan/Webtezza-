---
title: People Counter
emoji: 🚶
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Detect, track and count people crossing a line
---

# People Detection, Tracking & Bidirectional Counting

*(Full README is written in Task 14.)*

Upload a short video, draw a counting line, and the app detects people (YOLO11n),
tracks them (ByteTrack) and counts how many cross the line in each direction (IN / OUT).
