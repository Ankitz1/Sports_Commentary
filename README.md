# Sports_Commentary


🏏 AI-Powered Multimodal Cricket Commentary Generator
📘 Overview

This project uses computer vision, audio analysis, and natural language generation to automatically produce cricket commentary from raw video input.
It combines OCR, audio emotion detection, and event classification to generate realistic play-by-play narration — reducing human broadcasting effort and enabling scalable sports analytics.

⚙️ Features

✅ Video Frame Analysis:
Extracts frames from cricket videos at a fixed FPS using OpenCV.

✅ Scoreboard Detection (OCR):
Uses Tesseract OCR to identify and read live scoreboard elements like runs, wickets, and overs from the video.

✅ Audio Excitement Analysis:
Analyzes the video’s audio track using Librosa to detect crowd intensity based on RMS and zero-crossing rates.

✅ Event Classification:
Classifies game events like dot ball, single, four, six, or wicket based on scoreboard changes.

✅ Commentary Generation:
Produces structured commentary (saved to .txt and .csv), combining visual and audio cues for realism.

✅ Extensible for GenAI Commentary:
Outputs from the .csv file can be fed into a T5 / FLAN-T5 model to generate natural language commentary.
