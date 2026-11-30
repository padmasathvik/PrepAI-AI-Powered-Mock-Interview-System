print("Testing all imports...")

import flask
print("✅ Flask working")

import groq
print("✅ Groq working")

import whisper
print("✅ Whisper working")

import cv2
print("✅ OpenCV working")

import mediapipe
print("✅ MediaPipe working")

import sentence_transformers
print("✅ BERT working")

import reportlab
print("✅ ReportLab working")

import matplotlib
print("✅ Matplotlib working")

import sounddevice
print("✅ Sounddevice working")

import scipy
print("✅ Scipy working")

print("\n🎉 All libraries installed successfully! Ready to build!")python -c "import mediapipe as mp; print('MediaPipe:', mp.__version__); print('Has solutions:', hasattr(mp, 'solutions'))"