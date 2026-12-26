"""Mood Meter: real-time facial expression detection with OpenCV."""
import argparse
import csv
import hashlib
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

EXPRESSIONS = ["angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]
MODEL_DIR = Path(__file__).parent / "models"
ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
MODELS = {
    "face": (
        ZOO + "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "expression": (
        ZOO + "facial_expression_recognition/facial_expression_recognition_mobilefacenet_2022july.onnx",
        "4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9",
    ),
}
# Where the eyes, nose and mouth corners should sit in the 112x112 input.
FACE_TEMPLATE = np.float32(
    [[38.29, 51.70], [73.53, 51.50], [56.03, 71.74], [41.55, 92.37], [70.73, 92.20]]
)


def get_model(name):
    """Return the path of a model, downloading and verifying it the first time."""
    url, sha256 = MODELS[name]
    path = MODEL_DIR / url.rsplit("/", 1)[1]
    if not path.exists():
        print(f"Downloading {path.name} ...")
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise RuntimeError(f"{path.name} did not match its checksum")
        MODEL_DIR.mkdir(exist_ok=True)
        path.write_bytes(data)
    return str(path)


def softmax(scores):
    e = np.exp(scores - np.max(scores))
    return e / e.sum()


class Smoother:
    """Exponential moving average, so the label does not flicker between frames."""

    def __init__(self, weight=0.3):
        self.weight = weight
        self.value = None

    def update(self, probs):
        if self.value is None:
            self.value = probs
        else:
            self.value = self.weight * probs + (1 - self.weight) * self.value
        return self.value

    def reset(self):
        self.value = None


class MoodMeter:
    def __init__(self):
        self.detector = cv2.FaceDetectorYN.create(get_model("face"), "", (320, 320), 0.8)
        self.classifier = cv2.dnn.readNet(get_model("expression"))

    def find_faces(self, frame):
        """Return faces, largest first. Each row is x, y, w, h, 5 landmarks, score."""
        height, width = frame.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(frame)
        if faces is None:
            return []
        return sorted(faces, key=lambda f: f[2] * f[3], reverse=True)

    def classify(self, frame, face):
        """Align one face and return a probability for each expression."""
        landmarks = face[4:14].reshape(5, 2).astype(np.float32)
        matrix, _ = cv2.estimateAffinePartial2D(landmarks, FACE_TEMPLATE, method=cv2.LMEDS)
        if matrix is None:
            return None
        aligned = cv2.warpAffine(frame, matrix, (112, 112))
        blob = cv2.dnn.blobFromImage(aligned, 1 / 127.5, (112, 112), (127.5,) * 3, swapRB=True)
        self.classifier.setInput(blob)
        return softmax(self.classifier.forward().flatten())


def draw(frame, face, probs):
    x, y, w, h = face[:4].astype(int)
    best = int(np.argmax(probs))
    cv2.rectangle(frame, (x, y), (x + w, y + h), (240, 61, 27), 2)
    label = f"{EXPRESSIONS[best]} {probs[best]:.0%}"
    cv2.putText(frame, label, (x, max(20, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 61, 27), 2)


def draw_meter(frame, probs):
    """Draw one bar per expression in the top left corner."""
    cv2.rectangle(frame, (0, 0), (250, 24 * len(EXPRESSIONS) + 12), (30, 10, 58), -1)
    for i, (name, p) in enumerate(zip(EXPRESSIONS, probs)):
        y = 24 * i + 24
        cv2.putText(frame, name, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.rectangle(frame, (100, y - 12), (100 + int(140 * p), y), (203, 184, 255), -1)


def run_image(meter, source, output):
    frame = cv2.imread(source)
    if frame is None:
        raise SystemExit(f"Could not read {source}")
    faces = meter.find_faces(frame)
    for face in faces:
        probs = meter.classify(frame, face)
        if probs is not None:
            best = int(np.argmax(probs))
            print(f"{EXPRESSIONS[best]}: {probs[best]:.1%}")
            draw(frame, face, probs)
    print(f"{len(faces)} face(s) found")
    if output:
        cv2.imwrite(output, frame)


def run_video(meter, source, log):
    """Process a camera or video frame by frame until it ends or q is pressed."""
    video = cv2.VideoCapture(source)
    if not video.isOpened():
        raise SystemExit(f"Could not open {source}")
    smoother, rows, start = Smoother(), [], time.time()
    while True:
        ok, frame = video.read()
        if not ok:
            break
        tick = time.time()
        faces = meter.find_faces(frame)
        probs = meter.classify(frame, faces[0]) if faces else None
        if probs is None:
            smoother.reset()
        else:
            probs = smoother.update(probs)
            draw(frame, faces[0], probs)
            draw_meter(frame, probs)
            rows.append([round(tick - start, 2), EXPRESSIONS[int(np.argmax(probs))], *np.round(probs, 3)])
        fps = 1 / max(time.time() - tick, 1e-6)
        cv2.putText(frame, f"{fps:.0f} fps", (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("Mood Meter (press q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    video.release()
    cv2.destroyAllWindows()
    if log:
        with open(log, "w", newline="") as f:
            csv.writer(f).writerows([["seconds", "expression", *EXPRESSIONS], *rows])
        print(f"Saved {len(rows)} readings to {log}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", help="analyse one image instead of video")
    parser.add_argument("--output", help="where to save the marked image")
    parser.add_argument("--video", help="video file to use instead of the webcam")
    parser.add_argument("--camera", type=int, default=0, help="webcam number (default 0)")
    parser.add_argument("--log", help="save the readings to a CSV file")
    args = parser.parse_args()
    meter = MoodMeter()
    if args.image:
        run_image(meter, args.image, args.output)
    else:
        run_video(meter, args.video or args.camera, args.log)


if __name__ == "__main__":
    main()
