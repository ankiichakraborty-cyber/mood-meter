# Mood Meter

Real-time facial expression detection from a webcam, a video file or a single image, using Python and OpenCV.

Mood Meter finds each face, classifies its expression as **angry, disgust, fearful, happy, neutral, sad or surprised**, and draws a live bar for each one.

**[Try the browser version](http://ankitachakraborty.in/#moodmeter)** on my website. It runs the same two models in JavaScript, and nothing is uploaded.

## How it works

1. **Find the face.** The YuNet detector returns a box and five landmarks (eyes, nose, mouth corners).
2. **Align it.** The landmarks are used to rotate and scale the face to a standard 112 x 112 crop, so a tilted head is not a problem.
3. **Classify it.** A MobileFaceNet network gives a score for each of the seven expressions.
4. **Smooth it.** An exponential moving average over recent frames stops the label from flickering.

In video, the largest face is tracked. In image mode, every face is labelled.

## Run it

```bash
git clone https://github.com/ankiichakraborty-cyber/mood-meter.git
cd mood-meter
pip install -r requirements.txt
python mood_meter.py
```

Press `q` to quit. The two models (about 5 MB) download on the first run and are checked against a SHA-256 checksum.

| Command | What it does |
| --- | --- |
| `python mood_meter.py` | Use the webcam |
| `python mood_meter.py --video clip.mp4` | Use a video file |
| `python mood_meter.py --image photo.jpg --output result.jpg` | Label one image |
| `python mood_meter.py --log readings.csv` | Save every reading to a CSV file |

All processing happens on your computer. No video is uploaded or saved.

## Tests

```bash
pytest
```

The tests cover the smoothing, the probabilities, a frame with no face, and the full classifier.

## Models and credit

I did not train these models. Both come from the [OpenCV Zoo](https://github.com/opencv/opencv_zoo):

- **YuNet** face detection (MIT licence)
- **Progressive Teacher / MobileFaceNet** facial expression recognition (Apache 2.0). Its authors report 88.27% accuracy on the RAF-DB dataset. I have not measured it separately.

## Limitations

- An expression is not the same as a feeling. The model reads the face, not the person's mood, so it should not be used to judge anyone.
- Accuracy drops with poor light, side views and covered faces.
- Results can differ between groups of people, depending on who was in the training data.
