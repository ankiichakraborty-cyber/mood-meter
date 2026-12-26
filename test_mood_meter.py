import numpy as np

from mood_meter import EXPRESSIONS, MoodMeter, Smoother, softmax


def test_softmax_sums_to_one():
    probs = softmax(np.array([1.0, 2.0, 1000.0]))
    assert np.isclose(probs.sum(), 1)
    assert probs.argmax() == 2


def test_smoother_moves_gradually():
    smoother = Smoother(weight=0.25)
    smoother.update(np.array([1.0, 0.0]))
    assert np.allclose(smoother.update(np.array([0.0, 1.0])), [0.75, 0.25])


def test_smoother_reset_forgets_the_last_face():
    smoother = Smoother()
    smoother.update(np.array([1.0, 0.0]))
    smoother.reset()
    assert np.allclose(smoother.update(np.array([0.0, 1.0])), [0.0, 1.0])


def test_blank_frame_has_no_faces():
    assert MoodMeter().find_faces(np.zeros((240, 320, 3), np.uint8)) == []


def test_classifier_returns_one_probability_per_expression():
    # Landmarks of a level face; the frame content does not matter here.
    face = np.float32([60, 40, 120, 150, 90, 95, 150, 95, 120, 130, 95, 165, 145, 165, 0.9])
    probs = MoodMeter().classify(np.full((240, 320, 3), 127, np.uint8), face)
    assert len(probs) == len(EXPRESSIONS)
    assert np.isclose(probs.sum(), 1)
