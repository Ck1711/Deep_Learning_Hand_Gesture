"""
Canonical class order used when saving models (must match training label indices).

`image_dataset_from_directory` sorts folders alphabetically — this list matches that order.
"""

CLASS_NAMES = ["fist", "neutral", "palm", "peace", "three", "thumbs_up"]

CLASS_TO_FOLDER = {
    "fist": "fist",
    "neutral": "neutral",
    "palm": "palm",
    "peace": "peace",
    "three": "three",
    "thumbs_up": "thumbs_up",
}
