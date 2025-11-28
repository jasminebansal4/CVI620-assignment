import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array

MODEL_PATH = "q1_model.h5"
TEST_DIR = "q1/test"
IMG_SIZE = (150, 150)

def preprocess(img_path):
    img = load_img(img_path, target_size=IMG_SIZE)
    arr = img_to_array(img) / 255.0
    return np.expand_dims(arr, axis=0)


def main():
    model = load_model(MODEL_PATH)
    class_names = ["cat", "dog"]

    for folder in os.listdir(TEST_DIR):
        folder_path = os.path.join(TEST_DIR, folder)
        if not os.path.isdir(folder_path):
            continue

        print(f"\nTesting images in folder: {folder}")
        for img in os.listdir(folder_path):
            path = os.path.join(folder_path, img)
            pred = model.predict(preprocess(path))[0][0]
            label = class_names[1 if pred > 0.5 else 0]
            print(f"{img} → {label} ({pred:.3f})")


if __name__ == "__main__":
    main()
