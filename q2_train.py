import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

TRAIN_FILE = "q2/mnist_train.csv"
MODEL_PATH = "mnist_model.h5"

df = pd.read_csv(TRAIN_FILE)
y = df.iloc[:, 0].values
X = df.iloc[:, 1:].values / 255.0
X = X.reshape(-1, 28, 28, 1)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2)

model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

callbacks = [
    EarlyStopping(patience=3, restore_best_weights=True),
    ModelCheckpoint(MODEL_PATH, save_best_only=True)
]

history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=15)

val_loss, val_acc = model.evaluate(X_val, y_val)
print("Validation Accuracy:", val_acc)

model.save(MODEL_PATH)
print("Model saved:", MODEL_PATH)
