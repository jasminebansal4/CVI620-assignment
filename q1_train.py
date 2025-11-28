import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

TRAIN_DIR = "q1/train"
IMG_SIZE = (150, 150)
BATCH_SIZE = 32
EPOCHS = 20
MODEL_PATH = "q1_model.h5"


def build_model(input_shape):
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),

        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model


def main():
    datagen = ImageDataGenerator(
        rescale=1/255.0,
        validation_split=0.2,
        rotation_range=20,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True
    )

    train_set = datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        subset='training'
    )

    val_set = datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        subset='validation'
    )

    model = build_model(IMG_SIZE + (3,))
    model.summary()

    callbacks = [
        EarlyStopping(patience=3, monitor='val_loss', restore_best_weights=True),
        ModelCheckpoint(MODEL_PATH, save_best_only=True)
    ]

    model.fit(train_set, epochs=EPOCHS, validation_data=val_set, callbacks=callbacks)

    loss, acc = model.evaluate(val_set)
    print(f"Final Validation Accuracy: {acc:.4f}")
    print("Model saved as:", MODEL_PATH)


if __name__ == "__main__":
    main()
