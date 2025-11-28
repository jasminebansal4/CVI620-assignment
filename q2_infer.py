import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model

MODEL_PATH = "mnist_model.h5"
TEST_FILE = "q2/mnist_test.csv"

df = pd.read_csv(TEST_FILE)
y_true = df.iloc[:,0].values
X = df.iloc[:,1:].values / 255.0
X = X.reshape(-1,28,28,1)

model = load_model(MODEL_PATH)

predictions = model.predict(X[:10])  # test first 10
pred_labels = np.argmax(predictions, axis=1)

for i in range(10):
    print(f"Sample {i}: True={y_true[i]}, Predicted={pred_labels[i]}")
