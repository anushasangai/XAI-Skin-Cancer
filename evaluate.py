import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import os

IMG_SIZE = 224
BATCH_SIZE = 32

model = tf.keras.models.load_model("best_model.keras")

datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)

val_generator = datagen.flow_from_directory(
    "dataset/Train",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset=None,
    shuffle=False
)

predictions = model.predict(val_generator)
y_pred = np.argmax(predictions, axis=1)
y_true = val_generator.classes

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt="d")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.savefig("confusion_matrix.png")
print("Confusion matrix saved as confusion_matrix.png")

print("\nClassification Report:\n")
print(classification_report(y_true, y_pred))