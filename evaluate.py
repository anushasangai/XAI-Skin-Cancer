import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.utils import load_img, img_to_array
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_recall_fscore_support,
)
import os

IMG_SIZE = 224
BATCH_SIZE = 32
SEED = 42

MALIGNANT_CLASSES = {
    "actinic keratosis",
    "basal cell carcinoma",
    "melanoma",
    "squamous cell carcinoma",
}

def resolve_train_dir():
    import kagglehub

    cache_path = kagglehub.dataset_download("nodoubttome/skin-cancer9-classesisic")
    dataset_root = cache_path
    nested = [d for d in os.listdir(dataset_root) if os.path.isdir(os.path.join(dataset_root, d))]
    if len(nested) == 1:
        dataset_root = os.path.join(dataset_root, nested[0])

    kaggle_train = os.path.join(dataset_root, "Train")
    if os.path.isdir(kaggle_train):
        return kaggle_train

    raise FileNotFoundError(
        f"Kaggle Train folder not found in: {dataset_root}"
    )

train_dir = resolve_train_dir()
print(f"Using evaluation directory: {train_dir}")

model = tf.keras.models.load_model("best_model.keras")

datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2
)

val_generator = datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    seed=SEED,
    shuffle=False
)

idx_to_class = {v: k for k, v in val_generator.class_indices.items()}
class_names = [idx_to_class[i] for i in range(len(idx_to_class))]

predictions = model.predict(val_generator)
y_pred = np.argmax(predictions, axis=1)
y_true = val_generator.classes

acc = accuracy_score(y_true, y_pred)
precision, recall, f1, _ = precision_recall_fscore_support(
    y_true, y_pred, average='weighted', zero_division=0
)

cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

plt.figure(figsize=(10,8))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=class_names,
    yticklabels=class_names,
    cmap="Blues"
)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("confusion_matrix.png")
print("Confusion matrix saved as confusion_matrix.png")

print("\nOverall Metrics:")
print(f"Accuracy : {acc * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall   : {recall * 100:.2f}%")
print(f"F1-Score : {f1 * 100:.2f}%")

print("\nClassification Report:\n")
print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

malignant_indices = [
    idx for idx, name in enumerate(class_names)
    if name.lower() in MALIGNANT_CLASSES
]

print("\nEvaluation completed.")