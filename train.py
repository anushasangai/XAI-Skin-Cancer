import tensorflow as tf
import os
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

IMG_SIZE = 224
BATCH_SIZE = 16
HEAD_EPOCHS = 12
FINE_TUNE_EPOCHS = 24
NUM_CLASSES = 9
SEED = 42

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
print(f"Using train directory: {train_dir}")

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2,
    rotation_range=25,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.2,
    shear_range=0.15,
    brightness_range=(0.85, 1.15),
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2
)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True,
    seed=SEED
)

class_ids = np.unique(train_generator.classes)
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=class_ids,
    y=train_generator.classes
)
class_weight_map = {int(class_id): float(weight) for class_id, weight in zip(class_ids, class_weights)}
print(f"Class weights: {class_weight_map}")

val_generator = val_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False,
    seed=SEED
)

base_model = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Stage 1: train classifier head only
base_model.trainable = False

x = GlobalAveragePooling2D()(base_model.output)
x = Dropout(0.5)(x)
output = Dense(NUM_CLASSES, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=8e-4),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.06),
    metrics=['accuracy']
)

callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True, mode='max'),
    ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, min_lr=1e-7, verbose=1),
    ModelCheckpoint("best_model.keras", monitor='val_accuracy', save_best_only=True, mode='max')
]

print("\nStage 1/2: Training classifier head...\n")

model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=HEAD_EPOCHS,
    callbacks=callbacks,
    class_weight=class_weight_map
)

# Stage 2: fine-tune upper part of backbone
base_model.trainable = True
for layer in base_model.layers[:-90]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=8e-6),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.04),
    metrics=['accuracy']
)

print("\nStage 2/2: Fine-tuning top backbone layers...\n")

model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=HEAD_EPOCHS + FINE_TUNE_EPOCHS,
    initial_epoch=HEAD_EPOCHS,
    callbacks=callbacks,
    class_weight=class_weight_map
)

model.save("final_skin_cancer_model.keras")

print("\nTraining Complete!")