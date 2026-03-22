
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input
import sys
import os

# To hide TensorFlow info logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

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

    raise FileNotFoundError(f"Kaggle Train folder not found in: {dataset_root}")

def get_class_names(train_dir):
    # Match Keras flow_from_directory ordering (alphabetical folder names)
    class_dirs = [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
    return sorted(class_dirs)

model_path = "best_model.keras"
if not os.path.exists(model_path):
    print(f"ERROR: Model '{model_path}' not found. Please run train.py first.")
    sys.exit(1)

print("Loading Artificial Intelligence Model... It might take a few seconds.")
model = tf.keras.models.load_model(model_path)
print("Model Successfully Loaded!")

train_dir = resolve_train_dir()
class_names = get_class_names(train_dir)
malignant_indices = [
    idx for idx, name in enumerate(class_names)
    if name.lower() in MALIGNANT_CLASSES
]

print(f"Using class mapping from: {train_dir}")

while True:
    print("\n" + "="*50)
    img_path = input("Enter your image path here (or type 'exit'): ").strip()
    
    if img_path.lower() == 'exit':
        print("Shutting down the Diagnostic System. Goodbye!")
        break
        
    # Handle quotes if user drags and drops
    if img_path.startswith('"') and img_path.endswith('"'):
        img_path = img_path[1:-1]
    if img_path.startswith("'") and img_path.endswith("'"):
        img_path = img_path[1:-1]
        
    if not os.path.exists(img_path):
        print("ERROR: Image not found. Please check the path and try again.")
        continue
        
    try:
        # Load and preprocess image
        img = image.load_img(img_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        
        # Predict
        print("Analyzing the skin lesion...")
        predictions = model.predict(img_array, verbose=0)[0]
        
        print("\n" + "🩺 AI DIAGNOSTIC REPORT 🩺".center(50))
        print("-" * 50)
        
        # Calculate risk from dynamic malignant class set
        cancer_chance = float(np.sum([predictions[i] for i in malignant_indices])) * 100
        benign_chance = 100.0 - cancer_chance
        
        if cancer_chance > 50:
            print(f"⚠️  DANGER: {cancer_chance:.2f}% chance of Skin Cancer (Abnormal Lesion)")
        else:
            print(f"✅  SAFE: {benign_chance:.2f}% chance of Normal/Benign Skin")
            print(f"     (Cancer risk is only {cancer_chance:.2f}%)")
            
        print("\n[AI Detailed Match]")
        top_idx = int(np.argmax(predictions))
        top_class = class_names[top_idx]
        lesion_type = "Malignant" if top_class.lower() in MALIGNANT_CLASSES else "Benign"
        print(f"-> {top_class} ({predictions[top_idx]*100:.2f}%)")
        print(f"-> Lesion Type: {lesion_type}")

        top3_idx = np.argsort(predictions)[-3:][::-1]
        print("\nTop-3 Class Probabilities:")
        for idx in top3_idx:
            print(f"   - {class_names[idx]}: {predictions[idx] * 100:.2f}%")
            
        print("-" * 50)
        
    except Exception as e:
        print(f"Error processing image: {e}")
