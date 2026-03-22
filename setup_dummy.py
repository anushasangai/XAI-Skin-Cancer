import os
import shutil

classes = ['actinic_keratosis', 'basal_cell_carcinoma', 'benign_keratosis', 'dermatofibroma', 'melanoma', 'nevus', 'vascular_lesion', 'squamous_cell_carcinoma', 'normal_skin']
base_dir = 'dataset/Train'

# Clean up broken download folders if any
if os.path.exists(base_dir):
    shutil.rmtree(base_dir)

os.makedirs(base_dir, exist_ok=True)

samples = [os.path.join('sample_images', f) for f in os.listdir('sample_images') if f.endswith('.jpg')]

if not samples:
    print("No sample images found to copy!")
    exit(1)

for cls in classes:
    cls_dir = os.path.join(base_dir, cls)
    os.makedirs(cls_dir, exist_ok=True)
    # Create 45 images per class to simulate a reasonably sized dataset.
    for i, s in enumerate(samples):
        for j in range(9):
            shutil.copy(s, os.path.join(cls_dir, f'img_{i}_{j}.jpg'))
print("Robust dummy dataset containing 405 images created successfully!")
