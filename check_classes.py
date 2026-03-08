import os

train_dir = "dataset/Train"

print("Class distribution:\n")

for cls in os.listdir(train_dir):
    class_path = os.path.join(train_dir, cls)
    if os.path.isdir(class_path):
        print(cls, ":", len(os.listdir(class_path)))