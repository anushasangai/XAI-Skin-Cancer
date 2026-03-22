import os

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
print("Using train directory:", train_dir)

print("Class distribution:\n")

for cls in os.listdir(train_dir):
    class_path = os.path.join(train_dir, cls)
    if os.path.isdir(class_path):
        print(cls, ":", len(os.listdir(class_path)))