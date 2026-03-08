import tensorflow as tf
import numpy as np
import cv2
import os

IMG_SIZE = 224

# ==========================
# Load Trained Model
# ==========================
model = tf.keras.models.load_model("best_model.keras")

# IMPORTANT:
# Manually define class names in SAME order used during training
class_names = [
    "actinic keratosis",
    "basal cell carcinoma",
    "dermatofibroma",
    "melanoma",
    "nevus",
    "pigmented benign keratosis",
    "seborrheic keratosis",
    "squamous cell carcinoma",
    "vascular lesion"
]

sample_folder = "sample_images"
output_folder = "gradcam_outputs"

os.makedirs(output_folder, exist_ok=True)

# ==========================
# Find Last Convolution Layer
# ==========================
last_conv_layer = None
for layer in reversed(model.layers):
    if isinstance(layer, tf.keras.layers.Conv2D):
        last_conv_layer = layer.name
        break

print("Using last conv layer:", last_conv_layer)

grad_model = tf.keras.models.Model(
    inputs=model.input,
    outputs=[model.get_layer(last_conv_layer).output, model.output]
)

# ==========================
# Process Each Sample Image
# ==========================
for image_name in os.listdir(sample_folder):

    image_path = os.path.join(sample_folder, image_name)
    print("\nProcessing:", image_name)

    img = cv2.imread(image_path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_array = img.astype("float32") / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        predicted_class = tf.argmax(predictions[0])
        loss = predictions[:, predicted_class]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)

    heatmap = tf.maximum(heatmap, 0)
    if tf.reduce_max(heatmap) != 0:
        heatmap /= tf.reduce_max(heatmap)

    heatmap = heatmap.numpy()

    heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    superimposed_img = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)

    predicted_label = class_names[int(predicted_class)]

    # Add predicted label text on image
    cv2.putText(
        superimposed_img,
        f"Predicted: {predicted_label}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    output_path = os.path.join(output_folder, f"gradcam_{image_name}")
    cv2.imwrite(output_path, superimposed_img)

    print(f"Saved: {output_path}")
    print(f"Predicted Class: {predicted_label}")

print("\nAll Grad-CAM images generated successfully.")