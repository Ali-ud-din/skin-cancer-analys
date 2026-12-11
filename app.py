import numpy as np
import gradio as gr
from PIL import Image
import tensorflow as tf

# Load the quantized TensorFlow Lite model
interpreter = tf.lite.Interpreter(model_path="model.tflite")
interpreter.allocate_tensors()

# Get input and output tensors details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

class_names = [
    'Acne and Rosacea Photos',
    'Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions',
    'Light Diseases and Disorders of Pigmentation',
    'Tinea Ringworm Candidiasis and other Fungal Infections',
    'Warts Molluscum and other Viral Infections'
]

def predict_skin_lesion(img):
    if img is None:
        return "No image uploaded."

    # Resize the image to the size expected by the model (256x256)
    img = img.resize((256, 256))

    # Convert image to numpy array. Ensure it is float32 on scale [0, 255]
    img_array = np.array(img, dtype=np.float32)

    # Handle single-channel grayscale uploads
    if len(img_array.shape) == 2:
        img_array = np.stack([img_array] * 3, axis=-1)
    elif img_array.shape[-1] == 4:
        img_array = img_array[..., :3]

    # Add batch dimension
    img_batch = np.expand_dims(img_array, axis=0)

    # Set input tensor
    interpreter.set_tensor(input_details[0]['index'], img_batch)
    
    # Run inference
    interpreter.invoke()

    # Get output tensor
    predictions = interpreter.get_tensor(output_details[0]['index'])[0]

    # Map class labels to predicted confidence scores
    results = {class_names[i]: float(predictions[i]) for i in range(len(class_names))}
    return results

# Build the Gradio Interface
interface = gr.Interface(
    fn=predict_skin_lesion,
    inputs=gr.Image(type="pil", label="Upload Skin Lesion Image"),
    outputs=gr.Label(num_top_classes=3, label="Top Predictions"),
    title="5-Class Skin Disease Classifier (Optimized)",
    description="Upload an image of a skin lesion. This lightweight AI model uses a quantized EfficientNetV2-S model to identify Acne, Malignant Lesions, Pigmentation disorders, Fungal, or Viral infections.",
    theme="soft"
)

if __name__ == "__main__":
    interface.launch(share=True)
