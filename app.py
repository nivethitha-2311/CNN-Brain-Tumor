
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import os

app = Flask(__name__)

# Project folder path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load model only once
model = load_model(
    os.path.join(BASE_DIR, "brain_tumor_cnn.keras")
)

class_names = [
    'glioma',
    'meningioma',
    'no_tumor',
    'pituitary'
]

# Upload folder
upload_folder = os.path.join(
    BASE_DIR,
    'static',
    'uploads'
)

os.makedirs(upload_folder, exist_ok=True)

app.config['upload_folder'] = upload_folder


# Warm-up model during startup
dummy_image = np.zeros(
    (1, 128, 128, 3),
    dtype=np.float32
)

model(dummy_image, training=False)


@app.route('/', methods=['GET', 'POST'])
def home():

    prediction = None
    image_path = None

    if request.method == 'POST':

        file = request.files.get('image')

        if file and file.filename:

            filename = 'brain.jpg'

            filepath = os.path.join(
                app.config['upload_folder'],
                filename
            )

            # Save uploaded image for displaying in HTML
            file.save(filepath)

            # Read and preprocess image
            img = Image.open(filepath)

            img = img.convert("RGB")

            img = img.resize((128, 128))

            img = np.array(
                img,
                dtype=np.float32
            )

            img = np.expand_dims(img, axis=0)

            # Fast prediction
            result = model(
                img,
                training=False
            ).numpy()[0]

            # Get predicted class
            predicted_index = int(np.argmax(result))

            prediction = class_names[predicted_index]

            image_path = filepath

    return render_template(
        "index.html",
        prediction=prediction,
        image_path=image_path
    )


if __name__ == "__main__":
    app.run(debug=False)
