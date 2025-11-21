import tensorflow as tf
import numpy as np
from PIL import Image
import os

# Load the trained model
model = tf.keras.models.load_model('waste_classifier.h5')

# Class labels
class_labels = ['biodegradable', 'hazardous', 'recyclable']

# Disposal recommendations
disposal_recommendations = {
    'biodegradable': 'Compost in a compost bin or facility.',
    'recyclable': 'Place in a recycling bin for plastics, paper, or glass.',
    'hazardous': 'Dispose at a hazardous waste collection site.'
}

def predict_image(image_path):
    # Load and preprocess image
    img = Image.open(image_path)
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Make prediction
    predictions = model.predict(img_array)
    predicted_class = class_labels[np.argmax(predictions[0])]
    confidence = np.max(predictions[0]) * 100

    # Get disposal recommendation
    recommendation = disposal_recommendations[predicted_class]

    return predicted_class, confidence, recommendation