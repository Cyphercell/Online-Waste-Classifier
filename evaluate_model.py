import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report
import numpy as np
import os

print("Starting evaluation script...")

# Define paths and parameters
dataset_dir = 'dataset'
img_height, img_width = 160, 160
batch_size = 16
class_labels = ['biodegradable', 'hazardous', 'recyclable']

print(f"Checking dataset directory: {dataset_dir}")
if not os.path.exists(dataset_dir):
    print(f"Error: Dataset directory {dataset_dir} not found")
    exit(1)

# Load validation data
print("Loading validation data...")
val_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
val_generator = val_datagen.flow_from_directory(
    dataset_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)
print(f"Found {val_generator.samples} validation images")

# Load the trained model
print("Loading model...")
if not os.path.exists('waste_classifier.h5'):
    print("Error: waste_classifier.h5 not found")
    exit(1)
model = tf.keras.models.load_model('waste_classifier.h5')
print("Model loaded successfully")

# Evaluate model on validation data
print("Evaluating model...")
loss, accuracy = model.evaluate(val_generator, verbose=1)
print(f"Validation Loss: {loss:.4f}")
print(f"Validation Accuracy: {accuracy*100:.2f}%")

# Generate classification report
print("Generating classification report...")
y_true = val_generator.classes
y_pred = model.predict(val_generator)
y_pred_classes = np.argmax(y_pred, axis=1)

print("\nClassification Report:")
report = classification_report(y_true, y_pred_classes, target_names=class_labels)
print(report)

# Save results to a file
print("Saving report...")
with open('model_evaluation_report.txt', 'w') as f:
    f.write(f"Smart Waste Classifier Model Evaluation\n")
    f.write(f"Dataset: {dataset_dir} (~23,000 images)\n")
    f.write(f"Model: MobileNetV2\n")
    f.write(f"Validation Loss: {loss:.4f}\n")
    f.write(f"Validation Accuracy: {accuracy*100:.2f}%\n")
    f.write(f"\nClassification Report:\n")
    f.write(report)

print("Evaluation report saved as 'model_evaluation_report.txt'")