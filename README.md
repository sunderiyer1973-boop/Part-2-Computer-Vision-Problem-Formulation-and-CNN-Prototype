
# Part 2 - CNN Computer Vision Prototype

## Problem Statement

The objective of this assignment is to formulate a computer vision problem using the provided image dataset and build a Convolutional Neural Network (CNN) prototype capable of learning visual patterns from images.

---

# Task 1: Problem Identification

## Selected Problem Type

### Image Classification

### Reason

The dataset contains images grouped into predefined categories:

- Dent
- Normal
- Scratch
- Stain

Each image belongs to exactly one category.

The task is therefore to classify an image into one of the four defect categories.

This is a classic multiclass image classification problem because:

- Each image has a single label.
- No object bounding boxes are provided.
- No segmentation masks are provided.
- The goal is to predict the category of the image.

---

# Task 2: Dataset Exploration

## Dataset Summary

| Class | Number of Images |
|---|---|
| Dent | 120 |
| Normal | 120 |
| Scratch | 120 |
| Stain | 120 |

### Total Images
480 Images

### Image Dimensions
96 x 96 pixels

### Dataset Balance
The dataset is balanced with equal images across all classes.

---

# Task 3: Image Preprocessing

## Preprocessing Steps

- Resize images to (96,96)
- Normalize pixel values from 0-255 to 0-1
- Split into training, validation, and testing datasets
- Apply augmentation:
  - Rotation
  - Zoom
  - Horizontal Flip

---

# Task 4: CNN Model Creation

## CNN Architecture

```python
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(96,96,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),

    Dense(128, activation='relu'),
    Dropout(0.5),

    Dense(4, activation='softmax')
])
```

---

# Task 5: Model Training and Evaluation

## Metrics Included

- Training Accuracy
- Validation Accuracy
- Training Loss
- Validation Loss
- Confusion Matrix
- Sample Predictions

---

# Task 6: CNN Concept Explanation

## What is Convolution?

Convolution uses filters to scan across images and detect patterns such as edges, textures, and shapes.

## Why is Pooling Used?

Pooling reduces image dimensions while retaining important information. It reduces computation and overfitting.

## Why is ReLU Used?

ReLU introduces non-linearity and helps faster training.

Formula:

f(x) = max(0,x)

## Why are CNNs Better than Feed Forward Networks?

CNNs preserve spatial relationships in images and learn visual features efficiently.

---

# Task 7: Business Use Case Mapping

## Manufacturing Defect Detection

The CNN model can automate defect inspection in manufacturing industries.

It can detect:
- Dent
- Scratch
- Stain
- Normal products

### Benefits
- Faster inspection
- Reduced manual effort
- Improved quality control
- Reduced defective shipments

---

# Repository Structure

```text
part-2-cnn-computer-vision/
│
├── README.md
├── notebook.ipynb
├── requirements.txt
├── sample_predictions/
│   └── prediction_outputs.png
└── results/
    ├── accuracy_loss_curves.png
    └── confusion_matrix.png
```
