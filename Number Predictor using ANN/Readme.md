
# MNIST Handwritten Digit Classification using PyTorch

## 1. Project Overview

This project focuses on building an Artificial Neural Network (ANN) using PyTorch to classify handwritten digits from the MNIST dataset.

The objective was to understand the fundamentals of Deep Learning by implementing a neural network from scratch using PyTorch's neural network modules and training it on handwritten digit images.

The model learns to classify grayscale images into one of 10 categories, representing digits from 0 to 9.

## 2. Dataset

**Dataset:** MNIST (Modified National Institute of Standards and Technology)

- Training Images: 60,000
- Testing Images: 10,000
- Image Dimensions: 28 × 28 pixels
- Number of Channels: 1 (Grayscale)
- Number of Classes: 10 (Digits 0–9)

### Data Preprocessing

- Loaded the MNIST dataset using `torchvision.datasets.MNIST`.
- Converted images into PyTorch tensors using `transforms.ToTensor()`.
- Pixel values were normalized to the range [0, 1].
- Visualized sample images and their corresponding labels.
- Flattened each 28 × 28 image into a 784-dimensional input vector before feeding it into the ANN.

## 3. Neural Network Architecture

Implemented a fully connected Artificial Neural Network with the following architecture:

| Layer | Number of Neurons | Activation |
|---|---:|---|
| Input Layer | 784 | - |
| Hidden Layer 1 | 128 | ReLU |
| Hidden Layer 2 | 64 | ReLU |
| Output Layer | 10 | None (Logits) |

### Architecture Explanation

- **Input Layer:** Receives 784 features corresponding to the flattened image pixels.
- **Hidden Layer 1:** Contains 128 neurons that learn useful patterns from the input.
- **Hidden Layer 2:** Contains 64 neurons that learn further representations.
- **Output Layer:** Contains 10 neurons, one for each possible digit (0–9).

ReLU activation was applied after both hidden layers to introduce non-linearity.

The output layer produces raw logits. Softmax was not explicitly applied during training because CrossEntropyLoss internally handles the required LogSoftmax operation.

**Total Trainable Parameters: 109,386**

## 4. Training Configuration

| Parameter | Value |
|---|---|
| Loss Function | CrossEntropyLoss |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 64 |
| Number of Epochs | 10 |

### Training Workflow

The model was trained using mini-batch gradient descent.

Each training iteration involved:

1. **Forward Propagation:** Passing a batch of images through the neural network to generate predictions.
2. **Loss Calculation:** Using CrossEntropyLoss to measure the difference between predictions and actual labels.
3. **Gradient Calculation:** Using backpropagation to calculate gradients for weights and biases.
4. **Gradient Reset:** Clearing previously accumulated gradients using `optimizer.zero_grad()`.
5. **Parameter Update:** Using the Adam optimizer to update weights and biases.

The dataset was processed in batches of 64 images. Each complete pass through the training dataset was considered one epoch.

With 60,000 training images, approximately 938 batches were processed per epoch, resulting in approximately 9,380 optimizer updates over 10 epochs.

## 5. Training Results

The training loss decreased progressively across the 10 epochs, indicating that the network was learning useful patterns from the training data.

| Epoch | Training Loss |
|---|---:|
| 1 | 0.3307 |
| 2 | 0.1353 |
| 3 | 0.0940 |
| 4 | 0.0714 |
| 5 | 0.0550 |
| 6 | 0.0445 |
| 7 | 0.0367 |
| 8 | 0.0288 |
| 9 | 0.0254 |
| 10 | 0.0211 |

*Note: These are the results from one training run. Exact loss values may vary between runs because the model initialization and data shuffling were not fixed using a random seed.*

## 6. Model Evaluation

The trained model was evaluated using the separate MNIST test dataset containing 10,000 images that were not used during training.

**Observed Test Accuracy: Approximately 97.44%**

The following evaluation metrics were used:

- **Accuracy:** Measures the overall percentage of correctly classified images.
- **Confusion Matrix:** Identifies correct predictions and misclassifications across all 10 digit classes.
- **Precision:** Measures how many predictions for a particular digit were correct.
- **Recall:** Measures how many actual examples of a particular digit were correctly identified.
- **F1-score:** Represents the harmonic mean of precision and recall.

A classification report and confusion matrix were generated using Scikit-learn.

*Note: Test accuracy and other evaluation results may vary slightly across different training runs.*

## 7. Key Concepts Learned

Through this project, I explored and implemented the following Deep Learning concepts:

- Artificial Neural Networks and their architecture.
- Neurons, weights, biases and fully connected layers.
- Forward propagation.
- Activation functions and ReLU.
- Loss functions and Cross-Entropy Loss.
- Backpropagation and gradient calculation.
- Gradient descent and the Adam optimizer.
- Learning rates and mini-batch training.
- Epochs, iterations and parameter updates.
- Model training and evaluation.
- Accuracy, precision, recall and F1-score.
- Confusion Matrix and classification reports.

## 8. Future Improvements

- Implement a Convolutional Neural Network (CNN) using the same MNIST dataset.
- Compare ANN and CNN performance.
- Experiment with different neural network architectures.
- Explore regularization techniques such as Dropout.
- Study the effect of different optimizers and hyperparameters.

---

**Project:** MNIST Handwritten Digit Classification

**Framework:** PyTorch

**Model:** Artificial Neural Network (ANN)

**Task:** Multi-class Image Classification

**Status:** Completed
