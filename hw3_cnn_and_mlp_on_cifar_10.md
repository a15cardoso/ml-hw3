# Machine Learning & Neural Networks for Neuroscience - HW3
**Bar-Ilan University**

## Submission Instructions
* **Deadline:** December 9th at 23:59
* **Submission Email:** `maayannh1@gmail.com`
* **Format:** Submit in pairs *(note: confirm with the TA if a group of 3 is permitted)*.
* **Required Deliverables:**
  1. Final **PDF report** containing clear, concise explanations supported by figures and visualizations.
  2. **Python scripts** used to generate the main figures and analysis, uploaded to a project **GitHub repository** (with a separate file/script for each task).
* **Grading Criteria:** Accuracy, clear reasoning, and concise explanations.

---

## Background & Dataset
In this project, you will investigate how neural network architecture affects learning, performance, interpretability, and generalization using the **CIFAR-10** image dataset:
* **Total images:** $60,000$ color images of size $32 \times 32 \times 3$
* **Split:** $50,000$ training images and $10,000$ test images
* **Classes (10):**
  1. `airplane`
  2. `automobile`
  3. `bird`
  4. `cat`
  5. `deer`
  6. `dog`
  7. `frog`
  8. `horse`
  9. `ship`
  10. `truck`

---

## Tasks

### 1. Comparison between CNN and MLP (35 points)
* **Implementations:**
  * **Multi-Layer Perceptron (MLP):** Flatten each image into a 1D vector ($32 \times 32 \times 3 = 3072$ features), use at least **2 hidden layers**, train, and evaluate.
  * **Convolutional Neural Network (CNN):** Use a depth of at least **4 layers** (including the Fully Connected layer) and a kernel size of at least **$3 \times 3$**.
* **Hyperparameter Search & Validation:**
  * Perform a hyperparameter search for both architectures and present the full comparison results in an **appendix**.
  * Evaluate both models using **cross-validation**.
* **Comparative Analysis:**
  * Compare the CNN and MLP in terms of:
    1. Accuracy
    2. Parameters (total number of parameters and hyperparameter fine-tuning)
    3. Training speed
    4. Memory size required
* **Interpretability & Use-Cases:**
  * Visualize the optimized weights of each architecture to compare their interpretability.
  * Explain which types of tasks each architecture is best suited for.

### 2. Overfitting Analysis (25 points)
* **Model Scaling:** Train a larger version of the CNN (with more parameters) to test the effect of model capacity on overfitting.
* **Learning Curves:** Plot the following metrics as a function of epochs:
  * Training loss
  * Validation loss
  * Training accuracy
  * Validation accuracy
* **Overfitting Onset:** Identify when overfitting begins by defining a **computational threshold**.
* **Regularization Comparison:**
  * Compare two methods to reduce overfitting: **Dropout** and **Weight Decay** ($L_2$ regularization).
  * Illustrate how each overcomes overfitting and explain the differences between them both **mathematically/computationally** and in their **empirical results**.

### 3. Data Augmentation (25 points)
* **Image Transformations:** Apply basic data augmentation transformations to create additional training images:
  * Random crop
  * Rotation
  * Zoom / resize
  * Horizontal and vertical flips
* **Visual Demonstration:** Demonstrate visually in the report how each transformation affects an image.
* **Retraining & Evaluation:**
  * Retrain the CNN using the augmented dataset.
  * Compare test accuracy **with and without augmentation**, supporting your claims with visualizations (such as **confusion matrix** analysis).

### 4. Creativity Task (15 points)
* **Objective:** Design your own **hybrid network** combining CNN and MLP concepts, or dive deeper into a specific concept (e.g., augmentation, optimization).
* **Hybrid Architecture Examples:**
  * CNN feature extractor followed by an MLP classifier
  * Parallel MLP branch + CNN branch
  * Patch-based MLP + CNN fusion
* **Deliverables:**
  * Draw a diagram of your new architecture in the report.
  * Explain the intuition behind it and how it works.
  * Implement the model and compare its performance against the standalone CNN and MLP from Task 1.