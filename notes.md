# Learning Notes — Pet Breed Image Classifier

## Project Goal

Build an image classification system that identifies 37 cat and dog breeds using deep learning and the Oxford-IIIT Pet Dataset.

## Learning Log

### Task 1 — Project Structure

- Created the required project folders.
- Learned the purpose of each directory.
- Created `.gitignore` to prevent datasets and model outputs from being uploaded.
- Created `.dockerignore` to exclude unnecessary files from Docker builds.

### Confusions and Questions

- What is the difference between `.gitignore` and `.dockerignore`?
- Why should datasets and trained model weights not be committed to GitHub?

### Task 2 — Dataset Preparation

#### Dataset Selection

- Selected the Oxford-IIIT Pet Dataset.
- Dataset contains 37 pet breed categories.
- Contains approximately 7,349 images.

#### Dataset Splitting

- Used the official trainval split for training and validation.
- Divided trainval into 80% training and 20% validation.
- Used stratified splitting to preserve breed proportions.
- Kept the official test split separate for final evaluation.

| Dataset | Images |
|---|---:|
| Training | 2,944 |
| Validation | 736 |
| Testing | 3,669 |
| Total | 7,349 |

#### Image Preprocessing

- Resized images to 224 × 224 pixels.
- Applied random horizontal flipping to training images.
- Applied random rotation to training images.
- Converted images into PyTorch tensors.
- Applied ImageNet normalization.

#### Data Loading

- Used PyTorch Dataset to access images and labels.
- Used DataLoader to load images in batches.
- Used batch size 32 as the default.
- Used separate transformations for training and evaluation.

#### Important Concepts Learned

- Image preprocessing
- Data augmentation
- Normalization
- Stratified train-validation splitting
- Training, validation and test datasets
- PyTorch Dataset and DataLoader

### Task 3 — Custom CNN Model Development

#### Model Architecture

- Created a custom CNN using PyTorch.
- Used four convolution blocks.
- Applied Batch Normalization and ReLU activation.
- Used Max Pooling to reduce feature-map dimensions.
- Used Adaptive Average Pooling to reduce features to 1 × 1.
- Added fully connected classification layers.
- Used Dropout with probability 0.4.
- Configured the output layer for 37 pet breeds.

#### Input and Output

- Input shape: Batch × 3 × 224 × 224.
- Output shape: Batch × 37.
- Output values are logits (raw class scores).

#### Concepts Learned

- Convolutional Neural Networks
- Convolution filters
- Batch Normalization
- ReLU activation
- Max Pooling
- Feature extraction
- Adaptive Average Pooling
- Fully Connected Layers
- Dropout
- Classification logits

### Task 4 — CNN Training

- Trained the custom CNN for five epochs.
- Used Cross Entropy Loss as the loss function.
- Used the Adam optimizer.
- Monitored training and validation loss.
- Monitored training and validation accuracy.
- Saved the best model checkpoint based on validation loss.
- Saved training history and performance graphs.

#### Important Observation

- Final training accuracy: approximately 10.70%.
- Best validation accuracy: approximately 9.78%.
- The custom CNN struggled to learn useful features for all 37 breed categories.

### Task 5 — Custom CNN Evaluation

#### Evaluation Process

- Loaded the best saved CNN checkpoint.
- Evaluated the model using the separate test dataset.
- Generated predictions for all test images.
- Compared predicted labels with actual labels.

#### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

#### Test Results

- Test accuracy: 7.03%.
- Macro precision: 0.0871.
- Macro recall: 0.0710.
- Macro F1-score: 0.0533.
- Weighted F1-score: 0.0526.

#### Saved Results

- `classification_report.csv`
- `confusion_matrix.csv`
- `confusion_matrix.png`
- `test_accuracy.txt`

#### Concepts Learned

- Model evaluation
- Test dataset
- Classification metrics
- True predictions
- Incorrect predictions
- Confusion matrix
- Model generalization

### Task 6 — Image Prediction

#### Prediction Process

- Loaded the trained CNN checkpoint.
- Accepted an individual image path.
- Resized the image to 224 × 224 pixels.
- Normalized the image using ImageNet mean and standard deviation.
- Passed the image through the CNN.
- Applied Softmax to obtain class probabilities.
- Selected the class with the highest probability.

#### Concepts Learned

- Image preprocessing
- Model inference
- Softmax
- Class probabilities
- Prediction confidence
- Loading trained model weights

---

# Week 2 — CNN Evaluation and Transfer Learning

### Task 7 — ResNet18 Model Development

#### Transfer Learning

- Learned the concept of transfer learning.
- Used a pretrained ResNet18 model with ImageNet weights.
- Replaced its final fully connected layer with a new layer for 37 pet breeds.
- Froze the pretrained feature extraction layers initially.
- Used the pretrained model to extract useful image features.

#### Model Architecture

- Used ResNet18, a residual neural network.
- Learned how residual connections help train deeper networks.
- Used the final classification layer to predict pet breeds.

#### Concepts Learned

- Transfer learning
- Pretrained models
- ImageNet weights
- Residual connections
- Feature extraction
- Frozen and trainable layers

### Task 8 — ResNet18 Training and Fine-Tuning

Training was performed in two phases.

#### Phase 1 — Feature Extraction

- Froze the pretrained feature extraction layers.
- Trained only the final classification layer.
- Used a learning rate of 0.001.
- Trained for three epochs.

#### Phase 2 — Fine-Tuning

- Unfroze the final ResNet18 layer block (layer4).
- Trained layer4 and the classification layer.
- Used smaller learning rates for fine-tuning.
- Trained for two additional epochs.

#### Training Results

- Final training accuracy: 91.44%.
- Best validation accuracy: 89.67%.
- Best validation loss: approximately 0.4251.
- Saved the best checkpoint as `resnet18_best.pth`.

#### Concepts Learned

- Feature extraction
- Layer freezing
- Layer unfreezing
- Fine-tuning
- Learning rates
- Validation loss
- Model checkpoint selection