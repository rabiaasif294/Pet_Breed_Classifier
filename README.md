# Pet Breed Image Classifier

An image classification project that classifies images into **37 cat and dog breed categories** using deep learning. It uses the Oxford-IIIT Pet Dataset and compares a custom Convolutional Neural Network (CNN) with a pretrained ResNet18 model using transfer learning.

The project also provides a Streamlit application for image predictions and Docker deployment support.

## Project Overview

The project covers:

- Dataset preparation and preprocessing
- Custom CNN architecture and training
- ResNet18 transfer learning and fine-tuning
- Model evaluation and performance comparison
- Image prediction
- Streamlit web application
- Docker deployment

## Dataset

This project uses the **Oxford-IIIT Pet Dataset**, containing cats and dogs across 37 breed categories.

The dataset is stored locally and is not included in this repository.

Expected local dataset location:

```text
data/
└── oxford-iiit-pet/
    └── images/
```

The dataset is divided into:

| Dataset split | Images |
|---|---:|
| Training | 2,944 |
| Validation | 736 |
| Testing | 3,669 |
| **Total** | **7,349** |

The same dataset splits are used for both models to ensure a fair comparison. The test set is reserved for final evaluation.

## Models

### 1. Custom CNN

A custom CNN was developed using convolutional layers, batch normalization, ReLU activation, max pooling, and fully connected layers.

The model was trained from scratch for five epochs.

### 2. ResNet18 — Transfer Learning

A pretrained ResNet18 model with ImageNet weights was used.

Training was performed in two phases:

**Phase 1 — Feature Extraction**
- Froze the pretrained feature extractor.
- Trained the final classification layer for three epochs.

**Phase 2 — Fine-Tuning**
- Unfroze ResNet18's layer4.
- Fine-tuned layer4 and the classification layer for two additional epochs.
- Used lower learning rates for fine-tuning.

The final model was selected based on validation loss.

## Model Comparison

Both models were evaluated on the same 3,669-image test set.

| Metric | Custom CNN | ResNet18 |
|---|---:|---:|
| Accuracy | 7.03% | 87.11% |
| Macro Precision | 0.0871 | 0.8735 |
| Macro Recall | 0.0710 | 0.8704 |
| Macro F1-score | 0.0533 | 0.8692 |
| Weighted Precision | 0.0865 | 0.8741 |
| Weighted Recall | 0.0703 | 0.8711 |
| Weighted F1-score | 0.0526 | 0.8699 |

### Analysis

ResNet18 significantly outperformed the custom CNN.

The custom CNN struggled to learn useful features from the dataset, achieving only 7.03% test accuracy. In contrast, ResNet18 benefited from pretrained ImageNet features and its deeper residual architecture.

Fine-tuning the final residual block further improved its performance.

**Conclusion:** Transfer learning with ResNet18 was considerably more effective than training the custom CNN from scratch for this dataset.

## Project Structure

```text
Pet_Breed_Classifier/
│
├── data/                         # Local dataset (not committed)
├── exercises/                    # Practice exercises
├── notebooks/                    # Jupyter notebooks
├── experiments/                  # Timestamped experiment snapshots
├── outputs/                      # Model checkpoints (not committed)
│
├── results/
│   ├── resnet18_training_history.csv
│   └── resnet18_evaluation/
│       ├── classification_report.csv
│       ├── confusion_matrix.csv
│       ├── confusion_matrix.png
│       ├── test_metrics.json
│       ├── training_accuracy_curve.png
│       └── training_loss_curve.png
│
├── src/
│   ├── Config.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── app.py
│   ├── resnet_model.py
│   ├── resnet_train.py
│   ├── resnet_evaluate.py
│   └── plot_resnet_history.py
│
├── Dockerfile
├── requirements.txt
├── requirements-docker.txt
├── notes.md
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/rabiaasif294/Pet_Breed_Classifier.git
cd Pet_Breed_Classifier
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows CMD:

```cmd
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Prepare local files

- Place the Oxford-IIIT Pet Dataset in the expected `data/` directory.
- Obtain or train the required model checkpoint.
- Keep model checkpoints in the `outputs/` directory.

Dataset images and model weights are not included in GitHub.

## Training and Evaluation

### Train the custom CNN

```bash
python src/train.py
```

### Evaluate the custom CNN

```bash
python src/evaluate.py
```

### Train ResNet18

```bash
python src/resnet_train.py
```

The best ResNet18 checkpoint is saved as:

```text
outputs/resnet18_best.pth
```

### Evaluate ResNet18

```bash
python src/resnet_evaluate.py
```

Evaluation outputs are saved in:

```text
results/resnet18_evaluation/
```

### Generate ResNet18 training curves

```bash
python src/plot_resnet_history.py
```

The training history is saved in `results/resnet18_training_history.csv`.

## Run the Streamlit Application

From the project root, activate the virtual environment and run:

```cmd
python -m streamlit run src/app.py --server.port 8502
```

Open:

```text
http://localhost:8502
```

The application uses the local dataset and the checkpoint expected by its prediction code.

## Docker Deployment

### 1. Build the Docker image

Run from the project root:

```cmd
docker build -t pet-breed-classifier .
```

### 2. Run the container

On Windows CMD:

```cmd
docker run -d --name pet-breed-app -p 8502:8502 -v "%cd%\data:/app/data:ro" -v "%cd%\outputs:/app/outputs:ro" pet-breed-classifier
```

The dataset and model directories are mounted as read-only volumes. They remain on the host machine and are not embedded in the Docker image.

### 3. Open the application

```text
http://localhost:8502
```

### 4. Useful Docker commands

Check the running container:

```cmd
docker ps
```

View logs:

```cmd
docker logs pet-breed-app
```

Stop the container:

```cmd
docker stop pet-breed-app
```

Remove the container:

```cmd
docker rm pet-breed-app
```

## Important Notes

- The dataset and model checkpoints are stored locally and excluded from GitHub.
- Do not commit virtual environments, dataset images, model weights, or secrets.
- Both models use the same dataset splits for comparison.
- The test set is reserved for final evaluation.
- The ResNet18 checkpoint is saved as `outputs/resnet18_best.pth`.
- The Streamlit application must have its expected checkpoint available.

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Pillow
- Matplotlib
- Scikit-learn
- Streamlit
- Docker
- Git and GitHub

## Repository

[GitHub — Pet_Breed_Classifier](https://github.com/rabiaasif294/Pet_Breed_Classifier)