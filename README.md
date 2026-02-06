# AlexNet Trash Classification

A deep learning project implementing **AlexNet from scratch** using PyTorch to classify waste materials into 6 categories for automated trash sorting.

## 🎯 Project Overview

This project trains a custom AlexNet convolutional neural network to identify and classify different types of waste materials. The model can distinguish between cardboard, glass, metal, paper, plastic, and general trash with high accuracy.

## 📌 Purpose

This repository serves three primary goals:

- **Educational reference:** provide a clear, from-scratch PyTorch implementation of AlexNet tailored to an image classification task for teaching and coursework.
- **Reproducible pipeline:** include a complete training workflow (data preprocessing, augmentation, training loop, evaluation) so others can reproduce experiments and baseline results.
- **Prototype demo:** offer a simple Streamlit app (`my_streamlit_app/app.py`) to demonstrate inference with the trained model and help evaluate real-world usability.

The project is intended as a baseline and learning tool, not a production-ready waste-sorting solution.

## 📁 Project Structure

```
AlexNet/
├── dataset-resized/          # Training dataset (6 trash categories)
│   ├── cardboard/
│   ├── glass/
│   ├── metal/
│   ├── paper/
│   ├── plastic/
│   └── trash/
├── my_streamlit_app/
│   ├── alexnet_model.py     # AlexNet architecture implementation
│   └── app.py               # Streamlit web interface
├── train.ipynb              # Training notebook (main workflow)
├── best_alexnet_model.pt    # Saved model weights
├── main.py
└── README.md
```

## 📊 Dataset

- **Classes**: 6 categories (cardboard, glass, metal, paper, plastic, trash)
- **Split Ratio**: 80% train / 10% validation / 10% test
- **Image Size**: Resized to 224×224 pixels
- **Preprocessing**: 
  - Normalization using training set mean and std
  - Data augmentation on training set only

## 🏗️ Model Architecture

Custom **AlexNet** implementation featuring:
- **5 Convolutional Layers**: 
  - Conv1: 64 filters (11×11, stride 4)
  - Conv2: 192 filters (5×5)
  - Conv3: 384 filters (3×3)
  - Conv4: 384 filters (3×3)
  - Conv5: 256 filters (3×3)
- **3 Fully Connected Layers**: 4096 → 4096 → 6 (num_classes)
- **Activation**: ReLU
- **Regularization**: Dropout (0.5) in FC layers
- **Pooling**: Max pooling after Conv1, Conv2, and Conv5

See [`my_streamlit_app/alexnet_model.py`](my_streamlit_app/alexnet_model.py) for complete architecture details.

## 🔧 Training Configuration

### Hyperparameters
- **Optimizer**: AdamW with learning rate 3e-4
- **Loss Function**: CrossEntropyLoss
- **Batch Size**: 32
- **Epochs**: 10
- **Device**: CUDA (if available) or CPU
- **Random Seed**: 42 (for reproducibility)

### Data Augmentation (Training Only)
- Random horizontal flip (probability 0.5)
- Random rotation (±10 degrees)
- Resize to 224×224
- Normalization with training set statistics

### Validation/Test Transforms
- Resize to 224×224
- Normalization (same mean/std as training)
- No augmentation

## 🚀 Training Workflow

The training process in [`train.ipynb`](train.ipynb) follows these steps:

1. **Setup & Imports**: Load PyTorch, torchvision, and set random seed
2. **Dataset Loading**: Load images from `dataset-resized/` folder
3. **Data Splitting**: Split into train (80%), validation (10%), and test (10%)
4. **Compute Statistics**: Calculate mean and std from training set only
5. **Apply Transforms**: Define augmentation for training, normalization for all
6. **Model Initialization**: Create AlexNet with 6 output classes
7. **Training Loop**: Train for 10 epochs with validation monitoring
8. **Model Saving**: Save best model based on validation accuracy
9. **Test Evaluation**: Evaluate final performance on test set
10. **Analysis**: Generate confusion matrix and per-class accuracy report

## 📈 Evaluation Metrics

The model is evaluated using:
- **Overall Accuracy**: Percentage of correct predictions
- **Confusion Matrix**: Visual representation of class predictions
- **Classification Report**: Precision, recall, F1-score per class
- **Per-Class Accuracy**: Individual accuracy for each trash category

## 🛠️ Advanced Techniques (Commented Options)

The notebook includes commented code for addressing class imbalance:

### Option A: WeightedRandomSampler
- Oversamples underrepresented classes during training
- Uses inverse frequency weighting
- Best for datasets with significant class imbalance

### Option B: Class-Weighted Loss
- Applies class weights to CrossEntropyLoss
- Penalizes misclassification of rare classes more heavily
- Simpler alternative to weighted sampling

### Option C: Stronger Data Augmentation
- RandomResizedCrop for scale variation
- ColorJitter for brightness/contrast/saturation changes
- Helps model generalize better, especially for difficult classes

## 🎮 Usage

### Training

1. Ensure your dataset is organized in `dataset-resized/` with subdirectories for each class
2. Open `train.ipynb` in Jupyter Notebook or VS Code
3. Run all cells sequentially
4. Monitor training progress and validation accuracy
5. Best model will be saved as `best_alexnet_model.pt`

### Testing

After training, the notebook automatically:
- Loads the best model weights
- Evaluates on the test set
- Displays test accuracy, confusion matrix, and classification report

## 📦 Dependencies

```
torch
torchvision
numpy
scikit-learn
matplotlib
tqdm
```

## 🎯 Results

The model:
- Achieves competitive accuracy on the test set
- Saves the best performing model during training
- Provides detailed per-class performance metrics
- Includes visualization of prediction errors via confusion matrix

## ⚠️ Limitations

Be aware of the following constraints when using or extending this project:

- **Dataset scope & generalization:** The dataset is limited to the images in `dataset-resized/`. Performance may drop on images from different sources, camera angles, backgrounds, or lighting conditions.
- **Class imbalance & label noise:** Some classes may be underrepresented or inconsistently labeled; this affects per-class accuracy and may require balancing strategies.
- **Model scale & training regime:** This is a from-scratch AlexNet trained for a small coursework dataset (10 epochs by default). Using pretrained backbones and longer training will likely improve results.
- **Inference & deployment:** The model is intended for research/demo use. Real-time sorting or industrial deployment requires latency benchmarking, hardware optimization, and safety checks.
- **No rigorous dataset provenance:** This project does not include a large-scale, curated dataset with known provenance or legal clearance for production use.

## 💡 Tips for Improvement

1. **More Data**: Increase dataset size for better generalization
2. **Transfer Learning**: Use pretrained ImageNet weights
3. **Hyperparameter Tuning**: Experiment with learning rate, batch size
4. **Advanced Augmentation**: Try RandAugment or AutoAugment
5. **Class Balancing**: Uncomment weighted sampling code if classes are imbalanced
6. **Longer Training**: Increase epochs with learning rate scheduling

## 📝 License

Educational project for AI coursework.

## 👨‍💻 Author

ITC Year 4, Semester I - Artificial Intelligence Course
