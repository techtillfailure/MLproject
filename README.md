# 🧠 Brain Tumor Segmentation Using U-Net

A deep learning-based medical image segmentation project that uses a **U-Net Convolutional Neural Network (CNN)** to identify and segment suspected tumor regions from brain MRI images.

The project combines image preprocessing, segmentation mask generation, deep learning model training, and a Flask-based web application to visualize segmentation predictions.

---

## 📌 Project Overview

Brain MRI scans contain complex structures that can make identifying abnormal regions challenging.

This project explores the use of deep learning to automate pixel-level segmentation of annotated regions in brain MRI images.

A U-Net architecture is trained using MRI images and their corresponding ground-truth segmentation masks. The trained model is then integrated into a Flask web application, allowing users to upload MRI images and view the predicted segmentation results.

### 🎯 Objectives

- Process and prepare brain MRI images for deep learning.
- Generate binary segmentation masks from JSON annotations.
- Develop a U-Net-based image segmentation model.
- Train and evaluate the model using MRI image data.
- Integrate the trained model into a Flask web application.
- Visualize predicted segmentation masks.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep learning framework |
| Keras | Neural network development |
| U-Net | Image segmentation architecture |
| OpenCV | Image processing and mask generation |
| NumPy | Numerical computations |
| Matplotlib | Image visualization and training graphs |
| Flask | Backend web application |
| HTML | Webpage structure |
| CSS | Webpage styling |
| Google Colab | Model development and training |

---

## 🧠 Model Architecture: U-Net

The project uses U-Net, a convolutional neural network architecture designed for biomedical image segmentation.

U-Net follows an encoder-decoder structure with skip connections.

### Architecture Components

**1. Encoder (Contracting Path)**

- Extracts image features.
- Uses convolutional layers.
- Applies ReLU activation.
- Uses max pooling to reduce spatial dimensions.

**2. Bottleneck**

- Forms the deepest part of the network.
- Captures compressed feature representations.

**3. Decoder (Expanding Path)**

- Reconstructs spatial information.
- Uses transposed convolutions for upsampling.
- Generates the segmentation output.

**4. Skip Connections**

- Transfer feature maps from encoder layers to decoder layers.
- Help preserve spatial information.
- Improve localization of segmented regions.

### Model Configuration

| Parameter | Configuration |
|---|---|
| Architecture | U-Net |
| Input dimensions | 256 × 256 × 3 |
| Output channels | 1 |
| Initial filters | 16 |
| Number of encoder stages | 4 |
| Number of decoder stages | 4 |
| Optimizer | Adam |
| Loss function | Binary Cross-Entropy |
| Activation function | ReLU and Sigmoid |
| Dropout rate | 0.07 |

---

## 📂 Dataset and Preprocessing

The notebook uses a brain MRI dataset organized into three subsets:

- Training
- Validation
- Testing

The dataset contains MRI images and corresponding JSON annotation files.

### Dataset Preparation

**Step 1: Load MRI Images**

MRI images are loaded using OpenCV.

**Step 2: Read JSON Annotations**

JSON annotation files contain polygon coordinates representing the annotated regions.

**Step 3: Generate Segmentation Masks**

OpenCV's `fillPoly()` function is used to convert polygon annotations into binary masks.

- White pixels represent the annotated region.
- Black pixels represent the background.

**Step 4: Resize Images**

All images and masks are resized to 256 × 256 pixels.

**Step 5: Normalize Pixel Values**

Pixel values are divided by 255 to scale them between 0 and 1.

**Step 6: Prepare Model Inputs**

Images and masks are converted into NumPy arrays and prepared for TensorFlow model training.

> Note: The original MRI dataset is not included in this repository. The dataset must be obtained separately and its paths configured before running the training notebook.

---

## ⚙️ Model Training

The U-Net model is implemented using TensorFlow and Keras.

The training process includes:

1. Loading preprocessed MRI images and masks.
2. Building the U-Net architecture.
3. Compiling the model using Adam optimizer.
4. Using Binary Cross-Entropy as the loss function.
5. Training with training and validation datasets.
6. Monitoring model performance.
7. Saving trained model files.

### Training Callbacks

The initial training experiment uses:

- **EarlyStopping:** Stops training when validation loss stops improving.
- **ReduceLROnPlateau:** Reduces the learning rate when validation progress stalls.
- **ModelCheckpoint:** Saves the model with the best monitored validation loss.

A subsequent experiment trains a newly initialized U-Net model with Dice Coefficient and Mean IoU metrics.

---

## 📊 Model Evaluation

The project explores the following evaluation metrics:

### 1. Accuracy

Measures the proportion of correctly classified pixels.

### 2. Dice Similarity Coefficient

Measures the overlap between the predicted segmentation mask and the ground-truth mask.

Formula:

Dice = 2 × Intersection / (Predicted Area + Ground Truth Area)

### 3. Intersection over Union (IoU)

Measures the intersection divided by the union of the predicted and ground-truth masks.

Formula:

IoU = Intersection / Union

These metrics help evaluate the quality of image segmentation.

**Evaluation note:** The notebook's recorded IoU values use raw probability predictions. Proper binary-mask evaluation requires thresholding predictions before calculating conventional binary Dice and IoU scores. Corrected test-set results should be reported after independent evaluation.

---

## 🌐 Flask Web Application

The project includes a Flask-based web interface for performing segmentation on uploaded MRI images.

### Application Workflow

1. User opens the web application.
2. User uploads a brain MRI image.
3. Flask receives and saves the uploaded image.
4. The image is resized and normalized.
5. The trained U-Net model performs inference.
6. The predicted probability mask is generated.
7. A threshold of 0.5 converts the probability map into a binary mask.
8. The original image, predicted mask and segmented image are visualized.
9. The result is displayed on the webpage.

### Application Structure

- `app.py` – Flask backend and model inference.
- `templates/index.html` – MRI image upload interface.
- `templates/result.html` – Segmentation result page.
- `static/css/` – Frontend stylesheets.
- `static/uploads/` – Uploaded MRI images.
- `static/results/` – Generated segmentation visualizations.
- `model/` – Trained U-Net model files.

---

## 📁 Project Structure

```text
Brain-Tumor-Segmentation/
│
├── BrainTumor_segmentation.ipynb
│
├── app.py
│
├── model/
│   ├── final_UNET_Brain_Tumor.keras
│   └── unet_model_best.keras
│
├── templates/
│   ├── index.html
│   └── result.html
│
├── static/
│   ├── css/
│   │   ├── style.css
│   │   └── styles.css
│   │
│   ├── uploads/
│   │
│   └── results/
│
├── requirements.txt
│
└── README.md
```

The original project also contains a saved `.h5` model file and a project report.

---

## 🚀 Installation and Setup

### Prerequisites

- Python 3.10
- pip
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Brain-Tumor-Segmentation.git

cd Brain-Tumor-Segmentation
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Linux / macOS**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

Rename the supplied `requirements.txt.txt` file to `requirements.txt`, then run:

```bash
pip install -r requirements.txt
```

The project dependency versions are:

```text
Flask==2.2.2
tensorflow==2.11.0
numpy==1.23.5
opencv-python==4.7.0.72
matplotlib==3.6.0
gunicorn==20.1.0
```

Python 3.10 is recommended for compatibility with the listed TensorFlow version.

### 4. Verify the Model File

Ensure the trained model exists at:

```text
model/final_UNET_Brain_Tumor.keras
```

The Flask application loads this model when it starts.

### 5. Run the Application

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000/
```

Upload an MRI image to generate the segmentation visualization.

---

## 🧪 Running the Jupyter Notebook

To explore model training and preprocessing:

1. Open `BrainTumor_segmentation.ipynb` in Google Colab or Jupyter Notebook.
2. Obtain the original MRI dataset.
3. Configure the dataset paths in the notebook.
4. Ensure the training, validation and testing directories contain the corresponding images and JSON annotations.
5. Run the notebook cells sequentially.
6. Review the training graphs and segmentation predictions.

The original notebook uses Google Drive paths, so these paths must be updated when running in a different environment.

---

## 🔮 Future Improvements

Potential improvements include:

- Implementing data augmentation.
- Experimenting with Dice Loss and other segmentation loss functions.
- Improving binary segmentation evaluation.
- Testing different U-Net configurations.
- Evaluating the model on independent MRI datasets.
- Improving Flask input validation and error handling.
- Adding unique filenames for concurrent image uploads.
- Improving the user interface.
- Exploring deployment with a production-ready application server.

---

## ⚠️ Limitations and Disclaimer

- The project is an experimental deep learning segmentation prototype.
- Model performance requires further independent validation.
- The implementation has not undergone clinical validation.
- Segmentation predictions should not be interpreted as medical diagnoses.
- The original MRI dataset is not included in the repository.
- The Flask application requires additional security and production-readiness improvements.

**This project is intended for educational and research purposes only. It is not a substitute for professional medical evaluation.**

---

## 👨‍💻 Author

**Rethesh Naik**

GitHub: [Techtillfailure]((https://github.com/techtillfailure))

---

⭐ If you find this project interesting, feel free to explore the repository and its implementation.
