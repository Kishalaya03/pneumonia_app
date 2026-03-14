# 🩺 Pneumonia Detection from Chest X-Ray Images

An AI-powered web application that analyzes chest X-ray images and predicts whether the lungs are **NORMAL** or show signs of **PNEUMONIA** using a deep learning model built on Transfer Learning (ResNet50).

---

## 🚀 Features

- Upload chest X-ray images in `jpg`, `jpeg`, or `png` format
- Deep learning model predicts **Normal** or **Pneumonia**
- Displays prediction confidence score
- Simple and interactive Streamlit web interface
- CNN model based on ResNet50 (Transfer Learning)

---

## 🧠 Model Information

| Property | Detail |
|---|---|
| Model file | `pneumonia_detection_model_v2_corrected.h5` |
| Architecture | CNN based on ResNet50 (Transfer Learning) |
| Classes | `NORMAL`, `PNEUMONIA` |
| Classification threshold | 0.5 (probability score) |
| Input image size | 224 × 224 pixels |

---

## 🖥️ Application Interface

Users can:

1. Upload a chest X-ray image
2. The AI model processes the image
3. The system displays:
   - Predicted diagnosis
   - Confidence score
   - Result message

**Example predictions:**

```
NORMAL    ✅
PNEUMONIA ⚠️
```

---

## 📂 Project Structure

```
Pneumonia-Detection-App/
│
├── app.py                                      # Main Streamlit application
├── pneumonia_detection_model_v2_corrected.h5   # Trained deep learning model
├── README.md                                   # Project documentation
├── requirements.txt                            # Python dependencies
├── logs.txt                                    # Application logs
│
├── src/                                        # Source files
└── public/                                     # Public assets
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/pneumonia-detection-app.git
cd pneumonia-detection-app
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

**Windows:**
```bash
venv\Scripts\activate
```

**Mac/Linux:**
```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install streamlit tensorflow pillow numpy
```

---

## ▶️ Running the Application

```bash
streamlit run app.py
```

The application will be available at:

```
http://localhost:8501
```

---

## 🧪 How It Works

The model processes each uploaded image through the following steps:

1. **Resize** the image to 224 × 224 pixels
2. **Normalize** pixel values
3. **Run inference** using the trained CNN model
4. **Output** a probability score and classify as `NORMAL` or `PNEUMONIA`

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow / Keras | Deep learning framework |
| Streamlit | Web interface |
| NumPy | Numerical operations |
| Pillow | Image processing |
| ResNet50 (Transfer Learning) | Model architecture |

---

## ⚠️ Disclaimer

> This project is intended for **educational and research purposes only**.  
> It should **not** be used for real medical diagnosis.  
> Always consult a qualified medical professional for any healthcare decisions.

---

## 👨‍💻 Author

**Kishalaya Chattopadhyay**  
B.Tech Computer Science Student | Frontend Developer | AI/ML Enthusiast
