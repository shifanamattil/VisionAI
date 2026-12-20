# VisionAI – AI-Powered Computer Vision Application

VisionAI is an intelligent computer vision application built using Python, Streamlit, and Microsoft's Florence-2 vision-language model. It enables users to analyze images through multiple AI-powered tasks, including object detection, optical character recognition (OCR), and image captioning.

The application provides an interactive interface for uploading images, processing them using a pretrained vision model, and visualizing the results with bounding boxes, structured data, and downloadable reports.

## Features

### 1. Object Detection
- Identifies multiple objects present in an image.
- Detects object locations using bounding box coordinates.
- Displays detected objects with visual bounding-box annotations.
- Provides a summary of detected object categories and their distribution.

### 2. Optical Character Recognition (OCR)
- Extracts readable text from uploaded images.
- Processes image content using Florence-2's OCR capabilities.
- Allows extracted text to be downloaded.

### 3. Image Captioning
- Generates natural-language descriptions of uploaded images.
- Provides contextual information about the visual content.
- Supports automated image understanding.

### 4. Interactive Dashboard
- User-friendly Streamlit interface.
- Supports JPG, JPEG, PNG, and WEBP image formats.
- Displays image metadata, including dimensions, format, and file size.
- Shows processing time and analysis results.
- Visualizes object detection statistics.

### 5. Export and Download
- Download object detection results as CSV files.
- Export analysis results in JSON format.
- Download generated captions and extracted text.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Florence-2 | Vision-language model |
| PyTorch | Deep learning framework |
| Hugging Face Transformers | Model integration |
| Pillow (PIL) | Image processing |
| Pandas | Structured data handling |
| Matplotlib | Data visualization |

## Model

**Model:** Florence-2-base  
**Provider:** Microsoft / Florence Community  
**Model ID:** `florence-community/Florence-2-base`

Florence-2 is a vision-language model designed to perform different computer vision tasks through task-specific prompts. VisionAI uses the following capabilities:

- `<OD>` – Object Detection
- `<OCR>` – Optical Character Recognition
- `<CAPTION>` – Image Captioning

## Project Structure

```text
VisionAI/
│
├── app.py
├── requirements.txt
├── README.md
├── download_image.py
│
├── backend/
│   ├── __init__.py
│   ├── image_processor.py
│   ├── model_loader.py
│   └── vision_engine.py
│
├── utils/
│   ├── __init__.py
│   └── visualization.py
│
├── assets/
│   ├── car.jpg
│   └── detected_car.jpg
│
├── test_detection.py
├── test_environment.py
├── test_model.py
├── test_multitask.py
└── test_visualization.py
```

## Installation and Setup

### Prerequisites

- Python 3.10 or later
- Git
- Internet connection for downloading the pretrained model

### 1. Clone the Repository

```bash
git clone https://github.com/shifanamattil/VisionAI.git
cd VisionAI
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

The pretrained Florence-2 model will be downloaded when it is first loaded.

## How to Use

1. Launch the VisionAI application.
2. Upload an image in a supported format.
3. Select the required computer vision task:
   - Object Detection
   - OCR
   - Image Captioning
4. Start the image analysis.
5. View the generated results and visualizations.
6. Download the results in the available formats.

## Current Limitations

- Model inference may take longer on CPU-based systems.
- Detection accuracy depends on image quality and model capabilities.
- OCR performance may vary depending on text clarity, orientation, and image resolution.
- The application currently uses a pretrained model without task-specific fine-tuning.

## Future Enhancements

- Real-time object detection through a webcam.
- Support for video analysis.
- Integration of additional vision-language models.
- Improved object detection and classification.
- GPU acceleration for faster inference.
- Deployment as a publicly accessible web application.

## Author

**Shifana Mattil**  
M.Tech – Data Science and Analytics  
Cochin University of Science and Technology (CUSAT)

GitHub: [shifanamattil](https://github.com/shifanamattil)

---

*VisionAI demonstrates the practical application of modern vision-language models for intelligent image understanding and computer vision automation.*





| File | Responsibility |
|---|---|
| app.py | Main Streamlit frontend |
| model_loader.py | Load Florence-2 |
| vision_engine.py | Run AI tasks |
| image_processor.py | Prepare uploaded images |
| visualization.py | Draw bounding boxes |
| requirements.txt | Store project dependencies |
| README.md | Project documentation |
