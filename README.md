# Fruit Freshness and Quality Detection

A Python and Streamlit application that inspects fruit images using computer vision and machine-learning components. It estimates fruit identity, visible freshness, surface blemishes, browning, and shape-related quality indicators.

> **Grading note:** The current configuration uses project-defined AGMARK-style grade profiles and references Indian AGMARK/FSSAI terminology. These configurable thresholds should not be described as official certification or as a complete implementation of every commodity-specific legal standard. Verify each fruit's applicable standard before making regulatory claims.

## Features

- Upload a fruit image or capture one using a camera.
- Segment the fruit from its background.
- Calculate colour, browning, contour, solidity, and blemish metrics.
- Use a configured vision API for image-based fruit/freshness analysis.
- Fall back to the local inference pipeline when the API is unavailable and compatible trained weights are installed.
- View inspection history and export it as CSV.
- Run command-line image, webcam, and augmentation demos.

## Project structure

```text
.
├── app.py
├── web_app.py
├── config.py
├── lens_engine.py
├── universal_fruit_detector.py
├── run_demo.py
├── core/
│   ├── classifier.py
│   ├── preprocessor.py
│   ├── color_analyzer.py
│   ├── contour_analyzer.py
│   └── usda_grader.py
├── data/
│   └── augmentor.py
├── edge/
│   ├── stream_processor.py
│   └── export_edge.py
├── tests/
│   └── test_pipeline.py
├── requirements.txt
└── .env.example
```

## Setup

Use Python 3.10 or 3.11 in a virtual environment. TensorFlow and PyTorch are large packages; install them in an environment compatible with your operating system and Python version.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your own API key to the local `.env` file. Never commit `.env` or paste API keys into source code.

### Run the Streamlit application

```bash
streamlit run app.py
```

### Run a static image inspection

```bash
python run_demo.py --image path/to/fruit.jpg --output outputs/inspection.jpg
```

### Run the webcam demo

```bash
python run_demo.py --webcam --camera-id 0
```

### Run tests

```bash
python -m unittest discover -s tests -p "test_*.py"
```

## Vision API configuration

The app supports either OpenRouter or Gemini. Configure one of these in your local `.env` file:

```env
OPENROUTER_API_KEY=your_openrouter_key
# Optional: OPENROUTER_MODEL=google/gemini-2.5-flash

# Or use Gemini instead:
# GEMINI_API_KEY=your_gemini_key
# GEMINI_MODEL=gemini-2.5-flash
```

If both keys are present, OpenRouter is selected first. If the API is unavailable, local inference requires a compatible trained model file under `models/`; without either a working API key or trained weights, prediction cannot run.

## Model files and datasets

Trained weights, datasets, and generated model artifacts are not included in this repository. Place your compatible trained model and its class-label files in the expected local `models/` structure, or configure the model path in the code. The application does not create a random, untrained classifier when model weights are missing. Supply a compatible fruit-specific trained model and evaluate it on a held-out dataset before relying on its predictions.

## Important limitations

- Image-only inspection cannot reliably detect internal damage or microbial contamination.
- Lighting, camera quality, fruit variety, occlusion, and background can affect the measurements.
- The quality thresholds are heuristic project settings, not a legal grading certificate.
- API-based results depend on the selected provider, model, network access, and API quota.
