# TXON_03 — Image Description & OCR Reader App

Week 03, Task 03 for the TXON AI Engineer Internship. A Streamlit web application that accepts image uploads, extracts visible text locally using EasyOCR, and optionally generates plain-text descriptions or AI OCR using OpenAI's `gpt-4o-mini` Vision API.

## Features

- Interactive web interface for uploading and previewing PNG, JPG, JPEG, and WEBP images
- Local OCR text extraction with EasyOCR and average confidence score reporting
- Optional AI image description and OCR via OpenAI `gpt-4o-mini`
- One-click `.txt` download for extracted results

## Tech Stack

- Python (3.12 recommended on Windows)
- Streamlit
- EasyOCR
- Pillow (PIL)
- NumPy
- OpenAI API (`gpt-4o-mini`, optional)

## Setup & Installation

> **Note:** On Windows, Python 3.12 is recommended so `easyocr` and `scikit-image` install from prebuilt wheels.

1. Clone this repository:
   ```bash
   git clone [https://github.com/your-username/TXON_03.git](https://github.com/your-username/TXON_03.git)
   cd TXON_03
   ```
2. Create and activate a virtual environment:
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
4. _(Optional)_ To use OpenAI Vision mode, add your API key in the sidebar or store it in a `.env` file:
   ```env
   OPENAI_API_KEY=your_api_key_here
   ```
5. Run the app:
   ```bash
   python -m streamlit run app.py
   ```
