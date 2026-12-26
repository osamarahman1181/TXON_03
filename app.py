import base64
import io
import os

import easyocr
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image

# Load environment variables from .env (if present)
load_dotenv()

# --- Page Configuration ---
st.set_page_config(
    page_title="TXON Task 03 - Image Description & OCR App",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 Image Description & OCR Reader App")
st.write(
    "Upload an image to extract visible text using **EasyOCR** (free & local) "
    "or generate detailed descriptions using **OpenAI Vision (`gpt-4o-mini`)**."
)


# --- Helper Functions ---
@st.cache_resource
def load_ocr_reader():
    """Load and cache the EasyOCR model so it only initializes once."""
    return easyocr.Reader(["en"], gpu=False)


def run_easyocr(pil_image: Image.Image) -> tuple[str, float]:
    """Extract text from a PIL image using EasyOCR."""
    reader = load_ocr_reader()
    image_np = np.array(pil_image.convert("RGB"))
    results = reader.readtext(image_np, detail=1)

    if not results:
        return "", 0.0

    extracted_lines = [text for (_, text, _) in results]
    avg_confidence = sum(conf for (_, _, conf) in results) / len(results)
    return "\n".join(extracted_lines), avg_confidence


def encode_image_to_base64(pil_image: Image.Image) -> str:
    """Convert a PIL image to a base64-encoded JPEG string for Vision APIs."""
    buffer = io.BytesIO()
    pil_image.convert("RGB").save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def run_vision_api(pil_image: Image.Image, api_key: str, task_type: str) -> str:
    """Send the image to OpenAI gpt-4o-mini for description or OCR."""
    client = OpenAI(api_key=api_key)
    base64_image = encode_image_to_base64(pil_image)

    if task_type == "Describe Image":
        user_prompt = (
            "Provide a clear, plain-text description of this image. "
            "Include the main subject, setting, notable objects, and any context."
        )
    else:
        user_prompt = (
            "Extract all visible text from this image accurately. "
            "Preserve line breaks and structure where possible. "
            "If no text is visible, state that clearly."
        )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": "You are a precise image analysis and OCR assistant.",
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        },
                    },
                ],
            },
        ],
        max_tokens=500,
    )
    return response.choices[0].message.content


# --- Sidebar Controls ---
with st.sidebar:
    st.header("⚙️ Settings")
    engine = st.radio(
        "Choose Processing Engine:",
        options=["EasyOCR (Local & Free)", "OpenAI Vision API (gpt-4o-mini)"],
    )

    vision_task = None
    api_key = os.getenv("OPENAI_API_KEY", "")

    if engine == "OpenAI Vision API (gpt-4o-mini)":
        vision_task = st.selectbox(
            "Vision Task:",
            options=["Describe Image", "Extract Text (AI OCR)"],
        )
        api_key = st.text_input(
            "OpenAI API Key:",
            value=api_key,
            type="password",
            help="Enter your OpenAI API key or set OPENAI_API_KEY in a .env file.",
        )

    st.markdown("---")
    st.caption("TXON AI Engineer Internship — Week 03, Task 03")


# --- Main UI Layout ---
uploaded_file = st.file_uploader(
    "Upload an image (PNG, JPG, JPEG, WEBP)",
    type=["png", "jpg", "jpeg", "webp"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.subheader("🖼️ Image Preview")
        st.image(image, caption=uploaded_file.name, use_container_width=True)
        st.caption(
            f"Format: {image.format} | Dimensions: {image.width} x {image.height} px"
        )

    with col2:
        st.subheader("📄 Output")
        process_btn = st.button("Analyze Image", type="primary", use_container_width=True)

        if process_btn:
            if engine == "EasyOCR (Local & Free)":
                with st.spinner("Loading EasyOCR and reading text..."):
                    extracted_text, confidence = run_easyocr(image)

                if extracted_text:
                    st.success(f"Text extracted! (Avg. confidence: {confidence:.1%})")
                    st.text_area("Extracted Text", extracted_text, height=250)
                    st.download_button(
                        label="⬇️ Download Output (.txt)",
                        data=extracted_text,
                        file_name="ocr_output.txt",
                        mime="text/plain",
                    )
                else:
                    st.warning("No readable text was detected in this image.")

            else:
                if not api_key:
                    st.error("Please enter your OpenAI API key in the sidebar first.")
                else:
                    with st.spinner("Analyzing image with GPT-4o-mini Vision..."):
                        try:
                            output_text = run_vision_api(image, api_key, vision_task)
                            st.success("Analysis complete!")
                            st.text_area("AI Result", output_text, height=250)
                            st.download_button(
                                label="⬇️ Download Output (.txt)",
                                data=output_text,
                                file_name="vision_output.txt",
                                mime="text/plain",
                            )
                        except Exception as e:
                            st.error(f"API Error: {e}")
else:
    st.info("Upload an image above to get started.")