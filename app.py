import streamlit as st
import pandas as pd
import time
import json

from io import BytesIO
from collections import Counter
from PIL import Image, UnidentifiedImageError

from backend.model_loader import load_model
from backend.vision_engine import run_vision_task
from utils.visualization import draw_bounding_boxes


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="VisionAI | Image Intelligence",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #e2e8f0;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #f1f5f9;
}

.metric-card {
    background: #172033;
    border: 1px solid #29364d;
    padding: 20px;
    border-radius: 12px;
    margin-bottom: 12px;
}

.metric-title {
    color: #94a3b8;
    font-size: 14px;
}

.metric-value {
    color: #38bdf8;
    font-size: 28px;
    font-weight: bold;
}

.section-box {
    background: #172033;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #29364d;
}

div.stButton > button {
    background-color: #2563eb;
    color: white;
    border: none;
    border-radius: 8px;
    height: 45px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD FLORENCE-2 MODEL
# ==========================================

@st.cache_resource
def get_model():

    model, processor, device = load_model()

    return model, processor, device


# ==========================================
# 4. APPLICATION HEADER
# ==========================================

st.title("👁️ VisionAI")

st.markdown(
    "### Intelligent Image Understanding Platform"
)

st.write(
    "Transform images into meaningful information "
    "using Artificial Intelligence and Computer Vision."
)

st.divider()


# ==========================================
# 5. SIDEBAR
# ==========================================

st.sidebar.title("⚙️ Analysis Settings")

st.sidebar.write("Configure your image analysis.")

task_options = {

    "Object Detection": "<OD>",

    "Text Recognition (OCR)": "<OCR>",

    "Image Captioning": "<CAPTION>"

}

selected_task = st.sidebar.selectbox(
    "Select AI Task",
    list(task_options.keys())
)

task_prompt = task_options[selected_task]


st.sidebar.divider()

st.sidebar.markdown("### About VisionAI")

st.sidebar.write(
    "Powered by Florence-2, a vision-language "
    "model developed for image understanding tasks."
)

st.sidebar.markdown("**Available capabilities:**")

st.sidebar.write("🔍 Object Detection")
st.sidebar.write("📝 Text Recognition")
st.sidebar.write("🖼️ Image Captioning")


# ==========================================
# 6. IMAGE UPLOAD
# ==========================================

st.subheader("📤 Upload Image")

uploaded_file = st.file_uploader(
    "Choose an image to analyse",
    type=["jpg", "jpeg", "png", "webp"]
)


if uploaded_file is not None:

    try:

        image_bytes = uploaded_file.getvalue()

        original_image = Image.open(
            BytesIO(image_bytes)
        )

        image_format = original_image.format

        image = original_image.convert("RGB")

        width, height = image.size

        file_size = len(image_bytes) / (1024 * 1024)

        st.success("Image uploaded successfully!")

        # ==========================================
        # IMAGE INFORMATION
        # ==========================================

        st.subheader("📋 Image Information")

        c1, c2, c3 = st.columns(3)

        c1.metric("Width", f"{width} px")

        c2.metric("Height", f"{height} px")

        c3.metric("File Size", f"{file_size:.2f} MB")

        st.caption(f"Image format: {image_format}")

        # ==========================================
        # IMAGE PREVIEW
        # ==========================================

        st.subheader("🖼️ Original Image")

        st.image(
            image,
            width="stretch"
        )

        st.divider()

        # ==========================================
        # ANALYSE BUTTON
        # ==========================================

        if st.button("🚀 Analyse Image"):

            try:

                with st.spinner("Loading Florence-2..."):

                    model, processor, device = get_model()

                start_time = time.perf_counter()

                with st.spinner(
                    f"Performing {selected_task}..."
                ):

                    results = run_vision_task(
                        model,
                        processor,
                        image,
                        task_prompt
                    )

                processing_time = (
                    time.perf_counter() - start_time
                )

                st.session_state["analysis"] = {

                    "results": results,

                    "task": selected_task,

                    "filename": uploaded_file.name,

                    "processing_time": processing_time

                }

                st.success("Analysis completed successfully!")

            except Exception as e:

                st.error(f"Analysis failed: {str(e)}")


        # ==========================================
        # DISPLAY RESULTS
        # ==========================================

        analysis = st.session_state.get("analysis")

        if (
            analysis is not None
            and analysis["filename"] == uploaded_file.name
            and analysis["task"] == selected_task
        ):

            results = analysis["results"]

            processing_time = analysis["processing_time"]

            st.divider()

            st.header("📊 Analysis Results")

            # ==========================================
            # OBJECT DETECTION
            # ==========================================

            if selected_task == "Object Detection":

                detections = results["<OD>"]

                labels = detections["labels"]

                boxes = detections["bboxes"]

                output_image = draw_bounding_boxes(
                    image,
                    results
                )

                # VISUAL RESULTS

                st.subheader("Detection Visualisation")

                col1, col2 = st.columns(2)

                with col1:

                    st.image(
                        image,
                        caption="Original Image",
                        width="stretch"
                    )

                with col2:

                    st.image(
                        output_image,
                        caption="AI Detected Objects",
                        width="stretch"
                    )

                # METRICS

                object_counts = Counter(labels)

                total_objects = len(labels)

                unique_categories = len(object_counts)

                st.subheader("Detection Statistics")

                m1, m2, m3 = st.columns(3)

                m1.metric(
                    "Total Detections",
                    total_objects
                )

                m2.metric(
                    "Object Categories",
                    unique_categories
                )

                m3.metric(
                    "Processing Time",
                    f"{processing_time:.2f} sec"
                )

                # OBJECT DISTRIBUTION

                st.subheader("Object Distribution")

                chart_data = pd.DataFrame({

                    "Object": list(object_counts.keys()),

                    "Count": list(object_counts.values())

                })

                st.bar_chart(
                    chart_data.set_index("Object")
                )

                # OBJECT SUMMARY

                st.subheader("Object Summary")

                st.dataframe(
                    chart_data,
                    hide_index=True,
                    width="stretch"
                )

                # BOUNDING BOX TABLE

                st.subheader("Bounding Box Coordinates")

                coordinates_df = pd.DataFrame({

                    "Object": labels,

                    "X1": [box[0] for box in boxes],

                    "Y1": [box[1] for box in boxes],

                    "X2": [box[2] for box in boxes],

                    "Y2": [box[3] for box in boxes]

                })

                st.dataframe(
                    coordinates_df,
                    hide_index=True,
                    width="stretch"
                )

                # CSV DOWNLOAD

                csv_data = coordinates_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(

                    label="⬇️ Download Detection Results (CSV)",

                    data=csv_data,

                    file_name="visionai_detections.csv",

                    mime="text/csv"

                )


            # ==========================================
            # OCR RESULTS
            # ==========================================

            elif selected_task == "Text Recognition (OCR)":

                extracted_text = results["<OCR>"]

                st.subheader("📝 Extracted Text")

                st.metric(
                    "Processing Time",
                    f"{processing_time:.2f} sec"
                )

                if extracted_text.strip() == "-":

                    st.info(
                        "No readable text was detected."
                    )

                else:

                    st.text_area(
                        "Recognised Content",
                        extracted_text,
                        height=200
                    )

                    st.download_button(

                        "⬇️ Download Extracted Text",

                        data=extracted_text,

                        file_name="visionai_ocr.txt",

                        mime="text/plain"

                    )


            # ==========================================
            # IMAGE CAPTIONING
            # ==========================================

            elif selected_task == "Image Captioning":

                caption = results["<CAPTION>"]

                st.subheader("🖼️ AI Image Description")

                st.metric(
                    "Processing Time",
                    f"{processing_time:.2f} sec"
                )

                st.info(caption)

                st.download_button(

                    "⬇️ Download Image Description",

                    data=caption,

                    file_name="visionai_caption.txt",

                    mime="text/plain"

                )


            # ==========================================
            # JSON EXPORT
            # ==========================================

            st.divider()

            st.subheader("Export Analysis")

            json_data = json.dumps(
                results,
                indent=4
            )

            st.download_button(

                "⬇️ Download Complete Results (JSON)",

                data=json_data,

                file_name="visionai_results.json",

                mime="application/json"

            )


    except (UnidentifiedImageError, OSError):

        st.error(
            "Invalid or corrupted image. Please upload a valid image."
        )

    except Exception as e:

        st.error(f"Unable to process image: {str(e)}")


else:

    st.info(
        "Upload an image to begin your AI-powered analysis."
    )


# ==========================================
# 7. FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#94a3b8;">

    <h4>👁️ VisionAI</h4>

    Intelligent Image Understanding Platform

    <br><br>

    Powered by Python, Streamlit and Florence-2

    </div>
    """,
    unsafe_allow_html=True
)