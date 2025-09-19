import streamlit as st
from ultralytics import YOLO
from PIL import Image

# Load YOLOv8 model
model = YOLO("yolov8s.pt")

# Sidebar design
st.sidebar.header("🔍 Object Detection")
uploaded_file = st.sidebar.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

# Main title
st.markdown("<h1 style='text-align: center; color: #FF4B4B;'>YOLOv8 Object Detection</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Upload an image from the sidebar to see detection results.</p>", unsafe_allow_html=True)

if uploaded_file is not None:
    file_path = "uploaded_image.jpg"
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Run detection
    results = model(file_path)

    # Layout with columns
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📷 Original Image")
        st.image(Image.open(file_path), caption="Uploaded", use_container_width=True)

    with col2:
        st.subheader("✅ Detection Result")
        for r in results:
            annotated_img = r.plot()
            st.image(annotated_img, caption="Detected Objects", use_container_width=True)

    # Expanders for recognized details
    with st.expander("🔖 Recognized Objects"):
        labels = results[0].boxes.cls.cpu().numpy()
        names = [model.names[int(i)] for i in labels]
        st.write(", ".join(names) if names else "No objects detected.")

    with st.expander("📊 Confidence Scores"):
        confidences = results[0].boxes.conf.cpu().numpy()
        for obj, conf in zip(names, confidences):
            st.write(f"{obj}: {conf:.2f}")
