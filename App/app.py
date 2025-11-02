import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# === 🧩 Page Setup ===
st.set_page_config(
    page_title="🍎 Fruit Freshness Classifier",
    layout="centered",
    page_icon="🍓",
)

st.title("🍓 Fruit Freshness Classifier")
st.markdown("""
Upload a fruit image (🍓 **Strawberry**, 🍑 **Peach**, or 🍎 **Pomegranate**)  
and let the AI model predict whether it's **Fresh** or **Rotten**!  
This app uses a **Custom Simple CNN Model** trained on fruit freshness data.
""")

# === ⚙️ Load CNN Model ===
@st.cache_resource
def load_cnn_model():
    """Safely load the Simple CNN model from the ../models directory."""
    base_dir = os.path.dirname(__file__)
    model_dir = os.path.join(base_dir, "../models")
    cnn_path = os.path.join(model_dir, "simple_cnn.h5")

    if not os.path.exists(cnn_path):
        st.error("❌ Model file `simple_cnn.h5` not found in /models folder!")
        return None

    try:
        model = tf.keras.models.load_model(cnn_path)
        st.success("Simple CNN model loaded successfully!")
        return model
    except Exception as e:
        st.error(f"⚠️ Failed to load CNN model: {e}")
        return None


cnn_model = load_cnn_model()

# === 🏷️ Class Names ===
class_names = ["Fresh", "Rotten"]

# === 🧠 Preprocessing Function ===
def preprocess_image(image: Image.Image, target_size=(300, 300)):
    """Resize and normalize image for the CNN model."""
    image = image.resize(target_size)
    img_array = tf.keras.preprocessing.image.img_to_array(image)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # Normalize to [0,1]
    return img_array


# === 📤 File Upload ===
uploaded_file = st.file_uploader("📸 Upload a fruit image...", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="🖼️ Uploaded Image", use_container_width=True)

    if cnn_model is None:
        st.error("🚫 Model not loaded properly. Please ensure simple_cnn.h5 exists.")
    else:
        img_array = preprocess_image(image, target_size=(300, 300))

        # === 🔮 Prediction ===
        with st.spinner("🔍 Analyzing image... please wait"):
            preds = cnn_model.predict(img_array)
            pred_class = np.argmax(preds[0])
            confidence = float(preds[0][pred_class])

        # === 📊 Display Results ===
        st.markdown("---")
        st.subheader("🧠 Model Used: Simple CNN")
        st.metric(label="Prediction", value=class_names[pred_class])
        st.progress(confidence)
        st.write(f"**Confidence:** {confidence * 100:.2f}%")

        if class_names[pred_class] == "Fresh":
            st.success("✅ The fruit looks **Fresh** and ready to eat!")
        else:
            st.error("🚫 The fruit seems **Rotten** — handle with care!")

# === 💡 Footer ===
st.markdown("---")
st.caption("👨‍💻 Developed by **Zakaria Said** — HamiSkills Internship Project")
st.caption("🧠 Model: Simple CNN | ⚙️ Framework: TensorFlow | 🌐 Deployed with Streamlit")
