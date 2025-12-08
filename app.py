import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="Chest X-Ray Pneumonia Classifier")

model = tf.keras.models.load_model("best_resnet50_model.keras")

st.title("Chest X-Ray Pneumonia Detection")

uploaded = st.file_uploader("Upload Chest X-Ray Image", type=["jpg","jpeg","png"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, use_container_width=True)

    img = img.resize((224,224))
    img_arr = np.array(img) / 255.0
    img_arr = np.expand_dims(img_arr, axis=0)

    pred = model.predict(img_arr)[0][0]
    class_label = "PNEUMONIA" if pred > 0.5 else "NORMAL"

    st.markdown(f"""
    <div style= 'font-size:30px; padding:10px; text-align:center'>
    <b>Prediction Result</b>
    </div>
    """, unsafe_allow_html=True)

    if pred > 0.5:
        confidence = pred
        st.markdown(f"""
        <div style='padding:10px; background-color: ##6BC76B; color:white; text-align:center; border-radius:5px'>
            <h3>{class_label}</h3>
            <p><b>Confidence: {round(confidence*100, 2)}%</b></p>
        </div>
        """, unsafe_allow_html=True)
    else:
        confidence = 1 - pred        
        st.markdown(f"""
        <div style='padding:10px; background-color: #5FB15F; color:white; text-align:center; border-radius:5px'>
            <h3>{class_label}</h3>
            <p><b>Confidence: {round(confidence*100, 2)}%</b></p>
        </div>
        """, unsafe_allow_html=True)

st.markdown("""
<hr>
<div style='text-align:center; color:gray;'>
<h4>Group 7 AOL Deep Learning BINUS University</h4>
<p>
Meghan Hillary Mardjohan - 2702223443<br>
Jason Emanuel Halim - 2702242410<br>
Kayla Aurelia Susanto - 2702241074
</p>
<p style='font-size:14px; color:gray;'>Chest X-Ray Pneumonia Classification Project</p>
</div>
""", unsafe_allow_html=True)