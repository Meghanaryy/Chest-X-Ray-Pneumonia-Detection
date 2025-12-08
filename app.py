import streamlit as st
import tensorflow as tf
import numpy as np

from tensorflow.keras.preprocessing import image
from PIL import Image

model = tf.keras.models.load_model('chest_xray_model.h5')

CLASS_NAMES = ['NORMAL', 'PNEUMONIA']

st.title("CHEST X-RAY PNEUMONIA DETECTION")

uploaded_file = st.file_uploader('Upload a Chest X-ray Image', type=['jpg', 'jpeg', 'png'])
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    image = image.resize((150, 150))
    image_array = np.array(image)/255
    image_array = np.expand_dims(image_array, axis=0)

    prediction = model.predict(image_array)
    class_label = "PNEUMONIA" if prediction[0][0] > 0.5 else "NORMAL"

    st.markdown(f'### Prediction: {class_label}')
    st.markdown(f'**Accuracy:** {prediction[0][0]*100:.2f}%')

st.markdown("""
<hr>
<div style='text-align: center; color: gray;'>
    <h4>Group AOL Deep Learning BINUS University:</h4>
    <p>Meghan Hillary Mardjohan - 2702223443<br>
    Jason Emanuel Halim - 2702242410<br>
    Kayla Aurelia Susanto - 2702241074</p>
    <p style='font-size:14px;'>Bina Nusantara University<br>Chest X-Ray Pneumonia Classification Project</p>
</div>
""", unsafe_allow_html=True)

