import streamlit as st
from PIL import Image
from src.inference import load_classification_model, predict_classification
import os

st.set_page_config(page_title='SolarGuard', layout='centered')
st.title('SolarGuard - Demo (Synthetic Dataset)')

st.header('Upload Image for Classification')
uploaded = st.file_uploader('Upload a solar panel image', type=['jpg','jpeg','png'])
model_path = st.text_input('Model path', value='models/best_classification.pth')
img_size = st.number_input('Image size', value=128)
device = 'cuda' if False else 'cpu'
st.write('Device (demo):', device)

if uploaded:
    img = Image.open(uploaded).convert('RGB')
    st.image(img, caption='Input Image', use_column_width=True)
    if os.path.exists(model_path):
        model, labels = load_classification_model(model_path, device=device)
        label, prob = predict_classification(model, img, labels, device=device, img_size=img_size)
        st.success(f'Prediction: {label} — {prob*100:.2f}%')
    else:
        st.warning('Model path not found. Train the demo model first by running the training script.')
