import streamlit as st
import requests

st.title ('Image')
file = st.file_uploader('Загрузите файл', type=['png','jpg','jpeg'])
if file:
    st.image(file,caption = 'Загрузите изображение',width = 400)
    if st.button('Predict'):
        response = requests.post(
            'http://127.0.0.1:8001/predict',
            files={"file":(file.name,file.getvalue(),file.type)},
        )
        if response.ok:
            result = response.json()
            st.success(f"Класс: {result['class_name']}")
        else:
            st.error(response.text)