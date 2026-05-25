import streamlit as st
import httpx
import json
import pandas as pd

API_URL = "http://localhost:8000"

st.title("NLP DE/EN Classifier")

mode = st.radio("Mode", ["Single", "Batch"])

labels_input = st.text_input("Custom Labels (comma-separated)", "positive, negative, support, news")
labels = [label.strip() for label in labels_input.split(",") if label.strip()]

if mode == "Single":
    text_input = st.text_area("Text to classify")
    if st.button("Classify"):
        if not text_input or not labels:
            st.error("Please provide both text and labels.")
        else:
            with st.spinner("Processing..."):
                try:
                    # Detect Language
                    lang_res = httpx.post(f"{API_URL}/detect-language", json={"text": text_input})
                    lang_data = lang_res.json()
                    st.write(f"**Detected Language:** {lang_data['language']} (Confidence: {lang_data['confidence']:.2f})")

                    # Classify
                    class_res = httpx.post(f"{API_URL}/classify", json={"text": text_input, "labels": labels})
                    class_data = class_res.json()

                    st.write(f"**Predicted Label:** {class_data['label']}")
                    st.progress(class_data['score'])
                    st.write(f"Confidence: {class_data['score']:.2f}")
                except Exception as e:
                    st.error(f"Error connecting to API: {e}")

elif mode == "Batch":
    st.write("Upload a JSON file or paste JSON array of strings.")
    batch_json = st.text_area("JSON Array of texts", '["Das ist großartig", "This is terrible"]')

    if st.button("Classify Batch"):
        if not labels:
            st.error("Please provide labels.")
        else:
            try:
                texts = json.loads(batch_json)
                if not isinstance(texts, list):
                    st.error("Please provide a valid JSON array of strings.")
                else:
                    with st.spinner("Processing batch..."):
                        try:
                            batch_res = httpx.post(f"{API_URL}/classify/batch", json={"texts": texts, "labels": labels})
                            batch_data = batch_res.json()

                            df = pd.DataFrame(batch_data)
                            st.dataframe(df)
                        except Exception as e:
                            st.error(f"Error connecting to API: {e}")
            except json.JSONDecodeError:
                st.error("Invalid JSON format.")
