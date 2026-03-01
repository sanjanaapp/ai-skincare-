import streamlit as st
from datasets import load_dataset
from model import build_similarity, recommend

st.set_page_config(page_title="AI Ingredient Recommender")

st.title("🧴 AI Cosmetic Ingredient Recommender")

# Load dataset
ds = load_dataset("yavuzyilmaz/cosmetic-ingredients")
df = ds["train"].to_pandas()

similarity = build_similarity(df)

ingredient = st.selectbox("Choose an ingredient:", df['ingredient'])

if st.button("Find Similar Ingredients"):
    results = recommend(ingredient, df, similarity)
    st.subheader("Similar Ingredients:")
    st.write(results[['ingredient']])