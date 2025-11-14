# app.py
import streamlit as st
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import textwrap

st.set_page_config(page_title="Recomendador de libros - Matemáticas", layout="centered")

@st.cache_resource(ttl=60*60*24)
def load_model():
    return SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

@st.cache_data
def load_data():
    df = pd.read_csv("data/books.csv", sep=";")
    # aseguramos columna 'text' para embeddings
    if "text" not in df.columns:
        df["text"] = df["Abstract"].fillna("") + " " + df["Description"].fillna("")
    return df

@st.cache_data
def load_embeddings():
    return np.load("data/book_embeddings.npy")

model = load_model()
df = load_data()
embeddings = load_embeddings()

st.title("Recomendador de libros de Matemáticas")
st.markdown("Daniel Santiago Carreño Briceño")
st.subheader("Escribe la tematica que te interesa")

# Opciones de UI
col1, col2 = st.columns([3,1])
with col1:
    query = st.text_input("Describe lo que buscas:", placeholder="Ejemplo: 'álgebra lineal intuitiva para principiantes'")

with col2:
    top_k = st.selectbox("Nº resultados", [5, 10, 15, 20], index=0)

lang_filter = st.multiselect("Filtrar por idioma (opcional)", options=sorted(df["Language"].dropna().unique()), help="Deja vacío para no filtrar")

# Recomendación
def search_recommendations(query, k=5, language=None):
    q_emb = model.encode([query], convert_to_numpy=True)
    # Similaridad coseno
    sims = cosine_similarity(q_emb, embeddings)[0]
    idx_sorted = np.argsort(sims)[::-1]  # descendente
    if language:
        mask = df["Language"].isin(language)
        filtered_idx = [i for i in idx_sorted if mask.iloc[i]]
        idx = filtered_idx[:k]
    else:
        idx = idx_sorted[:k]
    results = []
    for i in idx:
        row = df.iloc[i]
        results.append({
            "score": float(sims[i]),
            "BookName": row.get("BookName", ""),
            "Author": row.get("Author", ""),
            "Year": row.get("Year", ""),
            "Pages": row.get("Pages", ""),
            "Language": row.get("Language", ""),
            "Description": row.get("Description", ""),
            "Abstract": row.get("Abstract", "")
        })
    return results

if st.button("Buscar") and query.strip():
    with st.spinner("Buscando..."):
        results = search_recommendations(query, k=top_k, language=lang_filter if lang_filter else None)
    if not results:
        st.info("No se encontraron resultados.")
    else:
        for r in results:
            st.markdown(f"### {r['BookName']} — {r['Author']} ({r.get('Year','')})")
            st.caption(f"Idioma: {r.get('Language','')} • Páginas: {r.get('Pages','')} • Similaridad Coseno: {r['score']:.3f}")
            desc = r.get("Abstract") or r.get("Description") or ""
            st.write(textwrap.shorten(desc, width=600, placeholder="..."))
            st.divider()

#mostrar algunos libros destacados al cargar sin buscar
if not query:
    st.subheader("Libros destacados")
    sample = df.sample(6, random_state=42).head(6)
    for _, row in sample.iterrows():
        st.write(f"**{row['BookName']}** — {row.get('Author','')} ({row.get('Year','')})")
