# DSA 4060XA: Personalized Gaming Recommender System

**Student:** Yahya Mohamed (Reg No: 669622)  
**Course:** DSA 4060XA — Recommender Systems  
**Project Option:** Option #15 — Gaming Recommender (`steam-200k.csv` / `archive.zip`)

---

## 1. Problem Formulation & Dataset Overview

Video game platforms contain large catalogs and long-tail player behavior where most players interact with only a small fraction of available titles. This project builds and evaluates a personalized **Top-N gaming recommender system** using Steam player interaction logs (`steam-200k.csv` / `archive.zip`), comparing a non-personalized popularity baseline against personalized collaborative filtering and latent factor matrix factorization.

### Dataset Summary (Post-Cleaning)
* **Unique Users:** 12,393
* **Unique Games:** 5,155
* **Cleaned User–Game Interactions:** 128,804
* **Interaction Matrix Sparsity:** 99.80%

> **Note on Data Licensing / Privacy:** Raw dataset files (`steam-200k.csv`, `archive.zip`) are not committed directly to the repository; upload them locally in Colab or via the Streamlit file uploader when running the code.

---

## 2. Repository Structure

```text
DSA4060XA-Gaming-Recommender/
├── README.md
├── requirements.txt
├── src/
│   └── recommender.py
├── app/
│   └── app.py
├── notebooks/
│   └── DSA4060XA_Gaming_Recommender.ipynb
└── images/
