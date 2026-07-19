# CODTECH-INTERNSHIP-2026
# Movie Genre Classification

**Internship Project**  
**Intern ID:** CITS2751

## 📌 Overview
A multi-label text classification project that predicts a movie's genre(s) from its plot summary, using the TMDB 5000 Movie Dataset.

## 📊 Dataset
- Source: [TMDB 5000 Movie Dataset (Kaggle)](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)
- Features used: `overview` (plot summary)
- Target: `genres` (multi-label — a movie can belong to multiple genres)

## 🛠️ Tech Stack
- Python, Pandas, NumPy
- Scikit-learn (TF-IDF, OneVsRestClassifier, Logistic Regression)
- Matplotlib, Seaborn (visualizations)

## 🔍 Approach
1. Parsed and cleaned genre labels; restricted to top 15 most frequent genres
2. Cleaned plot summary text (lowercased, removed punctuation)
3. Encoded genres using `MultiLabelBinarizer`
4. Vectorized text using TF-IDF (5000 features)
5. Trained a `OneVsRestClassifier` wrapping Logistic Regression
6. Evaluated using F1 score (micro & macro) and Hamming Loss

## 📈 Results
- F1 Score (micro): _add your value_
- F1 Score (macro): _add your value_
- Hamming Loss: _add your value_

(See notebook for full classification report and per-genre F1 visualization.)

## 🚀 How to Run
1. Open `Movie_Genre_Classification.ipynb` in Google Colab
2. Upload your `kaggle.json` API key when prompted
3. Run all cells sequentially

## 📷 Sample Visualizations
- Genre frequency distribution
- Word count distribution of plot summaries
- Per-genre F1 score comparison

## 🙌 Acknowledgements
Dataset provided by TMDB via Kaggle.
