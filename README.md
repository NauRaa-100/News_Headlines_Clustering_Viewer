
##  News Headlines Clustering — Semi-Structured Dataset

This project performs **unsupervised text clustering** on semi-structured **news headlines** using `MiniBatchKMeans`.
It includes data cleaning, text similarity analysis, sentiment extraction, keyword detection, and cluster visualization (PCA & WordClouds).

You can view the interactive app version on **Hugging Face Spaces**:
[https://huggingface.co/spaces/NauRaa/News_Headlines_Clustering_App](https://huggingface.co/spaces/NauRaa/News_Headlines_Clustering_Viewer)

---

###  Project Overview

| Step                           | Description                                                                                                            |
| ------------------------------ | ---------------------------------------------------------------------------------------------------------------------- |
| **1. Data Loading**            | Reads a semi-structured CSV dataset containing `News Headlines`, `Previous Day Headlines`, `Date`, and `Company Name`. |
| **2. Data Cleaning**           | Removes URLs, punctuation, and special symbols. Extracts company names and relevant keywords.                          |
| **3. Sentiment Analysis**      | Uses **TextBlob** to compute sentiment polarity for each headline.                                                     |
| **4. Word Frequency Analysis** | Displays the top 20 most frequent words using `CountVectorizer`.                                                       |
| **5. Day-to-Day Similarity**   | Computes cosine similarity between each day’s and previous day’s headlines.                                            |
| **6. Keyword Extraction**      | Extracts key terms using **YAKE (Yet Another Keyword Extractor)**.                                                     |
| **7. Time Series Analysis**    | Visualizes daily headline frequency per company.                                                                       |
| **8. Clustering**              | Applies `TF-IDF`, normalization, and **MiniBatchKMeans** with silhouette score evaluation.                             |
| **9. Model Pipeline**          | Saves the trained pipeline as `text_cluster_pipeline.pkl`.                                                             |
| **10. Visualization**          | Generates PCA 2D scatter plot and WordClouds for each cluster.                                                         |

---

###  Key Techniques Used

* **Text Cleaning:** Regular expressions (`re`) for removing noise
* **Vectorization:** TF-IDF and CountVectorizer
* **Unsupervised Clustering:** MiniBatchKMeans (`sklearn.cluster`)
* **Dimensionality Reduction:** PCA (2D visualization)
* **Keyword Extraction:** YAKE library
* **Sentiment Analysis:** TextBlob polarity scoring
* **Visualization:** Matplotlib, Seaborn, WordCloud

---

###  Example Outputs

* **Top Frequent Words**
  Bar chart showing the most used words in the news headlines.

* **PCA Visualization**
  2D scatter plot displaying cluster separation.

* **WordCloud per Cluster**
  Highlighting dominant keywords per group.

---

###  Model Output

After running the script, a cleaned and clustered dataset is saved as:

```bash
clustered_news.csv
```

And the trained text clustering pipeline is exported as:

```bash
text_cluster_pipeline.pkl
```

---

###  Running the Project

####  Clone the repository

```bash
git clone https://github.com/NauRaa-100/News_Headlines_Clustering_Viewer/blob/main/news.py
```

####  Install dependencies

```bash
pip install -r requirements.txt
```

####  Run the clustering script

```bash
python main.py
```

####  (Optional) Launch the Gradio interface

If you have the interactive app (`app.py`):

```bash
python app.py
```

---

###  Folder Structure

```
News_Headlines_Clustering/
│
├── main.py                 # Main clustering script (this file)
├── app.py                  # Optional Gradio interface
├── clustered_news.csv       # Output file with clusters
├── text_cluster_pipeline.pkl # Saved model pipeline
├── requirements.txt
└── README.md
```

---

###  requirements.txt

```text
numpy
pandas
matplotlib
seaborn
scikit-learn
textblob
yake
wordcloud
joblib
gradio
```

---

###  License

This project is available under the **MIT License**.
Feel free to fork, modify, and use it for research or educational purposes.

