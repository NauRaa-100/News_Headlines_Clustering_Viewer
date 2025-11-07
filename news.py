"""
Semi-Structured Dataset (News Headlines)
MiniBatchKMeans Clustering Only
"""

# =========================================
# Import Libraries
# =========================================
import numpy as np
import pandas as pd 
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import Normalizer
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score
from textblob import TextBlob
import yake
from sklearn.pipeline import Pipeline
import joblib
from wordcloud import WordCloud

# =========================================
# Read CSV File
# =========================================
try:
    df_ = pd.read_csv(r'E:\Rev-DataScience\AI-ML\semi-structured\news.csv', encoding='utf-8')
except UnicodeDecodeError:
    df_ = pd.read_csv(r'E:\Rev-DataScience\AI-ML\semi-structured\news.csv', encoding='latin')

# Fill missing values
for col in df_.columns:
    df_[col] = df_[col].fillna(df_[col].mode()[0])

# =========================================
# Cleaning Functions
# =========================================
def clean_headline(text):
    if not isinstance(text, str):
        return text
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'[\[\(].*?[\]\)]', '', text)
    text = text.replace('“', '').replace('”', '').replace("'", "").replace('`', '')
    text = re.sub(r'^[\w\s]+[:\-]\s*', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text 

def extracting_c(company):
    if not isinstance(company, str):
        return company
    company = re.findall(r'^[A-Z][a-z]+', company)
    return company

def extracting_k(keywords):
    if not isinstance(keywords, str):
        return keywords
    keywords = re.findall(r'\b(AI|OpenAI|Apple|Microsoft|Amazon)\b', keywords, re.IGNORECASE)
    return keywords

# =========================================
# Apply Cleaning
# =========================================
df_['cleaned_News_Headlines'] = df_['News Headlines'].apply(clean_headline)
df_['cleaned_Previous_Day_Headlines'] = df_['Previous Day Headlines'].apply(clean_headline)
df_['Company'] = df_['cleaned_News_Headlines'].apply(extracting_c)
df_['Keywords'] = df_['cleaned_News_Headlines'].apply(extracting_k)

df = df_.copy().drop(['News Headlines','Previous Day Headlines'], axis=1)

# =========================================
# Sentiment Analysis
# =========================================
df['Sentiment'] = df['cleaned_News_Headlines'].apply(lambda x: TextBlob(x).sentiment.polarity)
positive_df = df[df['Sentiment'] > 0]
negative_df = df[df['Sentiment'] < 0]

# =========================================
# Word Frequency Visualization
# =========================================
vectorizer = CountVectorizer(stop_words='english', max_features=20)
X_counts = vectorizer.fit_transform(df['cleaned_News_Headlines'])
word_freq = dict(zip(vectorizer.get_feature_names_out(), X_counts.sum(axis=0).tolist()[0]))

plt.barh(list(word_freq.keys()), list(word_freq.values()))
plt.title("Top 20 Frequent Words in Headlines")
plt.show()

# =========================================
# Day-to-Day Similarity
# =========================================
tfidf = TfidfVectorizer(stop_words='english')
similarity_scores = []
for i in range(len(df)):
    h1 = df['cleaned_News_Headlines'][i]
    h2 = df['cleaned_Previous_Day_Headlines'][i]
    sim = cosine_similarity(tfidf.fit_transform([h1, h2]))[0, 1]
    similarity_scores.append(sim)

df['Day_to_Day_Similarity'] = similarity_scores

# =========================================
# Keyword Extraction with YAKE
# =========================================
kw_extractor = yake.KeywordExtractor()
df['Keywords_Extracted'] = df['cleaned_News_Headlines'].apply(
    lambda x: [kw[0] for kw in kw_extractor.extract_keywords(x)]
)

# =========================================
# Time Analysis
# =========================================
df['Date'] = pd.to_datetime(df['Date'])
daily_count = df.groupby(['Company Name', 'Date']).size().unstack(0)
daily_count.plot(figsize=(15,6))
plt.title("Daily News Count per Company")
plt.show()

# =========================================
# TF-IDF + MiniBatchKMeans Clustering
# =========================================
df['All_Headlines'] = df['cleaned_News_Headlines'] + " " + df['cleaned_Previous_Day_Headlines']
tfidf = TfidfVectorizer(stop_words='english', max_features=1000)
X = tfidf.fit_transform(df['All_Headlines']).toarray()
X = Normalizer().fit_transform(X)

for n in [3, 5, 7, 8]:
    model = MiniBatchKMeans(n_clusters=n, random_state=42)
    labels = model.fit_predict(X)
    score = silhouette_score(X, labels)
    print(f"n={n} | silhouette score = {score:.3f}")

final_model = MiniBatchKMeans(n_clusters=8, random_state=42)
df['Cluster'] = final_model.fit_predict(X)

pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', max_features=1000)),
    ('norm', Normalizer()),
    ('kmeans', MiniBatchKMeans(n_clusters=8, random_state=42))
])
pipeline.fit(df['All_Headlines'])
joblib.dump(pipeline, 'text_cluster_pipeline.pkl')
print(" Model saved: text_cluster_pipeline.pkl")

# =========================================
# PCA Visualization
# =========================================
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X)

plt.figure(figsize=(8,6))
plt.scatter(X_pca[:,0], X_pca[:,1], c=df['Cluster'], cmap='viridis', s=40)
plt.title("Clusters Visualization (PCA 2D)")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.show()

# =========================================
# WordCloud per Cluster
# =========================================
for i in sorted(df['Cluster'].unique()):
    text = " ".join(df[df['Cluster']==i]['All_Headlines'].astype(str))
    if not text.strip():
        continue
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
    plt.figure(figsize=(10,5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title(f"Cluster {i}")
    plt.show()

df.to_csv("clustered_news.csv", index=False)
