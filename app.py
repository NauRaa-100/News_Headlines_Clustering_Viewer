import gradio as gr
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# ========== Load Processed Data ==========

df = pd.read_csv("clustered_news.csv")

# ========== Define Function for Display ==========
def show_cluster(cluster_number):

    if cluster_number not in df['Cluster'].unique():
        return f"No cluster {cluster_number} found.", None

    text = " ".join(df[df['Cluster'] == cluster_number]['All_Headlines'].astype(str))

    if not text.strip():
        return f"No text data in cluster {cluster_number}.", None

    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
    plt.figure(figsize=(8, 4))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title(f"Cluster {cluster_number}")
    plt.tight_layout()

    return f"Cluster {cluster_number} Headlines Visualization", plt

# ========== Build Gradio Interface ==========
demo = gr.Interface(
    fn=show_cluster,
    inputs=gr.Number(label="Enter Cluster Number", value=0, precision=0),
    outputs=[gr.Text(label="Cluster Info"), gr.Plot(label="WordCloud")],
    title="📰 News Headlines Clustering Viewer",
    description="Enter a cluster number [from 0 to 6] to visualize the WordCloud of its headlines."
)

if __name__ == "__main__":
    demo.launch()
