
import pandas as pd
from sentence_transformers import SentenceTransformer
import umap
import hdbscan
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import warnings

# Suppress some warnings
warnings.filterwarnings('ignore')

def main():
    input_file = "data/classified_sample.xlsx"
    output_file = "data/discovery_sample.xlsx"

    print(f"Loading data from {input_file}...")
    try:
        df = pd.read_excel(input_file)
    except FileNotFoundError:
        print(f"File not found: {input_file}")
        return

    # Combine text fields for embedding
    # We want to capture the full semantic profile
    df['combined_text'] = (
        "Title: " + df['Title'].astype(str) + ". " +
        "Summary: " + df['Summary'].astype(str) + ". " +
        "Themes: " + df['Themes'].astype(str) + ". " +
        "Mood: " + df['Mood'].astype(str)
    )

    print("Generating embeddings (all-MiniLM-L6-v2)...")
    # Load model
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(df['combined_text'].tolist(), show_progress_bar=True)

    print(f"Reducing dimensionality (UMAP)...")
    # UMAP helps HDBSCAN find clusters in lower dimensions
    # For small dataset (71 items), we need small n_neighbors
    umap_reducer = umap.UMAP(
        n_neighbors=5, 
        n_components=5, 
        min_dist=0.0, 
        metric='cosine',
        random_state=42 # For reproducibility
    )
    reduced_embeddings = umap_reducer.fit_transform(embeddings)

    print("Clustering (HDBSCAN)...")
    # HDBSCAN parameters need tuning for small datasets
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=3, # Small clusters allowed for this pilot
        min_samples=2,
        metric='euclidean',
        cluster_selection_method='eom'
    )
    cluster_labels = clusterer.fit_predict(reduced_embeddings)
    
    df['Cluster_ID'] = cluster_labels
    
    num_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    print(f"Found {num_clusters} clusters (excluding noise).")

    # Labelling Clusters using TF-IDF
    print("Generating cluster labels...")
    
    # Store keywords per cluster
    cluster_keywords = {}
    
    unique_clusters = set(cluster_labels)
    if -1 in unique_clusters:
        unique_clusters.remove(-1) # Ignore noise
        cluster_keywords[-1] = "Noise / Outlier"

    for cluster_id in unique_clusters:
        # Get documents in this cluster
        cluster_docs = df[df['Cluster_ID'] == cluster_id]['combined_text'].tolist()
        
        if not cluster_docs:
            continue
            
        # Use TF-IDF to find distinctive words for this cluster
        # We compare this cluster vs. the rest of the corpus (?) 
        # Or just extract top terms from this cluster.
        # Better: Top TF-IDF terms within this cluster's documents
        
        vectorizer = TfidfVectorizer(stop_words='english', max_features=5)
        try:
            tfidf_matrix = vectorizer.fit_transform(cluster_docs)
            feature_names = vectorizer.get_feature_names_out()
            # Sum tfidf scores for each term across docs in cluster
            # (simple average profiling)
            dense = tfidf_matrix.todense()
            avg_tfidf = dense.mean(axis=0)
            
            # Sort by score
            top_indices = np.argsort(np.asarray(avg_tfidf)[0])[::-1]
            top_terms = [feature_names[i] for i in top_indices[:3]] # Top 3 keywords
            
            label = ", ".join(top_terms)
            cluster_keywords[cluster_id] = label
        except ValueError:
            # e.g. empty vocabulary
            cluster_keywords[cluster_id] = "Unknown"

    # Map keywords back to dataframe
    df['Cluster_Keywords'] = df['Cluster_ID'].map(cluster_keywords)
    
    # Save output
    # Select columns to save
    output_columns = [
        'Title', 'Summary', 'Themes', 'Mood', 
        'Predicted_Category', 'Predicted_Category_Description', 'Confidence_Score',
        'Cluster_ID', 'Cluster_Keywords'
    ]
    # Ensure all columns exist
    final_cols = [c for c in output_columns if c in df.columns]
    
    print(f"Saving discovery data to {output_file}...")
    df[final_cols].to_excel(output_file, index=False)
    print("Done!")

if __name__ == "__main__":
    main()
