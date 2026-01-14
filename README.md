# Content-NLP-semantic-representation-with-Antigravity-
After developing my own NLP pipeline (see Content-NLP-semantic-representation repo), I was curious to reproduce this project using Antigravity, to test how vibe coding would compare!  

Project overview
This repo implements a 3-step pipeline to (1) enrich programme titles using an LLM, (2) classify enriched programmes into Editorial Categories using zero-shot classification, and (3) discover clusters/themes in the classified set using embeddings + clustering. 


# Pipeline steps

Enrichment (enrichment.py)
Input: data/Sample - films dramas for pilot.xlsx
Output: data/enriched_sample.xlsx
What it does: For each title, calls the OpenAI Chat Completions API and generates JSON fields: Summary, Themes, Mood. If the input has Programme / Series Title instead of Title, it renames it to Title. 
enrichment

Classification (classification.py)
Input: data/enriched_sample.xlsx (from enrichment step)
Categories reference: data/EdCats Drama Films.xlsx
Output: data/classified_sample.xlsx

What it does: Uses Hugging Face zero-shot classification (facebook/bart-large-mnli) to predict a single best-fit category description, then maps that description back to the category code. Produces: Predicted_Category, Predicted_Category_Description, Confidence_Score. 

Discovery / Clustering (discovery.py)
Input: data/classified_sample.xlsx (from classification step)
Output: data/discovery_sample.xlsx
What it does: Builds a combined text representation from Title, Summary, Themes, Mood, generates sentence embeddings (all-MiniLM-L6-v2), reduces dimensionality with UMAP, clusters with HDBSCAN, then creates lightweight cluster labels using TF-IDF keywords. Produces: Cluster_ID, Cluster_Keywords (and preserves classification columns). 

