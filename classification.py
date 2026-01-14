
import pandas as pd
from transformers import pipeline
import torch
from tqdm import tqdm

def main():
    # File paths
    input_file = "data/enriched_sample.xlsx"
    categories_file = "data/EdCats Drama Films.xlsx"
    output_file = "data/classified_sample.xlsx"

    # Load data
    print("Loading data...")
    try:
        df_enriched = pd.read_excel(input_file)
        df_categories = pd.read_excel(categories_file)
    except FileNotFoundError as e:
        print(f"Error loading file: {e}")
        return

    # Prepare categories
    # We will use the Description as the candidate label for the model
    # And map it back to the Category code
    # Clean descriptions: strip whitespace
    df_categories['Category description'] = df_categories['Category description'].astype(str).str.strip()
    
    # Create mapping: Description -> Category Code
    desc_to_code = dict(zip(df_categories['Category description'], df_categories['Category']))
    candidate_labels = list(df_categories['Category description'].unique())
    
    print(f"Loaded {len(candidate_labels)} categories.")

    # Initialize Zero-Shot Classification Pipeline
    # Using 'facebook/bart-large-mnli' which is standard for this
    print("Initializing model (facebook/bart-large-mnli)...")
    device = 0 if torch.cuda.is_available() else -1
    classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device=device)

    results = []

    print("Classifying programmes...")
    for index, row in tqdm(df_enriched.iterrows(), total=len(df_enriched)):
        title = row['Title']
        summary = str(row.get('Summary', ''))
        themes = str(row.get('Themes', ''))
        mood = str(row.get('Mood', ''))

        # Construct sequence to classify
        # Using a rich text representation
        sequence_to_classify = f"Title: {title}. Summary: {summary}. Themes: {themes}. Mood: {mood}."

        try:
            # Run classification
            # multi_label=False because we want the ONE best fit (hierarchical usually implies single primary parent, 
            # though the proposal mentioned multi-label is possible. 
            # For 'Best Edcat category', let's stick to single label for the primary prediction)
            prediction = classifier(sequence_to_classify, candidate_labels, multi_label=False)

            # Get top prediction
            best_label = prediction['labels'][0]
            best_score = prediction['scores'][0]
            
            # Map back to code
            best_code = desc_to_code.get(best_label, "UNKNOWN")

            results.append({
                "Predicted_Category": best_code,
                "Predicted_Category_Description": best_label,
                "Confidence_Score": best_score
            })
        except Exception as e:
            print(f"Error classifying '{title}': {e}")
            results.append({
                "Predicted_Category": "ERROR",
                "Predicted_Category_Description": str(e),
                "Confidence_Score": 0.0
            })

    # Add results to dataframe
    results_df = pd.DataFrame(results)
    final_df = pd.concat([df_enriched, results_df], axis=1)

    print(f"Saving classified data to {output_file}...")
    final_df.to_excel(output_file, index=False)
    print("Done!")

if __name__ == "__main__":
    main()
