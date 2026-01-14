
import os
import pandas as pd
from openai import OpenAI
import json

# Initialize OpenAI client
client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY"),
)

def enrich_title(title):
    """
    Enriches a programme title with Summary, Core Themes, and Mood/Tone using LLM.
    """
    prompt = f"""Given the programme title "{title}", generate a detailed description including:
1. Summary
2. Core Themes (e.g., family trauma, corporate greed)
3. Mood/Tone (e.g., claustrophobic, witty)

Return the output in JSON format with keys: "Summary", "Themes", "Mood".
"""
    try:
        response = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            model="gpt-4o",
            response_format={ "type": "json_object" },
        )
        content = response.choices[0].message.content
        return json.loads(content)
    except Exception as e:
        print(f"Error enriching '{title}': {e}")
        return {"Summary": "Error", "Themes": "Error", "Mood": "Error"}

def main():
    input_file = "data/Sample - films dramas for pilot.xlsx"
    output_file = "data/enriched_sample.xlsx"

    print(f"Loading data from {input_file}...")
    try:
        df = pd.read_excel(input_file)
    except FileNotFoundError:
        print(f"File not found: {input_file}")
        return

    # Check if 'Title' column exists
    if 'Title' not in df.columns:
        if 'Programme / Series Title' in df.columns:
            df.rename(columns={'Programme / Series Title': 'Title'}, inplace=True)
        else:
            print(f"Columns found: {df.columns}")
            return

    print("Enriching titles...")
    # Apply enrichment to a small sample first for testing (e.g., first 5 rows)
    # in production we would run all, but let's do all for the sample file since it's likely small
    
    enrichment_results = []
    
    # Iterate over the DataFrame
    for index, row in df.iterrows():
        title = row['Title']
        print(f"Processing: {title}")
        enriched_data = enrich_title(title)
        enrichment_results.append(enriched_data)

    # Create new DataFrame from results
    enrichment_df = pd.DataFrame(enrichment_results)
    
    # Concatenate with original data
    result_df = pd.concat([df, enrichment_df], axis=1)

    print(f"Saving enriched data to {output_file}...")
    result_df.to_excel(output_file, index=False)
    print("Done!")

if __name__ == "__main__":
    main()
