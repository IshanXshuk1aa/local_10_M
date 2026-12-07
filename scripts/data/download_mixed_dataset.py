from datasets import load_dataset
import json
import random

def main():
    print("Downloading Code Dataset (CodeAlpaca)...")
    code_dataset = load_dataset("sahil2801/CodeAlpaca-20k", split="train")
    
    print("Downloading General Chat Dataset (Databricks Dolly)...")
    chat_dataset = load_dataset("databricks/databricks-dolly-15k", split="train")
    
    combined_data = []
    
    for row in code_dataset:
        prompt = row["instruction"].strip()
        if "input" in row and row["input"].strip():
            prompt += "\n" + row["input"].strip()
            
        combined_data.append({
            "prompt": prompt,
            "completion": row["output"].strip()
        })
        
    for row in chat_dataset:
        prompt = row["instruction"].strip()
        if "context" in row and row["context"].strip():
            prompt += "\n" + row["context"].strip()
            
        combined_data.append({
            "prompt": prompt,
            "completion": row["response"].strip()
        })

    print(f"Total examples gathered: {len(combined_data)}")
    print("Shuffling and saving to data/train.jsonl and data/validation.jsonl...")
    random.seed(42)
    random.shuffle(combined_data)
    
    train_split = int(len(combined_data) * 0.9)
    train_data = combined_data[:train_split]
    val_data = combined_data[train_split:]
    
    import os
    os.makedirs("data", exist_ok=True)
    
    with open("data/train.jsonl", "w", encoding="utf-8") as f:
        for row in train_data:
            f.write(json.dumps(row) + "\n")
            
    with open("data/validation.jsonl", "w", encoding="utf-8") as f:
        for row in val_data:
            f.write(json.dumps(row) + "\n")
            
    print("Done! The custom Code + Dolly mix dataset is ready.")

if __name__ == "__main__":
    main()
