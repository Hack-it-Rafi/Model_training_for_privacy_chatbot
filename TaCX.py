import pandas as pd
import torch
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import numpy as np
from torch.utils.data import Dataset
import re
import warnings
warnings.filterwarnings('ignore')

# Custom Dataset Class for TaC Data
class TacDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

    def __len__(self):
        return len(self.labels)

# Load your custom dataset (replace 'your_dataset.csv' with your dataset path)
df = pd.read_csv('your_dataset.csv')

# Assume dataset has 'text' column for TaC excerpts and 'label' column (e.g., 'appropriate', 'data_theft')
# Encode labels
label_encoder = LabelEncoder()
df['label_encoded'] = label_encoder.fit_transform(df['label'])

# Split data into train and validation sets
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df['text'].tolist(),
    df['label_encoded'].tolist(),
    test_size=0.2,
    random_state=42
)

# Load tokenizer
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# Tokenize data
train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=512)
val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=512)

# Create datasets
train_dataset = TacDataset(train_encodings, train_labels)
val_dataset = TacDataset(val_encodings, val_labels)

# Load pre-trained BERT model
model = BertForSequenceClassification.from_pretrained(
    'bert-base-uncased',
    num_labels=len(label_encoder.classes_)
)

# Define training arguments
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    warmup_steps=500,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=10,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
)

# Initialize trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
)

# Train the model
trainer.train()

# Save the model and tokenizer
model.save_pretrained('./fine_tuned_bert')
tokenizer.save_pretrained('./fine_tuned_bert')

# Function to analyze TaC document
def analyze_tac_document(text):
    # Tokenize input text
    inputs = tokenizer(text, return_tensors='pt', truncation=True, padding=True, max_length=512)
    
    # Get model predictions
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    
    # Get probabilities for each class
    probs = probs.numpy()[0]
    results = dict(zip(label_encoder.classes_, probs))
    
    # Check for hidden links (simple regex for URLs)
    hidden_links = re.findall(r'(https?://[^\s]+)', text)
    
    # Check for data theft indicators (keywords)
    data_theft_keywords = ['collect', 'share', 'sell', 'personal data', 'third-party', 'tracking']
    data_theft_indicators = [kw for kw in data_theft_keywords if kw.lower() in text.lower()]
    
    # Check age appropriateness (simple keyword check, customize as needed)
    age_inappropriate = any(word in text.lower() for word in ['adult', '18+', 'mature'])
    
    return {
        'sentiment_probabilities': results,
        'hidden_links': hidden_links,
        'data_theft_indicators': data_theft_indicators,
        'age_inappropriate': age_inappropriate
    }

# Example usage with a TaC document (replace with your TaC text)
sample_tac = """
We collect personal data to share with third-parties for marketing. Visit https://hiddenlink.com for details. 
This service is not suitable for users under 18.
"""
results = analyze_tac_document(sample_tac)

# Print results
print("Sentiment Analysis Results:")
for label, prob in results['sentiment_probabilities'].items():
    print(f"{label}: {prob:.4f}")
print("\nHidden Links:", results['hidden_links'])
print("Data Theft Indicators:", results['data_theft_indicators'])
print("Age Inappropriate:", results['age_inappropriate'])