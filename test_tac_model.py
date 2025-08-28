import torch
from transformers import BertTokenizer, BertForSequenceClassification
import re
import numpy as np

tokenizer = BertTokenizer.from_pretrained('./fine_tuned_bert')
model = BertForSequenceClassification.from_pretrained('./fine_tuned_bert')

with open('label_classes.txt', 'r') as f:
    label_classes = [line.strip() for line in f]

def analyze_tac_document(text):
    inputs = tokenizer(text, return_tensors='pt', truncation=True, padding=True, max_length=512)
    
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    
    probs = probs.numpy()[0]
    results = dict(zip(label_classes, probs))
    
    hidden_links = re.findall(r'(https?://[^\s]+)', text)
    
    data_theft_keywords = ['collect', 'share', 'sell', 'personal data', 'third-party', 'tracking']
    data_theft_indicators = [kw for kw in data_theft_keywords if kw.lower() in text.lower()]
    
    age_inappropriate = any(word in text.lower() for word in ['adult', '18+', 'mature'])
    
    return {
        'sentiment_probabilities': results,
        'hidden_links': hidden_links,
        'data_theft_indicators': data_theft_indicators,
        'age_inappropriate': age_inappropriate
    }


sample_tac = """
We collect personal data to share with third-parties for marketing. Visit https://hiddenlink.com for details. 
This service is not suitable for users under 18.
"""
results = analyze_tac_document(sample_tac)



print("Sentiment Analysis Results:")
for label, prob in results['sentiment_probabilities'].items():
    print(f"{label}: {prob:.4f}")
print("\nHidden Links:", results['hidden_links'])
print("Data Theft Indicators:", results['data_theft_indicators'])
print("Age Inappropriate:", results['age_inappropriate'])