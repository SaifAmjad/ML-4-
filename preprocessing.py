

import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk

nltk.download("stopwords")
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)         
    text = re.sub(r"@\w+", "", text)            
    text = re.sub(r"#[A-Za-z0-9]+", "", text)  
    text = re.sub(r"[^a-zA-Z0-9\s:)(;=DPp]", "", text)  
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize(text):
   
    return re.findall(r'\b\w+\b|[:;=][\-]?[)DPp]', text)

def remove_stopwords(tokens):
    return [word for word in tokens if word not in stop_words]

def lemmatize_tokens(tokens):
    return [lemmatizer.lemmatize(word) for word in tokens]

def preprocess_pipeline(text):
    text = clean_text(text)
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    tokens = lemmatize_tokens(tokens)
    return " ".join(tokens)
