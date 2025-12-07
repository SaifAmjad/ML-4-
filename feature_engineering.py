from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import PCA
from gensim.models import Word2Vec
import numpy as np

def bow_features(texts):
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(texts)
    return X, vectorizer

def tfidf_features(texts):
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(texts)
    return X, vectorizer

def word2vec_features(tokenized_texts, size=100):
    model = Word2Vec(sentences=tokenized_texts, vector_size=size, window=5, min_count=1)
    vectors = []

    for tokens in tokenized_texts:
        if len(tokens) == 0:
            vectors.append(np.zeros(size))
        else:
            vectors.append(np.mean([model.wv[word] for word in tokens], axis=0))

    return np.array(vectors), model

def apply_pca(X, n_components=50):
    pca = PCA(n_components=n_components)
    X_reduced = pca.fit_transform(X.toarray())
    return X_reduced, pca
