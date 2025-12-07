# main.py

import pandas as pd
from sklearn.model_selection import train_test_split
from preprocessing import preprocess_pipeline
from feature_engineering import tfidf_features
from classical_models import train_decision_tree, train_naive_bayes, train_svm
from rl_sentiment_agent import RLSentimentAgent

df = pd.read_csv("Sentiment-Analysis-Dataset.csv", encoding="latin1")
df = df[["Text", "Sentiment"]]   
print("Loaded:", df.shape)


df["clean_text"] = df["Text"].apply(preprocess_pipeline)


X, vectorizer = tfidf_features(df["clean_text"])
y = df["Sentiment"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


print("\n===== Decision Tree =====")
print(train_decision_tree(X_train, y_train, X_test, y_test)[0])

print("\n===== Naive Bayes =====")
print(train_naive_bayes(X_train, y_train, X_test, y_test)[0])

print("\n===== SVM =====")
print(train_svm(X_train, y_train, X_test, y_test)[0])


print("\n===== Reinforcement Learning Agent (Q-Learning) =====")


states = df["clean_text"].tolist()
labels = df["Sentiment"].tolist()
states_train, states_test, labels_train, labels_test = train_test_split(
    states, labels, test_size=0.2, random_state=42
)


rl_agent = RLSentimentAgent(action_space=["positive", "negative", "neutral"])


rl_agent.train(states_train, labels_train, episodes=5)


accuracy = rl_agent.evaluate(states_test, labels_test)
print(f"RL Agent Test Accuracy: {accuracy:.2f}")
