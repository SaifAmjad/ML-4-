

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

class RLSentimentAgent:

    def __init__(self, action_space=["positive", "negative", "neutral"], lr=0.1, gamma=0.95, epsilon=1.0, epsilon_decay=0.995):
        self.action_space = action_space
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.q_table = {}  
        self.vectorizer = TfidfVectorizer()

   
    def featurize(self, text):
        vec = self.vectorizer.transform([text]).toarray()[0]
        
        return tuple((vec * 100).astype(int))

    
    def choose_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.action_space)  
        q_vals = self.q_table.get(state, np.zeros(len(self.action_space)))
        return self.action_space[np.argmax(q_vals)] 

    def update_q(self, state, action, reward, next_state):
        action_idx = self.action_space.index(action)
        q_vals = self.q_table.get(state, np.zeros(len(self.action_space)))
        q_next = self.q_table.get(next_state, np.zeros(len(self.action_space)))
        q_vals[action_idx] += self.lr * (reward + self.gamma * np.max(q_next) - q_vals[action_idx])
        self.q_table[state] = q_vals
        self.epsilon *= self.epsilon_decay

   
    def train(self, texts, labels, episodes=10):
        self.vectorizer.fit(texts) 
        for ep in range(episodes):
            for text, label in zip(texts, labels):
                state = self.featurize(text)
                action = self.choose_action(state)
                reward = 1 if action == label else -1
                next_state = state  
                self.update_q(state, action, reward, next_state)
            print(f"Episode {ep+1}/{episodes} completed, epsilon={self.epsilon:.3f}")


    def evaluate(self, texts, labels):
        correct = 0
        for text, label in zip(texts, labels):
            state = self.featurize(text)
            action = self.choose_action(state)
            if action == label:
                correct += 1
        accuracy = correct / len(labels)
        return accuracy
