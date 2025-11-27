"""Implementation of Naive Bayes classifier."""
from collections import defaultdict
from math import log, exp
import re
from typing import Dict, Set, Iterable

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

def tokenize(message: str) -> Set[str]:
    """Return the set ofwords presents in the message."""
    message = message.lower() # convert to lowercase
    all_words = re.findall("[a-z0-9']+", message) # extract the words
    return set(all_words)



class NaiveBayesSpam:
    """Naive Bayes classifier for categorical data."""
    def __init__(self) -> None:
        self.prior_words = defaultdict(lambda: {0:0., 1:0.})
        self.proba_spam = 0

    def count_words(self, messages: Iterable[str], labels: Iterable[int], min_count: int = 30)->Dict[str, Dict[int, int]]:
        """Count words in the message."""
        words_count = defaultdict(lambda: {0:0, 1:0})
        words_tot = defaultdict(int)
        for message, label in zip(messages, labels):
            for word in tokenize(message):
                words_count[word][label] += 1
                words_tot[word] += 1
        for word, count in words_tot.items():
            if count < 30:
                words_count.pop(word)
        return words_count

    def get_prior(self, training_set: pd.DataFrame, k=0.01)->None:
        """Get the prior from the training set."""
        messages = list(training_set.text)
        labels = list(training_set.spam)
        word_count = self.count_words(messages, labels)
        total_spam = sum(labels)
        total_ham = len(labels) - total_spam
        for word in word_count:
            self.prior_words[word][1] = (word_count[word][1] + k) / (total_spam + 2*k)
            self.prior_words[word][0] = (word_count[word][0] + k) / (total_ham + 2*k)
        self.proba_spam = total_spam / len(labels)
    

    def proba_message_spam(self, message: str) -> float:
        """Probability a message is a spam."""
        message_words = tokenize(message)
        log_prob_spam = 0
        log_prob_ham = 0
        for word in self.prior_words:
            if word in message_words:
                log_prob_spam += log(self.prior_words[word][1])
                log_prob_ham += log(self.prior_words[word][0])
            else:
                log_prob_spam += log(1 - self.prior_words[word][1])
                log_prob_ham += log(1 - self.prior_words[word][0])
        # print(log_prob_ham, log_prob_spam)
        prob_spam = exp(log_prob_spam)
        prob_ham = exp(log_prob_ham)
        return prob_spam * self.proba_spam / (prob_spam * self.proba_spam + prob_ham * (1-self.proba_spam))

    def predict(self, message: str, thres: float = 0.5) -> int:
        """Predict if the message is a spam."""
        return self.proba_message_spam(message) >= thres

def precision(counter):
    return counter[0,0] / sum(counter[:,0])

def recall(counter):
    return counter[0,0] / sum(counter[0,:])

def f1_score(counter):
    p = precision(counter)
    r = recall(counter)
    return 2 * p * r / (p + r)


if __name__=="__main__":
    data = pd.read_csv("data/spam_ham_dataset.csv")
    data = data[["text", "label"]]
    data = pd.get_dummies(data, columns=["label"])
    data["spam"] = data["label_spam"]
    data.drop(['label_ham', 'label_spam'], inplace=True, axis=1)

    train, test = train_test_split(data, test_size=0.8, shuffle=True)
    spam_classifier = NaiveBayesSpam()
    spam_classifier.get_prior(train)

    counter = np.zeros((2,2))
    proba = []

    for message, label in zip(test.text, test.spam):

        proba.append(spam_classifier.proba_message_spam(message))
        predicted_label = spam_classifier.predict(message)
        counter[int(label), int(predicted_label)] += 1

    plt.figure()
    plt.plot(test.spam, proba, ".")

    plt.figure()
    plt.hist(proba)
    plt.hist([int(spam) for spam in test.spam])

    plt.show(block=True)
    print(counter)
    print(precision(counter), recall(counter), f1_score(counter))