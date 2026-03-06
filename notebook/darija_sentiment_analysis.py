#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score,recall_score,confusion_matrix,classification_report


data=pd.read_excel("data1500.xlsx")
data


# In[2]:


data.info()
print("\n", data.describe())
print("\n",data['label'].value_counts())


# In[3]:


#2- data cleasnsing
def datacleansing(text):
    text=str(text).lower()
    text=re.sub(r"http\S+|www\S+", "", text)
    text=re.sub(r"[^ء-ي\s]","",text)
    text=re.sub(r"\s+", " ", text).strip()
    return text

data['cleansedText']=data['text'].apply(datacleansing)
data


# In[49]:


from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
arabic_stop_words = set([
    "في", "من", "على", "إلى", "عن", "مع", "حتى", "بين", "عند", "قبل", "بعد",
    "و", "أو", "ثم", "لكن", "بل", "ولا",
"هذا", "هذه", "هاذ", "هاذي", "ذلك", "تلك", "هنا", "هناك",
    "أنا", "أنت", "انتي", "هو", "هي", "نحن", "هم","ما", "مش", "ماشي", "ليس", "غير",
    "راه", "راني", "راك", "راهو", "راهي",
    "دي", "دا", "كي", "باش", "علش", "علاش",
    "كان", "كانت", "يكون", "تكون", "صار", "دار","كل", "بعض", "كامل", "بزاف", "شوية", "قليل", "كثير","وش", "واش", "كيفاش", "فين", "علاش","حتى", "برك", "يعني"
])


def remove_stop_words(text):
    words=text.split()
    words=[w for w in words if w not in arabic_stop_words]
    return " ".join(words)


data['no_stopwords_text'] = data['cleansedText'].apply(remove_stop_words)


# In[50]:


#stemming 

import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
from nltk.stem.isri import ISRIStemmer

stemmer = ISRIStemmer()

def stem_text(text):
    words = text.split()
    stemmed_words = [stemmer.stem(word) for word in words]
    return " ".join(stemmed_words)

data['clean_text'] = data['no_stopwords_text'].apply(stem_text)
data[['text', 'clean_text']]


# In[51]:


X=data['clean_text']
y=data['label']

X_train,X_test,y_train,y_test=train_test_split(
    X,y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# In[52]:


TF_IDF=TfidfVectorizer(
    max_features=5000,
    ngram_range=(1,2),
    min_df=2
)

X_train_TF_IDF=TF_IDF.fit_transform(X_train)
X_test_TF_IDF=TF_IDF.transform(X_test)

print('training 80% sample shape:',X_train_TF_IDF)
print("\ntest 20% sample shape:",X_test_TF_IDF)



# In[53]:


mlmodel = LogisticRegression(max_iter=1000)
mlmodel.fit(X_train_TF_IDF, y_train)


# In[54]:


y_prediction=mlmodel.predict(X_test_TF_IDF)


# In[55]:


#evaluation metrics


metrics = {
    'Accuracy': accuracy_score(y_test, y_prediction),
    'Precision': precision_score(y_test, y_prediction, pos_label='pos'),
    'Recall': recall_score(y_test, y_prediction, pos_label='pos')
}

plt.figure(figsize=(6,4))
plt.bar(metrics.keys(), metrics.values())
plt.ylim(0, 1)
plt.title("Evaluation Metrics")
plt.ylabel("Score")

for i, value in enumerate(metrics.values()):
    plt.text(i, value + 0.02, f"{value:.2f}", ha='center')

plt.tight_layout()
plt.show()


# In[56]:


report_dict = classification_report(y_test, y_prediction, output_dict=True)
report_df = pd.DataFrame(report_dict).transpose()
report_df


# In[57]:


confusionMatrix=confusion_matrix(y_test, y_prediction)
plt.figure(figsize=(6,5))
plt.imshow(confusionMatrix, cmap='Blues')
plt.title("Confusion Matrix", fontsize=14)
plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.xticks([0,1], ['neg','pos'])
plt.yticks([0,1], ['neg','pos'])

for i in range(confusionMatrix.shape[0]):
    for j in range(confusionMatrix.shape[1]):
        plt.text(j, i, confusionMatrix[i, j], ha="center", va="center")

plt.colorbar()
plt.show()


# In[58]:


#exploratory analysis

from collections import Counter
all_words = " ".join(data['clean_text']).split()
vocabulary_size = len(set(all_words))
print("Vocabulary size:", vocabulary_size)


# In[59]:


global_word_freq = Counter(all_words)
plt.figure(figsize=(8,5))
plt.hist(global_word_freq.values(), bins=50)
plt.title("Histogram of Word Frequencies - Global Corpus")
plt.xlabel("Word frequency")
plt.ylabel("Words number")
plt.tight_layout()
plt.show()


# In[60]:


train_words = " ".join(X_train).split()
train_word_freq = Counter(train_words)
plt.figure(figsize=(8,5))
plt.hist(train_word_freq.values(), bins=50)
plt.title("Histogram of Word Frequencies for the 80% Training")
plt.xlabel("Word frequency")
plt.ylabel("Words number")
plt.tight_layout()
plt.show()


# In[61]:


test_words = " ".join(X_test).split()
test_word_freq = Counter(test_words)
plt.figure(figsize=(8,5))
plt.hist(test_word_freq.values(), bins=50)
plt.title("Histogram of Word Frequencies for 20% test")
plt.xlabel("Word frequency")
plt.ylabel("Words number")
plt.tight_layout()
plt.show()


# In[62]:


neg_text = data[data['label'] == 'neg']['clean_text']
neg_words = " ".join(neg_text).split()
neg_word_freq = Counter(neg_words).most_common(20)
neg_words_list, neg_freqs = zip(*neg_word_freq)
plt.figure(figsize=(10,5))
plt.bar(neg_words_list, neg_freqs)
plt.title("most used words in negative")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# In[63]:


pos_text = data[data['label'] == 'pos']['clean_text']
pos_words = " ".join(pos_text).split()
pos_word_freq = Counter(pos_words).most_common(20)
pos_words_list, pos_freqs = zip(*pos_word_freq)
plt.figure(figsize=(10,5))
plt.bar(pos_words_list, pos_freqs)
plt.title("most positive used words")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# In[ ]:




