#!/usr/bin/env python
# coding: utf-8

# In[2]:


# Im trying to see if a logistic regression model could get the job done instead of having to implement a neural network,
# because the nn is leading to be quite computationally expensive, not that the logistic regression wouldn't be lol


# In[5]:


import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df = pd.read_csv("hvai.csv") # change name to however you stored the csv file

# Convert 'source' to binary labels since model doesn't understand text
df['label'] = np.where(df['source'] == "Human", 1, 0)

# features and labels
X = df['text']  # Input features
y = df['label']  # Human=1 | AI=0

# test to see correct load ins
print(X[0]) 
print(y[0]) 


# In[6]:


# train-test split of 80/20
X_train_raw, X_test_raw, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# In[23]:


vectorizer = TfidfVectorizer(max_features=5000) # remember the avg was 3213
vectorizer.fit(X_train_raw) # this should be operable when GPUS are available, mini batching isn't necessary at that point
model = SGDClassifier(loss="log_loss", max_iter=1, learning_rate="optimal")


# In[14]:


batch_size = 64
num_batches = len(X_train_raw) // batch_size + (len(X_train_raw) % batch_size > 0)


# In[28]:


# Train the model using mini-batch vectorization
for epoch in range(5):  # Number of passes through the data
    total_correct = 0
    total_samples = 0
    
    for i in range(0, len(X_train_raw), batch_size):
        X_batch_raw = X_train_raw[i:i+batch_size]
        y_batch = y_train[i:i+batch_size]
        
        # Transform the batch into TF-IDF features
        X_batch = vectorizer.transform(X_batch_raw).toarray() # using fit_transform is problematic here because the vectorizer is fitting to each mini batch instead of the whole dataset, but we do this because we cant fit the whole set until GPUS
        X_padded = X_batch # this is a formality, so that it is defined to be put in the model
        
        # If X has less than 5000 features, you can pad it | THIS IS NOT OPTIMAL, this might cause the model to learn features we dont want - adding noise
        if X_batch.shape[1] < 5000:
            padding = np.zeros((X_batch.shape[0], 5000 - X_batch.shape[1]))  # Padding with zeros
            X_padded = np.hstack((X_batch, padding))
            
        # Train the model on the mini-batch
        model.partial_fit(X_padded, y_batch, classes=np.array([0, 1]))  # Ensure all classes are present

        y_pred = model.predict(X_padded)
        accuracy = accuracy_score(y_batch, y_pred)
        total_correct += np.sum(y_pred == y_batch)
        total_samples += len(y_batch)

        # Print progress after each mini-batch
        #print(f"  Mini-batch {i // batch_size + 1}/{len(X_train_raw) // batch_size} - Accuracy: {accuracy:.4f}")

    # Print the loss and accuracy for the epoch
    avg_accuracy = total_correct / total_samples
    print(f"End of Epoch {epoch + 1} - Avg. Accuracy: {avg_accuracy:.4f}\n")


# In[29]:


# Evaluate the model
X_test = vectorizer.transform(X_test_raw)
y_test_pred = model.predict(X_test)


# In[32]:


from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Accuracy
accuracy = accuracy_score(y_test, y_test_pred)
print(f"Accuracy: {accuracy:.4f}")

# Precision
precision = precision_score(y_test, y_test_pred)
print(f"Precision: {precision:.4f}")

# Recall
recall = recall_score(y_test, y_test_pred)
print(f"Recall: {recall:.4f}")

# F1 Score
f1 = f1_score(y_test, y_test_pred)
print(f"F1 Score: {f1:.4f}")

# Confusion Matrix
conf_matrix = confusion_matrix(y_test, y_test_pred)
print(f"Confusion Matrix:\n{conf_matrix}")


# In[33]:


from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

# Compute ROC curve
fpr, tpr, thresholds = roc_curve(y_test, model.decision_function(X_test))
roc_auc = auc(fpr, tpr)

# Plot ROC curve
plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.show()


# In[ ]:




