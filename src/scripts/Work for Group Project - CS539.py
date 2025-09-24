#!/usr/bin/env python
# coding: utf-8

# In[16]:


import pandas as pd
import numpy as np

df = pd.read_csv("hvai.csv") # change name to however you stored the csv file

# Convert 'source' to binary labels: Human → 1, AI → 0
df['label'] = np.where(df['source'] == "Human", 1, 0)

# Extract features (text) and labels
X = df['text']  # Input features (text)
y = df['label']  # Human=1, AI=0

print(X[0]) 
print(y[0]) 


# In[3]:


#text = np.array(df['text'])
#source = np.array(df['source'])

#source[source != "Human"] = "AI"

#print(np.unique(source))  #should be only the two labels


# In[17]:


# doing some analysis on the text sets to determine the best max_features for the vectorization
text_lengths = df['text_length']

avg = text_lengths.mean()
max = text_lengths.max()

print(max) # there is a HUGE text in here
print(avg) # lol looks like we're gonna go like 5000 just to get some of the larger features as well

# So originally I tried to do with 5000 features, but it was about 30GiB worth of space that needed to be allocated, so Im dropping down to the average


# In[20]:


# vectorize because the network wont understand text
from sklearn.feature_extraction.text import TfidfVectorizer
vectorize = TfidfVectorizer(max_features=5000)
tX = vectorize.fit_transform(X[:4096]).toarray() # not used anymore


# In[21]:


# data partition at a 70/15/15 ratio, this partition was chosen randomly
# OLD PARTITION FOR SOMETHING I WAS WORKING ON WHEN TRYING TO FIGURE OUT HOW TO HANDLE BIG DATA
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(tX, y[:4096], test_size=0.3, shuffle=True)
X_test, X_val, y_test, y_val = train_test_split(X_test, y_test, test_size=0.5, shuffle=True)

print('train: ', X_train.shape)
print('val: ', X_val.shape)
print('test: ', X_test.shape)


# In[22]:


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, shuffle=True)
X_test, X_val, y_test, y_val = train_test_split(X_test, y_test, test_size=0.5, shuffle=True)

print('train: ', X_train.shape)
print('val: ', X_val.shape)
print('test: ', X_test.shape)


# In[39]:


# ReLU activation function
def relu(Z):
    return np.maximum(0, Z)

# Derivative of ReLU for backpropagation
def relu_derivative(Z):
    return Z > 0

# Sigmoid activation function
def sigmoid(Z):
    return 1 / (1 + np.exp(-Z))

# Derivative of sigmoid for backpropagation
def sigmoid_derivative(A):
    return A * (1 - A)

def initialize_weights(input_dim, hidden_dim):
    np.random.seed(42)  # Ensure reproducibility

    W1 = np.random.randn(hidden_dim, input_dim) * 0.01  # Hidden layer weights
    b1 = np.zeros((hidden_dim, 1))  # Hidden layer bias

    W2 = np.random.randn(1, hidden_dim) * 0.01  # Output layer weights
    b2 = np.zeros((1, 1))  # Output layer bias

    return W1, b1, W2, b2

def forward_propagation(X, W1, b1, W2, b2):
    Z1 = np.dot(W1, X.T) + b1  # Hidden layer linear transformation
    A1 = relu(Z1)  # ReLU activation

    Z2 = np.dot(W2, A1) + b2  # Output layer linear transformation
    A2 = sigmoid(Z2)  # Sigmoid activation (binary classification)

    return Z1, A1, Z2, A2

def compute_loss(A2, Y):
    m = Y.shape[0]  # Number of samples
    loss = (-1 / m) * np.sum(Y * np.log(A2) + (1 - Y) * np.log(1 - A2))
    return loss

def backward_propagation(X, Y, Z1, A1, Z2, A2, W2):
    m = X.shape[0]

    # Compute gradients
    dZ2 = A2 - Y.reshape(1, m)  # Output layer error
    dW2 = (1 / m) * np.dot(dZ2, A1.T)
    db2 = (1 / m) * np.sum(dZ2, axis=1, keepdims=True)

    dZ1 = np.dot(W2.T, dZ2) * relu_derivative(Z1)  # Hidden layer error
    dW1 = (1 / m) * np.dot(dZ1, X)
    db1 = (1 / m) * np.sum(dZ1, axis=1, keepdims=True)

    return dW1, db1, dW2, db2


# In[51]:


import numpy as np

def custom_nn(text_train, y_train, text_val, y_val, hidden_dim=16, learning_rate=0.01, epochs=1000, batch_size=512):
    num_samples = len(text_train)
    num_val_samples = len(text_val)
    input_dim = 5000  # matches max_features in TfidfVectorizer

    # Initialize weights
    W1, b1, W2, b2 = initialize_weights(input_dim, hidden_dim)

    # Store loss metrics
    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        indices = np.arange(num_samples)
        np.random.shuffle(indices)
        text_train = np.array(text_train)[indices]  # Shuffle text
        y_train = np.array(y_train)[indices]  # Shuffle labels

        batch_losses = []

        for i in range(0, num_samples, batch_size):
            text_batch = text_train[i:i + batch_size]
            y_batch = y_train[i:i + batch_size]

            # **Vectorize only this batch**
            X_batch = vectorize.transform(text_batch).toarray()  # Convert sparse to dense

            # Forward pass
            Z1, A1, Z2, A2 = forward_propagation(X_batch, W1, b1, W2, b2)

            # Compute loss
            batch_loss = compute_loss(A2, y_batch)
            batch_losses.append(batch_loss)

            # Backpropagation
            dW1, db1, dW2, db2 = backward_propagation(X_batch, y_batch, Z1, A1, Z2, A2, W2)

            # Update weights
            W1 -= learning_rate * dW1
            b1 -= learning_rate * db1
            W2 -= learning_rate * dW2
            b2 -= learning_rate * db2

        train_loss = np.mean(batch_losses)
        train_losses.append(train_loss)

        # **Vectorize validation set dynamically**
        #X_val = vectorize.transform(text_val).toarray()
        #y_val = np.array(y_val).reshape(-1, 1) # needed because of sizing in computer loss
        #_, _, _, A2_val = forward_propagation(X_val, W1, b1, W2, b2)
        #val_loss = compute_loss(A2_val, y_val)
        #val_losses.append(val_loss)

        # Validation loss computation with mini-batch
        val_batch_losses = []
        for i in range(0, num_val_samples, batch_size):
            # Select mini-batch for validation
            text_val_batch = text_val[i:i + batch_size]
            y_val_batch = y_val[i:i + batch_size]
            y_val_batch = np.array(y_val_batch).reshape(-1, 1)

            # Vectorize validation mini-batch
            X_val_batch = vectorize.transform(text_val_batch).toarray()

            # Forward pass (no backpropagation needed)
            _, _, _, A2_val = forward_propagation(X_val_batch, W1, b1, W2, b2)

            # Compute loss for current validation batch
            val_loss = compute_loss(A2_val, y_val_batch)
            val_batch_losses.append(val_loss)
        
        avg_val_loss = np.mean(val_batch_losses)
        val_losses.append(avg_val_loss)

        
        if epoch % 5 == 0:
            print(f"Epoch {epoch}, Train Loss: {train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
    
    return W1, b1, W2, b2


# In[53]:


# TRAIN BABY
W1, b1, W2, b2 = custom_nn(X_train, y_train, X_val, y_val, hidden_dim=16, learning_rate=0.01, epochs=1000, batch_size=512)


# In[74]:


# custom nn 2, no use of validation set inside of algorithm because it takes FOREVER
def custom_nn2(text_train, y_train, hidden_dim=16, learning_rate=0.01, epochs=1000, batch_size=4096):
    num_samples = len(text_train)
    input_dim = 5000  # matches max_features in TfidfVectorizer

    # Initialize weights
    W1, b1, W2, b2 = initialize_weights(input_dim, hidden_dim)

    # Store loss metrics
    train_losses = []

    for epoch in range(epochs):
        indices = np.arange(num_samples)
        np.random.shuffle(indices)
        text_train = np.array(text_train)[indices]  # Shuffle text
        y_train = np.array(y_train)[indices]  # Shuffle labels

        batch_losses = []

        for i in range(0, num_samples, batch_size):
            text_batch = text_train[i:i + batch_size]
            y_batch = y_train[i:i + batch_size]

            # **Vectorize only this batch**
            X_batch = vectorize.transform(text_batch).toarray()  # Convert sparse to dense

            # Forward pass
            Z1, A1, Z2, A2 = forward_propagation(X_batch, W1, b1, W2, b2)

            # Compute loss
            batch_loss = compute_loss(A2, y_batch)
            batch_losses.append(batch_loss)

            # Backpropagation
            dW1, db1, dW2, db2 = backward_propagation(X_batch, y_batch, Z1, A1, Z2, A2, W2)

            # Update weights
            W1 -= learning_rate * dW1
            b1 -= learning_rate * db1
            W2 -= learning_rate * dW2
            b2 -= learning_rate * db2

        train_loss = np.mean(batch_losses)
        train_losses.append(train_loss)
    
        if epoch % 5 == 0:
            print(f"Epoch {epoch}, Train Loss: {train_loss:.4f}")

    return W1, b1, W2, b2


# In[75]:


# TRAIN PT2 (smaller by half)
W1, b1, W2, b2 = custom_nn2(X_train[:12000], y_train[:12000], hidden_dim=16, learning_rate=0.01, epochs=1000, batch_size=4096)


# In[ ]:


# make prediction on new unseen texts
y_pred = predict(X_test, W1, b1, W2, b2)


# In[ ]:


# ANALYSIS TIME {ROC CURVE, HEATMAP}

