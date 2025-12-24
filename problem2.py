"""
Problem 2 – Fraud Keyword Detector

Train models to detect fraud-related text based on keywords.
- Input CSV: text,label.
- Thread A: Cleans text and extracts features using CountVectorizer.
- Thread B: Trains Naive Bayes model.
- Main thread: Trains a PyTorch linear classifier.
- Predict on user input and print model confidence scores.
_____________________________________________________________________________

logic:
1.create to dictionaries: one to store features and lable & one to store scikit model
2.thread A -->1.reads csv,real each lines,convert text lo lowercase and remove spaces
              2.create countVectorizer(coverts texts to numbers and stores count of each word)
              3.convert all text to word count matrix
              4.save features,lables and vectorizer seperately       
3.thread B -->1.wait until thread A finishes filling data
              2.train Naive Bayes model(learns freq words in normal msgs and fraud msgs and predicts based on probability)
              3.save the model
4.train pytorch model -->1.Prepare Data for PyTorch:(a)Convert text features and labels into tensors
                                                    (b)Handle sparse data conversion to dense matrices.
                         2.Split Data into Batches:Use a custom Dataset class and DataLoader for efficient batching.
                         3.Define Neural Network:Build a simple MLP model for binary classification.
                         4.Define Loss and Optimizer:Use BCEWithLogitsLoss and Adam optimize
                         5.Train the Model:Implement mini-batch gradient descent with loss tracking.
                         6.Validate the Model:Check accuracy on validation set after each epoch.
                         7.Save the Model:Save the trained model for future prediction         
5.Main thread waits until both threads finish
6.take user input for which you wanna predict
7.predict using naive bayes and pytorch

"""
import threading
import time
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader  

# Dictionaries to store features, labels, and models
clean = {}
models = {}

def thread_A():
    # Read CSV, clean text, and prepare features
    df = pd.read_csv("fraud.csv")
    texts = df["text"].str.lower().str.strip().tolist()
    labels = df["label"].tolist()
    
    # Using CountVectorizer to convert text into word count matrix
    vec = CountVectorizer()
    X = vec.fit_transform(texts)
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)
    
    # Store features, labels, and vectorizer
    clean["X_train"] = X_train
    clean["X_test"] = X_test
    clean["y_train"] = y_train
    clean["y_test"] = y_test
    clean["vec"] = vec
    
def thread_B():
    # Wait until thread A has finished creating features
    while "X_train" not in clean:
        time.sleep(0.1)
    
    # Get features and labels
    X_train = clean["X_train"]
    X_test = clean["X_test"]
    y_train = clean["y_train"]
    y_test = clean["y_test"]
    
    # Train Naive Bayes model
    nb = MultinomialNB()
    nb.fit(X_train, y_train)
    
    # Save the model in the models dictionary
    models["nb"] = nb
    
    # Evaluate model on test set
    preds = nb.predict(X_test)
    accuracy = accuracy_score(y_test, preds)
    print("Naive Bayes model accuracy =", accuracy * 100)
    

# Dataset class for PyTorch
class FraudDataset(Dataset):
    def __init__(self, X, y=None):
        """
        X: pandas DataFrame or 2D array of features
        y: labels (Series, 1D array) or None for unlabeled
        """
        self.X = torch.tensor(X.toarray(), dtype=torch.float32)  # Convert sparse matrix to dense array
        if y is not None:
            self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)  # Directly use the numpy array y
        else:
            self.y = None

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        if self.y is None:
            return self.X[idx]
        return self.X[idx], self.y[idx]


# Simple MLP model (for PyTorch)
class FraudNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)  # output = logit
        )

    def forward(self, x):
        return self.net(x)

# Helper function to train PyTorch model
def train_model(model, train_loader, val_loader, epochs=20, lr=0.001, device="cpu"):
    criterion = nn.BCEWithLogitsLoss()  # Binary Cross Entropy with logits
    optimizer = optim.Adam(model.parameters(), lr=lr)

    model.to(device)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * X_batch.size(0)

        avg_loss = total_loss / len(train_loader.dataset)

        # simple val accuracy
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for X_val, y_val in val_loader:
                X_val, y_val = X_val.to(device), y_val.to(device)
                logits_val = model(X_val)
                preds = (torch.sigmoid(logits_val) > 0.5).float()
                correct += (preds == y_val).sum().item()
                total += y_val.size(0)

        val_acc = correct / total if total > 0 else 0.0

        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Val Acc: {val_acc:.4f}")

    return model

# Main thread: Training PyTorch Model
def main():
    # Create and start threads for data processing and Naive Bayes training
    t1 = threading.Thread(target=thread_A)
    t2 = threading.Thread(target=thread_B)

    t1.start()
    t2.start()

    t1.join()
    t2.join()

    # Create PyTorch dataset and dataloaders
    X_train, X_test, y_train, y_test = clean["X_train"], clean["X_test"], clean["y_train"], clean["y_test"]
    train_ds = FraudDataset(X_train, y_train)
    val_ds = FraudDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    # Initialize PyTorch model
    input_dim = X_train.shape[1]  # Number of features
    model = FraudNet(input_dim=input_dim)
    print("PyTorch Model:\n", model)

    # Train PyTorch model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = train_model(model, train_loader, val_loader, epochs=20, lr=0.001, device=device)

    # Taking user input for prediction
    t = input("Enter text to check: ").strip().lower()
    vec = clean["vec"]
    user_v = vec.transform([t])

    # Predict using Naive Bayes model
    nb_model = models["nb"]
    fraud_proba_nb = nb_model.predict_proba(user_v)[:, 1]  # Probability of class 1 (fraud)
    fraud_pred_nb = (fraud_proba_nb > 0.5).astype(int)
    print("Naive Bayes Prediction:")
    print("Predicted label (Naive Bayes):", fraud_pred_nb[0])
    print("Probability of fraud (Naive Bayes):", fraud_proba_nb[0])

    # Predict using PyTorch model
    user_v_tensor = torch.tensor(user_v.toarray(), dtype=torch.float32).to(device)
    with torch.no_grad():
        logits = model(user_v_tensor)

    # Get the probability (sigmoid output)
    fraud_proba_pytorch = torch.sigmoid(logits).cpu().numpy()[0]  # Get the first (and only) element in the array
    fraud_pred_pytorch = (fraud_proba_pytorch > 0.5).astype(int)

    # Fix: Print as scalar value instead of list/array
    print("\nPyTorch Prediction:")
    print("Predicted label (PyTorch):", fraud_pred_pytorch[0])  # Extract the first element
    print("Probability of fraud (PyTorch):", fraud_proba_pytorch)  # It's already a scalar after .numpy()[0]


if __name__ == "__main__":
    main()

