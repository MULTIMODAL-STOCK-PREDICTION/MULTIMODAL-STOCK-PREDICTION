import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score

class BaselineModel:
    def __init__(self):
        # Use warm_start to allow incremental training
        self.model = LogisticRegression(random_state=42, max_iter=1, warm_start=True, solver='lbfgs')

    def train_and_log(self, X_train, y_train, X_test, y_test, epochs=100):
        train_hist = []
        test_hist = []
        classes = np.unique(y_train)
        
        for epoch in range(epochs):
            # For LogisticRegression, 'max_iter' is the maximum number of iterations for the solver to converge.
            # Setting it to 1 and using warm_start allows us to simulate "epochs" or steps.
            # However, standard LogisticRegression fit() doesn't strictly support partial_fit semantics like SGDClassifier.
            # But increasing max_iter incrementally with warm_start=True works for lbfgs.
            self.model.max_iter = epoch + 1
            self.model.fit(X_train, y_train)
            
            # Train Accuracy
            train_pred = self.model.predict(X_train)
            train_acc = accuracy_score(y_train, train_pred)
            train_hist.append(train_acc)
            
            # Test Accuracy
            y_pred = self.model.predict(X_test)
            test_acc = accuracy_score(y_test, y_pred)
            test_hist.append(test_acc)
            
        return {'train': train_hist, 'test': test_hist}

    def predict(self, X_test):
        return self.model.predict(X_test)

class RandomForestModel:
    def __init__(self, n_estimators=100, max_depth=10):
        # warm_start=True allows adding more trees
        self.model = RandomForestClassifier(n_estimators=1, max_depth=max_depth, random_state=42, warm_start=True)
        self.final_n_estimators = n_estimators

    def train_and_log(self, X_train, y_train, X_test, y_test, epochs=100):
        train_hist = []
        test_hist = []
        # We will add trees incrementally. 
        # If epochs > final_n_estimators, we might just plateau or we can scale it.
        # Let's assume epochs = number of trees to add or steps.
        
        step_size = max(1, self.final_n_estimators // epochs)
        if step_size == 0: step_size = 1
        
        current_estimators = 0
        
        for epoch in range(epochs):
            current_estimators += step_size
            self.model.n_estimators = current_estimators
            self.model.fit(X_train, y_train)
            
            # Train Accuracy
            train_pred = self.model.predict(X_train)
            train_acc = accuracy_score(y_train, train_pred)
            train_hist.append(train_acc)
            
            # Test Accuracy
            y_pred = self.model.predict(X_test)
            test_acc = accuracy_score(y_test, y_pred)
            test_hist.append(test_acc)
            
        return {'train': train_hist, 'test': test_hist}

    def predict(self, X_test):
        return self.model.predict(X_test)

class XGBoostModel:
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=5):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.model = None

    def train_and_log(self, X_train, y_train, X_test, y_test, epochs=100):
        # XGBoost supports eval_set to monitor performance
        # We can use the sklearn API's eval_set and return the history from the model object
        
        self.model = xgb.XGBClassifier(
            n_estimators=epochs, # Set n_estimators to epochs
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            random_state=42,
            use_label_encoder=False,
            eval_metric='error' # error = 1 - accuracy
        )
        
        eval_set = [(X_train, y_train), (X_test, y_test)]
        self.model.fit(X_train, y_train, eval_set=eval_set, verbose=False)
        
        # Retrieve performance metrics
        results = self.model.evals_result()
        
        # 'validation_0' is train, 'validation_1' is test
        train_errors = results['validation_0']['error']
        test_errors = results['validation_1']['error']
        
        train_hist = [1 - err for err in train_errors]
        test_hist = [1 - err for err in test_errors]
        
        return {'train': train_hist, 'test': test_hist}

    def predict(self, X_test):
        return self.model.predict(X_test)

class LSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim):
        super(LSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        out = self.sigmoid(out)
        return out
    
    def train_and_log(self, X_train, y_train, X_test, y_test, epochs=100, lr=0.001):
        train_hist = []
        test_hist = []
        criterion = nn.BCELoss()
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        
        # Convert to tensors if not already
        if not isinstance(X_train, torch.Tensor):
            X_train = torch.tensor(X_train).float().unsqueeze(1)
        if not isinstance(X_test, torch.Tensor):
            X_test = torch.tensor(X_test).float().unsqueeze(1)
            
        if not isinstance(y_train, torch.Tensor):
            y_val = y_train.values if hasattr(y_train, 'values') else y_train
            y_train = torch.tensor(y_val).float().unsqueeze(1)
            
        if not isinstance(y_test, torch.Tensor):
            y_val = y_test.values if hasattr(y_test, 'values') else y_test
            y_test = torch.tensor(y_val).float().unsqueeze(1)
        
        dataset = TensorDataset(X_train, y_train)
        loader = DataLoader(dataset, batch_size=32, shuffle=True)
            
        for epoch in range(epochs):
            self.train()
            running_loss = 0.0
            
            for X_batch, y_batch in loader:
                optimizer.zero_grad()
                outputs = self(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
            
            # Evaluate
            self.eval()
            with torch.no_grad():
                # Train
                train_out = self(X_train)
                train_pred = (train_out > 0.5).float()
                train_acc = (train_pred.eq(y_train).sum() / y_train.shape[0]).item()
                train_hist.append(train_acc)

                # Test
                test_outputs = self(X_test)
                test_predicted = (test_outputs > 0.5).float()
                test_acc = (test_predicted.eq(y_test).sum() / y_test.shape[0]).item()
                test_hist.append(test_acc)
                
        return {'train': train_hist, 'test': test_hist}
