"""The models. Each one has fit(X, y) and predict(X).

X has shape (samples, 5 days, features). Only the LSTM uses all five days;
the others look at the newest day.
"""
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from torch import nn

DAYS = 5


class Baseline:
    """Always predicts the average past return. A useful model must beat this."""

    def fit(self, X, y):
        self.mean = y.mean()

    def predict(self, X):
        return np.full(len(X), self.mean)


class Tabular:
    """Wraps a scikit-learn model so it reads only the newest day."""

    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        self.model.fit(X[:, -1], y)

    def predict(self, X):
        return self.model.predict(X[:, -1])


class LSTMNet(nn.Module):
    def __init__(self, n_features, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.output = nn.Linear(hidden, 1)

    def forward(self, x):
        states, _ = self.lstm(x)
        return self.output(self.dropout(states[:, -1])).squeeze(-1)


class LSTM:
    def __init__(self, hidden=32, epochs=15, batch_size=128, seed=42):
        self.hidden, self.epochs = hidden, epochs
        self.batch_size, self.seed = batch_size, seed

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        self.mean, self.std = y.mean(), y.std()
        X = torch.tensor(X, dtype=torch.float32)
        y = torch.tensor((y - self.mean) / self.std, dtype=torch.float32)
        self.net = LSTMNet(X.shape[2], self.hidden)
        optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-3, weight_decay=1e-4)
        loss_fn = nn.SmoothL1Loss()  # less upset by extreme days than squared error
        for _ in range(self.epochs):
            for batch in torch.randperm(len(X)).split(self.batch_size):
                optimizer.zero_grad()
                loss_fn(self.net(X[batch]), y[batch]).backward()
                optimizer.step()

    def predict(self, X):
        self.net.eval()
        with torch.no_grad():
            out = self.net(torch.tensor(X, dtype=torch.float32)).numpy()
        return out * self.std + self.mean


# Every model that was considered. notebook.ipynb compares them on validation data.
CANDIDATES = {
    "Baseline": Baseline,
    "Linear Regression": lambda: Tabular(LinearRegression()),
    "Ridge": lambda: Tabular(Ridge(alpha=100.0)),
    "Lasso": lambda: Tabular(Lasso(alpha=0.02)),
    "Nearest Neighbors": lambda: Tabular(KNeighborsRegressor(n_neighbors=100)),
    "Support Vector": lambda: Tabular(SVR(C=0.1)),
    "Random Forest": lambda: Tabular(RandomForestRegressor(
        n_estimators=200, max_depth=6, min_samples_leaf=20, n_jobs=-1, random_state=42)),
    "Gradient Boosting": lambda: Tabular(HistGradientBoostingRegressor(
        max_iter=100, learning_rate=0.03, max_depth=3, min_samples_leaf=50, random_state=42)),
    "LSTM": LSTM,
}

# The models the daily job uses: the three with the highest correlation on the
# validation year. The rule was set before the final test year was looked at.
CHOSEN = ["Random Forest", "LSTM", "Support Vector"]
MODELS = ["Baseline", *CHOSEN]
