# List of detectors to try
from src.models.gaussian import GaussianDetector
from src.models.isolation_forest import IsoForestDetector
from src.models.pca import PCADetector

import scipy.io as sio
import pandas as pd


# Load the data
# data = sio.loadmat('data1.mat')
data = sio.loadmat('./data/data1.mat')

# Get the features
X_train = data['X']

X_val = data['Xval']
y_val = data['yval'].ravel()

# Construct data frame
# df = pd.DataFrame({"latency":X_train[:,0],"throughput":X_train[:,1]})
# print(df.head())

detectors = [
    PCADetector(n_components=2),
    IsoForestDetector(contamination=0.05),
    GaussianDetector()
]

for det in detectors:
    print(f"{type(det).__name__} Results:")
    det.fit(X_train, validation_data=(X_val, y_val))
    idx, scores = det.predict(X_val)
    print(idx)
    det.visualize(X_val)