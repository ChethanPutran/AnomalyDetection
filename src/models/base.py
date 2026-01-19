from abc import ABC, abstractmethod
import numpy as np
import matplotlib.pyplot as plt

class AnomalyDetector(ABC):
    """Common Interface for all Anomaly Detection Models"""
    
    @abstractmethod
    def fit(self, X, validation_data=None):
        """Train the model on data X"""
        pass

    @abstractmethod
    def predict(self, X)-> tuple:
        """Return indices of detected anomalies and their scores"""
        pass

    @abstractmethod
    def visualize(self, X):
        """Model-specific visualization of the results"""
        pass