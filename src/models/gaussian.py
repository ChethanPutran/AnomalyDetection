import matplotlib.pyplot as plt
import numpy as np
from src.models.base import AnomalyDetector


class GaussianDetector(AnomalyDetector):
    def __init__(self, contamination=0.01, use_full_covariance=False):
        """
        Gaussian-based Anomaly Detector with option for full covariance matrix.

        Parameters:
        -----------
        contamination (float): Proportion of outliers in the data.
        use_full_covariance (bool): If True, use full covariance matrix; otherwise, use diagonal covariance.
        
        """

        self.mu = None
        self.cov_mat = None
        self.threshold = None
        self.contamination = contamination
        self.X_train_ref = None
        self.use_full_covariance = use_full_covariance  # New parameter
        
    def fit(self, X, validation_data=None):
        self.X_train_ref = X
        self.mu = np.mean(X, axis=0)
        
        # Allow choice between diagonal and full covariance
        if self.use_full_covariance:
            self.cov_mat = np.cov(X, rowvar=False) + 1e-5 * np.eye(X.shape[1])
        else:
            self.cov_mat = np.diag(np.var(X, axis=0) + 1e-5)
        
        # Use log probabilities for numerical stability
        log_p_train = self._get_log_density(X)
        
        if validation_data:
            X_val, y_val = validation_data
            log_p_val = self._get_log_density(X_val)
            self.threshold = self._optimize_threshold(y_val, log_p_val)
        else:
            # Use log probabilities directly
            self.threshold = np.percentile(log_p_train, 100 * self.contamination)
        print(f"Threshold set to: {self.threshold}")
    
    def _get_log_density(self, X, mu:np.ndarray=None, cov=None):
        """Calculate log probability density."""
        if mu is None: mu = self.mu
        if cov is None: cov = self.cov_mat
        
        d = mu.shape[0]
        inv_sigma = np.linalg.pinv(cov)
        sign, logdet = np.linalg.slogdet(cov)
        
        diff = X - mu
        # Mahalanobis distance
        mahal = np.sum((diff @ inv_sigma) * diff, axis=1)
        log_p = -0.5 * (d * np.log(2 * np.pi) + logdet + mahal)
        return log_p
    
    def _get_density(self, X, mu:np.ndarray=None, cov=None):
        """Wrapper for backward compatibility."""
        return np.exp(self._get_log_density(X, mu, cov))
    
    def predict(self, X):
        log_p = self._get_log_density(X)
        outliers_idx = np.where(log_p < self.threshold)[0]
        print("Number of outliers detected:", len(outliers_idx))
        return outliers_idx, np.exp(log_p)
    
    def _optimize_threshold(self, y_val, log_p_val):
        """Find best threshold using F1-score with more robust search."""
        # Sort probabilities for binary search-like approach
        sorted_log_p = np.sort(log_p_val)
        
        best_threshold = sorted_log_p[0]
        best_f1 = 0
        
        # Sample thresholds at percentiles for efficiency
        percentiles = np.linspace(0, 100, 1000)
        candidate_thresholds = np.percentile(sorted_log_p, percentiles)
        
        for threshold in candidate_thresholds:
            preds = (log_p_val < threshold)
            
            tp = np.sum((preds == 1) & (y_val == 1))
            fp = np.sum((preds == 1) & (y_val == 0))
            fn = np.sum((preds == 0) & (y_val == 1))
            
            # Avoid division by zero
            if tp + fp == 0 or tp + fn == 0:
                continue
                
            prec = tp / (tp + fp)
            rec = tp / (tp + fn)
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
            
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        
        return best_threshold
    
    def visualize(self, X, feature_idx=(0, 1)):
        """Plots with dimension validation."""
        if X.shape[1] < 2:
            print("Warning: Data must have at least 2 features for 2D visualization")
            return
            
        f1, f2 = feature_idx
        # Ensure feature indices are valid
        f1 = min(f1, X.shape[1] - 1)
        f2 = min(f2, X.shape[1] - 1)
        
        outliers_idx, _ = self.predict(X)
        
        # 1. Create a grid for contours
        x_min, x_max = X[:, f1].min() - 1, X[:, f1].max() + 1
        y_min, y_max = X[:, f2].min() - 1, X[:, f2].max() + 1
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100), np.linspace(y_min, y_max, 100))
        
        # 2. Evaluate density on the 2D slice
        # We use the sub-mean and sub-covariance for the chosen two features
        mu_subset = self.mu[[f1, f2]]
        cov_subset = self.cov_mat[np.ix_([f1, f2], [f1, f2])]
        
        grid_points = np.c_[xx.ravel(), yy.ravel()]
        zz = self._get_density(grid_points, mu=mu_subset, cov=cov_subset)
        zz = zz.reshape(xx.shape)

        # 3. Plotting
        plt.figure(figsize=(10, 7))
        
        # Draw contours - using log levels helps see the 'tail' of the distribution
        levels = np.logspace(np.log10(zz.min() + 1e-12), np.log10(zz.max()), 10)
        plt.contour(xx, yy, zz, levels=levels, linewidths=1, colors='green', alpha=0.3)
        plt.contourf(xx, yy, zz, levels=levels, cmap='viridis', alpha=0.2)
        
        # Plot points
        plt.scatter(X[:, f1], X[:, f2], c='blue', s=20, alpha=0.4, label='Normal Data')
        plt.scatter(X[outliers_idx, f1], X[outliers_idx, f2], 
                    edgecolors='red', facecolors='none', s=80, linewidths=1.5, label='Anomalies')
        
        plt.title(f"Gaussian Density Contours (Features {f1} vs {f2})")
        plt.xlabel(f"Feature {f1}")
        plt.ylabel(f"Feature {f2}")
        plt.legend()
        plt.colorbar(label='Probability Density')
        plt.show()
        