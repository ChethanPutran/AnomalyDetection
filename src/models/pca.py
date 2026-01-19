import matplotlib.pyplot as plt
import numpy as np
from src.models.base import AnomalyDetector
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

class PCADetector(AnomalyDetector):
    def __init__(self, n_components=2, contamination=0.01, use_full_variance=False):
        """
        PCA-based Anomaly Detector

        Parameters:
        -----------
        n_components : int, default=2
            Number of principal components to retain.
        contamination : float, default=0.01     
            Proportion of outliers in the data set.
        use_full_variance : bool, default=False
            Whether to use variance-based thresholding. 
        """
        self.n_components = n_components
        self.pca = PCA(n_components=n_components)
        self.scaler = StandardScaler()
        self.contamination = contamination
        self.threshold = None
        self.use_full_variance = use_full_variance  # Use variance-based thresholding
        
    def fit(self, X, validation_data=None):
        # Scale and fit PCA
        X_scaled = self.scaler.fit_transform(X)
        self.pca.fit(X_scaled)
        
        # Calculate reconstruction errors
        errors = self._calculate_reconstruction_error(X_scaled)
        
        # Store explained variance for information
        self.explained_variance_ratio_ = self.pca.explained_variance_ratio_
        self.cumulative_variance_ = np.cumsum(self.explained_variance_ratio_)
        
        if validation_data:
            X_val, y_val = validation_data
            X_val_scaled = self.scaler.transform(X_val)
            val_errors = self._calculate_reconstruction_error(X_val_scaled)
            self.threshold = self._optimize_threshold(y_val, val_errors)
        else:
            if self.use_full_variance:
                # Alternative: use variance of discarded components
                total_variance = np.sum(self.pca.explained_variance_)
                n_features = X.shape[1]
                if self.n_components < n_features:
                    # Approximate variance of residual components
                    residual_variance = np.var(X_scaled, axis=0).sum() - total_variance
                    # Set threshold based on chi-squared distribution
                    self.threshold = self._chi_squared_threshold(residual_variance)
                else:
                    self.threshold = np.percentile(errors, 100 * (1 - self.contamination))
            else:
                self.threshold = np.percentile(errors, 100 * (1 - self.contamination))
        
        print(f"Threshold set to: {self.threshold:.4f}")
        # print(f"Explained variance: {self.cumulative_variance_[-1]:.2%}")
        
    def _calculate_reconstruction_error(self, X_scaled):
        """Calculate reconstruction error efficiently."""
        # Project to PCA space and back
        X_proj = self.pca.transform(X_scaled)
        X_reconstructed = self.pca.inverse_transform(X_proj)
        
        # Calculate reconstruction error
        errors = np.sum((X_scaled - X_reconstructed) ** 2, axis=1)
        return errors
    
    def _chi_squared_threshold(self, residual_variance, confidence=0.99):
        """Calculate threshold based on chi-squared distribution."""
        from scipy.stats import chi2
        n_features = self.pca.n_features_in_
        dof = n_features - self.n_components
        threshold = chi2.ppf(confidence, dof) * residual_variance / dof
        return threshold
    
    def _optimize_threshold(self, y_val, errors):
        """Find optimal threshold using validation data."""
        # Sort errors for binary search
        sorted_errors = np.sort(errors)
        best_threshold = sorted_errors[0]
        best_f1 = 0
        
        # Sample thresholds at various percentiles
        percentiles = np.linspace(0, 100, 1000)
        candidate_thresholds = np.percentile(sorted_errors, percentiles)
        
        for threshold in candidate_thresholds:
            preds = errors > threshold
            tp = np.sum((preds == 1) & (y_val == 1))
            fp = np.sum((preds == 1) & (y_val == 0))
            fn = np.sum((preds == 0) & (y_val == 1))
            
            if tp + fp == 0 or tp + fn == 0:
                continue
                
            prec = tp / (tp + fp)
            rec = tp / (tp + fn)
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
            
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        
        return best_threshold
    
    def predict(self, X):
        X_scaled = self.scaler.transform(X)
        errors = self._calculate_reconstruction_error(X_scaled)
        outliers_idx = np.where(errors > self.threshold)[0]
        return outliers_idx, errors
    
    def visualize(self, X, figsize=(15, 4)):
        """Comprehensive visualization of PCA anomaly detection."""
        X_scaled = self.scaler.transform(X)
        outliers_idx, errors = self.predict(X)
        
        # Create figure with subplots
        fig = plt.figure(figsize=figsize)
        
        # 1. PCA Projection Plot
        n_components = min(self.n_components, 3)
        if n_components >= 2:
            ax1 = plt.subplot(131)
            X_proj = self.pca.transform(X_scaled)
            scatter = ax1.scatter(X_proj[:, 0], X_proj[:, 1], 
                                 c=errors, cmap='viridis', alpha=0.6)
            ax1.scatter(X_proj[outliers_idx, 0], X_proj[outliers_idx, 1], 
                       edgecolors='red', facecolors='none', s=100, linewidths=1.5)
            ax1.set_title(f"PCA Projection (Components 1-2)")
            ax1.set_xlabel(f"PC1 ({self.explained_variance_ratio_[0]:.1%} var.)")
            ax1.set_ylabel(f"PC2 ({self.explained_variance_ratio_[1]:.1%} var.)")
            plt.colorbar(scatter, ax=ax1, label='Reconstruction Error')
        
        # 2. Explained Variance Plot
        ax2 = plt.subplot(132)
        components = np.arange(1, len(self.explained_variance_ratio_) + 1)
        ax2.bar(components, self.explained_variance_ratio_, 
               alpha=0.7, label='Individual')
        ax2.step(components, self.cumulative_variance_, 
                where='mid', linewidth=2, label='Cumulative')
        ax2.set_xlabel('Principal Components')
        ax2.set_ylabel('Explained Variance Ratio')
        ax2.set_title('Explained Variance')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Reconstruction Error Distribution
        ax3 = plt.subplot(133)
        n_bins = min(50, len(errors) // 10)
        ax3.hist(errors, bins=n_bins, alpha=0.7, label='All Data')
        ax3.hist(errors[outliers_idx], bins=n_bins, alpha=0.7, 
                color='red', label='Outliers')
        ax3.axvline(self.threshold, color='black', linestyle='--', 
                   label=f'Threshold: {self.threshold:.2f}')
        ax3.set_xlabel('Reconstruction Error')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Error Distribution')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Print summary statistics
        print(f"Number of outliers detected: {len(outliers_idx)}")
        # print(f"Mean reconstruction error: {errors.mean():.4f}")
        # print(f"Std reconstruction error: {errors.std():.4f}")
    
    def get_explained_variance(self):
        """Return explained variance information."""
        return {
            'individual': self.explained_variance_ratio_,
            'cumulative': self.cumulative_variance_,
            'total': self.cumulative_variance_[-1]
        }