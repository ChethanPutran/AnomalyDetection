import matplotlib.pyplot as plt
import numpy as np
from src.models.base import AnomalyDetector
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_recall_curve, auc
import warnings

class IsoForestDetector(AnomalyDetector):
    def __init__(self, contamination=0.01, n_estimators=100, 
                 max_samples='auto', max_features=1.0, 
                 bootstrap=False, random_state=42, 
                 optimize_threshold=True):
        """
        Isolation Forest Anomaly Detector
        
        Parameters:
        -----------
        contamination : float, default=0.01
            Expected proportion of outliers in the data
        n_estimators : int, default=100
            Number of trees in the forest
        max_samples : int or float, default='auto'
            Number of samples to draw for each tree
        max_features : int or float, default=1.0
            Number of features to draw for each tree
        bootstrap : bool, default=False
            Whether to sample with replacement
        random_state : int, default=42
            Random seed for reproducibility
        optimize_threshold : bool, default=False
            Whether to optimize the threshold using validation data
        """
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.optimize_threshold = optimize_threshold
        
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            max_samples=max_samples,
            max_features=max_features,
            bootstrap=bootstrap,
            random_state=random_state
        )
        
        self.threshold = 0.0  # Default threshold for Isolation Forest
        self.feature_importances_ = None
        self.X_train_ref = None
        
    def fit(self, X, validation_data=None):
        """Fit the Isolation Forest model."""
        self.X_train_ref = X
        self.model.fit(X)
        
        # Get anomaly scores on training data
        train_scores = self.model.score_samples(X)
        
        # Calculate feature importances
        self._calculate_feature_importances(X)
        
        if validation_data is not None and self.optimize_threshold:
            X_val, y_val = validation_data
            val_scores = self.model.score_samples(X_val)
            self.threshold = self._optimize_threshold(y_val, val_scores)
        else:
            # Use the default Isolation Forest threshold (0)
            self.threshold = 0.0
        print(f"Threshold set to: {self.threshold:.4f}")
        # Store training scores statistics
        self.train_scores_mean_ = train_scores.mean()
        self.train_scores_std_ = train_scores.std()
        
        # print(f"Training complete. Mean score: {self.train_scores_mean_:.4f}, "
        #       f"Std: {self.train_scores_std_:.4f}")
        
    def _calculate_feature_importances(self, X):
        """Calculate feature importances for anomaly detection."""
        n_features = X.shape[1]
        importances = np.zeros(n_features)
        
        # Simple method: average depth across all trees
        for tree in self.model.estimators_:
            # Get feature usage in the tree
            feature = tree.tree_.feature
            # Only consider internal nodes (feature >= 0)
            valid_features = feature[feature >= 0]
            unique, counts = np.unique(valid_features, return_counts=True)
            for f, cnt in zip(unique, counts):
                importances[f] += cnt
        
        if importances.sum() > 0:
            self.feature_importances_ = importances / importances.sum()
        else:
            self.feature_importances_ = np.ones(n_features) / n_features
            
    def _optimize_threshold(self, y_val, scores):
        """Optimize threshold using validation data."""
        # Invert scores since Isolation Forest returns negative scores for anomalies
        # Lower scores = more anomalous, but we want higher = anomalous
        # So we use -scores
        scores_normalized = -scores
        
        # Find threshold that maximizes F1 score
        best_threshold = 0
        best_f1 = 0
        
        # Sample thresholds
        min_score, max_score = scores_normalized.min(), scores_normalized.max()
        thresholds = np.linspace(min_score, max_score, 1000)
        
        for threshold in thresholds:
            preds = scores_normalized > threshold
            f1 = f1_score(y_val, preds, zero_division=0)
            
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        
        # Convert back to original score scale
        return -best_threshold
    
    def predict(self, X):
        """Predict anomalies in X."""
        scores = self.model.score_samples(X)
        
        # Note: Isolation Forest returns negative scores for anomalies
        # So we compare with threshold (default is 0)
        outliers_idx = np.where(scores < self.threshold)[0]
        
        # Return normalized scores (higher = more anomalous)
        normalized_scores = -scores
        return outliers_idx, normalized_scores
    
    def visualize(self, X, figsize=(15, 10)):
        """Comprehensive visualization of Isolation Forest results."""
        outliers_idx, scores = self.predict(X)
        
        fig = plt.figure(figsize=figsize)
        
        # 1. Score Distribution
        ax1 = plt.subplot(221)
        ax1.hist(scores, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
        ax1.axvline(x=-self.threshold, color='red', linestyle='--', 
                   label=f'Threshold: {-self.threshold:.3f}')
        ax1.set_xlabel('Anomaly Score (higher = more anomalous)')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Anomaly Score Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Feature Importances
        if self.feature_importances_ is not None:
            ax2 = plt.subplot(222)
            n_features = len(self.feature_importances_)
            features = [f'F{i}' for i in range(n_features)]
            
            sorted_idx = np.argsort(self.feature_importances_)[::-1]
            ax2.bar(range(n_features), self.feature_importances_[sorted_idx])
            ax2.set_xlabel('Feature Index')
            ax2.set_ylabel('Importance')
            ax2.set_title('Feature Importances for Anomaly Detection')
            ax2.set_xticks(range(n_features))
            ax2.set_xticklabels([features[i] for i in sorted_idx], rotation=45)
            ax2.grid(True, alpha=0.3, axis='y')
        
        # 3. 2D Projection (if data is 2D or we reduce it)
        ax3 = plt.subplot(223)
        
        if X.shape[1] == 2:
            # Use original features
            x1, x2 = X[:, 0], X[:, 1]
            xlabel, ylabel = 'Feature 0', 'Feature 1'
        elif X.shape[1] > 2:
            # Use first two principal components for visualization
            from sklearn.decomposition import PCA
            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(X)
            x1, x2 = X_pca[:, 0], X_pca[:, 1]
            xlabel = f'PC1 ({pca.explained_variance_ratio_[0]:.1%} var.)'
            ylabel = f'PC2 ({pca.explained_variance_ratio_[1]:.1%} var.)'
        else:
            # 1D data - show distribution with anomalies
            ax3.clear()
            ax3 = plt.subplot(223)
            ax3.hist(X.flatten(), bins=50, alpha=0.5, label='All data')
            ax3.hist(X[outliers_idx].flatten(), bins=50, alpha=0.8, 
                    color='red', label='Outliers')
            ax3.set_xlabel('Feature Value')
            ax3.set_ylabel('Frequency')
            ax3.set_title('Feature Distribution with Outliers')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()
            return
        
        # Scatter plot for 2D data
        scatter = ax3.scatter(x1, x2, c=scores, cmap='coolwarm', 
                            alpha=0.6, s=20)
        ax3.scatter(x1[outliers_idx], x2[outliers_idx], 
                   edgecolors='black', facecolors='none', 
                   s=100, linewidths=1.5, label='Outliers')
        ax3.set_xlabel(xlabel)
        ax3.set_ylabel(ylabel)
        ax3.set_title('Data Projection with Anomaly Scores')
        plt.colorbar(scatter, ax=ax3, label='Anomaly Score')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Tree Depth Distribution
        ax4 = plt.subplot(224)
        # Get average path lengths from a sample of trees
        n_trees_to_plot = min(10, self.n_estimators)
        avg_path_lengths = []
        
        for i in range(n_trees_to_plot):
            tree = self.model.estimators_[i]
            # Get path lengths for training data
            path_lengths = tree.decision_path(self.X_train_ref[:100]).toarray().sum(axis=1)
            avg_path_lengths.append(path_lengths)
        
        # Box plot of path lengths
        box = ax4.boxplot(avg_path_lengths, patch_artist=True)
        # Customize box plot colors
        for patch in box['boxes']:
            patch.set_facecolor('lightgreen')
            patch.set_alpha(0.7)
        
        ax4.set_xlabel('Tree Index')
        ax4.set_ylabel('Path Length (samples)')
        ax4.set_title(f'Path Length Distribution (First {n_trees_to_plot} Trees)')
        ax4.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.show()
        
        # Print summary statistics
        print(f"Number of outliers detected: {len(outliers_idx)}")
        # print(f"Detection rate: {len(outliers_idx)/len(X):.2%}")
        # print(f"Mean anomaly score: {scores.mean():.4f}")
        # print(f"Std anomaly score: {scores.std():.4f}")
        # if self.feature_importances_ is not None:
        #     print(f"Top 3 important features: {np.argsort(self.feature_importances_)[-3:][::-1]}")
    
    def get_model_params(self):
        """Get the model parameters."""
        return {
            'n_estimators': self.n_estimators,
            'max_samples': self.max_samples,
            'max_features': self.max_features,
            'bootstrap': self.bootstrap,
            'contamination': self.contamination
        }
    
    def get_feature_importances(self):
        """Get feature importances."""
        return self.feature_importances_