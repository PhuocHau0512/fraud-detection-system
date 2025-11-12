import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_columns = None
    
    def create_sample_data(self, n_samples=10000):
        """Create synthetic credit card transaction data for demonstration"""
        np.random.seed(42)
        
        data = {}
        # Create 28 principal components (V1-V28) as in real credit card data
        for i in range(1, 29):
            # Create realistic distributions for PCA components
            data[f'V{i}'] = np.random.normal(0, 1 + i*0.1, n_samples)
        
        # Time feature (seconds since first transaction)
        data['Time'] = np.arange(n_samples)
        
        # Amount feature (exponential distribution similar to real transactions)
        data['Amount'] = np.random.exponential(88, n_samples)
        
        df = pd.DataFrame(data)
        
        # Create fraud patterns (0.5% fraud rate - realistic for credit card fraud)
        n_frauds = int(n_samples * 0.005)
        fraud_indices = np.random.choice(n_samples, n_frauds, replace=False)
        
        # Modify features for fraud cases to create realistic patterns
        for idx in fraud_indices:
            # Fraud transactions often have different patterns in PCA components
            df.loc[idx, 'V1'] += np.random.normal(2, 0.5)
            df.loc[idx, 'V2'] -= np.random.normal(1.5, 0.5)
            df.loc[idx, 'V3'] += np.random.normal(1, 0.3)
            df.loc[idx, 'V4'] += np.random.normal(2.5, 0.7)
            df.loc[idx, 'V7'] -= np.random.normal(1.2, 0.4)
            df.loc[idx, 'V11'] += np.random.normal(1.8, 0.6)
            df.loc[idx, 'V12'] -= np.random.normal(1.3, 0.4)
            df.loc[idx, 'V14'] += np.random.normal(2.2, 0.8)
            df.loc[idx, 'V17'] -= np.random.normal(1.7, 0.5)
            
            # Fraud transactions are typically larger
            df.loc[idx, 'Amount'] *= np.random.uniform(2, 8)
        
        # Add Class column
        df['Class'] = 0
        df.loc[fraud_indices, 'Class'] = 1
        
        return df
    
    def load_and_preprocess(self, file_path):
        """Load and preprocess credit card data"""
        try:
            # Load data
            df = pd.read_csv(file_path)
            
            # Basic validation
            required_columns = ['Time', 'Amount', 'Class']
            if not all(col in df.columns for col in required_columns):
                raise ValueError("Dataset missing required columns")
            
            # Handle missing values if any
            df.fillna(method='ffill', inplace=True)
            
            return df
            
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def prepare_features(self, df, use_columns=None):
        """Prepare features for training"""
        if use_columns is None:
            # Use all V* columns plus Time and Amount
            use_columns = [col for col in df.columns if col.startswith('V')] + ['Time', 'Amount']
        
        self.feature_columns = use_columns
        X = df[use_columns]
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        return X_scaled, df['Class']
    
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """Split data into train and test sets"""
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    
    def get_feature_names(self):
        """Get feature column names"""
        return self.feature_columns