import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import os

class UNSWDataLoader:
    def __init__(self, time_steps=10):
        """
        Initialize the data loader for UNSW-NB15 dataset.
        
        Args:
            time_steps (int): The number of time steps for the 3D reshape (samples, time_steps, features).
        """
        self.time_steps = time_steps
        self.scaler = MinMaxScaler()
        self.label_encoder = LabelEncoder()
        
    def load_data(self, train_path, test_path=None):
        """
        Load training and optional testing datasets.
        """
        if not os.path.exists(train_path):
            raise FileNotFoundError(f"Training file not found at: {train_path}")
            
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path) if test_path and os.path.exists(test_path) else None
        
        return train_df, test_df

    def preprocess(self, df, is_training=True):
        """
        Preprocess the dataframe: Label encoding, Scaling, and Reshaping.
        
        Args:
            df (pd.DataFrame): The input dataframe.
            is_training (bool): Whether this is the training set (to fit the encoders/scalers).
            
        Returns:
            X (np.ndarray): 3D features (samples, time_steps, features).
            y (np.ndarray): Label encoded target.
        """
        # 1. Identify categorical and numerical columns
        # In UNSW-NB15, common categorical features are: 'proto', 'service', 'state'
        # Target column is 'attack_cat' (multi-class) or 'label' (binary)
        
        # Handling missing values if any
        df = df.fillna(0)
        
        # Label encoding for the attack types (target)
        if 'attack_cat' in df.columns:
            target_col = 'attack_cat'
        else:
            # Fallback to 'label' if 'attack_cat' is not present
            target_col = 'label'
            
        if is_training:
            y = self.label_encoder.fit_transform(df[target_col].astype(str))
        else:
            y = self.label_encoder.transform(df[target_col].astype(str))
            
        # Drop non-numeric or redundant columns for features
        # Typically 'id' and the target column are dropped
        drop_cols = [target_col, 'id'] if 'id' in df.columns else [target_col]
        X_raw = df.drop(columns=drop_cols)
        
        # One-hot encoding or label encoding for other categorical features if they exist
        # For simplicity and following user request, we focus on Label Encoding for attack types.
        # However, we should also handle other categorical features to make them numeric for scaling.
        categorical_cols = X_raw.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            le = LabelEncoder()
            X_raw[col] = le.fit_transform(X_raw[col].astype(str))
            
        # 2. Min-Max scaling for numerical features
        if is_training:
            X_scaled = self.scaler.fit_transform(X_raw)
        else:
            X_scaled = self.scaler.transform(X_raw)
            
        # 3. Reshaping into 3D format (samples, time_steps, features)
        # We use a sliding window approach for time_steps
        X_3d, y_3d = self._create_sequences(X_scaled, y)
        
        return X_3d, y_3d

    def _create_sequences(self, data, labels):
        """
        Creates sequences for the hybrid CNN-LSTM model.
        """
        X_seq, y_seq = [], []
        for i in range(len(data) - self.time_steps + 1):
            X_seq.append(data[i : (i + self.time_steps)])
            # We take the label of the last element in the sequence
            y_seq.append(labels[i + self.time_steps - 1])
            
        return np.array(X_seq), np.array(y_seq)

if __name__ == "__main__":
    # Example usage with dummy data
    data = {
        'id': range(1, 21),
        'proto': ['tcp']*10 + ['udp']*10,
        'service': ['-']*20,
        'state': ['CON']*20,
        'attack_cat': ['Normal']*10 + ['Generic']*10,
        'sbytes': np.random.randint(100, 1000, 20),
        'dbytes': np.random.randint(100, 1000, 20)
    }
    df = pd.DataFrame(data)
    
    loader = UNSWDataLoader(time_steps=5)
    print("Initial DataFrame head:")
    print(df.head())
    
    X, y = loader.preprocess(df)
    print(f"\nProcessed features shape: {X.shape}") # Expected: (16, 5, 5) - (20-5+1), 5 time steps, 5 features (proto, service, state, sbytes, dbytes)
    print(f"Processed labels shape: {y.shape}")
    print("\nUNSW-NB15 Data Loader initialized and verified with dummy data.")
