import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense, Input, Dropout
import shap
import matplotlib.pyplot as plt
import numpy as np

def create_hybrid_model(input_shape, num_classes):
    """
    Creates a hybrid CNN-LSTM model for network security framework.
    
    Args:
        input_shape (tuple): The shape of the input data (time_steps, features).
        num_classes (int): The number of output classes.
        
    Returns:
        model (Sequential): The constructed Keras model.
    """
    model = Sequential([
        # Input layer
        Input(shape=input_shape),
        
        # 1D Convolutional layer for spatial feature extraction
        Conv1D(filters=64, kernel_size=3, activation='relu', padding='same'),
        
        # MaxPooling layer
        MaxPooling1D(pool_size=2),
        
        # LSTM layer to capture temporal sequences
        LSTM(units=50, activation='tanh'),
        
        # Optional: Add dropout for regularization if needed, but keeping it simple as requested
        # Dropout(0.2),
        
        # Dense output layer for multi-class classification
        Dense(units=num_classes, activation='softmax')
    ])
    
    return model

def compile_model(model):
    """
    Compiles the Keras model with Adam optimizer and categorical_crossentropy loss.
    
    Args:
        model (Sequential): The Keras model to compile.
        
    Returns:
        model (Sequential): The compiled Keras model.
    """
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def explain_prediction(model, background_data, sample, feature_names=None):
    """
    Generates a SHAP explanation for a specific prediction.
    
    Args:
        model: The compiled Keras model.
        background_data (np.ndarray): A representative sample of background data for SHAP.
        sample (np.ndarray): The specific 3D sample (1, time_steps, features) to explain.
        feature_names (list): List of feature names for the x-axis.
        
    Returns:
        shap_values: The calculated SHAP values.
    """
    # Initialize GradientExplainer (often more robust than DeepExplainer for TF 2.x)
    explainer = shap.GradientExplainer(model, background_data)
    
    # Calculate SHAP values for the sample
    # shap_values is typically a list of arrays (one per output class)
    # Each array has shape (samples, time_steps, features)
    shap_values = explainer.shap_values(sample)
    
    # Identify the predicted class
    pred_probs = model.predict(sample, verbose=0)
    pred_class_idx = np.argmax(pred_probs[0])
    
    # We explain the predicted class
    # Handle both list and single array output from SHAP
    if isinstance(shap_values, list):
        class_shap_values = shap_values[pred_class_idx]
    else:
        # If it's a single array, it might have shape (samples, time_steps, features, classes)
        # or similar depending on the explainer and TF version
        if len(shap_values.shape) == 4:
            class_shap_values = shap_values[:, :, :, pred_class_idx]
        else:
            class_shap_values = shap_values
            
    # Aggregate over time steps (mean of absolute values)
    # class_shap_values shape should now be (1, time_steps, features)
    feature_importance = np.mean(np.abs(class_shap_values[0]), axis=0)
    
    # Visualization
    plt.figure(figsize=(10, 6))
    if feature_names is None:
        feature_names = [f"Feature {i}" for i in range(len(feature_importance))]
        
    # Sort features by importance
    indices = np.argsort(feature_importance)
    plt.barh(range(len(indices)), feature_importance[indices], align='center')
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Mean Absolute SHAP Value (Impact on Prediction)')
    plt.title(f'Feature Contribution for Predicted Class: {pred_class_idx}')
    plt.tight_layout()
    
    # Save the plot
    plot_path = "remediation_explanation.png"
    plt.savefig(plot_path)
    plt.close()
    
    print(f"SHAP explanation plot saved to: {plot_path}")
    return shap_values

if __name__ == "__main__":
    # Example verification
    time_steps = 10
    features = 42 # Typical for UNSW-NB15 after preprocessing
    num_classes = 10 # Multi-class attack categories
    
    input_shape = (time_steps, features)
    
    model = create_hybrid_model(input_shape, num_classes)
    compiled_model = compile_model(model)
    
    print("Hybrid CNN-LSTM Model Summary:")
    compiled_model.summary()
    print("\nModel created and compiled successfully.")
