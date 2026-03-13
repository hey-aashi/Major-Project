import numpy as np
import pandas as pd
import datetime
import time
import logging
from data_preprocessing.loader import UNSWDataLoader
from models.detection_model import create_hybrid_model, compile_model, explain_prediction
from models.triage_engine import TriageEngine
from remediation.action_broker import ActionBroker

# Configure main logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

class SecurityFramework:
    def __init__(self, time_steps=10, features=42, num_classes=10):
        """
        Integrates Detection, Triage, and Remediation tiers.
        """
        self.loader = UNSWDataLoader(time_steps=time_steps)
        self.triage = TriageEngine()
        self.broker = ActionBroker()
        
        # Initialize and compile the Detection Model
        input_shape = (time_steps, features)
        self.detector = create_hybrid_model(input_shape, num_classes)
        self.detector = compile_model(self.detector)
        
        # Train triage engine on its internal mapping
        self.triage.train_triage_model()
        
        # For performance metrics
        self.ground_truth = []
        self.predictions = []
        self.ttm_history = []

    def simulate_packet_stream(self, X_stream, y_stream, targets, feature_names=None):
        """
        Simulates a stream of network packets.
        
        Args:
            X_stream (np.ndarray): 3D input data (samples, time_steps, features).
            y_stream (np.ndarray): Actual labels for verification.
            targets (list): Target identifiers for each sample (e.g., IPs).
            feature_names (list): Names of the features for SHAP.
        """
        logging.info(f"Starting simulation for {len(X_stream)} packets...")
        explained_once = False # Explain only the first attack for efficiency
        
        for i in range(len(X_stream)):
            # Capture detection start time
            detection_start = datetime.datetime.now()
            
            # Tier 1: Detection
            # Reshape for single sample prediction: (1, time_steps, features)
            packet = X_stream[i:i+1]
            pred_probs = self.detector.predict(packet, verbose=0)
            pred_label_idx = np.argmax(pred_probs)
            
            # Store for metrics
            self.ground_truth.append(y_stream[i])
            self.predictions.append(pred_label_idx)
            
            # Tier 2: Triage (only if not 'Normal')
            # Assuming 'Normal' is a specific label. Let's find it from the triage encoder.
            normal_idx = self.triage.label_encoder.transform(['Normal'])[0]
            
            if pred_label_idx != normal_idx:
                triage_result = self.triage.triage_prediction(pred_label_idx)
                logging.warning(f"ALERT: Detected {triage_result['attack_type']} (Severity: {triage_result['severity_score']})")
                
                # Generate explanation for the first detection to justify action
                if not explained_once:
                    # Use a small subset of the stream as background data for SHAP
                    background_data = X_stream[:10]
                    explain_prediction(self.detector, background_data, packet, feature_names)
                    explained_once = True
                
                # Tier 3: Remediation
                target = targets[i]
                action_entry = self.broker.execute_policy(triage_result, target, detection_start)
                
                if action_entry and action_entry['ttm_seconds'] is not None:
                    self.ttm_history.append(action_entry['ttm_seconds'])
            
            # Small delay to simulate real-time processing
            time.sleep(0.01)

    def generate_performance_report(self):
        """
        Generates a report with Accuracy, FPR, and average TTM.
        """
        y_true = np.array(self.ground_truth)
        y_pred = np.array(self.predictions)
        
        # Accuracy
        accuracy = np.mean(y_true == y_pred)
        
        # False Positive Rate (FPR)
        # FPR = FP / (FP + TN)
        # Normal index
        normal_idx = self.triage.label_encoder.transform(['Normal'])[0]
        
        # Negatives are 'Normal' in ground truth
        negatives_mask = (y_true == normal_idx)
        tn = np.sum((y_pred[negatives_mask] == normal_idx))
        fp = np.sum((y_pred[negatives_mask] != normal_idx))
        
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        # Average TTM
        avg_ttm = np.mean(self.ttm_history) if self.ttm_history else 0
        
        print("\n" + "="*40)
        print("SECURITY FRAMEWORK PERFORMANCE REPORT")
        print("="*40)
        print(f"Total Packets Processed: {len(self.ground_truth)}")
        print(f"Accuracy:                {accuracy:.4%}")
        print(f"False Positive Rate:     {fpr:.4%}")
        print(f"Average Time-to-Mitigation: {avg_ttm:.4f}s")
        print("="*40)
        
        return {
            'accuracy': accuracy,
            'fpr': fpr,
            'avg_ttm': avg_ttm
        }

if __name__ == "__main__":
    # Setup dummy data for verification
    time_steps = 5
    features = 10
    num_classes = 10
    num_samples = 20
    
    # Initialize framework
    framework = SecurityFramework(time_steps=time_steps, features=features, num_classes=num_classes)
    
    # Create synthetic stream
    X_dummy = np.random.rand(num_samples, time_steps, features)
    # Randomly assign labels from the triage categories
    y_dummy = framework.triage.label_encoder.transform(
        np.random.choice(framework.triage.categories, num_samples)
    )
    targets_dummy = [f"192.168.1.{100+i}" for i in range(num_samples)]
    
    # Feature names for SHAP (example for UNSW-NB15)
    feature_names = ['dur', 'proto', 'service', 'state', 'spkts', 'dpkts', 'sbytes', 'dbytes', 'rate', 'sttl']
    
    # Run integration simulation
    framework.simulate_packet_stream(X_dummy, y_dummy, targets_dummy, feature_names=feature_names)
    
    # Generate report
    framework.generate_performance_report()
