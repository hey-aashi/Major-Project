import sys
import os

# Add the project root to sys.path to allow importing from models
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pandas as pd
import logging
from models.detection_model import create_hybrid_model, compile_model
from models.triage_engine import TriageEngine

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

class AdversarialTester:
    def __init__(self, model, triage_engine, feature_names):
        self.model = model
        self.triage = triage_engine
        self.feature_names = feature_names
        
    def generate_ddos_sample(self, time_steps, features):
        """
        Generates a synthetic base DDoS sample.
        In a real scenario, this would be a real DDoS sample from the dataset.
        """
        # Create a base sample that looks "malicious" (e.g., high rate, high sbytes)
        sample = np.random.rand(1, time_steps, features) * 0.5
        
        # Manually increase values for 'rate', 'sbytes', 'sttl' if they exist in feature_names
        for i, name in enumerate(self.feature_names):
            if name in ['rate', 'sbytes', 'sttl', 'spkts']:
                sample[0, :, i] += 0.4 # Shift values to make it "attack-like"
                
        return sample

    def perturb_sample(self, sample, noise_level=0.1):
        """
        Adds slight perturbations (jitter/noise) to the input features.
        """
        noise = np.random.normal(0, noise_level, sample.shape)
        return np.clip(sample + noise, 0, 1)

    def test_robustness(self, num_trials=100, noise_levels=[0.01, 0.05, 0.1, 0.2]):
        """
        Tests model robustness across different noise levels.
        """
        time_steps, features = self.model.input_shape[1], self.model.input_shape[2]
        base_sample = self.generate_ddos_sample(time_steps, features)
        
        # Get target index for DDoS
        # Note: In our triage engine 'DoS' is the key
        try:
            target_idx = self.triage.label_encoder.transform(['DoS'])[0]
        except:
            # Fallback if label encoding differs
            target_idx = 1
            
        report = []
        
        print(f"\n{'Noise Level':<15} | {'Detection Rate':<15} | {'Status'}")
        print("-" * 50)
        
        for noise in noise_levels:
            correct_detections = 0
            for _ in range(num_trials):
                perturbed = self.perturb_sample(base_sample, noise)
                pred_probs = self.model.predict(perturbed, verbose=0)
                pred_idx = np.argmax(pred_probs[0])
                
                if pred_idx == target_idx:
                    correct_detections += 1
            
            detection_rate = correct_detections / num_trials
            status = "Robust" if detection_rate > 0.8 else "Vulnerable"
            
            print(f"{noise:<15.2f} | {detection_rate:<15.2%} | {status}")
            report.append({
                'noise_level': noise,
                'detection_rate': detection_rate,
                'status': status
            })
            
        return report

if __name__ == "__main__":
    # Setup parameters matching our project
    time_steps = 5
    features = 10
    num_classes = 10
    feature_names = ['dur', 'proto', 'service', 'state', 'spkts', 'dpkts', 'sbytes', 'dbytes', 'rate', 'sttl']
    
    # Initialize components
    model = create_hybrid_model((time_steps, features), num_classes)
    model = compile_model(model)
    
    triage = TriageEngine()
    triage.train_triage_model()
    
    # Start Adversarial Test
    tester = AdversarialTester(model, triage, feature_names)
    
    print("="*50)
    print("ADVERSARIAL ROBUSTNESS TEST: DDoS PERTURBATION")
    print("="*50)
    print(f"Base Attack Type: DoS")
    print(f"Trials per level: 50")
    
    report = tester.test_robustness(num_trials=50)
    
    print("\nRobustness analysis complete. Report generated.")
