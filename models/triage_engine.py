import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

class TriageEngine:
    def __init__(self):
        """
        Initialize the Triage Engine with predefined attack impacts.
        Maps detected attack types to Severity Scores (0-10) and Priority Levels.
        """
        # Predefined attack impact dictionary for UNSW-NB15 categories
        # Severity: 0-10 scale, Priority: Low, Medium, High
        self.impact_map = {
            'Normal':        {'severity': 0,  'priority': 'Low'},
            'Analysis':      {'severity': 3,  'priority': 'Low'},
            'Backdoor':      {'severity': 7,  'priority': 'High'},
            'DoS':           {'severity': 8,  'priority': 'High'},
            'Exploits':      {'severity': 6,  'priority': 'Medium'},
            'Fuzzers':       {'severity': 5,  'priority': 'Medium'},
            'Generic':       {'severity': 4,  'priority': 'Medium'},
            'Reconnaissance':{'severity': 2,  'priority': 'Low'},
            'Shellcode':     {'severity': 9,  'priority': 'High'},
            'Worms':         {'severity': 10, 'priority': 'High'}
        }
        
        self.rf_classifier = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
        self.label_encoder = LabelEncoder()
        
        # Fit label encoder on known categories
        self.categories = list(self.impact_map.keys())
        self.label_encoder.fit(self.categories)

    def train_triage_model(self):
        """
        Trains a lightweight Random Forest model to map encoded labels to severity scores.
        In a real scenario, this would learn from historical triage data.
        For now, it's a lightweight mapper to demonstrate the logic.
        """
        X = self.label_encoder.transform(self.categories).reshape(-1, 1)
        y_severity = [self.impact_map[cat]['severity'] for cat in self.categories]
        
        # Train to predict severity score from the label index
        self.rf_classifier.fit(X, y_severity)
        print("Triage RF Classifier trained on impact dictionary.")

    def triage_prediction(self, attack_label_index):
        """
        Triage the output from the Tier 1 model.
        
        Args:
            attack_label_index (int): The label index predicted by the Tier 1 model.
            
        Returns:
            dict: Triage results containing attack type, severity score, and priority.
        """
        # Get the string label from index
        attack_type = self.label_encoder.inverse_transform([attack_label_index])[0]
        
        # Use RF to "predict" severity (as a lightweight demonstrator)
        severity_score = self.rf_classifier.predict([[attack_label_index]])[0]
        
        # Look up priority from map (can also be learned, but map is more reliable for policy)
        priority = self.impact_map.get(attack_type, {'priority': 'Unknown'})['priority']
        
        return {
            'attack_type': attack_type,
            'severity_score': int(severity_score),
            'priority': priority
        }

    def batch_triage(self, attack_indices):
        """
        Process a batch of predictions from Tier 1.
        """
        results = []
        for idx in attack_indices:
            results.append(self.triage_prediction(idx))
        return pd.DataFrame(results)

if __name__ == "__main__":
    # Example usage
    triage = TriageEngine()
    triage.train_triage_model()
    
    # Simulate Tier 1 model outputs (label indices)
    # Let's say: 0=Normal, 3=DoS, 7=Reconnaissance, 8=Shellcode (indices vary by encoder)
    sample_indices = triage.label_encoder.transform(['Normal', 'DoS', 'Reconnaissance', 'Shellcode', 'Worms'])
    
    print("\n--- Triage Results for Sample Tier 1 Outputs ---")
    results_df = triage.batch_triage(sample_indices)
    print(results_df)
