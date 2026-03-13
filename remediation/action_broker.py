import datetime
import logging
import time

# Configure logging for remediation actions
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("remediation_log.log"),
        logging.StreamHandler()
    ]
)

class ActionBroker:
    def __init__(self):
        """
        Initialize the Action Broker for autonomous network remediation.
        """
        self.action_history = []

    def _log_action(self, action_name, target, details, detection_time=None):
        """
        Internal helper to log actions and calculate Time-to-Mitigation (TTM).
        """
        mitigation_time = datetime.datetime.now()
        ttm = None
        
        if detection_time:
            # detection_time should be a datetime object
            ttm = (mitigation_time - detection_time).total_seconds()
        
        log_entry = {
            'timestamp': mitigation_time.isoformat(),
            'action': action_name,
            'target': target,
            'details': details,
            'ttm_seconds': ttm
        }
        
        self.action_history.append(log_entry)
        
        ttm_str = f" | TTM: {ttm:.4f}s" if ttm is not None else ""
        logging.info(f"REMEDIATION EXECUTED: {action_name} on {target} ({details}){ttm_str}")
        return log_entry

    def block_ip(self, ip_address, detection_time=None):
        """
        Simulates adding an IP to an IPTables firewall.
        Used for High severity threats (e.g., DoS, Shellcode).
        """
        # Simulate command execution delay
        time.sleep(0.05) 
        details = "iptables -A INPUT -s {} -j DROP".format(ip_address)
        return self._log_action("BLOCK_IP", ip_address, details, detection_time)

    def isolate_node(self, node_id, detection_time=None):
        """
        Simulates VLAN isolation.
        Used for Critical/High severity threats (e.g., Worms, Backdoor).
        """
        time.sleep(0.1)
        details = "Moving node {} to Isolated VLAN (ID: 999)".format(node_id)
        return self._log_action("ISOLATE_NODE", node_id, details, detection_time)

    def rate_limit(self, connection_id, detection_time=None):
        """
        Simulates rate limiting for medium severity threats.
        Used for Medium severity threats (e.g., Fuzzers, Generic).
        """
        time.sleep(0.02)
        details = "Applying tc qdisc rate limit (100kbps) to connection {}".format(connection_id)
        return self._log_action("RATE_LIMIT", connection_id, details, detection_time)

    def execute_policy(self, triage_result, target_info, detection_time=None):
        """
        Autonomous policy engine that selects remediation based on Tier 2 Triage output.
        
        Args:
            triage_result (dict): Output from TriageEngine (attack_type, severity_score, priority).
            target_info (str): The target identifier (IP, Node ID, or Connection ID).
            detection_time (datetime): When the threat was first detected.
        """
        severity = triage_result.get('severity_score', 0)
        priority = triage_result.get('priority', 'Low')
        
        if severity >= 9 or priority == 'High' and triage_result['attack_type'] in ['Worms', 'Backdoor']:
            return self.isolate_node(target_info, detection_time)
        elif severity >= 7 or priority == 'High':
            return self.block_ip(target_info, detection_time)
        elif severity >= 4 or priority == 'Medium':
            return self.rate_limit(target_info, detection_time)
        else:
            logging.info(f"No autonomous action taken for {triage_result['attack_type']} (Severity: {severity}). Monitoring only.")
            return None

if __name__ == "__main__":
    # Example verification
    broker = ActionBroker()
    
    # Mock detection time (e.g., 0.5 seconds ago)
    mock_detection_time = datetime.datetime.now() - datetime.timedelta(seconds=0.5)
    
    print("--- Verifying Autonomous Remediation Actions ---")
    
    # Case 1: High Severity (DoS)
    triage_dos = {'attack_type': 'DoS', 'severity_score': 8, 'priority': 'High'}
    broker.execute_policy(triage_dos, "192.168.1.100", mock_detection_time)
    
    # Case 2: Critical Severity (Worms)
    triage_worms = {'attack_type': 'Worms', 'severity_score': 10, 'priority': 'High'}
    broker.execute_policy(triage_worms, "Server-Node-01", mock_detection_time)
    
    # Case 3: Medium Severity (Generic)
    triage_gen = {'attack_type': 'Generic', 'severity_score': 4, 'priority': 'Medium'}
    broker.execute_policy(triage_gen, "Conn-ID-456", mock_detection_time)
    
    # Case 4: Low Severity (Reconnaissance)
    triage_recon = {'attack_type': 'Reconnaissance', 'severity_score': 2, 'priority': 'Low'}
    broker.execute_policy(triage_recon, "192.168.1.105", mock_detection_time)

    print("\n--- Action History Summary ---")
    for entry in broker.action_history:
        print(f"{entry['timestamp']} | {entry['action']} on {entry['target']} | TTM: {entry['ttm_seconds']:.4f}s")
