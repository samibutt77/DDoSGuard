import json
import numpy as np

# -------- CONFIG --------
RUN_LOG = "run_log.jsonl"
NN_LOG = "nn_log.jsonl"

# ------------------------

# Helper to read JSONL logs
def read_jsonl(path):
    entries = []
    with open(path, 'r') as f:
        for line in f:
            if line.strip():
                entries.append(json.loads(line))
    return entries

# Read logs
run_entries = read_jsonl(RUN_LOG)
nn_entries = read_jsonl(NN_LOG)

# Determine reference start time (earliest timestamp across all logs)
all_times = [e["time_ms"] for e in run_entries + nn_entries if "time_ms" in e]
t0 = min(all_times) if all_times else 0

# ---------------- Metric 1: Detection Lead Time ----------------
suspect_windows = [e for e in run_entries if e.get("evt")=="suspect_window"]
if suspect_windows:
    first_alert_time = min(e["time_ms"] for e in suspect_windows)
    detection_lead_time = first_alert_time - t0
else:
    detection_lead_time = None

# ---------------- Metric 2: Throughput ----------------
processed_flows = [e for e in nn_entries if e.get("evt")=="flow_classified"]
if processed_flows:
    timestamps = [e["time_ms"] for e in processed_flows]
    start_time = min(timestamps)
    end_time = max(timestamps)
    total_time_s = max((end_time - start_time)/1000.0, 1e-3)  # prevent division by zero
    throughput_pps = len(processed_flows)/total_time_s
    total_bits = len(processed_flows) * 512 * 8  # approximate 512 bytes per flow
    throughput_gbps = total_bits / total_time_s / 1e9
else:
    throughput_pps = throughput_gbps = 0

# ---------------- Metric 3: Latency ----------------
latencies = [e["time_ms"] - t0 for e in processed_flows if "time_ms" in e]
if latencies:
    avg_latency = np.mean(latencies)
    perc95_latency = np.percentile(latencies, 95)
else:
    avg_latency = perc95_latency = 0

# ---------------- Metric 4: Blocking Effectiveness ----------------
rtbh_blocked = [e for e in nn_entries if e.get("action")=="RTBH_ADD"]
ipt_blocked = [e for e in nn_entries if e.get("action")=="IPT_DROP"]
rate_limited = [e for e in nn_entries if e.get("action")=="IPT_RATE_LIMIT"]

attack_flows = [e for e in processed_flows if e.get("pred_label")!="BENIGN"]
benign_flows = [e for e in processed_flows if e.get("pred_label")=="BENIGN"]

attack_blocked = len([e for e in rtbh_blocked + ipt_blocked + rate_limited if e.get("src_ip")])
benign_blocked = 0  # refine if your logs include benign drops

attack_blocked_pct = (attack_blocked/len(attack_flows)*100) if attack_flows else 0
benign_blocked_pct = (benign_blocked/len(benign_flows)*100) if benign_flows else 0

# ---------------- Metric 5: Resource Utilization Placeholder ----------------
# This requires separate logging (GPU/CPU/memory), currently just set placeholders
cpu_usage = np.nan
gpu_usage = np.nan
memory_usage = np.nan

# ---------------- Summary ----------------
print("===== DDoS Detection Metrics Summary =====")
print(f"Detection Lead Time: {detection_lead_time:.2f} ms" if detection_lead_time is not None else "Detection Lead Time: N/A")
print(f"Throughput: {throughput_pps:.2f} packets/sec, {throughput_gbps:.4f} Gbps")
print(f"Average Latency: {avg_latency:.2f} ms, 95th percentile: {perc95_latency:.2f} ms")
print(f"Blocking Effectiveness: Attack traffic blocked ~{attack_blocked_pct:.2f}%, Benign impact ~{benign_blocked_pct:.2f}%")
print(f"Total flows processed: {len(processed_flows)}")
print(f"Total suspect windows: {len(suspect_windows)}")
print(f"Total RTBH actions: {len(rtbh_blocked)}, IPT drops: {len(ipt_blocked)}, IPT rate-limit: {len(rate_limited)}")
print(f"Resource Usage (placeholders): CPU {cpu_usage}, GPU {gpu_usage}, Memory {memory_usage}")
