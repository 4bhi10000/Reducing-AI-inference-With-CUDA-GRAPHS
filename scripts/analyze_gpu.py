
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

CSV_FILE = BASE_DIR / "results" / "gpu_monitor.csv"
GRAPH_DIR = BASE_DIR / "graphs"

if not CSV_FILE.exists():
    raise FileNotFoundError("gpu_monitor.csv not found!")

GRAPH_DIR.mkdir(exist_ok=True)

df = pd.read_csv(CSV_FILE)

# Clean NVIDIA CSV headers and values.
df.columns = [c.strip() for c in df.columns]

print("GPU MONITORING ANALYSIS")
print("=" * 60)

print("Total samples:", len(df))

print("\nAvailable columns:")
print(df.columns.tolist())

# Convert GPU measurements to numeric.
for col in df.columns:
    if col != "timestamp" and col != "name":
        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace("%", "", regex=False)
            .str.replace("MiB", "", regex=False)
            .str.replace("W", "", regex=False)
            .str.strip(),
            errors="coerce"
        )

# Locate columns despite possible unit suffixes.
def find_column(keyword):
    matches = [c for c in df.columns if keyword in c.lower()]
    if not matches:
        raise ValueError(f"Missing column containing: {keyword}")
    return matches[0]

util_col = find_column("utilization.gpu")
memory_col = find_column("memory.used")
temp_col = find_column("temperature.gpu")
power_col = find_column("power.draw")

# Summary statistics.
print("\nGPU UTILIZATION")
print("Average:", round(df[util_col].mean(), 2), "%")
print("Maximum:", round(df[util_col].max(), 2), "%")

print("\nGPU MEMORY")
print("Average:", round(df[memory_col].mean(), 2), "MiB")
print("Maximum:", round(df[memory_col].max(), 2), "MiB")

print("\nGPU TEMPERATURE")
print("Average:", round(df[temp_col].mean(), 2), "C")
print("Maximum:", round(df[temp_col].max(), 2), "C")

print("\nGPU POWER")
print("Average:", round(df[power_col].mean(), 2), "W")
print("Maximum:", round(df[power_col].max(), 2), "W")

# Save summary.
summary = pd.DataFrame({
    "Metric": [
        "Average GPU Utilization (%)",
        "Maximum GPU Utilization (%)",
        "Average GPU Memory (MiB)",
        "Maximum GPU Memory (MiB)",
        "Average Temperature (C)",
        "Maximum Temperature (C)",
        "Average Power (W)",
        "Maximum Power (W)"
    ],
    "Value": [
        df[util_col].mean(),
        df[util_col].max(),
        df[memory_col].mean(),
        df[memory_col].max(),
        df[temp_col].mean(),
        df[temp_col].max(),
        df[power_col].mean(),
        df[power_col].max()
    ]
})

summary.to_csv(
    BASE_DIR / "results" / "gpu_analysis_summary.csv",
    index=False
)

# GPU utilization graph.
plt.figure(figsize=(10, 5))
plt.plot(df[util_col])
plt.title("GPU Utilization During Benchmark")
plt.xlabel("Monitoring Sample")
plt.ylabel("GPU Utilization (%)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(GRAPH_DIR / "gpu_utilization.png", dpi=300)
plt.close()

# GPU memory graph.
plt.figure(figsize=(10, 5))
plt.plot(df[memory_col])
plt.title("GPU Memory Usage During Benchmark")
plt.xlabel("Monitoring Sample")
plt.ylabel("Memory Used (MiB)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(GRAPH_DIR / "gpu_memory.png", dpi=300)
plt.close()

print("\nAnalysis completed!")
print("Saved: results/gpu_analysis_summary.csv")
print("Saved: graphs/gpu_utilization.png")
print("Saved: graphs/gpu_memory.png")
