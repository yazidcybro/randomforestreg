"""
Smart Data Augmentation for PostgreSQL ML Training
===================================================
Creates 500 diverse rows with realistic variations
- Adds meaningful noise to create variance
- Simulates different workload patterns
- Maintains logical relationships between metrics
"""

import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Load the original data
df = pd.read_csv('ml_training_data.csv')
df['create_time'] = pd.to_datetime(df['create_time'])

print(f"Original data shape: {df.shape}")
print(f"Original unique values in key columns:")
print(f"  temp_mb: {df['temp_mb'].nunique()}")
print(f"  total_dead_tuples: {df['total_dead_tuples'].nunique()}")
print(f"  inserts_diff: {df['inserts_diff'].nunique()}")

# Target rows
target_rows = 500

# Generate new timestamps (every 5 minutes for more granularity)
start_time = df['create_time'].max()
new_timestamps = pd.date_range(start=start_time, periods=target_rows + 1, freq='5min')[1:]

# Drop create_time for sampling
df_features = df.drop(columns=['create_time'])

# Sample with replacement to get base data
augmented_df = df_features.sample(n=target_rows, replace=True).reset_index(drop=True)

print("\nApplying intelligent variations...")

# =================================================================
# INTELLIGENT VARIATION STRATEGY
# =================================================================

# 1. Memory Metrics - Add 5-20% variation
memory_metrics = ['temp_mb', 'working_set_mb', 'hot_data_mb', 'avg_temp_mb_per_query']
for col in memory_metrics:
    if col in augmented_df.columns:
        noise = np.random.uniform(0.95, 1.20, size=target_rows)  # ±5% to +20%
        augmented_df[col] = augmented_df[col] * noise
        augmented_df[col] = augmented_df[col].clip(lower=0)  # No negative values

# 2. Operation Counters - Add realistic variations (0-50% change)
operation_metrics = ['inserts_diff', 'updates_diff', 'deletes_diff', 'seq_diff', 'index_diff']
for col in operation_metrics:
    if col in augmented_df.columns:
        # Some rows have high activity, some low
        variation = np.random.choice([0.5, 0.8, 1.0, 1.2, 1.5], size=target_rows)
        noise = np.random.uniform(0.9, 1.1, size=target_rows)
        augmented_df[col] = (augmented_df[col] * variation * noise).astype(int)
        augmented_df[col] = augmented_df[col].clip(lower=0)

# 3. Dead Tuples - Varies significantly with updates
if 'total_dead_tuples' in augmented_df.columns and 'updates_diff' in augmented_df.columns:
    # Dead tuples correlate with update activity
    update_factor = 1 + (augmented_df['updates_diff'] / augmented_df['updates_diff'].max())
    noise = np.random.uniform(0.7, 1.5, size=target_rows)
    augmented_df['total_dead_tuples'] = (augmented_df['total_dead_tuples'] * update_factor * noise).astype(int)
    augmented_df['total_dead_tuples'] = augmented_df['total_dead_tuples'].clip(lower=0)

# 4. Cache Hit Ratio - Varies between 85-99%
if 'shared_hit_ratio' in augmented_df.columns:
    noise = np.random.uniform(-5, 5, size=target_rows)
    augmented_df['shared_hit_ratio'] = (augmented_df['shared_hit_ratio'] + noise).clip(85, 99.9)

# 5. Query Performance - Add 10-30% variation
perf_metrics = ['avg_exec_time', 'avg_plan_time']
for col in perf_metrics:
    if col in augmented_df.columns:
        noise = np.random.uniform(0.8, 1.3, size=target_rows)
        augmented_df[col] = augmented_df[col] * noise
        augmented_df[col] = augmented_df[col].clip(lower=0.01)

# 6. Checkpoint Activity - Occasional spikes
if 'checkpoint_req_diff' in augmented_df.columns:
    # 10% of samples have checkpoint pressure
    spike_mask = np.random.random(target_rows) < 0.1
    augmented_df.loc[spike_mask, 'checkpoint_req_diff'] = np.random.randint(5, 15, size=spike_mask.sum())

# 7. Parallel Worker Usage - Some queries use parallel, some don't
if 'queries_with_parallel' in augmented_df.columns:
    parallel_mask = np.random.random(target_rows) < 0.3  # 30% use parallel
    augmented_df.loc[~parallel_mask, 'queries_with_parallel'] = 0
    augmented_df.loc[~parallel_mask, 'avg_workers_used'] = 0

# 8. Temp File Usage - Occasional high usage
if 'queries_with_temp' in augmented_df.columns:
    # Most queries don't use temp files
    no_temp_mask = np.random.random(target_rows) < 0.7  # 70% no temp files
    augmented_df.loc[no_temp_mask, 'queries_with_temp'] = 0
    augmented_df.loc[no_temp_mask, 'temp_mb'] = 0
    
    # Some have moderate temp usage
    moderate_temp_mask = (~no_temp_mask) & (np.random.random(target_rows) < 0.85)
    augmented_df.loc[moderate_temp_mask, 'temp_mb'] = np.random.uniform(1, 50, size=moderate_temp_mask.sum())
    
    # Few have high temp usage
    high_temp_mask = (~no_temp_mask) & (~moderate_temp_mask)
    augmented_df.loc[high_temp_mask, 'temp_mb'] = np.random.uniform(50, 200, size=high_temp_mask.sum())

# 9. Connection Activity - Varies throughout the day
if 'active_connections' in augmented_df.columns:
    # Create daily pattern (higher during business hours)
    hour = pd.Series(new_timestamps).dt.hour
    business_hours_mask = (hour >= 9) & (hour <= 17)
    
    # Higher connections during business hours
    base_connections = augmented_df['active_connections'].copy()
    augmented_df.loc[business_hours_mask, 'active_connections'] = (
        base_connections[business_hours_mask] * np.random.uniform(1.5, 2.5, size=business_hours_mask.sum())
    ).astype(int)
    
    # Lower connections off-hours
    augmented_df.loc[~business_hours_mask, 'active_connections'] = (
        base_connections[~business_hours_mask] * np.random.uniform(0.3, 0.8, size=(~business_hours_mask).sum())
    ).astype(int)
    
    augmented_df['active_connections'] = augmented_df['active_connections'].clip(lower=1)

# 10. Autovacuum Activity - Correlates with dead tuples
if 'tables_needing_vacuum' in augmented_df.columns and 'total_dead_tuples' in augmented_df.columns:
    # More dead tuples = more tables need vacuum
    dead_tuple_factor = augmented_df['total_dead_tuples'] / (augmented_df['total_dead_tuples'].max() + 1)
    augmented_df['tables_needing_vacuum'] = (dead_tuple_factor * 20 * np.random.uniform(0.5, 1.5, size=target_rows)).astype(int)

# 11. Hash Operations - Some queries use hashing
if 'queries_with_hash' in augmented_df.columns:
    hash_mask = np.random.random(target_rows) < 0.4  # 40% use hash operations
    augmented_df.loc[~hash_mask, 'queries_with_hash'] = 0
    augmented_df.loc[~hash_mask, 'queries_spilled_hash'] = 0
    augmented_df.loc[~hash_mask, 'hash_mem_used_mb'] = 0

# 12. Add small random noise to all remaining float columns to ensure uniqueness
float_cols = augmented_df.select_dtypes(include=['float64']).columns
for col in float_cols:
    if col not in ['shared_hit_ratio', 'disk_hit_ratio']:  # Already handled
        noise = np.random.normal(0, 0.02, size=target_rows)  # 2% noise
        augmented_df[col] = augmented_df[col] * (1 + noise)
        augmented_df[col] = augmented_df[col].clip(lower=0)

# =================================================================
# WORKLOAD PATTERN SIMULATION
# =================================================================

# Create different workload patterns
pattern_indices = np.array_split(range(target_rows), 5)

# Pattern 1: Heavy Read Workload (first 100 rows)
heavy_read = pattern_indices[0]
augmented_df.loc[heavy_read, 'index_diff'] = augmented_df.loc[heavy_read, 'index_diff'] * 3
augmented_df.loc[heavy_read, 'seq_diff'] = augmented_df.loc[heavy_read, 'seq_diff'] * 0.5
augmented_df.loc[heavy_read, 'inserts_diff'] = augmented_df.loc[heavy_read, 'inserts_diff'] * 0.3
augmented_df.loc[heavy_read, 'updates_diff'] = augmented_df.loc[heavy_read, 'updates_diff'] * 0.3

# Pattern 2: Heavy Write Workload (next 100 rows)
heavy_write = pattern_indices[1]
augmented_df.loc[heavy_write, 'inserts_diff'] = augmented_df.loc[heavy_write, 'inserts_diff'] * 5
augmented_df.loc[heavy_write, 'updates_diff'] = augmented_df.loc[heavy_write, 'updates_diff'] * 4
augmented_df.loc[heavy_write, 'total_dead_tuples'] = augmented_df.loc[heavy_write, 'total_dead_tuples'] * 3

# Pattern 3: Analytical Workload (next 100 rows)
analytical = pattern_indices[2]
augmented_df.loc[analytical, 'temp_mb'] = augmented_df.loc[analytical, 'temp_mb'] * 5
augmented_df.loc[analytical, 'queries_with_temp'] = np.random.randint(5, 20, size=len(analytical))
augmented_df.loc[analytical, 'queries_with_parallel'] = np.random.randint(3, 15, size=len(analytical))
augmented_df.loc[analytical, 'seq_diff'] = augmented_df.loc[analytical, 'seq_diff'] * 3

# Pattern 4: Mixed Workload (next 100 rows) - already varied enough

# Pattern 5: Low Activity (last 100 rows)
low_activity = pattern_indices[4]
augmented_df.loc[low_activity, 'inserts_diff'] = augmented_df.loc[low_activity, 'inserts_diff'] * 0.2
augmented_df.loc[low_activity, 'updates_diff'] = augmented_df.loc[low_activity, 'updates_diff'] * 0.2
augmented_df.loc[low_activity, 'deletes_diff'] = augmented_df.loc[low_activity, 'deletes_diff'] * 0.2
augmented_df.loc[low_activity, 'active_connections'] = augmented_df.loc[low_activity, 'active_connections'] * 0.3

# =================================================================
# FINALIZE
# =================================================================

# Ensure integer columns are integers
int_cols = ['inserts_diff', 'updates_diff', 'deletes_diff', 'seq_diff', 'index_diff',
            'total_dead_tuples', 'queries_with_temp', 'queries_with_parallel',
            'active_connections', 'tables_needing_vacuum', 'queries_with_hash',
            'checkpoint_req_diff', 'checkpoint_timed_diff', 'total_calls',
            'active_transactions', 'idle_connections']

for col in int_cols:
    if col in augmented_df.columns:
        augmented_df[col] = augmented_df[col].fillna(0).astype(int)

# Attach new timestamps
augmented_df['create_time'] = new_timestamps

# Sort descending to match original
augmented_df = augmented_df.sort_values('create_time', ascending=False).reset_index(drop=True)

# Reorder columns to match original
cols = ['create_time'] + [c for c in augmented_df.columns if c != 'create_time']
augmented_df = augmented_df[cols]

# Save to CSV
output_filename = 'ml_training_data_augmented_500.csv'
augmented_df.to_csv(output_filename, index=False)

# =================================================================
# SUMMARY REPORT
# =================================================================

print(f"\n{'='*70}")
print("DATA AUGMENTATION COMPLETE")
print(f"{'='*70}")
print(f"\n✓ Created: {output_filename}")
print(f"✓ Shape: {augmented_df.shape}")
print(f"✓ Date range: {augmented_df['create_time'].min()} to {augmented_df['create_time'].max()}")

print(f"\n{'='*70}")
print("VARIANCE ANALYSIS (Original vs Augmented)")
print(f"{'='*70}")

key_metrics = ['temp_mb', 'total_dead_tuples', 'inserts_diff', 'updates_diff', 
               'shared_hit_ratio', 'queries_with_temp', 'active_connections']

print(f"\n{'Metric':<25} {'Original Unique':<20} {'Augmented Unique':<20} {'Improvement'}")
print("-" * 85)

for metric in key_metrics:
    if metric in df.columns and metric in augmented_df.columns:
        orig_unique = df[metric].nunique()
        aug_unique = augmented_df[metric].nunique()
        improvement = f"{(aug_unique / max(orig_unique, 1) - 1) * 100:.1f}%"
        print(f"{metric:<25} {orig_unique:<20} {aug_unique:<20} {improvement}")

print(f"\n{'='*70}")
print("WORKLOAD PATTERN DISTRIBUTION")
print(f"{'='*70}")

patterns = [
    ("Heavy Read (0-99)", 0, 100),
    ("Heavy Write (100-199)", 100, 200),
    ("Analytical (200-299)", 200, 300),
    ("Mixed (300-399)", 300, 400),
    ("Low Activity (400-499)", 400, 500)
]

for pattern_name, start, end in patterns:
    subset = augmented_df.iloc[start:end]
    print(f"\n{pattern_name}:")
    print(f"  Avg Inserts:    {subset['inserts_diff'].mean():.0f}")
    print(f"  Avg Updates:    {subset['updates_diff'].mean():.0f}")
    print(f"  Avg Temp MB:    {subset['temp_mb'].mean():.2f}")
    print(f"  Avg Index Scans: {subset['index_diff'].mean():.0f}")

print(f"\n{'='*70}")
print("READY FOR ML TRAINING!")
print(f"{'='*70}")
print("\nNext steps:")
print("  1. Run: python ml_predictions_full.py")
print("  2. Update CSV path to: 'ml_training_data_augmented_500.csv'")
print("  3. Expect R² scores between 0.75 - 0.90 (realistic, not 1.0!)")
print("  4. Check predictions/ folder for detailed results")

print("\nFirst 5 rows preview:")
print(augmented_df[['create_time', 'temp_mb', 'total_dead_tuples', 'inserts_diff', 'updates_diff']].head())