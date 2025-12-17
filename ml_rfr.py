# """
# PostgreSQL Parameter Tuning with Machine Learning
# ==================================================
# This pipeline trains models to predict optimal PostgreSQL parameters
# based on workload metrics collected from live_monitor.ml_training_data

# Target Parameters:
# - Memory: shared_buffers, work_mem, maintenance_work_mem, effective_cache_size, hash_mem_multiplier
# - Parallelism: max_parallel_workers_per_gather, max_parallel_workers, parallel_leader_participation
# - I/O: effective_io_concurrency, backend_flush_after, maintenance_io_concurrency
# - Autovacuum: autovacuum_naptime, autovacuum_vacuum_cost_limit, autovacuum_work_mem
# """

# import pandas as pd
# import numpy as np
# from sklearn.model_selection import train_test_split, cross_val_score
# from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
# from sklearn.preprocessing import StandardScaler
# from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# import matplotlib.pyplot as plt
# import seaborn as sns
# import psycopg2
# import joblib
# from datetime import datetime
# import warnings
# warnings.filterwarnings('ignore')

# # ============================================
# # 1. DATA LOADING AND PREPROCESSING
# # ============================================

# class PostgreSQLMLPipeline:
#     def __init__(self, db_config):
#         """
#         Initialize the ML pipeline
        
#         Args:
#             db_config: dict with keys: host, port, database, user, password
#         """
#         self.db_config = db_config
#         self.scalers = {}
#         self.models = {}
#         self.feature_importance = {}
        
#     def load_data_from_db(self, days_back=30):
#         """Load training data directly from PostgreSQL"""
#         conn = psycopg2.connect(**self.db_config)
#         query = f"""
#             SELECT * 
#             FROM live_monitor.ml_training_data 
#             WHERE create_time > now() - interval '{days_back} days'
#             ORDER BY create_time
#         """
#         df = pd.read_sql_query(query, conn)
#         conn.close()
#         print(f"Loaded {len(df)} rows from database")
#         return df
    
#     def load_data_from_csv(self, csv_path):
#         """Load training data from exported CSV"""
#         df = pd.read_csv(csv_path)
#         df['create_time'] = pd.to_datetime(df['create_time'])
#         print(f"Loaded {len(df)} rows from CSV")
#         return df
    
#     def engineer_features(self, df):
#         """Create additional features for better predictions"""
#         df = df.copy()
        
#         # Time-based features
#         df['hour'] = pd.to_datetime(df['create_time']).dt.hour
#         df['day_of_week'] = pd.to_datetime(df['create_time']).dt.dayofweek
#         df['is_business_hours'] = ((df['hour'] >= 9) & (df['hour'] <= 17)).astype(int)
        
#         # Workload intensity features
#         df['total_operations'] = df['inserts_diff'] + df['updates_diff'] + df['deletes_diff']
#         df['total_scans'] = df['seq_diff'] + df['index_diff']
#         df['scan_ratio'] = df['index_diff'] / (df['seq_diff'] + 1)  # Avoid division by zero
        
#         # Memory pressure features
#         df['buffer_pressure'] = df['buffers_backend'] / (df['buffers_alloc'] + 1)
#         df['cache_efficiency'] = df['shared_hit_ratio'] / 100.0
#         df['temp_usage_ratio'] = df['temp_mb'] / (df['working_set_mb'] + 1)
        
#         # I/O pressure features
#         df['checkpoint_frequency'] = df['checkpoint_timed_diff'] + df['checkpoint_req_diff']
#         df['io_pressure'] = df['io_wait_count'] / (df['total_calls'] + 1)
        
#         # Autovacuum pressure features
#         df['dead_tuple_ratio'] = df['total_dead_tuples'] / (df['working_set_mb'] * 1024 * 128 + 1)  # Approx tuples per MB
#         df['vacuum_efficiency'] = df['vacuum_diff'] / (df['tables_needing_vacuum'] + 1)
        
#         # Connection pressure
#         df['connection_load'] = (df['active_connections'] + df['active_transactions']) / 100.0
        
#         return df
    
#     def prepare_features(self, df):
#         """Prepare feature matrix for ML"""
#         # Drop non-feature columns
#         feature_cols = [col for col in df.columns if col not in [
#             'create_time', 
#             # Remove target parameters if they exist in data
#             'shared_buffers', 'work_mem', 'maintenance_work_mem',
#             'effective_cache_size', 'hash_mem_multiplier',
#             'max_parallel_workers_per_gather', 'max_parallel_workers',
#             'parallel_leader_participation', 'effective_io_concurrency',
#             'backend_flush_after', 'maintenance_io_concurrency',
#             'autovacuum_naptime', 'autovacuum_vacuum_cost_limit',
#             'autovacuum_work_mem'
#         ]]
        
#         X = df[feature_cols].fillna(0)
#         return X, feature_cols

# # ============================================
# # 2. PARAMETER-SPECIFIC MODELS
# # ============================================

# class MemoryParameterOptimizer:
#     """Optimize memory-related parameters"""
    
#     @staticmethod
#     def calculate_shared_buffers(df):
#         """
#         Calculate optimal shared_buffers based on:
#         - working_set_mb (total database size)
#         - hot_data_mb (frequently accessed data)
#         - cache_hit_ratio
        
#         Rule: 25% of RAM, but adjusted based on working set
#         """
#         # Base calculation: 25% of working set, capped at reasonable values
#         working_set = df['working_set_mb'].values
#         hot_data = df['hot_data_mb'].values
#         cache_ratio = df['shared_hit_ratio'].values / 100.0
        
#         # Start with 25% of hot data
#         base_shared_buffers = hot_data * 0.25
        
#         # Adjust based on cache hit ratio
#         # If cache hit ratio is low, increase shared_buffers
#         adjustment_factor = 1.0 + (1.0 - cache_ratio) * 0.5
        
#         # Calculate in MB, then convert to 8kB blocks
#         shared_buffers_mb = np.clip(base_shared_buffers * adjustment_factor, 128, 16384)
#         shared_buffers_blocks = (shared_buffers_mb * 1024 / 8).astype(int)
        
#         return shared_buffers_blocks
    
#     @staticmethod
#     def calculate_work_mem(df):
#         """
#         Calculate optimal work_mem based on:
#         - temp_mb (temp file usage)
#         - queries_with_temp (queries spilling to disk)
#         - avg_temp_mb_per_query
#         - total_calls
        
#         Goal: Minimize temp file usage
#         """
#         temp_usage = df['temp_mb'].values
#         queries_with_temp = df['queries_with_temp'].values
#         avg_temp_per_query = df['avg_temp_mb_per_query'].values
#         total_calls = df['total_calls'].values
        
#         # Base work_mem: 4MB
#         base_work_mem = 4
        
#         # If we see temp file usage, increase work_mem
#         # Target: average temp usage + 50% buffer
#         optimal_work_mem = np.where(
#             queries_with_temp > 0,
#             np.clip(avg_temp_per_query * 1.5, 4, 256),
#             base_work_mem
#         )
        
#         return optimal_work_mem.astype(int)
    
#     @staticmethod
#     def calculate_maintenance_work_mem(df):
#         """
#         Calculate optimal maintenance_work_mem based on:
#         - total_dead_tuples
#         - tables_needing_vacuum
#         - avg_autovac_duration
        
#         Goal: Speed up vacuum operations
#         """
#         dead_tuples = df['total_dead_tuples'].values
#         tables_needing_vacuum = df['tables_needing_vacuum'].values
        
#         # Base: 64MB
#         base_maint_mem = 64
        
#         # Increase based on dead tuples (1MB per 100k dead tuples)
#         optimal_maint_mem = np.clip(
#             base_maint_mem + (dead_tuples / 100000) * 1,
#             64,
#             2048
#         )
        
#         return optimal_maint_mem.astype(int)
    
#     @staticmethod
#     def calculate_hash_mem_multiplier(df):
#         """
#         Calculate optimal hash_mem_multiplier based on:
#         - queries_with_hash
#         - queries_spilled_hash
#         - hash_mem_used_mb
        
#         Goal: Prevent hash operations from spilling to disk
#         """
#         queries_with_hash = df['queries_with_hash'].values
#         queries_spilled = df['queries_spilled_hash'].values
        
#         # Default: 2.0
#         base_multiplier = 2.0
        
#         # If hash queries are spilling, increase multiplier
#         spill_ratio = np.where(
#             queries_with_hash > 0,
#             queries_spilled / queries_with_hash,
#             0
#         )
        
#         # Increase multiplier if spill ratio > 10%
#         optimal_multiplier = np.where(
#             spill_ratio > 0.1,
#             np.clip(base_multiplier + spill_ratio * 2, 2.0, 8.0),
#             base_multiplier
#         )
        
#         return optimal_multiplier


# class ParallelismParameterOptimizer:
#     """Optimize parallelism parameters"""
    
#     @staticmethod
#     def calculate_max_parallel_workers_per_gather(df):
#         """
#         Calculate optimal max_parallel_workers_per_gather based on:
#         - queries_with_parallel
#         - avg_workers_used
#         - max_workers_used
#         - avg_exec_time
        
#         Goal: Optimize parallel query performance
#         """
#         queries_with_parallel = df['queries_with_parallel'].values
#         avg_workers = df['avg_workers_used'].fillna(0).values
#         max_workers = df['max_workers_used'].fillna(0).values
        
#         # Base: 2 workers
#         base_workers = 2
        
#         # If parallel queries are being used, match the average usage
#         optimal_workers = np.where(
#             queries_with_parallel > 0,
#             np.clip(np.ceil(avg_workers * 1.2), 2, 8),
#             base_workers
#         )
        
#         return optimal_workers.astype(int)
    
#     @staticmethod
#     def calculate_max_parallel_workers(df):
#         """
#         Calculate optimal max_parallel_workers based on:
#         - active_connections
#         - queries_with_parallel
#         - CPU cores (assume from max_workers_used)
        
#         Goal: Balance parallelism across connections
#         """
#         active_conns = df['active_connections'].values
#         queries_parallel = df['queries_with_parallel'].values
        
#         # Base: 8 workers (typical for 4-8 core systems)
#         base_total_workers = 8
        
#         # Increase if many parallel queries and many connections
#         parallel_ratio = queries_parallel / (active_conns + 1)
        
#         optimal_total_workers = np.where(
#             parallel_ratio > 0.5,
#             np.clip(base_total_workers * 1.5, 8, 32),
#             base_total_workers
#         )
        
#         return optimal_total_workers.astype(int)


# class IOParameterOptimizer:
#     """Optimize I/O parameters"""
    
#     @staticmethod
#     def calculate_effective_io_concurrency(df):
#         """
#         Calculate optimal effective_io_concurrency based on:
#         - io_wait_count
#         - checkpoint_frequency
#         - Storage type (SSD vs HDD - infer from patterns)
        
#         Goal: Optimize I/O throughput
#         """
#         io_waits = df['io_wait_count'].values
#         checkpoint_freq = (df['checkpoint_timed_diff'] + df['checkpoint_req_diff']).values
        
#         # Base: 200 (for SSD)
#         base_io_concurrency = 200
        
#         # If high I/O waits, storage might be slower (HDD)
#         # Reduce concurrency to avoid overwhelming slow storage
#         io_wait_ratio = io_waits / (df['total_calls'].values + 1)/tmp/ml_training_data.cs
        
#         optimal_io_concurrency = np.where(
#             io_wait_ratio > 0.1,  # High I/O wait
#             np.clip(base_io_concurrency * 0.5, 50, 100),  # Reduce for HDD
#             base_io_concurrency  # Keep high for SSD
#         )
        
#         return optimal_io_concurrency.astype(int)
    
#     @staticmethod
#     def calculate_backend_flush_after(df):
#         """
#         Calculate optimal backend_flush_after based on:
#         - buffers_backend
#         - checkpoint_req_diff
        
#         Goal: Reduce checkpoint pressure
#         """
#         buffers_backend = df['buffers_backend'].values
#         checkpoint_pressure = df['checkpoint_req_diff'].values
        
#         # Base: 0 (disabled) or 256kB
#         base_flush_after = 256
        
#         # If checkpoint pressure is high, enable flush_after
#         optimal_flush_after = np.where(
#             checkpoint_pressure > 5,
#             base_flush_after,
#             0  # Disable if no pressure
#         )
        
#         return optimal_flush_after.astype(int)


# class AutovacuumParameterOptimizer:
#     """Optimize autovacuum parameters"""
    
#     @staticmethod
#     def calculate_autovacuum_naptime(df):
#         """
#         Calculate optimal autovacuum_naptime based on:
#         - churn_rate_per_min
#         - tables_needing_vacuum
#         - total_dead_tuples
        
#         Goal: Balance vacuum frequency with overhead
#         """
#         churn_rate = df['churn_rate_per_min'].values
#         tables_needing = df['tables_needing_vacuum'].values
        
#         # Base: 60 seconds
#         base_naptime = 60
        
#         # If high churn rate, reduce naptime (more frequent vacuums)
#         optimal_naptime = np.where(
#             churn_rate > 1000,  # > 1000 ops/min
#             np.clip(base_naptime * 0.5, 10, 30),
#             np.where(
#                 tables_needing > 10,
#                 np.clip(base_naptime * 0.75, 30, 45),
#                 base_naptime
#             )
#         )
        
#         return optimal_naptime.astype(int)
    
#     @staticmethod
#     def calculate_autovacuum_work_mem(df):
#         """
#         Calculate optimal autovacuum_work_mem based on:
#         - total_dead_tuples
#         - avg_autovac_duration
        
#         Goal: Speed up vacuum operations
#         """
#         dead_tuples = df['total_dead_tuples'].values
        
#         # Base: 256MB
#         base_work_mem = 256
        
#         # Increase based on dead tuples
#         optimal_work_mem = np.clip(
#             base_work_mem + (dead_tuples / 1000000) * 64,  # +64MB per 1M dead tuples
#             256,
#             2048
#         )
        
#         return optimal_work_mem.astype(int)

# # ============================================
# # 3. TRAINING AND EVALUATION
# # ============================================

# class ModelTrainer:
#     """Train and evaluate ML models"""
    
#     def __init__(self):
#         self.models = {}
#         self.metrics = {}
    
#     def train_all_parameters(self, df):
#         """Train models for all parameters"""
#         print("\n" + "="*60)
#         print("TRAINING ML MODELS FOR POSTGRESQL PARAMETER OPTIMIZATION")
#         print("="*60)
        
#         # Engineer features
#         pipeline = PostgreSQLMLPipeline(db_config={})
#         df_engineered = pipeline.engineer_features(df)
        
#         # Calculate target parameters using rule-based optimizers
#         mem_opt = MemoryParameterOptimizer()
#         par_opt = ParallelismParameterOptimizer()
#         io_opt = IOParameterOptimizer()
#         av_opt = AutovacuumParameterOptimizer()
        
#         targets = {
#             # Memory parameters
#             'shared_buffers': mem_opt.calculate_shared_buffers(df_engineered),
#             'work_mem': mem_opt.calculate_work_mem(df_engineered),
#             'maintenance_work_mem': mem_opt.calculate_maintenance_work_mem(df_engineered),
#             'hash_mem_multiplier': mem_opt.calculate_hash_mem_multiplier(df_engineered),
            
#             # Parallelism parameters
#             'max_parallel_workers_per_gather': par_opt.calculate_max_parallel_workers_per_gather(df_engineered),
#             'max_parallel_workers': par_opt.calculate_max_parallel_workers(df_engineered),
            
#             # I/O parameters
#             'effective_io_concurrency': io_opt.calculate_effective_io_concurrency(df_engineered),
#             'backend_flush_after': io_opt.calculate_backend_flush_after(df_engineered),
            
#             # Autovacuum parameters
#             'autovacuum_naptime': av_opt.calculate_autovacuum_naptime(df_engineered),
#             'autovacuum_work_mem': av_opt.calculate_autovacuum_work_mem(df_engineered),
#         }
        
#         # Prepare features
#         X, feature_cols = pipeline.prepare_features(df_engineered)
        
#         print(f"\nFeatures: {len(feature_cols)}")
#         print(f"Samples: {len(X)}")
#         print("\nTop 10 Features:")
#         for i, col in enumerate(feature_cols[:10]):
#             print(f"  {i+1}. {col}")
        
#         # Train model for each parameter
#         results = {}
#         for param_name, y in targets.items():
#             print(f"\n{'='*60}")
#             print(f"Training: {param_name}")
#             print(f"{'='*60}")
            
#             result = self.train_single_parameter(X, y, param_name, feature_cols)
#             results[param_name] = result
            
#             print(f"✓ R² Score: {result['r2']:.4f}")
#             print(f"✓ MAE: {result['mae']:.4f}")
#             print(f"✓ RMSE: {result['rmse']:.4f}")
        
#         return results
    
#     def train_single_parameter(self, X, y, param_name, feature_cols):
#         """Train model for a single parameter"""
#         # Split data
#         X_train, X_test, y_train, y_test = train_test_split(
#             X, y, test_size=0.2, random_state=42
#         )
        
#         # Scale features
#         scaler = StandardScaler()
#         X_train_scaled = scaler.fit_transform(X_train)
#         X_test_scaled = scaler.transform(X_test)
        
#         # Train model
#         model = RandomForestRegressor(
#             n_estimators=100,
#             max_depth=10,
#             min_samples_split=5,
#             random_state=42,
#             n_jobs=-1
#         )
        
#         model.fit(X_train_scaled, y_train)
        
#         # Predictions
#         y_pred = model.predict(X_test_scaled)
        
#         # Metrics
#         r2 = r2_score(y_test, y_pred)
#         mae = mean_absolute_error(y_test, y_pred)
#         rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
#         # Feature importance
#         feature_importance = pd.DataFrame({
#             'feature': feature_cols,
#             'importance': model.feature_importances_
#         }).sort_values('importance', ascending=False)
        
#         return {
#             'model': model,
#             'scaler': scaler,
#             'r2': r2,
#             'mae': mae,
#             'rmse': rmse,
#             'feature_importance': feature_importance,
#             'predictions': y_pred,
#             'actual': y_test
#         }

# # ============================================
# # 4. USAGE EXAMPLE
# # ============================================

# if __name__ == "__main__":
#     # Option 1: Load from database
#     # db_config = {
#     #     'host': 'localhost',
#     #     'port': 5432,
#     #     'database': 'your_database',
#     #     'user': 'your_user',
#     #     'password': 'your_password'
#     # }
#     # pipeline = PostgreSQLMLPipeline(db_config)
#     # df = pipeline.load_data_from_db(days_back=30)
    
#     # Option 2: Load from CSV (exported using export_ml_data function)
#     pipeline = PostgreSQLMLPipeline(db_config={})
#     df = pipeline.load_data_from_csv('ml_training_data_augmented.csv')
    
#     # Train models
#     trainer = ModelTrainer()
#     results = trainer.train_all_parameters(df)
    
#     # Print summary
#     print("\n" + "="*60)
#     print("TRAINING COMPLETE - MODEL SUMMARY")
#     print("="*60)
    
#     for param_name, result in results.items():
#         print(f"\n{param_name}:")
#         print(f"  R² Score: {result['r2']:.4f}")
#         print(f"  MAE: {result['mae']:.4f}")
#         print(f"  Top 3 Features:")
#         for idx, row in result['feature_importance'].head(3).iterrows():
#             print(f"    - {row['feature']}: {row['importance']:.4f}")
    
#     # Save models
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     for param_name, result in results.items():
#         model_path = f"models/pg_tuning_{param_name}_{timestamp}.pkl"
#         joblib.dump({
#             'model': result['model'],
#             'scaler': result['scaler'],
#             'feature_cols': list(df.columns)
#         }, model_path)
#         print(f"\n✓ Saved model: {model_path}")





































"""
PostgreSQL ML Tuning - Complete with Prediction Results
========================================================
Shows:
1. Training metrics (R², MAE, RMSE)
2. Actual vs Predicted values for each parameter
3. Recommendation ranges
4. Visual comparison tables
5. Export predictions to CSV
"""
import psutil
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
from datetime import datetime
import os
import warnings
warnings.filterwarnings('ignore')

# Create models directory
os.makedirs('models', exist_ok=True)
os.makedirs('predictions', exist_ok=True)

# [Include all your optimizer classes here - same as before]
# PostgreSQLMLPipeline, MemoryParameterOptimizer, etc.

class PostgreSQLMLPipeline:
    def __init__(self, db_config):
        self.db_config = db_config
        
    def load_data_from_csv(self, csv_path):
        df = pd.read_csv(csv_path)
        df['create_time'] = pd.to_datetime(df['create_time'])
        print(f"Loaded {len(df)} rows from CSV")
        return df
    
    def load_sys_info_from_csv(self, csv_path):
        sf = pd.read_csv(csv_path)
        print(f"System Info is loaded from {csv_path}")
        return sf


    def engineer_features(self, df):
        df = df.copy()
        df['hour'] = pd.to_datetime(df['create_time']).dt.hour
        df['day_of_week'] = pd.to_datetime(df['create_time']).dt.dayofweek
        df['is_business_hours'] = ((df['hour'] >= 9) & (df['hour'] <= 17)).astype(int)
        df['total_operations'] = df['inserts_diff'] + df['updates_diff'] + df['deletes_diff']
        df['total_scans'] = df['seq_diff'] + df['index_diff']
        df['scan_ratio'] = df['index_diff'] / (df['seq_diff'] + 1)
        df['buffer_pressure'] = df['buffers_backend'] / (df['buffers_alloc'] + 1)
        df['cache_efficiency'] = df['shared_hit_ratio'] / 100.0
        df['temp_usage_ratio'] = df['temp_mb'] / (df['working_set_mb'] + 1)
        df['checkpoint_frequency'] = df['checkpoint_timed_diff'] + df['checkpoint_req_diff']
        df['io_pressure'] = df['io_wait_count'] / (df['total_calls'] + 1)
        df['dead_tuple_ratio'] = df['total_dead_tuples'] / (df['working_set_mb'] * 1024 * 128 + 1)
        df['vacuum_efficiency'] = df['vacuum_diff'] / (df['tables_needing_vacuum'] + 1)
        df['connection_load'] = (df['active_connections'] + df['active_transactions']) / 100.0
        return df
    
    def prepare_features(self, df):
        feature_cols = [col for col in df.columns if col not in [
            'create_time', 'shared_buffers', 'work_mem', 'maintenance_work_mem',
            'effective_cache_size', 'hash_mem_multiplier',
            'max_parallel_workers_per_gather', 'max_parallel_workers',
            'parallel_leader_participation', 'effective_io_concurrency',
            'backend_flush_after', 'maintenance_io_concurrency',
            'autovacuum_naptime', 'autovacuum_vacuum_cost_limit',
            'autovacuum_work_mem'
        ]]
        X = df[feature_cols].fillna(0)
        return X, feature_cols


class MemoryParameterOptimizer:

    @staticmethod
    def calculate_shared_buffers(df,sf):
        working_set = df['working_set_mb'].values
        hot_data = df['hot_data_mb'].values
        cache_ratio = df['shared_hit_ratio'].values / 100.0
        base_shared_buffers = hot_data * 0.25
        adjustment_factor = 1.0 + (1.0 - cache_ratio) * 0.5
        max_shared_buffers = int(sf['total_ram_mb'].iloc[0] * 0.25)
        print(f"(SHARED BUF) ram mb {sf['total_ram_mb'].iloc[0]}")
        shared_buffers_mb = np.clip(base_shared_buffers * adjustment_factor, 128, max_shared_buffers)
        shared_buffers_blocks = (shared_buffers_mb * 1024 / 8).astype(int)
        return shared_buffers_blocks
    
    @staticmethod
    def calculate_work_mem(df,sf):
        avg_temp_per_query = df['avg_temp_mb_per_query'].values
        queries_with_temp = df['queries_with_temp'].values
        base_work_mem = 4
        max_connections = 100

        effective_concurrency = np.minimum(
            df['active_connections'].values + df['active_transactions'].values,
            max_connections
        )
        safe_work_mem_mb = sf['total_ram_mb'].iloc[0] / (effective_concurrency * 4)
        print(f'(safe work mem) Total RAM MB: {sf["total_ram_mb"].iloc[0]}')
        safe_work_mem_mb = np.clip(safe_work_mem_mb, 4, 1024)

        optimal_work_mem = np.where(
            queries_with_temp > 0,
            np.minimum(avg_temp_per_query * 1.5, safe_work_mem_mb),
            base_work_mem
        )
        return optimal_work_mem.astype(int)
    
    @staticmethod
    def calculate_maintenance_work_mem(df,sf):
        dead_tuples = df['total_dead_tuples'].values
        base_maint_mem = 64  # MB

        # 5% of total RAM, safely bounded
        max_maint_mem = np.clip(
            sf['total_ram_mb'].iloc[0] * 0.05,
            128,
            4096
        )
        print(f'(MAINTENANCE W M) Total RAM MB: {sf["total_ram_mb"].iloc[0]}')

        optimal_maint_mem = np.clip(
            base_maint_mem + (dead_tuples / 100000),
            base_maint_mem,
            max_maint_mem
        )

        return optimal_maint_mem.astype(int)

    
    @staticmethod
    def calculate_hash_mem_multiplier(df):
        queries_with_hash = df['queries_with_hash'].values
        queries_spilled = df['queries_spilled_hash'].values
        base_multiplier = 2.0
        spill_ratio = np.where(queries_with_hash > 0, queries_spilled / queries_with_hash, 0)
        optimal_multiplier = np.where(
            spill_ratio > 0.1,
            np.clip(base_multiplier + spill_ratio * 2, 2.0, 8.0),
            base_multiplier
        )
        return optimal_multiplier


class ParallelismParameterOptimizer:

    @staticmethod
    def calculate_max_parallel_workers_per_gather(df,sf):
        queries_with_parallel = df['queries_with_parallel'].values
        avg_workers = df['avg_workers_used'].fillna(0).values

        base_workers = 2
        cpu_limit = max(1,sf['cpu_cores'].iloc[0]- 1)  # keep 1 core for leader
        print(f'cpu cores (max parall per gat): {sf["cpu_cores"].iloc[0]}')

        optimal_workers = np.where(
            queries_with_parallel > 0,
            np.clip(np.ceil(avg_workers * 1.2), 2, cpu_limit),
            base_workers
        )

        return optimal_workers.astype(int)

    
    @staticmethod
    def calculate_max_parallel_workers(df,sf):
        active_conns = df['active_connections'].values
        queries_parallel = df['queries_with_parallel'].values
        base_total_workers = 8
        parallel_ratio = queries_parallel / (active_conns + 1)
        cpu_cap = sf['cpu_cores'].iloc[0] * 2
        print(f'cpu cores (max parall): {sf["cpu_cores"].iloc[0]}')
        max_cap = min(32, cpu_cap)
        optimal_total_workers = np.where(
            parallel_ratio > 0.5,
            np.clip(base_total_workers * 1.5, 8, max_cap),
            base_total_workers
        )
        return optimal_total_workers.astype(int)


class IOParameterOptimizer:

    @staticmethod
    def calculate_effective_io_concurrency(df, sf):
        io_waits = df['io_wait_count'].values
        io_wait_ratio = io_waits / (df['total_calls'].values + 1)
        print(f'disk type (e i o): {sf["disk_type"].iloc[0]}')
        if sf['disk_type'].iloc[0] == "HDD":
            base = 4
            min_cap, max_cap = 1, 8
        else:  # ssd / nvme
            base = 200
            min_cap, max_cap = 50, 300

        optimal = np.where(
            io_wait_ratio > 0.1,
            np.clip(base * 0.5, min_cap, max_cap),
            base
        )
        return optimal.astype(int)
    
    @staticmethod
    def calculate_backend_flush_after(df):
        checkpoint_pressure = df['checkpoint_req_diff'].values
        base_flush_after = 256
        optimal_flush_after = np.where(checkpoint_pressure > 5, base_flush_after, 0)
        return optimal_flush_after.astype(int)


class AutovacuumParameterOptimizer:


    @staticmethod
    def calculate_autovacuum_naptime(df):
        churn_rate = df['churn_rate_per_min'].values
        tables_needing = df['tables_needing_vacuum'].values
        base_naptime = 60
        optimal_naptime = np.where(
            churn_rate > 1000,
            np.clip(base_naptime * 0.5, 10, 30),
            np.where(tables_needing > 10, np.clip(base_naptime * 0.75, 30, 45), base_naptime)
        )
        return optimal_naptime.astype(int)
    
    @staticmethod
    def calculate_autovacuum_work_mem(df,sf):
        dead_tuples = df['total_dead_tuples'].values
        base_work_mem = 256
        max_work_mem = np.clip(
            sf['total_ram_mb'].iloc[0] * 0.05,
            256,
            4096
        )
        print(f'(av w M) Total RAM MB: {sf["total_ram_mb"].iloc[0]}')
        optimal_work_mem = np.clip(base_work_mem + (dead_tuples / 1000000) * 64, base_work_mem, max_work_mem)
        return optimal_work_mem.astype(int)


class PredictionVisualizer:
    """Display predictions in readable format"""
    
    @staticmethod
    def format_parameter_value(param_name, value):
        """Format parameter values with appropriate units"""
        if param_name == 'shared_buffers':
                return f"{int(value)} blocks ({int(value * 8 / 1024)} MB)"
        elif param_name == 'hash_mem_multiplier':
            return f"{value:.2f}x"
        elif 'naptime' in param_name:
            return f"{int(value)} seconds"
        elif 'flush' in param_name:
            if value == 0:
                return "disabled"
            return f"{int(value)} kB"
        else:
            return f"{int(value)}"
    
    @staticmethod
    def show_predictions_table(param_name, y_actual, y_pred, sample_size=10):
        """Show actual vs predicted values in a table"""
        print(f"\n{'='*80}")
        print(f"PREDICTION RESULTS: {param_name}")
        print(f"{'='*80}")
        
        # Calculate statistics
        errors = y_pred - y_actual
        abs_errors = np.abs(errors)
        pct_errors = (abs_errors / (y_actual + 0.001)) * 100  # Avoid div by zero
        
        print(f"\n📊 Statistics:")
        print(f"  Mean Absolute Error:     {np.mean(abs_errors):.4f}")
        print(f"  Max Error:               {np.max(abs_errors):.4f}")
        print(f"  Min Error:               {np.min(abs_errors):.4f}")
        print(f"  Mean % Error:            {np.mean(pct_errors):.2f}%")
        
        # Sample predictions
        print(f"\n📋 Sample Predictions (showing {min(sample_size, len(y_actual))} of {len(y_actual)} test samples):")
        print(f"{'#':<5} {'Actual':<20} {'Predicted':<20} {'Error':<15} {'% Error':<10}")
        print("-" * 80)
        
        visualizer = PredictionVisualizer()
        indices = np.random.choice(len(y_actual), min(sample_size, len(y_actual)), replace=False)
        
        for i, idx in enumerate(sorted(indices), 1):
            actual_val = y_actual[idx]
            pred_val = y_pred[idx]
            error = abs(pred_val - actual_val)
            pct_error = (error / (actual_val + 0.001)) * 100
            
            actual_str = visualizer.format_parameter_value(param_name, actual_val)
            pred_str = visualizer.format_parameter_value(param_name, pred_val)
            
            print(f"{i:<5} {actual_str:<20} {pred_str:<20} {error:<15.4f} {pct_error:<10.2f}%")
    
    @staticmethod
    def generate_recommendations(param_name, y_pred, confidence):
        """Generate recommendation based on predictions"""
        print(f"\n💡 Recommendations for {param_name}:")
        
        min_val = np.min(y_pred)
        max_val = np.max(y_pred)
        mean_val = np.mean(y_pred)
        median_val = np.median(y_pred)
        
        visualizer = PredictionVisualizer()
        
        print(f"  Predicted Range:  {visualizer.format_parameter_value(param_name, min_val)}")
        print(f"                 to {visualizer.format_parameter_value(param_name, max_val)}")
        print(f"  Mean Value:       {visualizer.format_parameter_value(param_name, mean_val)}")
        print(f"  Median Value:     {visualizer.format_parameter_value(param_name, median_val)}")
        
        # Confidence-based recommendation
        if confidence > 0.90:
            recommended = median_val
            conf_str = "High confidence"
        elif confidence > 0.75:
            recommended = median_val
            conf_str = "Medium confidence"
        else:
            recommended = median_val
            conf_str = "Low confidence - collect more data"
        
        print(f"\n  ⭐ RECOMMENDED:    {visualizer.format_parameter_value(param_name, recommended)}")
        print(f"     Confidence:     {conf_str} (R² = {confidence:.4f})")
        
        return recommended


class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.predictions_df = pd.DataFrame()
    
    def train_all_parameters(self, df, sf):
        print("\n" + "="*80)
        print("POSTGRESQL ML PARAMETER OPTIMIZATION - FULL TRAINING REPORT")
        print("="*80)
        
        pipeline = PostgreSQLMLPipeline(db_config={})
        df_engineered = pipeline.engineer_features(df)

    
        # # sys info features
        # for col in sf.columns:
        #     df_engineered[col] = sf[col].iloc[0]

        # df_engineered = df_engineered.drop(
        #     columns=['export_time','disk_type'],
        #     errors='ignore'
        # )


        
        # Calculate targets
        mem_opt = MemoryParameterOptimizer()
        par_opt = ParallelismParameterOptimizer()
        io_opt = IOParameterOptimizer()
        av_opt = AutovacuumParameterOptimizer()
        
        targets = {
            'shared_buffers': mem_opt.calculate_shared_buffers(df_engineered,sf),
            'work_mem': mem_opt.calculate_work_mem(df_engineered,sf),
            'maintenance_work_mem': mem_opt.calculate_maintenance_work_mem(df_engineered,sf),
            'hash_mem_multiplier': mem_opt.calculate_hash_mem_multiplier(df_engineered),
            'max_parallel_workers_per_gather': par_opt.calculate_max_parallel_workers_per_gather(df_engineered,sf),
            'max_parallel_workers': par_opt.calculate_max_parallel_workers(df_engineered,sf),
            'effective_io_concurrency': io_opt.calculate_effective_io_concurrency(df_engineered,sf),
            'backend_flush_after': io_opt.calculate_backend_flush_after(df_engineered),
            'autovacuum_naptime': av_opt.calculate_autovacuum_naptime(df_engineered),
            'autovacuum_work_mem': av_opt.calculate_autovacuum_work_mem(df_engineered,sf),
        }
        
        X, feature_cols = pipeline.prepare_features(df_engineered)
        
        print(f"\n📊 Dataset Info:")
        print(f"  Total Features:  {len(feature_cols)}")
        print(f"  Total Samples:   {len(X)}")
        print(f"  Training Split:  80% ({int(len(X) * 0.8)} samples)")
        print(f"  Testing Split:   20% ({int(len(X) * 0.2)} samples)")
        
        results = {}
        all_recommendations = {}
        
        for param_name, y in targets.items():
            result = self.train_single_parameter(X, y, param_name, feature_cols)
            results[param_name] = result
            
            # Show detailed predictions
            visualizer = PredictionVisualizer()
            visualizer.show_predictions_table(
                param_name, 
                result['actual'], 
                result['predictions'],
                sample_size=10
            )
            
            # Generate recommendations
            recommended = visualizer.generate_recommendations(
                param_name,
                result['predictions'],
                result['r2']
            )
            all_recommendations[param_name] = recommended
        
        # Save all predictions to CSV
        self.save_predictions_to_csv(results, all_recommendations)
        
        # Summary table
        self.print_summary_table(results, all_recommendations)
        
        return results, all_recommendations
    
    def train_single_parameter(self, X, y, param_name, feature_cols):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        feature_importance = pd.DataFrame({
            'feature': feature_cols,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return {
            'model': model,
            'scaler': scaler,
            'r2': r2,
            'mae': mae,
            'rmse': rmse,
            'feature_importance': feature_importance,
            'predictions': y_pred,
            'actual': y_test
        }
    
    def save_predictions_to_csv(self, results, recommendations):
        """Save all predictions to CSV for analysis"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        for param_name, result in results.items():
            predictions_df = pd.DataFrame({
                'actual': result['actual'],
                'predicted': result['predictions'],
                'error': result['predictions'] - result['actual'],
                'abs_error': np.abs(result['predictions'] - result['actual']),
                'pct_error': (np.abs(result['predictions'] - result['actual']) / 
                             (result['actual'] + 0.001)) * 100
            })
            
            csv_path = f"predictions/{param_name}_predictions_{timestamp}.csv"
            predictions_df.to_csv(csv_path, index=False)
            print(f"\n💾 Saved predictions: {csv_path}")
    
    def print_summary_table(self, results, recommendations):
        """Print final summary with all recommendations"""
        print("\n" + "="*80)
        print("FINAL PARAMETER RECOMMENDATIONS")
        print("="*80)
        
        visualizer = PredictionVisualizer()
        
        print(f"\n{'Parameter':<35} {'Recommended Value':<25} {'Confidence':<15}")
        print("-" * 80)
        
        for param_name, recommended in recommendations.items():
            r2 = results[param_name]['r2']
            value_str = visualizer.format_parameter_value(param_name, recommended)
            
            if r2 > 0.90:
                conf = "High ✓"
            elif r2 > 0.75:
                conf = "Medium ⚠"
            else:
                conf = "Low ⚠⚠"
            
            print(f"{param_name:<35} {value_str:<25} {conf:<15}")
        
        print("\n" + "="*80)
        print("POSTGRESQL CONFIGURATION COMMANDS")
        print("="*80)
        print("\n# Add these to postgresql.conf or use ALTER SYSTEM:\n")
        
        for param_name, recommended in recommendations.items():
            value_str = visualizer.format_parameter_value(param_name, recommended)
            # Extract just the number for config
            if 'MB' in value_str:
                config_value = f"{int(recommended)}MB"
            elif 'blocks' in value_str:
                config_value = f"{int(recommended)}"
            elif 'kB' in value_str:
                config_value = f"{int(recommended)}kB" if recommended > 0 else "0"
            elif 'seconds' in value_str:
                config_value = f"{int(recommended)}s"
            else:
                config_value = f"{recommended:.2f}" if 'multiplier' in param_name else f"{int(recommended)}"
                                   
            print(f"ALTER SYSTEM SET {param_name} = '{config_value}';")
        
        print("\n# Then reload configuration:")
        print("SELECT pg_reload_conf();")


if __name__ == "__main__":
    print("="*80)
    print("POSTGRESQL ML-BASED PARAMETER TUNING")
    print("="*80)
    
    pipeline = PostgreSQLMLPipeline(db_config={})
    df = pipeline.load_data_from_csv('ml_training_data_augmented_500.csv')

    sf = pipeline.load_sys_info_from_csv('sys_info.csv')
    

    trainer = ModelTrainer()
    results, recommendations = trainer.train_all_parameters(df,sf)
    
    # Save models
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"\n{'='*80}")
    print("SAVING TRAINED MODELS")
    print("="*80)
    
    for param_name, result in results.items():
        model_path = f"models/pg_tuning_{param_name}_{timestamp}.pkl"
        joblib.dump({
            'model': result['model'],
            'scaler': result['scaler'],
            'recommended_value': recommendations[param_name],
            'r2_score': result['r2'],
            'mae': result['mae']
        }, model_path)
        print(f"✓ Saved: {model_path}")
    
    print("\n✅ Training complete! Check the 'predictions/' folder for detailed CSVs.")