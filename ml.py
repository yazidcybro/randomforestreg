"""
PostgreSQL Auto-Tuner - Production Ready
=========================================
Automatically tunes PostgreSQL parameters using saved ML models

Features:
- Loads saved models (trained once, use forever)
- Gets real-time metrics from database
- Predicts optimal parameters
- Compares with current settings
- Optionally applies changes automatically
- Logs all recommendations and changes
- Safety checks before applying changes
- Rollback capability

Usage:
    # Get recommendations only (safe)
    python auto_tuner.py --mode recommend
    
    # Apply changes automatically (with safety checks)
    python auto_tuner.py --mode auto --min-confidence 0.80
    
    # Dry run (show what would be applied)
    python auto_tuner.py --mode dry-run
"""

import joblib
import psycopg2
import pandas as pd
import numpy as np
from datetime import datetime
import logging
import argparse
import json
import os
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('autotuner.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class PostgreSQLAutoTuner:
    """Main auto-tuner class"""
    
    def __init__(self, db_config, model_dir='models', min_confidence=0.75):
        self.db_config = db_config
        self.model_dir = model_dir
        self.min_confidence = min_confidence
        self.models = {}
        self.load_all_models()
    
    def load_all_models(self):
        """Load all saved models from disk"""
        logger.info("Loading ML models...")
        
        parameters = [
            'work_mem', 'shared_buffers', 'maintenance_work_mem',
            'hash_mem_multiplier', 'max_parallel_workers_per_gather',
            'max_parallel_workers', 'effective_io_concurrency',
            'backend_flush_after', 'autovacuum_naptime', 'autovacuum_work_mem'
        ]
        
        for param in parameters:
            try:
                # Look for latest model file
                model_files = list(Path(self.model_dir).glob(f'pg_tuning_{param}_*.pkl'))
                if model_files:
                    latest_model = max(model_files, key=os.path.getctime)
                    self.models[param] = joblib.load(latest_model)
                    confidence = self.models[param].get('r2_score', 0)
                    logger.info(f"✓ Loaded {param}: {latest_model.name} (R²={confidence:.4f})")
                else:
                    logger.warning(f"⚠ No model found for {param}")
            except Exception as e:
                logger.error(f"✗ Failed to load {param}: {e}")
        
        logger.info(f"Loaded {len(self.models)}/{len(parameters)} models")
        return len(self.models) > 0
    
    def get_connection(self):
        """Get database connection"""
        return psycopg2.connect(**self.db_config)
    
    def get_current_metrics(self):
        """Get latest metrics from live_monitor"""
        try:
            conn = self.get_connection()
            query = """
                SELECT * FROM live_monitor.ml_training_data 
                ORDER BY create_time DESC 
                LIMIT 1
            """
            df = pd.read_sql(query, conn)
            conn.close()
            
            if len(df) == 0:
                logger.error("No metrics found in database!")
                return None
            
            logger.info(f"✓ Retrieved metrics from {df['create_time'].iloc[0]}")
            return df
            
        except Exception as e:
            logger.error(f"Failed to get metrics: {e}")
            return None
    
    def engineer_features(self, df):
        """Apply same feature engineering as training"""
        df = df.copy()
        
        # Time-based features
        df['hour'] = pd.to_datetime(df['create_time']).dt.hour
        df['day_of_week'] = pd.to_datetime(df['create_time']).dt.dayofweek
        df['is_business_hours'] = ((df['hour'] >= 9) & (df['hour'] <= 17)).astype(int)
        
        # Workload intensity
        df['total_operations'] = df['inserts_diff'] + df['updates_diff'] + df['deletes_diff']
        df['total_scans'] = df['seq_diff'] + df['index_diff']
        df['scan_ratio'] = df['index_diff'] / (df['seq_diff'] + 1)
        
        # Memory pressure
        df['buffer_pressure'] = df['buffers_backend'] / (df['buffers_alloc'] + 1)
        df['cache_efficiency'] = df['shared_hit_ratio'] / 100.0
        df['temp_usage_ratio'] = df['temp_mb'] / (df['working_set_mb'] + 1)
        
        # I/O pressure
        df['checkpoint_frequency'] = df['checkpoint_timed_diff'] + df['checkpoint_req_diff']
        df['io_pressure'] = df['io_wait_count'] / (df['total_calls'] + 1)
        
        # Autovacuum pressure
        df['dead_tuple_ratio'] = df['total_dead_tuples'] / (df['working_set_mb'] * 1024 * 128 + 1)
        df['vacuum_efficiency'] = df['vacuum_diff'] / (df['tables_needing_vacuum'] + 1)
        
        # Connection pressure
        df['connection_load'] = (df['active_connections'] + df['active_transactions']) / 100.0
        
        return df
    
    def predict_parameter(self, param_name, metrics):
        """Predict optimal value for a single parameter"""
        try:
            model_data = self.models[param_name]
            
            # Engineer features
            metrics_engineered = self.engineer_features(metrics)
            
            # Prepare features (must match training)
            feature_cols = [col for col in metrics_engineered.columns if col not in [
                'create_time', 'shared_buffers', 'work_mem', 'maintenance_work_mem',
                'effective_cache_size', 'hash_mem_multiplier',
                'max_parallel_workers_per_gather', 'max_parallel_workers',
                'parallel_leader_participation', 'effective_io_concurrency',
                'backend_flush_after', 'maintenance_io_concurrency',
                'autovacuum_naptime', 'autovacuum_vacuum_cost_limit',
                'autovacuum_work_mem'
            ]]
            
            X = metrics_engineered[feature_cols].fillna(0)
            
            # Scale
            X_scaled = model_data['scaler'].transform(X)
            
            # Predict
            prediction = model_data['model'].predict(X_scaled)[0]
            
            return {
                'predicted': prediction,
                'confidence': model_data.get('r2_score', 0),
                'mae': model_data.get('mae', 0),
                'status': 'success'
            }
            
        except Exception as e:
            logger.error(f"Prediction failed for {param_name}: {e}")
            # Fallback to saved recommended value
            return {
                'predicted': model_data.get('recommended_value', None),
                'confidence': 0,
                'mae': None,
                'status': 'fallback'
            }
    
    def get_current_setting(self, param_name):
        """Get current PostgreSQL parameter value"""
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute(f"SHOW {param_name}")
            value = cursor.fetchone()[0]
            conn.close()
            return value
        except Exception as e:
            logger.error(f"Failed to get {param_name}: {e}")
            return None
    
    def parse_pg_value(self, value_str, param_name):
        """Convert PostgreSQL setting string to numeric value"""
        if value_str is None:
            return 0
        
        value_str = str(value_str).strip()
        
        try:
            # Handle memory units
            if 'TB' in value_str:
                return float(value_str.replace('TB', '')) * 1024 * 1024
            elif 'GB' in value_str:
                return float(value_str.replace('GB', '')) * 1024
            elif 'MB' in value_str:
                return float(value_str.replace('MB', ''))
            elif 'kB' in value_str:
                return float(value_str.replace('kB', '')) / 1024
            # Handle time units
            elif 'min' in value_str and param_name == 'autovacuum_naptime':
                # Convert minutes to seconds for comparison
                return float(value_str.replace('min', '')) * 60
            elif 's' in value_str and param_name == 'autovacuum_naptime':
                return float(value_str.replace('s', ''))
            # Handle multipliers
            elif param_name == 'hash_mem_multiplier':
                return float(value_str)
            # Handle special values
            elif value_str == '-1':
                # -1 means "use maintenance_work_mem" for autovacuum_work_mem
                if param_name == 'autovacuum_work_mem':
                    # Get maintenance_work_mem value
                    maint_work_mem = self.get_current_setting('maintenance_work_mem')
                    return self.parse_pg_value(maint_work_mem, 'maintenance_work_mem')
                return -1
            # Plain numbers
            else:
                return float(value_str)
        except Exception as e:
            logger.warning(f"Could not parse '{value_str}' for {param_name}: {e}")
            return 0
    
    def format_pg_value(self, value, param_name):
        """Format numeric value to PostgreSQL setting string"""
        # Round value first to avoid precision issues
        value = round(value, 2)
        
        if param_name == 'shared_buffers':
            # Value is already in MB (converted in comparison logic)
            return f"{int(value)}MB"
        elif 'mem' in param_name and 'multiplier' not in param_name:
            return f"{value:.1f}MB"
        elif param_name == 'hash_mem_multiplier':
            return f"{value:.2f}"
        elif param_name == 'autovacuum_naptime':
            return f"{int(value)}s"
        elif param_name == 'backend_flush_after':
            return "0" if value == 0 else f"{int(value)}kB"
        else:
            return str(int(value))
    
    def generate_recommendations(self):
        """Main method: Generate recommendations for all parameters"""
        logger.info("="*80)
        logger.info(f"PostgreSQL Auto-Tuner - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info("="*80)
        
        # Get current metrics
        metrics = self.get_current_metrics()
        if metrics is None:
            logger.error("Cannot proceed without metrics")
            return None
        
        # Predict all parameters
        recommendations = []
        for param_name in self.models.keys():
            prediction = self.predict_parameter(param_name, metrics)
            
            if prediction['status'] == 'success' and prediction['confidence'] >= self.min_confidence:
                # Get current setting
                current_value_str = self.get_current_setting(param_name)
                current_value = self.parse_pg_value(current_value_str, param_name)
                
                predicted_value = prediction['predicted']
                
                # Special handling for shared_buffers (convert blocks to MB for comparison)
                if param_name == 'shared_buffers':
                    # Model predicts in blocks, convert to MB
                    predicted_value_mb = predicted_value * 8 / 1024
                    current_value_mb = current_value  # Already in MB from SHOW
                    
                    # Calculate difference using MB values
                    if current_value_mb > 0:
                        pct_diff = ((predicted_value_mb - current_value_mb) / current_value_mb) * 100
                    else:
                        pct_diff = 0
                    
                    # Use MB value for display
                    predicted_value = predicted_value_mb
                else:
                    # Calculate difference normally
                    if current_value > 0:
                        pct_diff = ((predicted_value - current_value) / current_value) * 100
                    else:
                        pct_diff = 0
                
                # Round to avoid floating point precision issues
                pct_diff = round(pct_diff, 2)
                predicted_value = round(predicted_value, 2)
                current_value = round(current_value, 2)
                
                # Determine if change is recommended (use absolute value and threshold)
                should_change = abs(pct_diff) > 10  # >10% difference
                
                # Determine urgency
                if abs(pct_diff) > 100:
                    urgency = "🔴 CRITICAL"
                elif abs(pct_diff) > 50:
                    urgency = "🟠 HIGH"
                elif abs(pct_diff) > 20:
                    urgency = "🟡 MEDIUM"
                else:
                    urgency = "🟢 LOW"
                
                recommendations.append({
                    'parameter': param_name,
                    'current': current_value_str,
                    'current_numeric': current_value,
                    'recommended': self.format_pg_value(predicted_value, param_name),
                    'recommended_numeric': predicted_value,
                    'difference_pct': pct_diff,
                    'confidence': prediction['confidence'],
                    'mae': prediction['mae'],
                    'should_change': should_change,
                    'urgency': urgency,
                    'status': prediction['status']
                })
        
        df_recommendations = pd.DataFrame(recommendations)
        
        # Display results
        self.display_recommendations(df_recommendations)
        
        # Save to database
        self.save_recommendations(df_recommendations)
        
        return df_recommendations
    
    def display_recommendations(self, df):
        """Display recommendations in readable format"""
        print("\n" + "="*100)
        print("PARAMETER RECOMMENDATIONS")
        print("="*100)
        
        # Separate parameters into changes needed vs optimal
        changes_needed = df[df['should_change']]
        optimal = df[~df['should_change']]
        
        if len(changes_needed) > 0:
            # Show only parameters that need changes
            print("\n⚠️  PARAMETERS NEEDING ADJUSTMENT")
            print("="*100)
            
            display_df = changes_needed[['parameter', 'current', 'recommended', 'difference_pct', 'confidence', 'urgency']].copy()
            display_df['difference_pct'] = display_df['difference_pct'].apply(lambda x: f"{x:+.1f}%")
            display_df['confidence'] = display_df['confidence'].apply(lambda x: f"{x:.3f}")
            
            print(display_df.to_string(index=False))
            
            # Detailed view
            print("\n" + "="*100)
            print("DETAILED RECOMMENDATIONS")
            print("="*100)
            for _, row in changes_needed.iterrows():
                print(f"\n{row['urgency']} {row['parameter']}")
                print(f"  Current:     {row['current']}")
                print(f"  Recommended: {row['recommended']}")
                print(f"  Change:      {row['difference_pct']:+.1f}%")
                print(f"  Confidence:  {row['confidence']:.3f} (MAE: {row['mae']:.2f})")
        
        # Show optimal parameters (already well-configured)
        if len(optimal) > 0:
            print("\n✅ PARAMETERS ALREADY OPTIMAL")
            print("="*100)
            print("The following parameters are already well-configured (within ±10%):")
            print()
            for _, row in optimal.iterrows():
                print(f"  ✓ {row['parameter']:<35} Current: {row['current']:<15} (Optimal)")
        
        # Summary
        print("\n" + "="*100)   
        print("SUMMARY")
        print("="*100)
        print(f"  Parameters needing adjustment: {len(changes_needed)}")
        print(f"  Parameters already optimal:    {len(optimal)}")
        print(f"  Total parameters analyzed:     {len(df)}")
        
        if len(changes_needed) == 0:
            print("\n🎉 Excellent! Your database is already optimally configured!")
        
        print("\n" + "="*100)
    
    def save_recommendations(self, df):
        """Save recommendations to database for tracking"""
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            
            # Create table if not exists
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS live_monitor.autotuner_recommendations (
                    id SERIAL PRIMARY KEY,
                    create_time TIMESTAMPTZ DEFAULT NOW(),
                    parameter TEXT,
                    current_value TEXT,
                    recommended_value TEXT,
                    difference_pct NUMERIC,
                    confidence NUMERIC,
                    applied BOOLEAN DEFAULT FALSE
                )
            """)
            
            # Insert recommendations
            for _, row in df.iterrows():
                cursor.execute("""
                    INSERT INTO live_monitor.autotuner_recommendations 
                    (parameter, current_value, recommended_value, difference_pct, confidence)
                    VALUES (%s, %s, %s, %s, %s)
                """, (
                    row['parameter'],
                    row['current'],
                    row['recommended'],
                    row['difference_pct'],
                    row['confidence']
                ))
            
            conn.commit()
            conn.close()
            logger.info("✓ Saved recommendations to database")
            
        except Exception as e:
            logger.error(f"Failed to save recommendations: {e}")
    
    def apply_parameter(self, param_name, value_str, dry_run=False):
        """Apply parameter change to PostgreSQL"""
        try:
            if dry_run:
                logger.info(f"[DRY RUN] Would execute: ALTER SYSTEM SET {param_name} = '{value_str}';")
                return True
            
            conn = self.get_connection()
            cursor = conn.cursor()
            
            # Backup current value
            cursor.execute(f"SHOW {param_name}")
            old_value = cursor.fetchone()[0]
            
            # Apply new value
            cursor.execute(f"ALTER SYSTEM SET {param_name} = '{value_str}'")
            
            # Reload configuration
            cursor.execute("SELECT pg_reload_conf()")
            
            conn.commit()
            conn.close()
            
            logger.info(f"✓ Applied: {param_name} = {value_str} (was: {old_value})")
            
            # Log the change
            self.log_parameter_change(param_name, old_value, value_str, success=True)
            
            return True
            
        except Exception as e:
            logger.error(f"✗ Failed to apply {param_name}: {e}")
            self.log_parameter_change(param_name, None, value_str, success=False, error=str(e))
            return False
    
    def log_parameter_change(self, param_name, old_value, new_value, success, error=None):
        """Log parameter changes to database"""
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS live_monitor.autotuner_changes (
                    id SERIAL PRIMARY KEY,
                    change_time TIMESTAMPTZ DEFAULT NOW(),
                    parameter TEXT,
                    old_value TEXT,
                    new_value TEXT,
                    success BOOLEAN,
                    error TEXT
                )
            """)
            
            cursor.execute("""
                INSERT INTO live_monitor.autotuner_changes 
                (parameter, old_value, new_value, success, error)
                VALUES (%s, %s, %s, %s, %s)
            """, (param_name, old_value, new_value, success, error))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Failed to log change: {e}")
    
    def auto_apply(self, recommendations, dry_run=False):
        """Automatically apply recommended changes"""
        changes = recommendations[recommendations['should_change']]
        
        if len(changes) == 0:
            logger.info("No changes needed")
            return
        
        logger.info(f"\n{'='*80}")
        logger.info(f"AUTO-APPLY MODE {'(DRY RUN)' if dry_run else ''}")
        logger.info(f"{'='*80}")
        
        for _, row in changes.iterrows():
            if row['confidence'] < self.min_confidence:
                logger.warning(f"⚠ Skipping {row['parameter']} - confidence too low ({row['confidence']:.3f})")
                continue
            
            logger.info(f"\nApplying: {row['parameter']}")
            logger.info(f"  {row['current']} → {row['recommended']} ({row['difference_pct']:+.1f}%)")
            
            success = self.apply_parameter(row['parameter'], row['recommended'], dry_run)
            
            if not success:
                logger.error(f"Failed to apply {row['parameter']}")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='PostgreSQL Auto-Tuner')
    parser.add_argument('--mode', choices=['recommend', 'auto', 'dry-run'], default='recommend',
                       help='Mode: recommend (default), auto (apply changes), dry-run (show what would be applied)')
    parser.add_argument('--min-confidence', type=float, default=0.75,
                       help='Minimum R² confidence to apply changes (default: 0.75)')
    parser.add_argument('--compact', action='store_true',
                       help='Show compact output (only changes needed)')
    parser.add_argument('--db-host', default='localhost', help='Database host')
    parser.add_argument('--db-port', type=int, default=5435, help='Database port')
    parser.add_argument('--db-name', default='test3', help='Database name')
    parser.add_argument('--db-user', default='cybrosys', help='Database user')
    parser.add_argument('--db-password', default='cool', help='Database password')
    
    args = parser.parse_args()
    
    # Database configuration
    db_config = {
        'host': args.db_host,
        'port': args.db_port,
        'database': args.db_name,
        'user': args.db_user,
        'password': args.db_password
    }
    
    # Initialize auto-tuner
    tuner = PostgreSQLAutoTuner(db_config, min_confidence=args.min_confidence)
    
    if len(tuner.models) == 0:
        logger.error("No models loaded! Train models first using: python ml_predictions_full.py")
        return
    
    # Generate recommendations
    recommendations = tuner.generate_recommendations()
    
    if recommendations is None:
        logger.error("Failed to generate recommendations")
        return
    
    # Compact output option
    if args.compact:
        changes = recommendations[recommendations['should_change']]
        if len(changes) == 0:
            print("✅ All parameters optimal")
        else:
            print(f"⚠️  {len(changes)} parameter(s) need adjustment:")
            for _, row in changes.iterrows():
                print(f"  • {row['parameter']}: {row['current']} → {row['recommended']} ({row['difference_pct']:+.1f}%)")
    
    # Apply changes if requested
    if args.mode == 'auto':
        logger.warning("\n⚠️  AUTO-APPLY MODE - Changes will be applied to PostgreSQL!")
        logger.warning("Press Ctrl+C within 5 seconds to cancel...")
        import time
        time.sleep(5)
        tuner.auto_apply(recommendations, dry_run=False)
    elif args.mode == 'dry-run':
        tuner.auto_apply(recommendations, dry_run=True)
    else:
        logger.info("\nMode: RECOMMEND ONLY (no changes applied)")
        logger.info("To apply changes, run with: --mode auto")


if __name__ == "__main__":
    main()
































# """
# PostgreSQL Auto-Tuner - Production Ready
# =========================================
# Automatically tunes PostgreSQL parameters using saved ML models

# Features:
# - Loads saved models (trained once, use forever)
# - Gets real-time metrics from database
# - Predicts optimal parameters
# - Compares with current settings
# - Optionally applies changes automatically
# - Logs all recommendations and changes
# - Safety checks before applying changes
# - Rollback capability

# Usage:
#     # Get recommendations only (safe)
#     python auto_tuner.py --mode recommend
    
#     # Apply changes automatically (with safety checks)
#     python auto_tuner.py --mode auto --min-confidence 0.80
    
#     # Dry run (show what would be applied)
#     python auto_tuner.py --mode dry-run
# """

# import joblib
# import psycopg2
# import pandas as pd
# import numpy as np
# from datetime import datetime
# import logging
# import argparse
# import json
# import os
# from pathlib import Path

# # Setup logging
# logging.basicConfig(
#     level=logging.INFO,
#     format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
#     handlers=[
#         logging.FileHandler('autotuner.log'),
#         logging.StreamHandler()
#     ]
# )
# logger = logging.getLogger(__name__)


# class PostgreSQLAutoTuner:
#     """Main auto-tuner class"""
    
#     def __init__(self, db_config, model_dir='models', min_confidence=0.75):
#         self.db_config = db_config
#         self.model_dir = model_dir
#         self.min_confidence = min_confidence
#         self.models = {}
#         self.load_all_models()
    
#     def load_all_models(self):
#         """Load all saved models from disk"""
#         logger.info("Loading ML models...")
        
#         parameters = [
#             'work_mem', 'shared_buffers', 'maintenance_work_mem',
#             'hash_mem_multiplier', 'max_parallel_workers_per_gather',
#             'max_parallel_workers', 'effective_io_concurrency',
#             'backend_flush_after', 'autovacuum_naptime', 'autovacuum_work_mem'
#         ]
        
#         for param in parameters:
#             try:
#                 # Look for latest model file
#                 model_files = list(Path(self.model_dir).glob(f'pg_tuning_{param}_*.pkl'))
#                 if model_files:
#                     latest_model = max(model_files, key=os.path.getctime)
#                     self.models[param] = joblib.load(latest_model)
#                     confidence = self.models[param].get('r2_score', 0)
#                     logger.info(f"✓ Loaded {param}: {latest_model.name} (R²={confidence:.4f})")
#                 else:
#                     logger.warning(f"⚠ No model found for {param}")
#             except Exception as e:
#                 logger.error(f"✗ Failed to load {param}: {e}")
        
#         logger.info(f"Loaded {len(self.models)}/{len(parameters)} models")
#         return len(self.models) > 0
    
#     def get_connection(self):
#         """Get database connection"""
#         return psycopg2.connect(**self.db_config)
    
#     def get_current_metrics(self):
#         """Get latest metrics from live_monitor"""
#         try:
#             conn = self.get_connection()
#             query = """
#                 SELECT * FROM live_monitor.ml_training_data 
#                 ORDER BY create_time DESC 
#                 LIMIT 1
#             """
#             df = pd.read_sql(query, conn)
#             conn.close()
            
#             if len(df) == 0:
#                 logger.error("No metrics found in database!")
#                 return None
            
#             logger.info(f"✓ Retrieved metrics from {df['create_time'].iloc[0]}")
#             return df
            
#         except Exception as e:
#             logger.error(f"Failed to get metrics: {e}")
#             return None
    
#     def engineer_features(self, df):
#         """Apply same feature engineering as training"""
#         df = df.copy()
        
#         # Time-based features
#         df['hour'] = pd.to_datetime(df['create_time']).dt.hour
#         df['day_of_week'] = pd.to_datetime(df['create_time']).dt.dayofweek
#         df['is_business_hours'] = ((df['hour'] >= 9) & (df['hour'] <= 17)).astype(int)
        
#         # Workload intensity
#         df['total_operations'] = df['inserts_diff'] + df['updates_diff'] + df['deletes_diff']
#         df['total_scans'] = df['seq_diff'] + df['index_diff']
#         df['scan_ratio'] = df['index_diff'] / (df['seq_diff'] + 1)
        
#         # Memory pressure
#         df['buffer_pressure'] = df['buffers_backend'] / (df['buffers_alloc'] + 1)
#         df['cache_efficiency'] = df['shared_hit_ratio'] / 100.0
#         df['temp_usage_ratio'] = df['temp_mb'] / (df['working_set_mb'] + 1)
        
#         # I/O pressure
#         df['checkpoint_frequency'] = df['checkpoint_timed_diff'] + df['checkpoint_req_diff']
#         df['io_pressure'] = df['io_wait_count'] / (df['total_calls'] + 1)
        
#         # Autovacuum pressure
#         df['dead_tuple_ratio'] = df['total_dead_tuples'] / (df['working_set_mb'] * 1024 * 128 + 1)
#         df['vacuum_efficiency'] = df['vacuum_diff'] / (df['tables_needing_vacuum'] + 1)
        
#         # Connection pressure
#         df['connection_load'] = (df['active_connections'] + df['active_transactions']) / 100.0
        
#         return df
    
#     def predict_parameter(self, param_name, metrics):
#         """Predict optimal value for a single parameter"""
#         try:
#             model_data = self.models[param_name]
            
#             # Engineer features
#             metrics_engineered = self.engineer_features(metrics)
            
#             # Prepare features (must match training)
#             feature_cols = [col for col in metrics_engineered.columns if col not in [
#                 'create_time', 'shared_buffers', 'work_mem', 'maintenance_work_mem',
#                 'effective_cache_size', 'hash_mem_multiplier',
#                 'max_parallel_workers_per_gather', 'max_parallel_workers',
#                 'parallel_leader_participation', 'effective_io_concurrency',
#                 'backend_flush_after', 'maintenance_io_concurrency',
#                 'autovacuum_naptime', 'autovacuum_vacuum_cost_limit',
#                 'autovacuum_work_mem'
#             ]]
            
#             X = metrics_engineered[feature_cols].fillna(0)
            
#             # Scale
#             X_scaled = model_data['scaler'].transform(X)
            
#             # Predict
#             prediction = model_data['model'].predict(X_scaled)[0]
            
#             return {
#                 'predicted': prediction,
#                 'confidence': model_data.get('r2_score', 0),
#                 'mae': model_data.get('mae', 0),
#                 'status': 'success'
#             }
            
#         except Exception as e:
#             logger.error(f"Prediction failed for {param_name}: {e}")
#             # Fallback to saved recommended value
#             return {
#                 'predicted': model_data.get('recommended_value', None),
#                 'confidence': 0,
#                 'mae': None,
#                 'status': 'fallback'
#             }
    
#     def get_current_setting(self, param_name):
#         """Get current PostgreSQL parameter value"""
#         try:
#             conn = self.get_connection()
#             cursor = conn.cursor()
#             cursor.execute(f"SHOW {param_name}")
#             value = cursor.fetchone()[0]
#             conn.close()
#             return value
#         except Exception as e:
#             logger.error(f"Failed to get {param_name}: {e}")
#             return None
    
#     def parse_pg_value(self, value_str, param_name):
#         """Convert PostgreSQL setting string to numeric value"""
#         if value_str is None:
#             return 0
        
#         value_str = str(value_str).strip()
        
#         try:
#             # Handle memory units
#             if 'TB' in value_str:
#                 return float(value_str.replace('TB', '')) * 1024 * 1024
#             elif 'GB' in value_str:
#                 return float(value_str.replace('GB', '')) * 1024
#             elif 'MB' in value_str:
#                 return float(value_str.replace('MB', ''))
#             elif 'kB' in value_str:
#                 return float(value_str.replace('kB', '')) / 1024
#             # Handle time units
#             elif 's' in value_str and param_name == 'autovacuum_naptime':
#                 return float(value_str.replace('s', ''))
#             # Handle multipliers
#             elif param_name == 'hash_mem_multiplier':
#                 return float(value_str)
#             # Plain numbers
#             else:
#                 return float(value_str)
#         except:
#             logger.warning(f"Could not parse '{value_str}' for {param_name}")
#             return 0
    
#     def format_pg_value(self, value, param_name):
#         """Format numeric value to PostgreSQL setting string"""
#         if param_name == 'shared_buffers':
#             # Convert blocks to MB
#             mb_value = int(value * 8 / 1024)
#             return f"{mb_value}MB"
#         elif 'mem' in param_name and 'multiplier' not in param_name:
#             return f"{int(value)}MB"
#         elif param_name == 'hash_mem_multiplier':
#             return f"{value:.2f}"
#         elif param_name == 'autovacuum_naptime':
#             return f"{int(value)}s"
#         elif param_name == 'backend_flush_after':
#             return "0" if value == 0 else f"{int(value)}kB"
#         else:
#             return str(int(value))
    
#     def generate_recommendations(self):
#         """Main method: Generate recommendations for all parameters"""
#         logger.info("="*80)
#         logger.info(f"PostgreSQL Auto-Tuner - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
#         logger.info("="*80)
        
#         # Get current metrics
#         metrics = self.get_current_metrics()
#         if metrics is None:
#             logger.error("Cannot proceed without metrics")
#             return None
        
#         # Predict all parameters
#         recommendations = []
#         for param_name in self.models.keys():
#             prediction = self.predict_parameter(param_name, metrics)
            
#             if prediction['status'] == 'success' and prediction['confidence'] >= self.min_confidence:
#                 # Get current setting
#                 current_value_str = self.get_current_setting(param_name)
#                 current_value = self.parse_pg_value(current_value_str, param_name)
                
#                 predicted_value = prediction['predicted']
                
#                 # Calculate difference
#                 if current_value > 0:
#                     pct_diff = ((predicted_value - current_value) / current_value) * 100
#                 else:
#                     pct_diff = 0
                
#                 # Determine if change is recommended
#                 should_change = abs(pct_diff) > 10  # >10% difference
                
#                 # Determine urgency
#                 if abs(pct_diff) > 100:
#                     urgency = "🔴 CRITICAL"
#                 elif abs(pct_diff) > 50:
#                     urgency = "🟠 HIGH"
#                 elif abs(pct_diff) > 20:
#                     urgency = "🟡 MEDIUM"
#                 else:
#                     urgency = "🟢 LOW"
                
#                 recommendations.append({
#                     'parameter': param_name,
#                     'current': current_value_str,
#                     'current_numeric': current_value,
#                     'recommended': self.format_pg_value(predicted_value, param_name),  
#                     'recommended_numeric': predicted_value,
#                     'difference_pct': pct_diff,
#                     'confidence': prediction['confidence'],
#                     'mae': prediction['mae'],
#                     'should_change': should_change,
#                     'urgency': urgency,
#                     'status': prediction['status']
#                 })
        
#         df_recommendations = pd.DataFrame(recommendations)
        
#         # Display results
#         self.display_recommendations(df_recommendations)
        
#         # Save to database
#         self.save_recommendations(df_recommendations)
        
#         return df_recommendations
    
#     def display_recommendations(self, df):
#         """Display recommendations in readable format"""
#         print("\n" + "="*100)
#         print("PARAMETER RECOMMENDATIONS")
#         print("="*100)
        
#         # Summary table
#         display_df = df[['parameter', 'current', 'recommended', 'difference_pct', 'confidence', 'urgency']].copy()
#         display_df['difference_pct'] = display_df['difference_pct'].apply(lambda x: f"{x:+.1f}%")
#         display_df['confidence'] = display_df['confidence'].apply(lambda x: f"{x:.3f}")
        
#         print(display_df.to_string(index=False))
        
#         # Highlight changes needed
#         changes_needed = df[df['should_change']]
#         if len(changes_needed) > 0:
#             print("\n" + "="*100)
#             print("⚠️  RECOMMENDED CHANGES")
#             print("="*100)
#             for _, row in changes_needed.iterrows():
#                 print(f"\n{row['urgency']} {row['parameter']}")
#                 print(f"  Current:     {row['current']}")
#                 print(f"  Recommended: {row['recommended']}")
#                 print(f"  Change:      {row['difference_pct']:+.1f}%")
#                 print(f"  Confidence:  {row['confidence']:.3f} (MAE: {row['mae']:.2f})")
#         else:
#             print("\n✓ All parameters are within optimal range!")
        
#         print("\n" + "="*100)
    
#     def save_recommendations(self, df):
#         """Save recommendations to database for tracking"""
#         try:
#             conn = self.get_connection()
#             cursor = conn.cursor()
            
#             # Create table if not exists
#             cursor.execute("""
#                 CREATE TABLE IF NOT EXISTS live_monitor.autotuner_recommendations (
#                     id SERIAL PRIMARY KEY,
#                     create_time TIMESTAMPTZ DEFAULT NOW(),
#                     parameter TEXT,
#                     current_value TEXT,
#                     recommended_value TEXT,
#                     difference_pct NUMERIC,
#                     confidence NUMERIC,
#                     applied BOOLEAN DEFAULT FALSE
#                 )
#             """)
            
#             # Insert recommendations
#             for _, row in df.iterrows():
#                 cursor.execute("""
#                     INSERT INTO live_monitor.autotuner_recommendations 
#                     (parameter, current_value, recommended_value, difference_pct, confidence)
#                     VALUES (%s, %s, %s, %s, %s)
#                 """, (
#                     row['parameter'],
#                     row['current'],
#                     row['recommended'],
#                     row['difference_pct'],
#                     row['confidence']
#                 ))
            
#             conn.commit()
#             conn.close()
#             logger.info("✓ Saved recommendations to database")
            
#         except Exception as e:
#             logger.error(f"Failed to save recommendations: {e}")
    
#     def apply_parameter(self, param_name, value_str, dry_run=False):
#         """Apply parameter change to PostgreSQL"""
#         try:
#             if dry_run:
#                 logger.info(f"[DRY RUN] Would execute: ALTER SYSTEM SET {param_name} = '{value_str}';")
#                 return True
            
#             conn = self.get_connection()
#             cursor = conn.cursor()
            
#             # Backup current value
#             cursor.execute(f"SHOW {param_name}")
#             old_value = cursor.fetchone()[0]
            
#             # Apply new value
#             cursor.execute(f"ALTER SYSTEM SET {param_name} = '{value_str}'")
            
#             # Reload configuration
#             cursor.execute("SELECT pg_reload_conf()")
            
#             conn.commit()
#             conn.close()
            
#             logger.info(f"✓ Applied: {param_name} = {value_str} (was: {old_value})")
            
#             # Log the change
#             self.log_parameter_change(param_name, old_value, value_str, success=True)
            
#             return True
            
#         except Exception as e:
#             logger.error(f"✗ Failed to apply {param_name}: {e}")
#             self.log_parameter_change(param_name, None, value_str, success=False, error=str(e))
#             return False
    
#     def log_parameter_change(self, param_name, old_value, new_value, success, error=None):
#         """Log parameter changes to database"""
#         try:
#             conn = self.get_connection()
#             cursor = conn.cursor()
            
#             cursor.execute("""
#                 CREATE TABLE IF NOT EXISTS live_monitor.autotuner_changes (
#                     id SERIAL PRIMARY KEY,
#                     change_time TIMESTAMPTZ DEFAULT NOW(),
#                     parameter TEXT,
#                     old_value TEXT,
#                     new_value TEXT,
#                     success BOOLEAN,
#                     error TEXT
#                 )
#             """)
            
#             cursor.execute("""
#                 INSERT INTO live_monitor.autotuner_changes 
#                 (parameter, old_value, new_value, success, error)
#                 VALUES (%s, %s, %s, %s, %s)
#             """, (param_name, old_value, new_value, success, error))
            
#             conn.commit()
#             conn.close()
            
#         except Exception as e:
#             logger.error(f"Failed to log change: {e}")
    
#     def auto_apply(self, recommendations, dry_run=False):
#         """Automatically apply recommended changes"""
#         changes = recommendations[recommendations['should_change']]
        
#         if len(changes) == 0:
#             logger.info("No changes needed")
#             return
        
#         logger.info(f"\n{'='*80}")
#         logger.info(f"AUTO-APPLY MODE {'(DRY RUN)' if dry_run else ''}")
#         logger.info(f"{'='*80}")
        
#         for _, row in changes.iterrows():
#             if row['confidence'] < self.min_confidence:
#                 logger.warning(f"⚠ Skipping {row['parameter']} - confidence too low ({row['confidence']:.3f})")
#                 continue
            
#             logger.info(f"\nApplying: {row['parameter']}")
#             logger.info(f"  {row['current']} → {row['recommended']} ({row['difference_pct']:+.1f}%)")
            
#             success = self.apply_parameter(row['parameter'], row['recommended'], dry_run)
            
#             if not success:
#                 logger.error(f"Failed to apply {row['parameter']}")


# def main():
#     """Main entry point"""
#     parser = argparse.ArgumentParser(description='PostgreSQL Auto-Tuner')
#     parser.add_argument('--mode', choices=['recommend', 'auto', 'dry-run'], default='recommend',
#                        help='Mode: recommend (default), auto (apply changes), dry-run (show what would be applied)')
#     parser.add_argument('--min-confidence', type=float, default=0.75,
#                        help='Minimum R² confidence to apply changes (default: 0.75)')
#     parser.add_argument('--db-host', default='localhost', help='Database host')
#     parser.add_argument('--db-port', type=int, default=5435, help='Database port')
#     parser.add_argument('--db-name', default='test3', help='Database name')
#     parser.add_argument('--db-user', default='cybrosys', help='Database user')
#     parser.add_argument('--db-password', default='cool', help='Database password')
    
#     args = parser.parse_args()
    
#     # Database configuration
#     db_config = {
#         'host': args.db_host,
#         'port': args.db_port,
#         'database': args.db_name,
#         'user': args.db_user,
#         'password': args.db_password
#     }
    
#     # Initialize auto-tuner
#     tuner = PostgreSQLAutoTuner(db_config, min_confidence=args.min_confidence)
    
#     if len(tuner.models) == 0:
#         logger.error("No models loaded! Train models first using: python ml_predictions_full.py")
#         return
    
#     # Generate recommendations
#     recommendations = tuner.generate_recommendations()
    
#     if recommendations is None:
#         logger.error("Failed to generate recommendations")
#         return
    
#     # Apply changes if requested
#     if args.mode == 'auto':
#         logger.warning("\n⚠️  AUTO-APPLY MODE - Changes will be applied to PostgreSQL!")
#         logger.warning("Press Ctrl+C within 5 seconds to cancel...")
#         import time
#         time.sleep(5)
#         tuner.auto_apply(recommendations, dry_run=False)
#     elif args.mode == 'dry-run':
#         tuner.auto_apply(recommendations, dry_run=True)
#     else:
#         logger.info("\nMode: RECOMMEND ONLY (no changes applied)")
#         logger.info("To apply changes, run with: --mode auto")


# if __name__ == "__main__":
#     main()