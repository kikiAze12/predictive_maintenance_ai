import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score

# Set visualization styles for modern, high-quality aesthetic
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.figsize'] = (10, 6)

def run_training_pipeline():
    data_path = "sensor_data.csv"
    
    # 1. Automatic Data Generation Check
    if not os.path.exists(data_path):
        print(f"Dataset '{data_path}' not found. Programmatically generating synthetic sensor logs...")
        from data_generator import generate_synthetic_data
        df = generate_synthetic_data(num_logs=5000, seed=42)
        df.to_csv(data_path, index=False)
        print("Data generation completed successfully.")
    else:
        print(f"Loading existing sensor dataset from '{data_path}'...")
        df = pd.read_csv(data_path)
        
    print(f"Dataset Shape: {df.shape}")
    
    # 2. Features and Target Selection
    # Target: 'Failure' (binary)
    # Features: Multivariate sensor logs
    features = ["Vibration", "Temperature", "Torque", "Rotational_Speed"]
    X = df[features]
    y = df["Failure"]
    
    # Class Distribution Check
    class_counts = y.value_counts()
    normal_count = class_counts.get(0, 0)
    failure_count = class_counts.get(1, 0)
    imbalance_ratio = (failure_count / (normal_count + failure_count)) * 100
    
    print("\n--- Asset Class Distribution ---")
    print(f"Normal logs (0): {normal_count} ({100 - imbalance_ratio:.2f}%)")
    print(f"Failure logs (1): {failure_count} ({imbalance_ratio:.2f}%)")
    
    # 3. Stratified Train/Test Split
    # We use 80% training and 20% test, stratifying by target to preserve imbalance ratio in splits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    print(f"\nTraining set size: {X_train.shape[0]} samples")
    print(f"Testing set size: {X_test.shape[0]} samples")
    
    # 4. Model Definition & Training
    # RandomForestClassifier handles multivariate non-linear combinations and threshold relationships well.
    # class_weight='balanced' automatically adjusts weights inversely proportional to class frequencies.
    print("\nTraining Random Forest Classifier with balanced class weights...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    print("Training finished.")
    
    # 5. Model Evaluation
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    
    print("\n==============================================")
    print("           MODEL PERFORMANCE REPORT           ")
    print("==============================================")
    print("\n--- Confusion Matrix ---")
    print(f"True Negatives (TN):  {conf_matrix[0][0]:4d} | False Positives (FP): {conf_matrix[0][1]:4d}")
    print(f"False Negatives (FN): {conf_matrix[1][0]:4d} | True Positives (TP):  {conf_matrix[1][1]:4d}")
    
    print("\n--- Key Metrics ---")
    print(f"Precision Score: {precision:.4f} (Ability to avoid false alarms)")
    print(f"Recall Score:    {recall:.4f} (Ability to capture actual failure signatures)")
    
    print("\n--- Detailed Classification Report ---")
    print(classification_report(y_test, y_pred, target_names=["Normal Operation", "System Failure"]))
    
    # 6. Feature Importance Analysis
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("\n--- Feature Importance Ranking ---")
    for r in range(X.shape[1]):
        print(f"{r + 1}. Feature: {features[indices[r]]:18s} | Gini Importance: {importances[indices[r]]:.4f}")
        
    # 7. Generate Aesthetic Visualization
    plot_feature_importance(features, importances, indices)
    
    print("\nPipeline execution complete. All evaluations generated successfully.")

def plot_feature_importance(features, importances, indices):
    # Sort values for plotting
    sorted_features = [features[i] for i in indices]
    sorted_importances = importances[indices]
    
    # Define an elegant dark teal / neon cyan-accented color palette
    colors = plt.cm.viridis(np.linspace(0.4, 0.85, len(sorted_importances)))
    
    fig, ax = plt.subplots(figsize=(9, 5.5))
    
    # Draw horizontal bar chart
    bars = ax.barh(sorted_features[::-1], sorted_importances[::-1], color=colors[::-1], edgecolor='none', height=0.6)
    
    # Customize aesthetic parameters
    ax.set_title("Robotic Arm Predictive Maintenance\nFeature Importance Analysis (Random Forest)", 
                 fontsize=14, fontweight='bold', pad=20, color='#1A2530')
    ax.set_xlabel("Gini Feature Importance Score", fontsize=11, labelpad=12, fontweight='semibold', color='#334155')
    ax.tick_params(colors='#475569', labelsize=10.5)
    
    # Add numerical labels inside/on the right of the bars
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.01, bar.get_y() + bar.get_height()/2, f'{width:.4f}', 
                va='center', ha='left', fontsize=10, fontweight='bold', color='#1E293B')
                
    # Remove outer bounds to make the plot look clean and modern
    for spine in ['top', 'right', 'left']:
        ax.spines[spine].set_visible(False)
    ax.spines['bottom'].set_color('#CBD5E1')
    ax.spines['bottom'].set_linewidth(1.2)
    ax.xaxis.grid(True, linestyle='--', alpha=0.6, color='#E2E8F0')
    ax.yaxis.grid(False)
    
    plt.tight_layout()
    
    # Save image
    output_filename = "feature_importance.png"
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nSaved premium feature importance plot to: '{os.path.abspath(output_filename)}'")

if __name__ == "__main__":
    run_training_pipeline()
