# Industrial IoT Predictive Maintenance AI Pipeline

This repository implements a production-grade, end-to-end Machine Learning pipeline designed to monitor and predict physical mechanical failures in a high-precision robotic joint. By ingesting continuous, multi-variate streams of physical sensor data, the pipeline trains a supervised Random Forest Classifier to identify developing structural anomalies before catastrophic mechanical failure occurs.

---

## 1. Physical System Architecture & Sensor Modalities

The monitored physical asset is a 6-axis industrial manipulator joint driven by a brushless DC motor coupled with a harmonic drive reducer. The state of the asset is recorded across four continuous telemetry channels:

*   **Vibration ($V$, units: $\text{mm/s}$)**: Monitored via a triaxial accelerometer mounted on the housing of the joint's output bearing. It records mechanical oscillations. High vibration amplitudes indicate bearing raceway pitting, misalignment, or gear tooth spalling.
*   **Temperature ($T$, units: $^\circ\text{C}$)**: Measured using an embedded RTD sensor placed near the motor stator windings. Normal operations maintain a thermal equilibrium under $55.0^\circ\text{C}$. Rising temperatures represent frictional losses, electrical overcurrent, or lubrication breakdown.
*   **Torque ($\tau$, units: $\text{Nm}$)**: Captured by an inline strain-gauge torsion transducer. It measures the mechanical force applied by the actuator. Fluctuations indicate changes in drag coefficient or joint resistance.
*   **Rotational Speed ($\omega$, units: $\text{RPM}$)**: Measured using a high-resolution optical shaft encoder. It records the angular velocity of the main shaft.

---

## 2. Simulated Physical Failure Modes

The `data_generator.py` script synthesizes $5,000$ consecutive logs representing operational timelines. To simulate realistic aging and field failures, it models:
1.  **Normal Operating Jitter & Drift**: Base white noise combined with daily diurnal cycles (representing operational shift changes) and a progressive linear degradation drift representing natural component wear.
2.  **Multivariate Anomaly Injections**: Programmatic injection of three distinct physical failure signatures:

```mermaid
graph TD
    A[Robotic Joint Operation] --> B[Normal Cyclic Drifts]
    A --> C[Anomaly Injection Phase]
    
    C --> D["Thermal Overload & Friction (Type 1)"]
    D --> D1["T rises to >80°C"]
    D --> D2["Torque decays by ~18Nm"]
    D --> D3["Speed plummets"]
    
    C --> E["Mechanical Bearing Wear (Type 2)"]
    E --> E1["Vibration spikes to >6mm/s"]
    E --> E2["Speed falls under drag"]
    
    C --> F["Overload Stall (Type 3)"]
    F --> F1["Torque spikes to >65Nm"]
    F --> F2["Speed drops near 0 RPM"]
    
    D1 & D2 & D3 & E1 & E2 & F1 & F2 --> G[System Failure Target = 1]
```

*   **Failure Mode 1: Thermal Overload & Friction**: Frictional resistance inside the harmonic gear set leads to severe heat dissipation ($T \to 80.0^\circ\text{C}-95.0^\circ\text{C}$) accompanied by torque degradation ($\tau \to 15.0\text{ Nm}-20.0\text{ Nm}$), representing efficiency loss in the actuator.
*   **Failure Mode 2: Bearing Wear / Mechanical Jolt**: Micro-spalling in the bearing raceway leads to sudden spikes in vibration amplitude ($V \to 6.0\text{ mm/s}-9.0\text{ mm/s}$) and high mechanical drag which slows the rotational velocity ($\omega \to 1000.0\text{ RPM}-1200.0\text{ RPM}$).
*   **Failure Mode 3: Overload Stall**: The manipulator joint experiences an immovable mechanical blockage, forcing a torque surge ($\tau \to 60.0\text{ Nm}-75.0\text{ Nm}$) while the rotational speed plummets to near zero ($\omega \to 50.0\text{ RPM}-150.0\text{ RPM}$).

---

## 3. Machine Learning Modeling & Imbalance Management

Predicting failures involves high class imbalance since mechanical breakdowns are sparse. 
*   **Dataset Split**: Stratified 80/20 train/test split. Stratification ensures that the $14.24\%$ minority failure class is proportionally distributed across both sets.
*   **Model**: Random Forest Classifier with $100$ estimators.
*   **Imbalance Handling**: We utilize class-weight balancing:
    $$\text{Weight}_c = \frac{N_{\text{samples}}}{C \times N_{\text{samples}, c}}$$
    By enabling `class_weight='balanced'`, the classifier dynamically penalizes misclassifications of the minority "System Failure" class, optimizing the boundary decision surface without requiring synthetic oversampling techniques like SMOTE.

---

## 4. Rigorous Mathematical Metrics

In predictive maintenance, raw accuracy is a misleading metric due to class imbalance (a naive model predicting "Normal" everywhere achieves $>85\%$ accuracy). Hence, we optimize for **Precision** and **Recall**:

### Precision
Precision measures the classifier's fidelity. It represents the proportion of predicted failures that were actual physical failures, minimizing expensive false alarms:

$$\text{Precision} = \frac{\text{True Positives (TP)}}{\text{True Positives (TP)} + \text{False Positives (FP)}}$$

### Recall (Sensitivity)
Recall measures the classifier's coverage. It represents the proportion of actual physical failures that were successfully captured, ensuring no catastrophic breakdown goes undetected:

$$\text{Recall} = \frac{\text{True Positives (TP)}}{\text{True Positives (TP)} + \text{False Negatives (FN)}}$$

---

## 5. Model Performance & Feature Importance Analysis

### Real-Time Validation Results

Following training, the model achieves the following classification results on the unseen test set:

*   **Overall Accuracy**: $97.00\%$
*   **Precision Score**: $91.60\%$
*   **Recall Score**: $84.51\%$
*   **F1-Score**: $0.88$

#### Confusion Matrix:
$$\begin{array}{c|cc}
& \text{Predicted Normal} & \text{Predicted Failure} \\
\hline
\text{Actual Normal} & 847\text{ (TN)} & 11\text{ (FP)} \\
\text{Actual Failure} & 22\text{ (FN)} & 120\text{ (TP)}
\end{array}$$

### Feature Importance Analysis

The Random Forest model calculates **Gini Feature Importances** across all sensor channels:

1.  **Rotational Speed ($\omega$) [Importance: $0.5283$]**: Represents the primary indicator. This aligns with mechanical physics, as *all three* major physical failure types (friction, bearing wear, and stalls) result in a severe, sudden reduction in output shaft speed.
2.  **Temperature ($T$) [Importance: $0.1814$]**: Key identifier for electrical and thermal dissipation anomalies. Excellent for early warning of lubricating oil breakdown.
3.  **Torque ($\tau$) [Importance: $0.1738$]**: High Gini score due to its high diagnostic value in differentiating mechanical friction degradation (low torque) from structural stalls (torque spikes).
4.  **Vibration ($V$) [Importance: $0.1164$]**: Crucial sensor for localized bearing wear signatures (Type 2).

Below is the horizontal Gini Importance visualization generated automatically by our training pipeline:

![Feature Importance](feature_importance.png)

---

## 6. Execution Manual

### Prerequisites
Make sure Python 3.10+ is installed on your local system.

### Installation
Clone the repository or navigate to the project directory, then run:
```bash
pip install -r requirements.txt
```

### Running the Complete Pipeline
To run the automated pipeline (which checks for data, programmatically synthesizes the logs, trains the model, and plots evaluations):
```bash
python train_model.py
```

Upon execution, the terminal will display the full performance report and save the `feature_importance.png` plot directly in the root directory.
