"""
Advanced Health Management System with Machine Learning and SQL Integration
Repository: H-M-SQL
Author: AI Assistant
Description: Comprehensive healthcare ML system for patient management, diagnosis prediction, and treatment optimization
"""

import numpy as np
import pandas as pd
import sqlite3
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor, IsolationForest
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import logging
import json
import pickle
from typing import List, Dict, Tuple, Optional, Any, Union
from dataclasses import dataclass
from enum import Enum
import re
import hashlib
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class RiskLevel(Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"

@dataclass
class PatientRecord:
    """Data structure for patient information"""
    patient_id: str
    age: int
    gender: str
    weight: float
    height: float
    blood_pressure_systolic: int
    blood_pressure_diastolic: int
    heart_rate: int
    temperature: float
    medical_history: List[str]
    medications: List[str]
    symptoms: List[str]
    lab_results: Dict[str, float]
    admission_date: datetime
    discharge_date: Optional[datetime] = None

@dataclass
class DiagnosisResult:
    """Structure for diagnosis predictions"""
    patient_id: str
    predicted_conditions: List[Tuple[str, float]]
    risk_level: RiskLevel
    confidence_score: float
    recommended_tests: List[str]
    treatment_suggestions: List[str]
    follow_up_days: int

class HealthDataset(Dataset):
    """Custom dataset for health data"""
    
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.FloatTensor(features)
        self.labels = torch.FloatTensor(labels)
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

class HealthNeuralNetwork(nn.Module):
    """Deep neural network for health prediction"""
    
    def __init__(self, input_size: int, hidden_sizes: List[int], output_size: int, dropout_rate: float = 0.3):
        super(HealthNeuralNetwork, self).__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, output_size))
        
        if output_size > 1:
            layers.append(nn.Softmax(dim=1))
        else:
            layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.network(x)

class VitalSignsMonitor:
    """Monitor and analyze vital signs patterns"""
    
    def __init__(self):
        self.anomaly_detector = IsolationForest(contamination=0.1, random_state=42)
        self.scaler = StandardScaler()
        self.is_fitted = False
        
    def fit(self, vital_signs_data: pd.DataFrame):
        """Train anomaly detection on vital signs"""
        features = ['heart_rate', 'blood_pressure_systolic', 'blood_pressure_diastolic', 'temperature']
        X = vital_signs_data[features].values
        X_scaled = self.scaler.fit_transform(X)
        self.anomaly_detector.fit(X_scaled)
        self.is_fitted = True
        logger.info("Vital signs monitor trained successfully")
    
    def detect_anomalies(self, vital_signs: Dict[str, float]) -> Tuple[bool, float]:
        """Detect anomalies in vital signs"""
        if not self.is_fitted:
            return False, 0.0
        
        features = np.array([[
            vital_signs.get('heart_rate', 70),
            vital_signs.get('blood_pressure_systolic', 120),
            vital_signs.get('blood_pressure_diastolic', 80),
            vital_signs.get('temperature', 98.6)
        ]])
        
        features_scaled = self.scaler.transform(features)
        anomaly_score = self.anomaly_detector.decision_function(features_scaled)[0]
        is_anomaly = self.anomaly_detector.predict(features_scaled)[0] == -1
        
        return is_anomaly, anomaly_score
    
    def assess_vital_signs_risk(self, vital_signs: Dict[str, float]) -> RiskLevel:
        """Assess risk level based on vital signs"""
        hr = vital_signs.get('heart_rate', 70)
        sys_bp = vital_signs.get('blood_pressure_systolic', 120)
        dia_bp = vital_signs.get('blood_pressure_diastolic', 80)
        temp = vital_signs.get('temperature', 98.6)
        
        risk_score = 0
        
        # Heart rate assessment
        if hr < 50 or hr > 120:
            risk_score += 3
        elif hr < 60 or hr > 100:
            risk_score += 1
        
        # Blood pressure assessment
        if sys_bp > 180 or dia_bp > 110:
            risk_score += 4
        elif sys_bp > 140 or dia_bp > 90:
            risk_score += 2
        elif sys_bp < 90 or dia_bp < 60:
            risk_score += 2
        
        # Temperature assessment
        if temp > 103 or temp < 95:
            risk_score += 4
        elif temp > 100.4 or temp < 97:
            risk_score += 1
        
        if risk_score >= 6:
            return RiskLevel.CRITICAL
        elif risk_score >= 4:
            return RiskLevel.HIGH
        elif risk_score >= 2:
            return RiskLevel.MODERATE
        else:
            return RiskLevel.LOW

class DiseasePredictor:
    """Predict diseases based on symptoms and patient data"""
    
    def __init__(self):
        self.models = {
            'random_forest': RandomForestClassifier(n_estimators=200, random_state=42),
            'xgboost': xgb.XGBClassifier(random_state=42),
            'neural_network': MLPClassifier(hidden_layer_sizes=(100, 50), random_state=42),
            'svm': SVC(probability=True, random_state=42)
        }
        self.ensemble_weights = {}
        self.feature_scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_selector = SelectKBest(f_classif, k=20)
        self.is_trained = False
        
    def prepare_features(self, patient_data: Dict[str, Any]) -> np.ndarray:
        """Prepare features from patient data"""
        features = []
        
        # Basic demographics
        features.extend([
            patient_data.get('age', 0),
            1 if patient_data.get('gender') == 'M' else 0,
            patient_data.get('weight', 0),
            patient_data.get('height', 0)
        ])
        
        # Vital signs
        features.extend([
            patient_data.get('heart_rate', 70),
            patient_data.get('blood_pressure_systolic', 120),
            patient_data.get('blood_pressure_diastolic', 80),
            patient_data.get('temperature', 98.6)
        ])
        
        # Symptoms (binary encoding for common symptoms)
        common_symptoms = [
            'fever', 'cough', 'fatigue', 'headache', 'nausea', 'vomiting',
            'chest_pain', 'shortness_of_breath', 'dizziness', 'abdominal_pain'
        ]
        
        patient_symptoms = patient_data.get('symptoms', [])
        for symptom in common_symptoms:
            features.append(1 if symptom in patient_symptoms else 0)
        
        # Lab results
        lab_results = patient_data.get('lab_results', {})
        features.extend([
            lab_results.get('white_blood_cell_count', 5000),
            lab_results.get('red_blood_cell_count', 4.5),
            lab_results.get('hemoglobin', 14),
            lab_results.get('glucose', 100),
            lab_results.get('cholesterol', 200)
        ])
        
        return np.array(features).reshape(1, -1)
    
    def train(self, training_data: List[Dict[str, Any]], labels: List[str]):
        """Train the disease prediction ensemble"""
        # Prepare features
        X = []
        for patient_data in training_data:
            features = self.prepare_features(patient_data).flatten()
            X.append(features)
        
        X = np.array(X)
        y = self.label_encoder.fit_transform(labels)
        
        # Feature selection
        X_selected = self.feature_selector.fit_transform(X, y)
        X_scaled = self.feature_scaler.fit_transform(X_selected)
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        
        # Train individual models
        validation_scores = {}
        
        for name, model in self.models.items():
            logger.info(f"Training {name} model...")
            model.fit(X_train, y_train)
            
            # Validate
            val_predictions = model.predict(X_val)
            val_score = accuracy_score(y_val, val_predictions)
            validation_scores[name] = val_score
            
            logger.info(f"{name} validation accuracy: {val_score:.4f}")
        
        # Calculate ensemble weights based on validation performance
        total_score = sum(validation_scores.values())
        self.ensemble_weights = {name: score/total_score for name, score in validation_scores.items()}
        
        self.is_trained = True
        logger.info("Disease prediction ensemble trained successfully")
    
    def predict(self, patient_data: Dict[str, Any]) -> Tuple[str, float, List[Tuple[str, float]]]:
        """Predict disease with confidence and alternatives"""
        if not self.is_trained:
            return "Unknown", 0.0, []
        
        features = self.prepare_features(patient_data)
        features_selected = self.feature_selector.transform(features)
        features_scaled = self.feature_scaler.transform(features_selected)
        
        # Get predictions from all models
        ensemble_probs = np.zeros(len(self.label_encoder.classes_))
        
        for name, model in self.models.items():
            if hasattr(model, 'predict_proba'):
                probs = model.predict_proba(features_scaled)[0]
            else:
                # For models without predict_proba, use decision function
                decision = model.decision_function(features_scaled)[0]
                probs = np.exp(decision) / np.sum(np.exp(decision))
            
            ensemble_probs += probs * self.ensemble_weights[name]
        
        # Get top predictions
        top_indices = np.argsort(ensemble_probs)[::-1]
        
        primary_prediction = self.label_encoder.inverse_transform([top_indices[0]])[0]
        confidence = ensemble_probs[top_indices[0]]
        
        alternatives = []
        for i in range(1, min(4, len(top_indices))):
            alt_disease = self.label_encoder.inverse_transform([top_indices[i]])[0]
            alt_confidence = ensemble_probs[top_indices[i]]
            alternatives.append((alt_disease, alt_confidence))
        
        return primary_prediction, confidence, alternatives

class TreatmentRecommender:
    """Recommend treatments based on diagnosis and patient profile"""
    
    def __init__(self):
        self.treatment_database = {}
        self.drug_interactions = {}
        self.patient_profiles = {}
        self.load_treatment_knowledge()
    
    def load_treatment_knowledge(self):
        """Load treatment knowledge base"""
        # This would typically load from a comprehensive medical database
        self.treatment_database = {
            'hypertension': {
                'first_line': ['ACE inhibitors', 'Diuretics', 'Calcium channel blockers'],
                'lifestyle': ['Reduce sodium intake', 'Regular exercise', 'Weight management'],
                'monitoring': ['Blood pressure checks', 'Kidney function tests']
            },
            'diabetes': {
                'first_line': ['Metformin', 'Lifestyle modifications'],
                'lifestyle': ['Dietary changes', 'Regular exercise', 'Blood sugar monitoring'],
                'monitoring': ['HbA1c tests', 'Blood glucose monitoring', 'Eye exams']
            },
            'pneumonia': {
                'first_line': ['Antibiotics (based on culture)', 'Supportive care'],
                'lifestyle': ['Rest', 'Hydration', 'Respiratory therapy'],
                'monitoring': ['Chest X-rays', 'Vital signs monitoring']
            },
            'heart_disease': {
                'first_line': ['Statins', 'Beta-blockers', 'Antiplatelet therapy'],
                'lifestyle': ['Heart-healthy diet', 'Regular exercise', 'Smoking cessation'],
                'monitoring': ['ECG monitoring', 'Cardiac enzymes', 'Echocardiogram']
            }
        }
        
        # Drug interaction matrix (simplified)
        self.drug_interactions = {
            ('warfarin', 'aspirin'): 'increased bleeding risk',
            ('metformin', 'contrast_dye'): 'kidney function monitoring required',
            ('ace_inhibitors', 'potassium_supplements'): 'hyperkalemia risk'
        }
    
    def recommend_treatment(self, diagnosis: str, patient_data: Dict[str, Any]) -> Dict[str, Any]:
        """Recommend treatment plan"""
        diagnosis_lower = diagnosis.lower().replace(' ', '_')
        
        if diagnosis_lower not in self.treatment_database:
            return {
                'diagnosis': diagnosis,
                'recommendations': ['Consult specialist for detailed treatment plan'],
                'lifestyle_changes': ['General health maintenance'],
                'monitoring_required': ['Regular follow-up'],
                'warnings': ['Diagnosis not in treatment database']
            }
        
        treatment_plan = self.treatment_database[diagnosis_lower]
        
        # Check for contraindications based on patient profile
        current_medications = patient_data.get('medications', [])
        medical_history = patient_data.get('medical_history', [])
        
        recommendations = treatment_plan['first_line'].copy()
        warnings = []
        
        # Check drug interactions
        for med in current_medications:
            for recommended in recommendations:
                interaction_key = (med.lower(), recommended.lower())
                if interaction_key in self.drug_interactions:
                    warnings.append(f"Interaction warning: {med} + {recommended} - {self.drug_interactions[interaction_key]}")
        
        # Age-specific adjustments
        age = patient_data.get('age', 0)
        if age > 65:
            warnings.append("Consider reduced dosages for elderly patient")
        if age < 18:
            warnings.append("Pediatric dosing required")
        
        return {
            'diagnosis': diagnosis,
            'medications': recommendations,
            'lifestyle_changes': treatment_plan['lifestyle'],
            'monitoring_required': treatment_plan['monitoring'],
            'warnings': warnings,
            'follow_up_recommended': True
        }

class HealthDataManager:
    """Manage health data with SQL integration"""
    
    def __init__(self, db_path: str = 'health_management.db'):
        self.db_path = db_path
        self.connection = sqlite3.connect(db_path)
        self.create_tables()
        
    def create_tables(self):
        """Create database tables for health management"""
        cursor = self.connection.cursor()
        
        # Patients table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS patients (
                patient_id TEXT PRIMARY KEY,
                first_name TEXT NOT NULL,
                last_name TEXT NOT NULL,
                date_of_birth DATE,
                gender TEXT,
                phone TEXT,
                email TEXT,
                address TEXT,
                emergency_contact TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Medical history table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS medical_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT,
                condition_name TEXT,
                diagnosis_date DATE,
                status TEXT,
                notes TEXT,
                FOREIGN KEY (patient_id) REFERENCES patients (patient_id)
            )
        ''')
        
        # Vital signs table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS vital_signs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT,
                measurement_date TIMESTAMP,
                heart_rate INTEGER,
                blood_pressure_systolic INTEGER,
                blood_pressure_diastolic INTEGER,
                temperature REAL,
                weight REAL,
                height REAL,
                recorded_by TEXT,
                FOREIGN KEY (patient_id) REFERENCES patients (patient_id)
            )
        ''')
        
        # Lab results table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS lab_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT,
                test_date TIMESTAMP,
                test_name TEXT,
                result_value REAL,
                reference_range TEXT,
                unit TEXT,
                status TEXT,
                notes TEXT,
                FOREIGN KEY (patient_id) REFERENCES patients (patient_id)
            )
        ''')
        
        # Medications table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS medications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT,
                medication_name TEXT,
                dosage TEXT,
                frequency TEXT,
                start_date DATE,
                end_date DATE,
                prescribed_by TEXT,
                status TEXT,
                FOREIGN KEY (patient_id) REFERENCES patients (patient_id)
            )
        ''')
        
        # Appointments table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS appointments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT,
                appointment_date TIMESTAMP,
                appointment_type TEXT,
                provider_name TEXT,
                status TEXT,
                notes TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (patient_id) REFERENCES patients (patient_id)
            )
        ''')
        
        # Diagnoses table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS diagnoses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT,
                diagnosis_date TIMESTAMP,
                primary_diagnosis TEXT,
                confidence_score REAL,
                alternative_diagnoses TEXT,
                symptoms TEXT,
                treatment_plan TEXT,
                follow_up_date DATE,
                created_by TEXT,
                FOREIGN KEY (patient_id) REFERENCES patients (patient_id)
            )
        ''')
        
        self.connection.commit()
        logger.info("Database tables created successfully")
    
    def add_patient(self, patient_data: Dict[str, Any]) -> str:
        """Add new patient to database"""
        patient_id = self._generate_patient_id()
        cursor = self.connection.cursor()
        
        cursor.execute('''
            INSERT INTO patients (patient_id, first_name, last_name, date_of_birth, gender, phone, email, address, emergency_contact)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            patient_id,
            patient_data.get('first_name'),
            patient_data.get('last_name'),
            patient_data.get('date_of_birth'),
            patient_data.get('gender'),
            patient_data.get('phone'),
            patient_data.get('email'),
            patient_data.get('address'),
            patient_data.get('emergency_contact')
        ))
        
        self.connection.commit()
        logger.info(f"Patient {patient_id} added successfully")
        return patient_id
    
    def _generate_patient_id(self) -> str:
        """Generate unique patient ID"""
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        hash_input = f"{timestamp}{np.random.randint(1000, 9999)}"
        return f"P{hashlib.md5(hash_input.encode()).hexdigest()[:8].upper()}"
    
    def record_vital_signs(self, patient_id: str, vital_signs: Dict[str, Any]):
        """Record vital signs for patient"""
        cursor = self.connection.cursor()
        
        cursor.execute('''
            INSERT INTO vital_signs (patient_id, measurement_date, heart_rate, blood_pressure_systolic, 
                                   blood_pressure_diastolic, temperature, weight, height, recorded_by)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            patient_id,
            datetime.now(),
            vital_signs.get('heart_rate'),
            vital_signs.get('blood_pressure_systolic'),
            vital_signs.get('blood_pressure_diastolic'),
            vital_signs.get('temperature'),
            vital_signs.get('weight'),
            vital_signs.get('height'),
            vital_signs.get('recorded_by', 'System')
        ))
        
        self.connection.commit()
        logger.info(f"Vital signs recorded for patient {patient_id}")
    
    def add_lab_result(self, patient_id: str, test_name: str, result_value: float, unit: str, reference_range: str = None):
        """Add lab result for patient"""
        cursor = self.connection.cursor()
        
        cursor.execute('''
            INSERT INTO lab_results (patient_id, test_date, test_name, result_value, reference_range, unit, status)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            patient_id,
            datetime.now(),
            test_name,
            result_value,
            reference_range,
            unit,
            'completed'
        ))
        
        self.connection.commit()
        logger.info(f"Lab result added for patient {patient_id}: {test_name} = {result_value} {unit}")
    
    def get_patient_data(self, patient_id: str) -> Dict[str, Any]:
        """Retrieve comprehensive patient data"""
        cursor = self.connection.cursor()
        
        # Get basic patient info
        cursor.execute('SELECT * FROM patients WHERE patient_id = ?', (patient_id,))
        patient_info = cursor.fetchone()
        
        if not patient_info:
            return {}
        
        # Get latest vital signs
        cursor.execute('''
            SELECT * FROM vital_signs WHERE patient_id = ? 
            ORDER BY measurement_date DESC LIMIT 1
        ''', (patient_id,))
        latest_vitals = cursor.fetchone()
        
        # Get lab results
        cursor.execute('''
            SELECT test_name, result_value, unit FROM lab_results 
            WHERE patient_id = ? ORDER BY test_date DESC
        ''', (patient_id,))
        lab_results = cursor.fetchall()
        
        # Get medical history
        cursor.execute('''
            SELECT condition_name FROM medical_history 
            WHERE patient_id = ? AND status = 'active'
        ''', (patient_id,))
        medical_history = [row[0] for row in cursor.fetchall()]
        
        # Get current medications
        cursor.execute('''
            SELECT medication_name FROM medications 
            WHERE patient_id = ? AND status = 'active'
        ''', (patient_id,))
        medications = [row[0] for row in cursor.fetchall()]
        
        patient_data = {
            'patient_id': patient_id,
            'first_name': patient_info[1],
            'last_name': patient_info[2],
            'date_of_birth': patient_info[3],
            'gender': patient_info[4],
            'medical_history': medical_history,
            'medications': medications
        }
        
        if latest_vitals:
            patient_data.update({
                'heart_rate': latest_vitals[3],
                'blood_pressure_systolic': latest_vitals[4],
                'blood_pressure_diastolic': latest_vitals[5],
                'temperature': latest_vitals[6],
                'weight': latest_vitals[7],
                'height': latest_vitals[8]
            })
        
        if lab_results:
            lab_dict = {}
            for test_name, value, unit in lab_results:
                lab_dict[test_name.lower().replace(' ', '_')] = value
            patient_data['lab_results'] = lab_dict
        
        return patient_data
    
    def save_diagnosis(self, patient_id: str, diagnosis_result: DiagnosisResult):
        """Save diagnosis result to database"""
        cursor = self.connection.cursor()
        
        alternative_diagnoses = json.dumps([
            {'condition': cond, 'confidence': conf} 
            for cond, conf in diagnosis_result.predicted_conditions
        ])
        
        cursor.execute('''
            INSERT INTO diagnoses (patient_id, diagnosis_date, primary_diagnosis, confidence_score,
                                 alternative_diagnoses, treatment_plan, follow_up_date, created_by)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            patient_id,
            datetime.now(),
            diagnosis_result.predicted_conditions[0][0] if diagnosis_result.predicted_conditions else 'Unknown',
            diagnosis_result.confidence_score,
            alternative_diagnoses,
            json.dumps(diagnosis_result.treatment_suggestions),
            datetime.now() + timedelta(days=diagnosis_result.follow_up_days),
            'ML_System'
        ))
        
        self.connection.commit()
        logger.info(f"Diagnosis saved for patient {patient_id}")

class HealthAnalytics:
    """Advanced analytics for health data"""
    
    def __init__(self, data_manager: HealthDataManager):
        self.data_manager = data_manager
        self.connection = data_manager.connection
    
    def generate_population_health_report(self) -> Dict[str, Any]:
        """Generate population health analytics"""
        cursor = self.connection.cursor()
        
        # Get total patient count
        cursor.execute('SELECT COUNT(*) FROM patients')
        total_patients = cursor.fetchone()[0]
        
        # Age distribution
        cursor.execute('''
            SELECT 
                CASE 
                    WHEN (julianday('now') - julianday(date_of_birth))/365.25 < 18 THEN 'Under 18'
                    WHEN (julianday('now') - julianday(date_of_birth))/365.25 BETWEEN 18 AND 35 THEN '18-35'
                    WHEN (julianday('now') - julianday(date_of_birth))/365.25 BETWEEN 36 AND 55 THEN '36-55'
                    WHEN (julianday('now') - julianday(date_of_birth))/365.25 BETWEEN 56 AND 75 THEN '56-75'
                    ELSE 'Over 75'
                END as age_group,
                COUNT(*) as count
            FROM patients 
            GROUP BY age_group
        ''')
        age_distribution = dict(cursor.fetchall())
        
        # Gender distribution
        cursor.execute('SELECT gender, COUNT(*) FROM patients GROUP BY gender')
        gender_distribution = dict(cursor.fetchall())
        
        # Most common diagnoses
        cursor.execute('''
            SELECT primary_diagnosis, COUNT(*) as frequency
            FROM diagnoses 
            GROUP BY primary_diagnosis 
            ORDER BY frequency DESC 
            LIMIT 10
        ''')
        common_diagnoses = dict(cursor.fetchall())
        
        # Average vital signs
        cursor.execute('''
            SELECT 
                AVG(heart_rate) as avg_hr,
                AVG(blood_pressure_systolic) as avg_sys,
                AVG(blood_pressure_diastolic) as avg_dia,
                AVG(temperature) as avg_temp
            FROM vital_signs
        ''')
        avg_vitals = cursor.fetchone()
        
        report = {
            'total_patients': total_patients,
            'age_distribution': age_distribution,
            'gender_distribution': gender_distribution,
            'common_diagnoses': common_diagnoses,
            'average_vital_signs': {
                'heart_rate': round(avg_vitals[0], 1) if avg_vitals[0] else None,
                'blood_pressure_systolic': round(avg_vitals[1], 1) if avg_vitals[1] else None,
                'blood_pressure_diastolic': round(avg_vitals[2], 1) if avg_vitals[2] else None,
                'temperature': round(avg_vitals[3], 1) if avg_vitals[3] else None
            },
            'report_date': datetime.now().isoformat()
        }
        
        return report
    
    def identify_high_risk_patients(self) -> List[Dict[str, Any]]:
        """Identify patients at high risk based on various factors"""
        cursor = self.connection.cursor()
        
        # Find patients with abnormal vital signs
        cursor.execute('''
            SELECT DISTINCT p.patient_id, p.first_name, p.last_name,
                   vs.heart_rate, vs.blood_pressure_systolic, vs.blood_pressure_diastolic
            FROM patients p
            JOIN vital_signs vs ON p.patient_id = vs.patient_id
            WHERE vs.heart_rate > 120 OR vs.heart_rate < 50
               OR vs.blood_pressure_systolic > 180 OR vs.blood_pressure_systolic < 90
               OR vs.blood_pressure_diastolic > 110 OR vs.blood_pressure_diastolic < 60
            ORDER BY vs.measurement_date DESC
        ''')
        
        high_risk_patients = []
        for row in cursor.fetchall():
            patient_id, first_name, last_name, hr, sys_bp, dia_bp = row
            
            risk_factors = []
            if hr > 120 or hr < 50:
                risk_factors.append(f"Abnormal heart rate: {hr}")
            if sys_bp > 180 or sys_bp < 90:
                risk_factors.append(f"Abnormal systolic BP: {sys_bp}")
            if dia_bp > 110 or dia_bp < 60:
                risk_factors.append(f"Abnormal diastolic BP: {dia_bp}")
            
            high_risk_patients.append({
                'patient_id': patient_id,
                'name': f"{first_name} {last_name}",
                'risk_factors': risk_factors
            })
        
        return high_risk_patients
    
    def predict_readmission_risk(self, patient_id: str) -> Dict[str, Any]:
        """Predict readmission risk for a patient"""
        # This is a simplified version - in practice, you'd use more sophisticated models
        cursor = self.connection.cursor()
        
        # Get patient's recent diagnoses and vital signs
        cursor.execute('''
            SELECT COUNT(*) FROM diagnoses 
            WHERE patient_id = ? AND diagnosis_date > date('now', '-30 days')
        ''', (patient_id,))
        recent_diagnoses = cursor.fetchone()[0]
        
        cursor.execute('''
            SELECT COUNT(*) FROM appointments 
            WHERE patient_id = ? AND appointment_date > date('now', '-30 days')
        ''', (patient_id,))
        recent_appointments = cursor.fetchone()[0]
        
        # Simple risk scoring
        risk_score = 0
        risk_factors = []
        
        if recent_diagnoses > 2:
            risk_score += 30
            risk_factors.append("Multiple recent diagnoses")
        
        if recent_appointments > 5:
            risk_score += 20
            risk_factors.append("Frequent recent appointments")
        
        # Determine risk level
        if risk_score >= 50:
            risk_level = "High"
        elif risk_score >= 25:
            risk_level = "Moderate"
        else:
            risk_level = "Low"
        
        return {
            'patient_id': patient_id,
            'readmission_risk_score': risk_score,
            'risk_level': risk_level,
            'risk_factors': risk_factors,
            'recommendations': [
                "Schedule follow-up appointment",
                "Monitor vital signs closely",
                "Ensure medication compliance"
            ] if risk_score > 25 else ["Continue regular monitoring"]
        }

class HealthManagementSystem:
    """Main health management system integrating all components"""
    
    def __init__(self, db_path: str = 'health_management.db'):
        self.data_manager = HealthDataManager(db_path)
        self.vital_signs_monitor = VitalSignsMonitor()
        self.disease_predictor = DiseasePredictor()
        self.treatment_recommender = TreatmentRecommender()
        self.analytics = HealthAnalytics(self.data_manager)
        
        logger.info("Health Management System initialized")
    
    def register_patient(self, patient_data: Dict[str, Any]) -> str:
        """Register new patient"""
        return self.data_manager.add_patient(patient_data)
    
    def conduct_health_assessment(self, patient_id: str, symptoms: List[str] = None) -> DiagnosisResult:
        """Conduct comprehensive health assessment"""
        # Get patient data
        patient_data = self.data_manager.get_patient_data(patient_id)
        
        if not patient_data:
            raise ValueError(f"Patient {patient_id} not found")
        
        if symptoms:
            patient_data['symptoms'] = symptoms
        
        # Monitor vital signs
        vital_signs = {
            'heart_rate': patient_data.get('heart_rate'),
            'blood_pressure_systolic': patient_data.get('blood_pressure_systolic'),
            'blood_pressure_diastolic': patient_data.get('blood_pressure_diastolic'),
            'temperature': patient_data.get('temperature')
        }
        
        # Assess vital signs risk
        vital_risk = self.vital_signs_monitor.assess_vital_signs_risk(vital_signs)
        
        # Predict disease (if models are trained)
        if self.disease_predictor.is_trained:
            primary_diagnosis, confidence, alternatives = self.disease_predictor.predict(patient_data)
        else:
            primary_diagnosis = "Assessment pending - models need training"
            confidence = 0.0
            alternatives = []
        
        # Get treatment recommendations
        treatment_plan = self.treatment_recommender.recommend_treatment(primary_diagnosis, patient_data)
        
        # Create diagnosis result
        diagnosis_result = DiagnosisResult(
            patient_id=patient_id,
            predicted_conditions=[(primary_diagnosis, confidence)] + alternatives,
            risk_level=vital_risk,
            confidence_score=confidence,
            recommended_tests=["Complete Blood Count", "Basic Metabolic Panel"],
            treatment_suggestions=treatment_plan.get('medications', []),
            follow_up_days=7 if vital_risk in [RiskLevel.HIGH, RiskLevel.CRITICAL] else 14
        )
        
        # Save diagnosis
        self.data_manager.save_diagnosis(patient_id, diagnosis_result)
        
        return diagnosis_result
    
    def train_prediction_models(self):
        """Train ML models with available data"""
        cursor = self.data_manager.connection.cursor()
        
        # Get training data from diagnoses
        cursor.execute('''
            SELECT d.primary_diagnosis, p.patient_id
            FROM diagnoses d
            JOIN patients p ON d.patient_id = p.patient_id
        ''')
        
        training_records = cursor.fetchall()
        
        if len(training_records) < 10:
            logger.warning("Not enough data for training. Need at least 10 diagnosis records.")
            return
        
        # Prepare training data
        training_data = []
        labels = []
        
        for diagnosis, patient_id in training_records:
            patient_data = self.data_manager.get_patient_data(patient_id)
            if patient_data:
                training_data.append(patient_data)
                labels.append(diagnosis)
        
        # Train disease predictor
        self.disease_predictor.train(training_data, labels)
        
        # Train vital signs monitor
        cursor.execute('SELECT heart_rate, blood_pressure_systolic, blood_pressure_diastolic, temperature FROM vital_signs')
        vital_signs_data = pd.DataFrame(cursor.fetchall(), 
                                       columns=['heart_rate', 'blood_pressure_systolic', 'blood_pressure_diastolic', 'temperature'])
        
        if len(vital_signs_data) > 0:
            self.vital_signs_monitor.fit(vital_signs_data)
        
        logger.info("ML models trained successfully")
    
    def generate_health_report(self, patient_id: str) -> Dict[str, Any]:
        """Generate comprehensive health report for patient"""
        patient_data = self.data_manager.get_patient_data(patient_id)
        
        if not patient_data:
            return {'error': f'Patient {patient_id} not found'}
        
        # Get readmission risk
        readmission_risk = self.analytics.predict_readmission_risk(patient_id)
        
        # Get recent diagnoses
        cursor = self.data_manager.connection.cursor()
        cursor.execute('''
            SELECT diagnosis_date, primary_diagnosis, confidence_score
            FROM diagnoses 
            WHERE patient_id = ? 
            ORDER BY diagnosis_date DESC 
            LIMIT 5
        ''', (patient_id,))
        
        recent_diagnoses = [
            {
                'date': row[0],
                'diagnosis': row[1],
                'confidence': row[2]
            }
            for row in cursor.fetchall()
        ]
        
        report = {
            'patient_info': {
                'patient_id': patient_id,
                'name': f"{patient_data.get('first_name', '')} {patient_data.get('last_name', '')}",
                'date_of_birth': patient_data.get('date_of_birth'),
                'gender': patient_data.get('gender')
            },
            'current_vital_signs': {
                'heart_rate': patient_data.get('heart_rate'),
                'blood_pressure': f"{patient_data.get('blood_pressure_systolic', 'N/A')}/{patient_data.get('blood_pressure_diastolic', 'N/A')}",
                'temperature': patient_data.get('temperature'),
                'weight': patient_data.get('weight'),
                'height': patient_data.get('height')
            },
            'medical_history': patient_data.get('medical_history', []),
            'current_medications': patient_data.get('medications', []),
            'recent_diagnoses': recent_diagnoses,
            'readmission_risk': readmission_risk,
            'lab_results': patient_data.get('lab_results', {}),
            'report_generated': datetime.now().isoformat()
        }
        
        return report

# Example usage and demonstration
def create_sample_health_data():
    """Create sample health data for demonstration"""
    system = HealthManagementSystem()
    
    # Register sample patients
    patients_data = [
        {
            'first_name': 'John',
            'last_name': 'Doe',
            'date_of_birth': '1980-05-15',
            'gender': 'M',
            'phone': '555-0101',
            'email': 'john.doe@email.com',
            'address': '123 Main St',
            'emergency_contact': '555-0102'
        },
        {
            'first_name': 'Jane',
            'last_name': 'Smith',
            'date_of_birth': '1975-08-22',
            'gender': 'F',
            'phone': '555-0201',
            'email': 'jane.smith@email.com',
            'address': '456 Oak Ave',
            'emergency_contact': '555-0202'
        }
    ]
    
    patient_ids = []
    for patient_data in patients_data:
        patient_id = system.register_patient(patient_data)
        patient_ids.append(patient_id)
        
        # Record vital signs
        vital_signs = {
            'heart_rate': np.random.randint(60, 100),
            'blood_pressure_systolic': np.random.randint(110, 140),
            'blood_pressure_diastolic': np.random.randint(70, 90),
            'temperature': round(np.random.uniform(97.0, 99.5), 1),
            'weight': round(np.random.uniform(120, 200), 1),
            'height': round(np.random.uniform(60, 75), 1)
        }
        
        system.data_manager.record_vital_signs(patient_id, vital_signs)
        
        # Add lab results
        system.data_manager.add_lab_result(patient_id, 'White Blood Cell Count', np.random.uniform(4000, 11000), 'cells/μL')
        system.data_manager.add_lab_result(patient_id, 'Hemoglobin', np.random.uniform(12, 16), 'g/dL')
        system.data_manager.add_lab_result(patient_id, 'Glucose', np.random.uniform(80, 120), 'mg/dL')
    
    return system, patient_ids

def demonstrate_health_system():
    """Demonstrate the health management system"""
    system, patient_ids = create_sample_health_data()
    
    print("=== Health Management System Demonstration ===\n")
    
    # Conduct health assessment
    patient_id = patient_ids[0]
    symptoms = ['fever', 'cough', 'fatigue']
    
    print(f"Conducting health assessment for patient {patient_id}")
    print(f"Symptoms: {symptoms}\n")
    
    diagnosis_result = system.conduct_health_assessment(patient_id, symptoms)
    
    print("=== Diagnosis Result ===")
    print(f"Patient ID: {diagnosis_result.patient_id}")
    print(f"Primary Prediction: {diagnosis_result.predicted_conditions[0] if diagnosis_result.predicted_conditions else 'N/A'}")
    print(f"Risk Level: {diagnosis_result.risk_level.value}")
    print(f"Confidence Score: {diagnosis_result.confidence_score:.2f}")
    print(f"Recommended Tests: {', '.join(diagnosis_result.recommended_tests)}")
    print(f"Follow-up in: {diagnosis_result.follow_up_days} days\n")
    
    # Generate health report
    health_report = system.generate_health_report(patient_id)
    print("=== Patient Health Report ===")
    print(json.dumps(health_report, indent=2, default=str))
    
    # Generate population health report
    population_report = system.analytics.generate_population_health_report()
    print("\n=== Population Health Report ===")
    print(json.dumps(population_report, indent=2, default=str))
    
    # Identify high-risk patients
    high_risk_patients = system.analytics.identify_high_risk_patients()
    print("\n=== High-Risk Patients ===")
    for patient in high_risk_patients:
        print(f"Patient: {patient['name']} (ID: {patient['patient_id']})")
        print(f"Risk Factors: {', '.join(patient['risk_factors'])}\n")

if __name__ == "__main__":
    demonstrate_health_system()
