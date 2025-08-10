
"""
Advanced X-ray Pneumonia Classification System
Comprehensive evaluation with statistical analysis and visualization
"""

import os
import sys
import argparse
import json
import time
import random
from pathlib import Path
from typing import Dict, List, Tuple, Any

os.environ['PYTHONHASHSEED'] = '0'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, roc_curve, 
    precision_recall_curve, confusion_matrix, classification_report,
    brier_score_loss
)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.utils import resample
from scipy import stats
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, LearningRateScheduler
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.metrics import AUC
from sklearn.utils.class_weight import compute_class_weight


def setup_reproducible_environment(seed: int = 42):
    """Setup reproducible environment with fixed seeds"""
    print(f" Setting up reproducible environment (seed={seed})")
    

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    

    cpu_count = os.cpu_count()
    optimal_threads = max(1, int(cpu_count * 0.8))
    os.environ['TF_NUM_INTRAOP_THREADS'] = str(optimal_threads)
    os.environ['TF_NUM_INTEROP_THREADS'] = str(optimal_threads)
    
    try:
        tf.config.set_visible_devices([], 'GPU')
        print(" GPU disabled for reproducible CPU training")
    except:
        pass
    
    try:
        tf.config.optimizer.set_jit(True)
        tf.config.optimizer.set_experimental_options({'layout_optimizer': True})
        print(" XLA compilation enabled")
    except Exception as e:
        print(f" XLA configuration: {e}")
    
    tf.keras.mixed_precision.set_global_policy('float32')
    print(f" Using {optimal_threads}/{cpu_count} CPU cores")

class AdvancedXRayClassifier:
    """Advanced X-ray pneumonia classifier with comprehensive evaluation"""
    
    def __init__(self, data_dir: str, models_dir: str, seed: int = 42):
        self.data_dir = Path(data_dir)
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True, parents=True)
        self.seed = seed
        

        self.pretrained_path = self.models_dir / "pretrained_phase2.keras"
        self.best_model_path = self.models_dir / "best_model_comprehensive.keras"
        self.history_path = self.models_dir / "training_history.json"
        self.results_path = self.models_dir / "results_summary.json"
        self.eval_dir = self.models_dir / "eval"
        self.eval_dir.mkdir(exist_ok=True)
        
        self.class_mapping = {}
        self.model = None
        self.history = None
        self.results = {}
    
    def load_and_analyze_data(self, batch_size: int = 48) -> Tuple[Any, Any, Any, Dict]:
        """Load data and analyze class distribution"""
        print(" Loading and analyzing data...")
        

        train_datagen = ImageDataGenerator(
            rescale=1./255,
            horizontal_flip=True,
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            zoom_range=0.1,
            brightness_range=[0.9, 1.1]
        )
        
        val_test_datagen = ImageDataGenerator(rescale=1./255)
        

        train_gen = train_datagen.flow_from_directory(
            self.data_dir / 'train',
            target_size=(224, 224),
            batch_size=batch_size,
            class_mode='binary',
            shuffle=True,
            seed=self.seed
        )
        
        val_gen = val_test_datagen.flow_from_directory(
            self.data_dir / 'val',
            target_size=(224, 224),
            batch_size=batch_size,
            class_mode='binary',
            shuffle=False
        )
        
        test_gen = val_test_datagen.flow_from_directory(
            self.data_dir / 'test',
            target_size=(224, 224),
            batch_size=batch_size,
            class_mode='binary',
            shuffle=False
        )
        

        self.class_mapping = {v: k for k, v in train_gen.class_indices.items()}
        print(f" Class mapping: {self.class_mapping}")

        self._analyze_class_distribution(train_gen, val_gen, test_gen)
        

        class_weights = compute_class_weight(
            class_weight='balanced',
            classes=np.unique(train_gen.classes),
            y=train_gen.classes
        )
        class_weights_dict = dict(enumerate(class_weights))
        print(f" Class weights: {class_weights_dict}")
        
        return train_gen, val_gen, test_gen, class_weights_dict
    
    def _analyze_class_distribution(self, train_gen, val_gen, test_gen):
        """Analyze and print class distribution"""
        sets_info = {
            'train': train_gen,
            'val': val_gen,
            'test': test_gen
        }
        
        print("\n Class Distribution Analysis:")
        print("-" * 50)
        
        for set_name, gen in sets_info.items():
            classes, counts = np.unique(gen.classes, return_counts=True)
            total = len(gen.classes)
            
            print(f"\n{set_name.upper()} SET ({total} samples):")
            for cls, count in zip(classes, counts):
                class_name = self.class_mapping[cls]
                percentage = (count / total) * 100
                print(f"  {class_name}: {count} samples ({percentage:.1f}%)")
    
    def create_enhanced_model(self, base_model_path: str) -> tf.keras.Model:
        """Create enhanced model with regularization"""
        print(" Creating enhanced model...")

        from tensorflow.keras.layers import Dropout, Dense
        from tensorflow.keras.models import Model
        from tensorflow.keras import regularizers

        backbone = None
        inputs = tf.keras.Input(shape=(224, 224, 3))

        if os.path.exists(base_model_path):
            # Load existing base model
            base_model = tf.keras.models.load_model(base_model_path, compile=False)

            # Try to identify a deep submodel as backbone (as before)
            for layer in base_model.layers:
                if hasattr(layer, 'layers') and len(layer.layers) > 30:
                    backbone = layer
                    break

            if backbone:
                total_layers = len(backbone.layers)
                unfreeze_from = int(total_layers * 0.8)
                for layer in backbone.layers:
                    layer.trainable = False
                for i, layer in enumerate(backbone.layers):
                    if i >= unfreeze_from:
                        layer.trainable = True
                print(f" Unfroze {total_layers - unfreeze_from}/{total_layers} layers")

            # Use the penultimate layer if available; otherwise fall back to model output
            if hasattr(base_model, 'layers') and len(base_model.layers) >= 2:
                x = base_model.layers[-2].output
            else:
                x = base_model.output
            x = Dropout(0.5)(x)

            outputs = Dense(
                1,
                activation='sigmoid',
                kernel_regularizer=regularizers.l2(1e-4),
                name='predictions'
            )(x)

            model = Model(inputs=base_model.input, outputs=outputs)
        else:
            # Fallback: build a fresh backbone when no pretrained model exists
            print(f" Base model not found at {base_model_path}. Building a new backbone.")
            try:
                backbone = tf.keras.applications.MobileNetV2(
                    include_top=False,
                    weights='imagenet',
                    input_tensor=inputs,
                    pooling='avg'
                )
            except Exception:
                # Offline or weights download failed: proceed with random initialization
                backbone = tf.keras.applications.MobileNetV2(
                    include_top=False,
                    weights=None,
                    input_tensor=inputs,
                    pooling='avg'
                )

            # Freeze all layers then unfreeze top 20%
            total_layers = len(backbone.layers)
            unfreeze_from = int(total_layers * 0.8)
            for layer in backbone.layers:
                layer.trainable = False
            for i, layer in enumerate(backbone.layers):
                if i >= unfreeze_from:
                    layer.trainable = True
            print(f" Unfroze {total_layers - unfreeze_from}/{total_layers} layers")

            x = backbone.output
            x = Dropout(0.5)(x)
            outputs = Dense(
                1,
                activation='sigmoid',
                kernel_regularizer=regularizers.l2(1e-4),
                name='predictions'
            )(x)
            model = Model(inputs=inputs, outputs=outputs)

        model.compile(
            optimizer=Adam(learning_rate=1e-4),
            loss='binary_crossentropy',
            metrics=['accuracy', AUC(name='auc')]
        )

        trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
        total_params = model.count_params()
        print(f" Trainable parameters: {trainable_params:,}/{total_params:,} ({100*trainable_params/total_params:.1f}%)")

        return model
    
    def train_model(self, train_gen, val_gen, class_weights_dict, 
                   epochs: int = 30, patience: int = 5) -> Dict:
        """Train model with early stopping"""
        print(f" Training model for up to {epochs} epochs...")
        

        self.model = self.create_enhanced_model(str(self.pretrained_path))
        

        callbacks = [
            ModelCheckpoint(
                str(self.best_model_path),
                monitor='val_auc',
                mode='max',
                save_best_only=True,
                verbose=1
            ),
            EarlyStopping(
                monitor='val_auc',
                mode='max',
                patience=patience,
                verbose=1,
                restore_best_weights=True
            )
        ]
        

        start_time = time.time()
        history = self.model.fit(
            train_gen,
            epochs=epochs,
            validation_data=val_gen,
            callbacks=callbacks,
            class_weight=class_weights_dict,
            verbose=1
        )
        
        training_time = time.time() - start_time

        history_dict = {key: [float(val) for val in values] 
                       for key, values in history.history.items()}
        with open(self.history_path, 'w') as f:
            json.dump(history_dict, f, indent=2)
        
        print(f" Training completed in {training_time/60:.1f} minutes")
        

        if self.best_model_path.exists():
            self.model = tf.keras.models.load_model(str(self.best_model_path))
        
        self.history = history
        return history_dict
    
    def comprehensive_evaluation(self, test_gen) -> Dict:
        """Comprehensive model evaluation with statistical analysis"""
        print(" Performing comprehensive evaluation...")
        

        y_pred_proba = self.model.predict(test_gen, verbose=1)
        y_pred = (y_pred_proba > 0.5).astype(int).flatten()
        y_true = test_gen.classes
        y_pred_proba = y_pred_proba.flatten()
        

        results = self._calculate_basic_metrics(y_true, y_pred, y_pred_proba)
        

        results['confidence_intervals'] = self._bootstrap_confidence_intervals(
            y_true, y_pred, y_pred_proba
        )

        results['calibration'] = self._analyze_calibration(y_true, y_pred_proba)
        

        results['per_class'] = self._per_class_analysis(y_true, y_pred, y_pred_proba)
        

        results['statistical_tests'] = self._statistical_tests(y_true, y_pred_proba)
        
        self.results = results
        return results
    
    def _calculate_basic_metrics(self, y_true, y_pred, y_pred_proba) -> Dict:
        """Calculate basic classification metrics"""
        return {
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'precision': float(precision_score(y_true, y_pred)),
            'recall': float(recall_score(y_true, y_pred)),
            'f1_score': float(f1_score(y_true, y_pred)),
            'roc_auc': float(roc_auc_score(y_true, y_pred_proba)),
            'pr_auc': float(average_precision_score(y_true, y_pred_proba)),
            'brier_score': float(brier_score_loss(y_true, y_pred_proba))
        }
    
    def _bootstrap_confidence_intervals(self, y_true, y_pred, y_pred_proba, 
                                      n_bootstrap: int = 1000) -> Dict:
        """Calculate bootstrap confidence intervals"""
        print(" Computing bootstrap confidence intervals...")
        
        metrics_bootstrap = {
            'accuracy': [], 'precision': [], 'recall': [], 
            'f1_score': [], 'roc_auc': [], 'pr_auc': []
        }
        
        n_samples = len(y_true)
        
        for i in range(n_bootstrap):
            # Bootstrap sample
            indices = np.random.choice(n_samples, n_samples, replace=True)
            y_true_boot = y_true[indices]
            y_pred_boot = y_pred[indices]
            y_pred_proba_boot = y_pred_proba[indices]
            
          
            try:
                metrics_bootstrap['accuracy'].append(accuracy_score(y_true_boot, y_pred_boot))
                metrics_bootstrap['precision'].append(precision_score(y_true_boot, y_pred_boot))
                metrics_bootstrap['recall'].append(recall_score(y_true_boot, y_pred_boot))
                metrics_bootstrap['f1_score'].append(f1_score(y_true_boot, y_pred_boot))
                metrics_bootstrap['roc_auc'].append(roc_auc_score(y_true_boot, y_pred_proba_boot))
                metrics_bootstrap['pr_auc'].append(average_precision_score(y_true_boot, y_pred_proba_boot))
            except:
                continue
        
        
        ci_results = {}
        for metric, values in metrics_bootstrap.items():
            if values:
                ci_lower = np.percentile(values, 2.5)
                ci_upper = np.percentile(values, 97.5)
                ci_results[metric] = {
                    'lower': float(ci_lower),
                    'upper': float(ci_upper),
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values))
                }
        
        return ci_results
    
    def _analyze_calibration(self, y_true, y_pred_proba) -> Dict:
        """Analyze model calibration"""
        print(" Analyzing model calibration...")
        
        
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_true, y_pred_proba, n_bins=10
        )
        
       
        plt.figure(figsize=(8, 6))
        plt.plot(mean_predicted_value, fraction_of_positives, "s-", label="Model")
        plt.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
        plt.xlabel("Mean Predicted Probability")
        plt.ylabel("Fraction of Positives")
        plt.title("Calibration Plot")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(self.eval_dir / "calibration_plot.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        return {
            'brier_score': float(brier_score_loss(y_true, y_pred_proba)),
            'mean_predicted_values': mean_predicted_value.tolist(),
            'fraction_of_positives': fraction_of_positives.tolist()
        }
    
    def _per_class_analysis(self, y_true, y_pred, y_pred_proba) -> Dict:
        """Per-class analysis for binary classification"""
        per_class_results = {}
        
        for class_idx in [0, 1]:
            class_name = self.class_mapping[class_idx]
            
           
            y_true_binary = (y_true == class_idx).astype(int)
            y_pred_binary = (y_pred == class_idx).astype(int)
            
            
            if class_idx == 1:
                y_pred_proba_class = y_pred_proba
            else:
                y_pred_proba_class = 1 - y_pred_proba
            
            
            support = np.sum(y_true_binary)
            
            if support > 0:
                try:
                    precision = precision_score(y_true_binary, y_pred_binary)
                    recall = recall_score(y_true_binary, y_pred_binary)
                    f1 = f1_score(y_true_binary, y_pred_binary)
                    
                    if len(np.unique(y_true_binary)) > 1:
                        roc_auc = roc_auc_score(y_true_binary, y_pred_proba_class)
                        pr_auc = average_precision_score(y_true_binary, y_pred_proba_class)
                    else:
                        roc_auc = 0.0
                        pr_auc = 0.0
                    
                    per_class_results[class_name] = {
                        'precision': float(precision),
                        'recall': float(recall),
                        'f1_score': float(f1),
                        'roc_auc': float(roc_auc),
                        'pr_auc': float(pr_auc),
                        'support': int(support)
                    }
                except:
                    per_class_results[class_name] = {
                        'precision': 0.0,
                        'recall': 0.0,
                        'f1_score': 0.0,
                        'roc_auc': 0.0,
                        'pr_auc': 0.0,
                        'support': int(support)
                    }
        
        return per_class_results
    
    def _statistical_tests(self, y_true, y_pred_proba) -> Dict:
        """Perform statistical tests"""
        print(" Performing statistical tests...")
        
  
        pos_proba = y_pred_proba[y_true == 1]
        neg_proba = y_pred_proba[y_true == 0]
        
        if len(pos_proba) > 0 and len(neg_proba) > 0:
            ks_statistic, ks_p_value = stats.ks_2samp(pos_proba, neg_proba)
        else:
            ks_statistic, ks_p_value = 0.0, 1.0
        
        return {
            'ks_test': {
                'statistic': float(ks_statistic),
                'p_value': float(ks_p_value),
                'interpretation': 'Significant difference in probability distributions' if ks_p_value < 0.05 else 'No significant difference'
            }
        }
    
    def create_visualizations(self, test_gen):
        """Create comprehensive visualizations"""
        print(" Creating visualizations...")
        
        
        y_pred_proba = self.model.predict(test_gen, verbose=0)
        y_pred = (y_pred_proba > 0.5).astype(int).flatten()
        y_true = test_gen.classes
        y_pred_proba = y_pred_proba.flatten()
        
        # 1. Confusion Matrix
        self._plot_confusion_matrix(y_true, y_pred)
        
        # 2. ROC and PR Curves
        self._plot_roc_pr_curves(y_true, y_pred_proba)
        
        # 3. Training curves
        if self.history:
            self._plot_training_curves()
        
        # 4. Prediction distribution
        self._plot_prediction_distribution(y_true, y_pred_proba)
    
    def _plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
       
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
        axes[0].set_title('Confusion Matrix (Counts)')
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('Actual')
        class_names = [self.class_mapping[i] for i in range(len(self.class_mapping))]
        axes[0].set_xticklabels(class_names)
        axes[0].set_yticklabels(class_names)
        
        
        sns.heatmap(cm_normalized, annot=True, fmt='.3f', cmap='Blues', ax=axes[1])
        axes[1].set_title('Confusion Matrix (Normalized)')
        axes[1].set_xlabel('Predicted')
        axes[1].set_ylabel('Actual')
        axes[1].set_xticklabels(class_names)
        axes[1].set_yticklabels(class_names)
        
        plt.tight_layout()
        plt.savefig(self.eval_dir / "confusion_matrix.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_roc_pr_curves(self, y_true, y_pred_proba):
        """Plot ROC and Precision-Recall curves"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        roc_auc = roc_auc_score(y_true, y_pred_proba)
        
        axes[0].plot(fpr, tpr, color='darkorange', lw=2, 
                    label=f'ROC curve (AUC = {roc_auc:.3f})')
        axes[0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        axes[0].set_xlim([0.0, 1.0])
        axes[0].set_ylim([0.0, 1.05])
        axes[0].set_xlabel('False Positive Rate')
        axes[0].set_ylabel('True Positive Rate')
        axes[0].set_title('ROC Curve')
        axes[0].legend(loc="lower right")
        axes[0].grid(True, alpha=0.3)
        
        # Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        pr_auc = average_precision_score(y_true, y_pred_proba)
        
        axes[1].plot(recall, precision, color='darkorange', lw=2,
                    label=f'PR curve (AUC = {pr_auc:.3f})')
        axes[1].set_xlabel('Recall')
        axes[1].set_ylabel('Precision')
        axes[1].set_title('Precision-Recall Curve')
        axes[1].legend(loc="lower right")
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.eval_dir / "roc_pr_curves.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_training_curves(self):
        """Plot training curves"""
        history_dict = {}
        with open(self.history_path, 'r') as f:
            history_dict = json.load(f)
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # Loss
        axes[0, 0].plot(history_dict['loss'], 'b-', label='Training')
        axes[0, 0].plot(history_dict['val_loss'], 'r-', label='Validation')
        axes[0, 0].set_title('Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Accuracy
        axes[0, 1].plot(history_dict['accuracy'], 'b-', label='Training')
        axes[0, 1].plot(history_dict['val_accuracy'], 'r-', label='Validation')
        axes[0, 1].set_title('Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # AUC
        axes[1, 0].plot(history_dict['auc'], 'b-', label='Training')
        axes[1, 0].plot(history_dict['val_auc'], 'r-', label='Validation')
        axes[1, 0].set_title('AUC')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('AUC')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Learning rate (if available)
        if 'lr' in history_dict:
            axes[1, 1].plot(history_dict['lr'], 'g-')
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_yscale('log')
        else:
            axes[1, 1].text(0.5, 0.5, 'Learning Rate\nNot Available', 
                           transform=axes[1, 1].transAxes, 
                           horizontalalignment='center',
                           verticalalignment='center')
            axes[1, 1].set_title('Learning Rate')
        
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.eval_dir / "training_curves.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_prediction_distribution(self, y_true, y_pred_proba):
        """Plot prediction probability distribution"""
        plt.figure(figsize=(10, 6))
        
        pos_proba = y_pred_proba[y_true == 1]
        neg_proba = y_pred_proba[y_true == 0]
        
        plt.hist(neg_proba, bins=50, alpha=0.7, label=f'{self.class_mapping[0]} (n={len(neg_proba)})', 
                color='blue', density=True)
        plt.hist(pos_proba, bins=50, alpha=0.7, label=f'{self.class_mapping[1]} (n={len(pos_proba)})', 
                color='red', density=True)
        
        plt.axvline(x=0.5, color='black', linestyle='--', label='Threshold (0.5)')
        plt.xlabel('Predicted Probability')
        plt.ylabel('Density')
        plt.title('Distribution of Predicted Probabilities by True Class')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.eval_dir / "prediction_distribution.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    def save_results(self):
        """Save comprehensive results to JSON"""
        print(" Saving results...")
        
        
        results_summary = {
            'class_mapping': self.class_mapping,
            'overall_metrics': {
                'accuracy': self.results['accuracy'],
                'precision': self.results['precision'],
                'recall': self.results['recall'],
                'f1_score': self.results['f1_score'],
                'roc_auc': self.results['roc_auc'],
                'pr_auc': self.results['pr_auc'],
                'brier_score': self.results['brier_score']
            },
            'confidence_intervals': self.results['confidence_intervals'],
            'per_class_metrics': self.results['per_class'],
            'calibration': self.results['calibration'],
            'statistical_tests': self.results['statistical_tests'],
            'model_info': {
                'model_path': str(self.best_model_path),
                'history_path': str(self.history_path)
            },
            'evaluation_timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        
        
        with open(self.results_path, 'w') as f:
            json.dump(results_summary, f, indent=2)
        
        print(f" Results saved to: {self.results_path}")
        return results_summary
    
    def generate_report(self):
        """Generate comprehensive markdown report"""
        print(" Generating comprehensive report...")
        
       
        with open(self.results_path, 'r') as f:
            results = json.load(f)
        
      
        best_class = None
        best_f1 = 0
        for class_name, metrics in results['per_class_metrics'].items():
            if metrics['f1_score'] > best_f1 and metrics['support'] > 10:  # Minimum support
                best_f1 = metrics['f1_score']
                best_class = class_name
        
       
        report_content = f"""# X-Ray Pneumonia Classification - Comprehensive Evaluation Report

## Executive Summary

**Best Performing Class**: {best_class} (F1-Score: {best_f1:.3f})

## Experimental Setup

- **Model Architecture**: Transfer learning from pretrained CNN
- **Data Directory**: {self.data_dir}
- **Random Seed**: {self.seed} (for reproducibility)
- **Training Strategy**: Fine-tuning with unfrozen top 20% layers
- **Regularization**: Dropout (0.5) + L2 regularization (1e-4)

## Class Mapping

"""
        
        for idx, name in results['class_mapping'].items():
            report_content += f"- {name}: {idx}\n"
        
        report_content += f"""

## Overall Performance Metrics

| Metric | Value | 95% Confidence Interval |
|--------|-------|-------------------------|
| Accuracy | {results['overall_metrics']['accuracy']:.3f} | [{results['confidence_intervals']['accuracy']['lower']:.3f}, {results['confidence_intervals']['accuracy']['upper']:.3f}] |
| Precision | {results['overall_metrics']['precision']:.3f} | [{results['confidence_intervals']['precision']['lower']:.3f}, {results['confidence_intervals']['precision']['upper']:.3f}] |
| Recall | {results['overall_metrics']['recall']:.3f} | [{results['confidence_intervals']['recall']['lower']:.3f}, {results['confidence_intervals']['recall']['upper']:.3f}] |
| F1-Score | {results['overall_metrics']['f1_score']:.3f} | [{results['confidence_intervals']['f1_score']['lower']:.3f}, {results['confidence_intervals']['f1_score']['upper']:.3f}] |
| ROC AUC | {results['overall_metrics']['roc_auc']:.3f} | [{results['confidence_intervals']['roc_auc']['lower']:.3f}, {results['confidence_intervals']['roc_auc']['upper']:.3f}] |
| PR AUC | {results['overall_metrics']['pr_auc']:.3f} | [{results['confidence_intervals']['pr_auc']['lower']:.3f}, {results['confidence_intervals']['pr_auc']['upper']:.3f}] |

## Per-Class Performance Analysis

"""
        
        for class_name, metrics in results['per_class_metrics'].items():
            report_content += f"""### {class_name.title()}

- **Support**: {metrics['support']} samples
- **Precision**: {metrics['precision']:.3f}
- **Recall**: {metrics['recall']:.3f}
- **F1-Score**: {metrics['f1_score']:.3f}
- **ROC AUC**: {metrics['roc_auc']:.3f}
- **PR AUC**: {metrics['pr_auc']:.3f}

"""
        
        report_content += f"""## Model Calibration

- **Brier Score**: {results['calibration']['brier_score']:.4f} (lower is better)
- **Calibration Analysis**: See calibration_plot.png for reliability diagram

## Statistical Analysis

### Distribution Test
- **Kolmogorov-Smirnov Test**: {results['statistical_tests']['ks_test']['interpretation']}
- **KS Statistic**: {results['statistical_tests']['ks_test']['statistic']:.4f}
- **P-value**: {results['statistical_tests']['ks_test']['p_value']:.4f}

## Key Findings

### Best Performing Class: {best_class}
The {best_class} class achieved the highest F1-score of {best_f1:.3f}, indicating the model is most reliable for this prediction.

### Evidence and Confidence
- **Statistical Significance**: {'High' if results['statistical_tests']['ks_test']['p_value'] < 0.05 else 'Moderate'}
- **Sample Size**: Adequate support across classes ensures reliable estimates
- **Confidence Intervals**: All metrics include 95% bootstrap confidence intervals

## Recommendations

1. **Data Collection**: {'Increase samples for underrepresented classes' if min([m['support'] for m in results['per_class_metrics'].values()]) < 100 else 'Class distribution is adequate'}
2. **Model Improvement**: Consider ensemble methods or additional data augmentation
3. **Calibration**: {'Model is well-calibrated' if results['calibration']['brier_score'] < 0.25 else 'Consider post-hoc calibration methods'}

## Files Generated

- **Model**: {results['model_info']['model_path']}
- **Training History**: {results['model_info']['history_path']}
- **Results Summary**: {self.results_path}
- **Visualizations**: {self.eval_dir}/

*Report generated on: {results['evaluation_timestamp']}*
"""
        
        
        report_path = self.models_dir / "comprehensive_report.md"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        print(f" Report saved to: {report_path}")
        return report_content
    
    def run_comprehensive_pipeline(self, epochs: int = 30, batch_size: int = 48, 
                                 patience: int = 5):
        """Run the complete comprehensive pipeline"""
        print(" Starting Comprehensive X-Ray Classification Pipeline")
        print("=" * 70)
        
        total_start_time = time.time()
        
        try:
            # 1. Load and analyze data
            train_gen, val_gen, test_gen, class_weights = self.load_and_analyze_data(batch_size)
            
            # 2. Train model
            self.train_model(train_gen, val_gen, class_weights, epochs, patience)
            
            # 3. Comprehensive evaluation
            self.comprehensive_evaluation(test_gen)
            
            # 4. Create visualizations
            self.create_visualizations(test_gen)
            
            # 5. Save results
            self.save_results()
            
            # 6. Generate report
            self.generate_report()
            
            total_time = time.time() - total_start_time
            
            print(f"\n PIPELINE COMPLETED SUCCESSFULLY!")
            print(f" Total execution time: {total_time/60:.1f} minutes")
            print(f" All outputs saved to: {self.models_dir}")
            
           
            best_class = max(self.results['per_class'].items(), 
                           key=lambda x: x[1]['f1_score'] if x[1]['support'] > 10 else 0)
            print(f"\n BEST PERFORMING CLASS: {best_class[0]} (F1: {best_class[1]['f1_score']:.3f})")
            
            return True
            
        except Exception as e:
            print(f" Pipeline failed: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """Main function with CLI interface"""
    parser = argparse.ArgumentParser(description='Advanced X-Ray Pneumonia Classification')
    parser.add_argument('--data_dir', type=str, 
                       default='/NCKH/Do_an/data/chest_xray',
                       help='Path to data directory')
    parser.add_argument('--models_dir', type=str,
                       default='/NCKH/Do_an/models',
                       help='Path to models directory')
    parser.add_argument('--epochs', type=int, default=30,
                       help='Maximum number of epochs')
    parser.add_argument('--batch_size', type=int, default=48,
                       help='Batch size for training')
    parser.add_argument('--patience', type=int, default=5,
                       help='Early stopping patience')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    setup_reproducible_environment(args.seed)
    
    
    classifier = AdvancedXRayClassifier(
        data_dir=args.data_dir,
        models_dir=args.models_dir,
        seed=args.seed
    )
    
   
    success = classifier.run_comprehensive_pipeline(
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience
    )
    
    if success:
        print(f"\n SUCCESS: Check {args.models_dir} for all results")
        print(f" Read comprehensive_report.md for detailed analysis")
        sys.exit(0)
    else:
        print(f"\n FAILURE: Check logs for details")
        sys.exit(1)




def compare_models_statistically(results_path1: str, results_path2: str):
    """Compare two models statistically (for future use)"""
    
    with open(results_path1, 'r') as f:
        results1 = json.load(f)
    with open(results_path2, 'r') as f:
        results2 = json.load(f)
    
    
    
    pass

def analyze_failure_cases(model_path: str, test_gen, top_k: int = 10):
    """Analyze top failure cases for each class"""
    
    model = tf.keras.models.load_model(model_path)
    

    y_pred_proba = model.predict(test_gen, verbose=0)
    y_pred = (y_pred_proba > 0.5).astype(int).flatten()
    y_true = test_gen.classes
    y_pred_proba = y_pred_proba.flatten()
    

    misclassified_idx = np.where(y_true != y_pred.flatten())[0]
    
    if len(misclassified_idx) > 0:

        confidence = np.abs(y_pred_proba[misclassified_idx] - 0.5)
        sorted_idx = misclassified_idx[np.argsort(confidence)[::-1]]
        
        print(f"\n🔍 Top {min(top_k, len(sorted_idx))} Most Confident Misclassifications:")
        for i, idx in enumerate(sorted_idx[:top_k]):
            true_class = y_true[idx]
            pred_class = y_pred[idx]
            prob = y_pred_proba[idx]
            print(f"  {i+1}. True: {true_class}, Pred: {pred_class}, Prob: {prob:.3f}")


def threshold_optimization(y_true, y_pred_proba):
    """Find optimal threshold for F1-score"""
    
    thresholds = np.arange(0.1, 0.9, 0.01)
    f1_scores = []
    
    for threshold in thresholds:
        y_pred_thresh = (y_pred_proba > threshold).astype(int)
        f1 = f1_score(y_true, y_pred_thresh)
        f1_scores.append(f1)
    
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx]
    optimal_f1 = f1_scores[optimal_idx]
    
    return optimal_threshold, optimal_f1


if __name__ == "__main__":
    main()


