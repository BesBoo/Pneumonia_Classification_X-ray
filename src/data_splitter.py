import numpy as np
import pandas as pd
from pathlib import Path
import json
from sklearn.model_selection import train_test_split, StratifiedKFold
from collections import defaultdict, Counter
import re

class MedicalDataSplitter:
    def __init__(self, dataset_path, random_state=42):
        self.dataset_path = Path(dataset_path)
        self.random_state = random_state
        np.random.seed(random_state)
        
    def extract_patient_id(self, filename):
        """Extract patient ID từ filename (tùy thuộc naming convention)"""
        # Assuming format: person1_bacteria_1.jpeg, person2_virus_3.jpeg
        # Modify this based on your actual filename pattern
        match = re.search(r'person(\d+)', filename.lower())
        if match:
            return f"patient_{match.group(1)}"
        else:
            # Fallback: use first part of filename
            return filename.split('_')[0] if '_' in filename else filename.split('.')[0]
    
    def create_file_inventory(self):
        """Tạo inventory của tất cả files"""
        inventory = []
        
        for split in ['train', 'test']:
            for class_name in ['NORMAL', 'PNEUMONIA']:
                folder_path = self.dataset_path / split / class_name
                if not folder_path.exists():
                    continue
                
                for img_path in folder_path.glob("*"):
                    if img_path.is_file():
                        patient_id = self.extract_patient_id(img_path.name)
                        
                        inventory.append({
                            'file_path': str(img_path),
                            'filename': img_path.name,
                            'original_split': split,
                            'class': class_name,
                            'patient_id': patient_id,
                            'class_numeric': 0 if class_name == 'NORMAL' else 1
                        })
        
        return pd.DataFrame(inventory)
    
    def check_patient_distribution(self, df):
        """Kiểm tra patient distribution across classes"""
        patient_stats = df.groupby('patient_id').agg({
            'class': 'nunique',  # Number of different classes per patient
            'class_numeric': 'first',  # Assuming one class per patient
            'filename': 'count'  # Number of images per patient
        }).rename(columns={'filename': 'image_count'})
        
        # Check for patients with multiple classes (potential issue)
        multi_class_patients = patient_stats[patient_stats['class'] > 1]
        if len(multi_class_patients) > 0:
            print(f"Warning: {len(multi_class_patients)} patients have images in multiple classes")
        
        return patient_stats
    
    def patient_level_split(self, df, train_size=0.7, val_size=0.15, test_size=0.15):
        """Split based on patients, not individual images"""
        assert abs(train_size + val_size + test_size - 1.0) < 0.001, "Split ratios must sum to 1"
        
        # Get unique patients with their primary class
        patient_stats = self.check_patient_distribution(df)
        patients_df = patient_stats.reset_index()
        
        # First split: separate test set
        train_val_patients, test_patients = train_test_split(
            patients_df,
            test_size=test_size,
            stratify=patients_df['class_numeric'],
            random_state=self.random_state
        )
        
        # Second split: separate train and validation
        val_ratio = val_size / (train_size + val_size)
        train_patients, val_patients = train_test_split(
            train_val_patients,
            test_size=val_ratio,
            stratify=train_val_patients['class_numeric'],
            random_state=self.random_state
        )
        
        # Get file indices for each split
        train_indices = df[df['patient_id'].isin(train_patients['patient_id'])].index.tolist()
        val_indices = df[df['patient_id'].isin(val_patients['patient_id'])].index.tolist()
        test_indices = df[df['patient_id'].isin(test_patients['patient_id'])].index.tolist()
        
        return train_indices, val_indices, test_indices
    
    def image_level_split(self, df, train_size=0.7, val_size=0.15, test_size=0.15):
        """Traditional image-level split (fallback)"""
        # First split: separate test
        train_val_indices, test_indices = train_test_split(
            df.index.tolist(),
            test_size=test_size,
            stratify=df['class_numeric'],
            random_state=self.random_state
        )
        
        # Second split: separate train and validation
        train_val_df = df.loc[train_val_indices]
        val_ratio = val_size / (train_size + val_size)
        
        train_indices, val_indices = train_test_split(
            train_val_indices,
            test_size=val_ratio,
            stratify=train_val_df['class_numeric'],
            random_state=self.random_state
        )
        
        return train_indices, val_indices, test_indices
    
    def create_cv_folds(self, train_indices, df, n_folds=5):
        """Tạo cross-validation folds"""
        train_df = df.loc[train_indices]
        
        # Try patient-level CV first
        try:
            patients = train_df['patient_id'].unique()
            patient_classes = train_df.groupby('patient_id')['class_numeric'].first()
            
            skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=self.random_state)
            cv_folds = []
            
            for fold, (train_patients_idx, val_patients_idx) in enumerate(skf.split(patients, patient_classes)):
                train_patients = patients[train_patients_idx]
                val_patients = patients[val_patients_idx] 
                
                fold_train_indices = train_df[train_df['patient_id'].isin(train_patients)].index.tolist()
                fold_val_indices = train_df[train_df['patient_id'].isin(val_patients)].index.tolist()
                
                cv_folds.append({
                    'fold': fold,
                    'train_indices': fold_train_indices,
                    'val_indices': fold_val_indices
                })
            
            return cv_folds
            
        except Exception as e:
            print(f"Patient-level CV failed: {e}. Using image-level CV.")
            
            # Fallback: image-level CV
            skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=self.random_state)
            cv_folds = []
            
            for fold, (train_idx, val_idx) in enumerate(skf.split(train_indices, train_df['class_numeric'])):
                fold_train_indices = [train_indices[i] for i in train_idx]
                fold_val_indices = [train_indices[i] for i in val_idx]
                
                cv_folds.append({
                    'fold': fold,
                    'train_indices': fold_train_indices,
                    'val_indices': fold_val_indices
                })
            
            return cv_folds
    
    def validate_split(self, train_indices, val_indices, test_indices, df):
        """Validate split quality"""
        print("=== Split Validation ===")
        
        # Check no overlap
        train_set = set(train_indices)
        val_set = set(val_indices)
        test_set = set(test_indices)
        
        assert len(train_set & val_set) == 0, "Train and validation sets overlap!"
        assert len(train_set & test_set) == 0, "Train and test sets overlap!"
        assert len(val_set & test_set) == 0, "Validation and test sets overlap!"
        
        print("✓ No overlap between splits")
        
        # Check patient overlap (if patient info available)
        train_patients = set(df.loc[train_indices]['patient_id'])
        val_patients = set(df.loc[val_indices]['patient_id'])
        test_patients = set(df.loc[test_indices]['patient_id'])
        
        patient_overlap = len(train_patients & val_patients) + len(train_patients & test_patients) + len(val_patients & test_patients)
        if patient_overlap == 0:
            print("✓ No patient overlap between splits")
        else:
            print(f" Warning: {patient_overlap} patients appear in multiple splits")
        
        # Check class distribution
        for split_name, indices in [("Train", train_indices), ("Val", val_indices), ("Test", test_indices)]:
            split_df = df.loc[indices]
            class_dist = split_df['class'].value_counts()
            total = len(indices)
            
            print(f"{split_name}: {total} images")
            for class_name, count in class_dist.items():
                print(f"  {class_name}: {count} ({count/total*100:.1f}%)")
    
    def create_splits(self, train_size=0.7, val_size=0.15, test_size=0.15, 
                     use_patient_split=True, create_cv=True, n_folds=5):
        """Main function để tạo splits"""
        
        # Create file inventory
        print("Creating file inventory...")
        df = self.create_file_inventory()
        print(f"Total files: {len(df)}")
        
        # Choose splitting strategy
        if use_patient_split:
            print("Using patient-level splitting...")
            try:
                train_indices, val_indices, test_indices = self.patient_level_split(
                    df, train_size, val_size, test_size)
            except Exception as e:
                print(f"Patient-level split failed: {e}")
                print("Falling back to image-level split...")
                train_indices, val_indices, test_indices = self.image_level_split(
                    df, train_size, val_size, test_size)
        else:
            print("Using image-level splitting...")
            train_indices, val_indices, test_indices = self.image_level_split(
                df, train_size, val_size, test_size)
        
        # Validate splits
        self.validate_split(train_indices, val_indices, test_indices, df)
        
        # Create CV folds if requested
        cv_folds = None
        if create_cv:
            print(f"\nCreating {n_folds}-fold cross-validation...")
            cv_folds = self.create_cv_folds(train_indices, df, n_folds)
        
        # Save splits
        splits_dir = Path("data/splits")
        splits_dir.mkdir(exist_ok=True)
        
        # Save file inventory
        df.to_csv(splits_dir / "file_inventory.csv", index=False)
        
        # Save split indices with metadata
        split_data = {
            'train_indices': train_indices,
            'val_indices': val_indices,
            'test_indices': test_indices,
            'config': {
                'train_size': train_size,
                'val_size': val_size,
                'test_size': test_size,
                'use_patient_split': use_patient_split,
                'random_state': self.random_state
            },
            'statistics': {
                'train_count': len(train_indices),
                'val_count': len(val_indices),
                'test_count': len(test_indices),
                'total_files': len(df)
            }
        }
        
        with open(splits_dir / "splits.json", 'w') as f:
            json.dump(split_data, f, indent=2)
        
        if cv_folds:
            with open(splits_dir / "cv_folds.json", 'w') as f:
                json.dump(cv_folds, f, indent=2)
        
        print(f"\nSplits saved to {splits_dir}/")
        return df, train_indices, val_indices, test_indices, cv_folds

# Usage
if __name__ == "__main__":
    splitter = MedicalDataSplitter("data/chest_xray")
    df, train_idx, val_idx, test_idx, cv_folds = splitter.create_splits(
        train_size=0.7, val_size=0.15, test_size=0.15,
        use_patient_split=True, create_cv=True, n_folds=5
    )