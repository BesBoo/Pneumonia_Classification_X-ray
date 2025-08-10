import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import hashlib
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns

class DatasetValidator:
    def __init__(self, dataset_path, output_dir="/NCKH/Do_an/reports"):
        self.dataset_path = Path(dataset_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.issues = []
        self.file_info_df = pd.DataFrame()
        self.duplicates_info = []  # Lưu thông tin chi tiết về duplicates
        
    def validate_folder_structure(self):
        """Kiểm tra cấu trúc folder chuẩn"""
        expected_structure = [
            "train/NORMAL",
            "train/PNEUMONIA", 
            "test/NORMAL",
            "test/PNEUMONIA"
        ]
        
        missing_folders = []
        for folder in expected_structure:
            if not (self.dataset_path / folder).exists():
                missing_folders.append(folder)
                
        if missing_folders:
            self.issues.append(f"Missing folders: {missing_folders}")
            
        return len(missing_folders) == 0
    
    def validate_images(self):
        """Kiểm tra từng image có valid không"""
        corrupted_files = []
        valid_files = []
        file_info = []
        
        # Kiểm tra xem dataset path có tồn tại không
        if not self.dataset_path.exists():
            self.issues.append(f"Dataset path does not exist: {self.dataset_path}")
            self.file_info_df = pd.DataFrame()
            return corrupted_files, valid_files
        
        for split in ['train', 'test']:
            for class_name in ['NORMAL', 'PNEUMONIA']:
                folder_path = self.dataset_path / split / class_name
                if not folder_path.exists():
                    continue
                    
                for img_path in folder_path.glob("*"):
                    if img_path.is_file():
                        try:
                            # Thử đọc image
                            img = cv2.imread(str(img_path))
                            if img is None:
                                corrupted_files.append(str(img_path))
                            else:
                                h, w, c = img.shape
                                file_size = img_path.stat().st_size
                                
                                file_info.append({
                                    'path': str(img_path),
                                    'filename': img_path.name,
                                    'split': split,
                                    'class': class_name,
                                    'width': w,
                                    'height': h,
                                    'channels': c,
                                    'file_size_mb': file_size / (1024*1024),
                                    'aspect_ratio': w/h
                                })
                                valid_files.append(str(img_path))
                                
                        except Exception as e:
                            corrupted_files.append(f"{img_path}: {str(e)}")
        
        self.file_info_df = pd.DataFrame(file_info)
        
        if corrupted_files:
            self.issues.append(f"Corrupted files ({len(corrupted_files)}): {corrupted_files[:5]}")
            
        return corrupted_files, valid_files
    
    def detect_duplicates(self):
        """Detect duplicate images bằng hash và phân tích chi tiết"""
        if self.file_info_df.empty:
            return []
            
        hash_dict = defaultdict(list)
        duplicates = []
        
        print("🔍 Calculating file hashes...")
        for idx, row in self.file_info_df.iterrows():
            try:
                # Tính hash của file
                with open(row['path'], 'rb') as f:
                    file_hash = hashlib.md5(f.read()).hexdigest()
                hash_dict[file_hash].append({
                    'path': row['path'],
                    'filename': row['filename'],
                    'split': row['split'],
                    'class': row['class'],
                    'file_size_mb': row['file_size_mb']
                })
            except Exception as e:
                self.issues.append(f"Error reading file for hash: {row['path']}: {str(e)}")
        
        # Phân tích duplicates chi tiết
        cross_split_duplicates = 0
        same_split_duplicates = 0
        cross_class_duplicates = 0
        
        for file_hash, files in hash_dict.items():
            if len(files) > 1:
                duplicates.append([f['path'] for f in files])
                
                # Phân tích loại duplicate
                splits = set(f['split'] for f in files)
                classes = set(f['class'] for f in files)
                
                duplicate_info = {
                    'hash': file_hash,
                    'files': files,
                    'count': len(files),
                    'splits': list(splits),
                    'classes': list(classes),
                    'is_cross_split': len(splits) > 1,
                    'is_cross_class': len(classes) > 1,
                    'severity': 'HIGH' if len(splits) > 1 else 'MEDIUM' if len(classes) > 1 else 'LOW'
                }
                
                self.duplicates_info.append(duplicate_info)
                
                if len(splits) > 1:
                    cross_split_duplicates += 1
                else:
                    same_split_duplicates += 1
                    
                if len(classes) > 1:
                    cross_class_duplicates += 1
        
        if duplicates:
            self.issues.append(f"Duplicate files found: {len(duplicates)} groups")
            self.issues.append(f"  - Cross train-test duplicates: {cross_split_duplicates} groups ( HIGH RISK)")
            self.issues.append(f"  - Cross-class duplicates: {cross_class_duplicates} groups ( MEDIUM RISK)")
            self.issues.append(f"  - Same split duplicates: {same_split_duplicates} groups ( LOW RISK)")
            
        return duplicates
    
    def analyze_duplicates_detailed(self):
        """Phân tích chi tiết từng nhóm duplicate"""
        if not self.duplicates_info:
            return
            
        print("\n DETAILED DUPLICATE ANALYSIS")
        print("=" * 60)
        
        # Sắp xếp theo mức độ nghiêm trọng
        sorted_duplicates = sorted(self.duplicates_info, 
                                 key=lambda x: (x['severity'] == 'HIGH', x['severity'] == 'MEDIUM', x['count']), 
                                 reverse=True)
        
        high_risk_count = 0
        for i, dup_info in enumerate(sorted_duplicates[:10]):  # Hiển thị top 10
            print(f"\n🔍 Duplicate Group #{i+1} [{dup_info['severity']} RISK]")
            print(f"   Hash: {dup_info['hash'][:12]}...")
            print(f"   Count: {dup_info['count']} files")
            print(f"   Splits: {', '.join(dup_info['splits'])}")
            print(f"   Classes: {', '.join(dup_info['classes'])}")
            
            if dup_info['severity'] == 'HIGH':
                high_risk_count += 1
                
            print("   Files:")
            for j, file_info in enumerate(dup_info['files']):
                risk_marker = "⚠️" if dup_info['is_cross_split'] else "ℹ️"
                print(f"   {risk_marker} [{file_info['split']}/{file_info['class']}] {file_info['filename']} ({file_info['file_size_mb']:.2f}MB)")
        
        if len(sorted_duplicates) > 10:
            print(f"\n... and {len(sorted_duplicates) - 10} more duplicate groups")
            
        # Tạo file CSV với chi tiết duplicates
        self.save_duplicates_report()
        
        return high_risk_count
    
    def save_duplicates_report(self):
        """Lưu báo cáo chi tiết duplicates vào CSV"""
        if not self.duplicates_info:
            return
            
        duplicate_rows = []
        for dup_info in self.duplicates_info:
            for file_info in dup_info['files']:
                duplicate_rows.append({
                    'hash': dup_info['hash'],
                    'group_size': dup_info['count'],
                    'severity': dup_info['severity'],
                    'is_cross_split': dup_info['is_cross_split'],
                    'is_cross_class': dup_info['is_cross_class'],
                    'file_path': file_info['path'],
                    'filename': file_info['filename'],
                    'split': file_info['split'],
                    'class': file_info['class'],
                    'file_size_mb': file_info['file_size_mb']
                })
        
        duplicates_df = pd.DataFrame(duplicate_rows)
        duplicates_df.to_csv(self.output_dir / 'duplicates_detailed_report.csv', index=False)
        print(f"\n Detailed duplicates report saved to: {self.output_dir / 'duplicates_detailed_report.csv'}")
    
    def generate_duplicate_removal_script(self):
        """Tạo script để remove duplicates một cách an toàn"""
        if not self.duplicates_info:
            return
            
        script_content = """#!/usr/bin/env python3
# Auto-generated script to remove duplicate files
# Review carefully before running!

import os
from pathlib import Path

def remove_duplicates():
    \"\"\"Remove duplicate files, keeping the first one in each group\"\"\"
    
    # Files to remove (keeping first file in each duplicate group)
    files_to_remove = [
"""
        
        files_removed = 0
        for dup_info in self.duplicates_info:
            # Ưu tiên giữ file trong train set, sau đó giữ file đầu tiên
            files = dup_info['files']
            train_files = [f for f in files if f['split'] == 'train']
            
            if train_files:
                # Giữ file train đầu tiên, xóa các file khác
                keep_file = train_files[0]
                remove_files = [f for f in files if f['path'] != keep_file['path']]
            else:
                # Giữ file đầu tiên
                keep_file = files[0]
                remove_files = files[1:]
            
            for file_info in remove_files:
                script_content += f'        r"{file_info["path"]}",  # {file_info["split"]}/{file_info["class"]} - duplicate of {keep_file["split"]}/{keep_file["class"]}\n'
                files_removed += 1
        
        script_content += f"""    ]
    
    print(f"Will remove {{len(files_to_remove)}} duplicate files...")
    
    for file_path in files_to_remove:
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
                print(f"Removed: {{file_path}}")
            else:
                print(f"File not found: {{file_path}}")
        except Exception as e:
            print(f"Error removing {{file_path}}: {{e}}")
    
    print("\\nDuplicate removal completed!")

if __name__ == "__main__":
    # Uncomment the line below to actually remove files
    # remove_duplicates()
    print("Script generated. Review the files list above and uncomment the remove_duplicates() call to execute.")
"""
        
        script_path = self.output_dir / 'remove_duplicates.py'
        with open(script_path, 'w', encoding='utf-8') as f:
            f.write(script_content)
        
        print(f" Duplicate removal script generated: {script_path}")
        print(f"   Will remove {files_removed} files if executed")
        print("     Review the script carefully before running!")
    
    def generate_statistics(self):
        """Tạo statistics chi tiết"""
        stats = {}
        
        # Kiểm tra xem có dữ liệu không
        if self.file_info_df.empty:
            self.issues.append("No valid images found to generate statistics")
            stats['class_distribution'] = {}
            stats['image_stats'] = {
                'width': {'count': 0, 'mean': 0},
                'height': {'count': 0, 'mean': 0},
                'aspect_ratio': {'count': 0, 'mean': 0},
                'file_size_mb': {'count': 0, 'mean': 0}
            }
            return stats
        
        # Class distribution
        if 'split' in self.file_info_df.columns and 'class' in self.file_info_df.columns:
            class_counts = self.file_info_df.groupby(['split', 'class']).size()
            stats['class_distribution'] = class_counts.to_dict()
        else:
            stats['class_distribution'] = {}
            self.issues.append("Missing required columns for class distribution analysis")
        
        # Image dimensions
        numeric_columns = ['width', 'height', 'aspect_ratio', 'file_size_mb']
        stats['image_stats'] = {}
        
        for col in numeric_columns:
            if col in self.file_info_df.columns:
                stats['image_stats'][col] = self.file_info_df[col].describe().to_dict()
            else:
                stats['image_stats'][col] = {'count': 0, 'mean': 0}
        
        return stats
    
    def create_visualizations(self):
        """Tạo charts cho report"""
        if self.file_info_df.empty:
            self.issues.append("No data available for visualization")
            return
            
        try:
            fig, axes = plt.subplots(2, 3, figsize=(20, 12))
            
            # Class distribution
            if 'split' in self.file_info_df.columns and 'class' in self.file_info_df.columns:
                class_dist = self.file_info_df.groupby(['split', 'class']).size().unstack(fill_value=0)
                class_dist.plot(kind='bar', ax=axes[0,0])
                axes[0,0].set_title('Class Distribution by Split')
                axes[0,0].set_ylabel('Number of Images')
                axes[0,0].tick_params(axis='x', rotation=45)
            else:
                axes[0,0].text(0.5, 0.5, 'No class distribution data', 
                              ha='center', va='center', transform=axes[0,0].transAxes)
                axes[0,0].set_title('Class Distribution by Split (No Data)')
            
            # Image dimensions distribution
            if 'width' in self.file_info_df.columns and 'height' in self.file_info_df.columns:
                axes[0,1].hist2d(self.file_info_df['width'], self.file_info_df['height'], bins=50)
                axes[0,1].set_title('Image Dimensions Distribution')
                axes[0,1].set_xlabel('Width')
                axes[0,1].set_ylabel('Height')
            else:
                axes[0,1].text(0.5, 0.5, 'No dimension data', 
                              ha='center', va='center', transform=axes[0,1].transAxes)
                axes[0,1].set_title('Image Dimensions Distribution (No Data)')
            
            # Aspect ratio distribution
            if 'aspect_ratio' in self.file_info_df.columns:
                self.file_info_df['aspect_ratio'].hist(bins=50, ax=axes[1,0])
                axes[1,0].set_title('Aspect Ratio Distribution')
                axes[1,0].set_xlabel('Aspect Ratio (W/H)')
            else:
                axes[1,0].text(0.5, 0.5, 'No aspect ratio data', 
                              ha='center', va='center', transform=axes[1,0].transAxes)
                axes[1,0].set_title('Aspect Ratio Distribution (No Data)')
            
            # File size distribution
            if 'file_size_mb' in self.file_info_df.columns:
                self.file_info_df['file_size_mb'].hist(bins=50, ax=axes[1,1])
                axes[1,1].set_title('File Size Distribution')
                axes[1,1].set_xlabel('File Size (MB)')
            else:
                axes[1,1].text(0.5, 0.5, 'No file size data', 
                              ha='center', va='center', transform=axes[1,1].transAxes)
                axes[1,1].set_title('File Size Distribution (No Data)')
            
            # Duplicates analysis chart
            if self.duplicates_info:
                severity_counts = {}
                for dup in self.duplicates_info:
                    severity = dup['severity']
                    severity_counts[severity] = severity_counts.get(severity, 0) + 1
                
                colors = {'HIGH': 'red', 'MEDIUM': 'orange', 'LOW': 'green'}
                severities = list(severity_counts.keys())
                counts = list(severity_counts.values())
                bar_colors = [colors.get(s, 'blue') for s in severities]
                
                axes[0,2].bar(severities, counts, color=bar_colors)
                axes[0,2].set_title('Duplicate Groups by Severity')
                axes[0,2].set_ylabel('Number of Groups')
            else:
                axes[0,2].text(0.5, 0.5, 'No duplicates found', 
                              ha='center', va='center', transform=axes[0,2].transAxes)
                axes[0,2].set_title('Duplicate Groups by Severity (No Data)')
            
            # Duplicate group sizes
            if self.duplicates_info:
                group_sizes = [dup['count'] for dup in self.duplicates_info]
                axes[1,2].hist(group_sizes, bins=range(2, max(group_sizes)+2), edgecolor='black')
                axes[1,2].set_title('Duplicate Group Sizes')
                axes[1,2].set_xlabel('Files per Group')
                axes[1,2].set_ylabel('Number of Groups')
            else:
                axes[1,2].text(0.5, 0.5, 'No duplicates found', 
                              ha='center', va='center', transform=axes[1,2].transAxes)
                axes[1,2].set_title('Duplicate Group Sizes (No Data)')
            
            plt.tight_layout()
            plt.savefig(self.output_dir / 'data_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            self.issues.append(f"Error creating visualizations: {str(e)}")
    
    def generate_report(self):
        """Tạo comprehensive report"""
        print(" Starting dataset validation...")
        
        # Validate folder structure first
        self.validate_folder_structure()
        
        corrupted, valid = self.validate_images()
        duplicates = self.detect_duplicates()
        
        # Phân tích chi tiết duplicates
        high_risk_duplicates = 0
        if self.duplicates_info:
            high_risk_duplicates = self.analyze_duplicates_detailed()
            self.generate_duplicate_removal_script()
        
        stats = self.generate_statistics()
        self.create_visualizations()
        
        # Tạo markdown report
        report = f"""# Dataset Validation Report

## Summary
- Dataset path: {self.dataset_path}
- Total valid images: {len(valid)}
- Corrupted images: {len(corrupted)}
- Duplicate groups: {len(duplicates)}
- High-risk duplicates (cross train-test): {high_risk_duplicates}
- Issues found: {len(self.issues)}

## Class Distribution
"""
        
        if stats['class_distribution']:
            for (split, class_name), count in stats['class_distribution'].items():
                report += f"- {split}/{class_name}: {count} images\n"
        else:
            report += "- No class distribution data available\n"
        
        report += f"""
## Image Statistics
"""
        
        if stats['image_stats']['width'].get('count', 0) > 0:
            report += f"""- Average width: {stats['image_stats']['width']['mean']:.1f}px
- Average height: {stats['image_stats']['height']['mean']:.1f}px
- Average file size: {stats['image_stats']['file_size_mb']['mean']:.2f}MB
- Most common aspect ratio: {stats['image_stats']['aspect_ratio'].get('50%', 0):.2f}
"""
        else:
            report += "- No image statistics available\n"
        
        report += f"""
## Duplicate Analysis
"""
        if self.duplicates_info:
            severity_counts = {'HIGH': 0, 'MEDIUM': 0, 'LOW': 0}
            for dup in self.duplicates_info:
                severity_counts[dup['severity']] += 1
            
            report += f"""- High-risk duplicates (cross train-test): {severity_counts['HIGH']} groups 
- Medium-risk duplicates (cross-class): {severity_counts['MEDIUM']} groups 
- Low-risk duplicates (same split/class): {severity_counts['LOW']} groups 

### Recommendations:
"""
            if severity_counts['HIGH'] > 0:
                report += "- **URGENT**: Remove cross train-test duplicates to prevent data leakage\n"
            if severity_counts['MEDIUM'] > 0:
                report += "- **IMPORTANT**: Review cross-class duplicates for labeling errors\n"
            if severity_counts['LOW'] > 0:
                report += "- **OPTIONAL**: Consider removing same-split duplicates to reduce dataset size\n"
        else:
            report += "- No duplicates found \n"
        
        report += f"""
## Issues Found
"""
        if self.issues:
            for issue in self.issues:
                report += f"- {issue}\n"
        else:
            report += "- No issues found \n"
        
        report += f"""
## Files Generated
- `duplicates_detailed_report.csv`: Detailed duplicate analysis
- `remove_duplicates.py`: Script to safely remove duplicates
- `data_analysis.png`: Visual analysis charts
"""
        
        # Save report
        try:
            with open(self.output_dir / 'data_validation_report.md', 'w', encoding='utf-8') as f:
                f.write(report)
        except Exception as e:
            print(f"Error saving report: {str(e)}")
        
        return stats, self.issues

# Usage
if __name__ == "__main__":
    validator = DatasetValidator("/NCKH/Do_an/data/chest_xray")
    stats, issues = validator.generate_report()
    print("\n Validation completed. Check reports/ folder for details.")
    
    # Print summary
    print(f"\n SUMMARY:")
    print(f"- Issues found: {len(issues)}")
    for issue in issues:
        print(f"  - {issue}")
        
    print(f"\n Generated files:")
    print(f"  - reports/data_validation_report.md")
    print(f"  - reports/duplicates_detailed_report.csv") 
    print(f"  - reports/remove_duplicates.py")
    print(f"  - reports/data_analysis.png")