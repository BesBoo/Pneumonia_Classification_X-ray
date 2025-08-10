#!/usr/bin/env python3
# Auto-generated script to remove duplicate files
# Review carefully before running!

import os
from pathlib import Path

def remove_duplicates():
    """Remove duplicate files, keeping the first one in each group"""
    
    # Files to remove (keeping first file in each duplicate group)
    files_to_remove = [
        r"\NCKH\Do_an\data\chest_xray\train\NORMAL\NORMAL2-IM-0587-0001-0002.jpeg",  # train/NORMAL - duplicate of train/NORMAL
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person1159_virus_1945.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person124_virus_247.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person1261_virus_2148.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person1312_bacteria_3318.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person1343_bacteria_3414.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person1349_bacteria_3437.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person1372_bacteria_3502.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person1372_bacteria_3503.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person1430_bacteria_3696.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person1481_bacteria_3863.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person1481_bacteria_3865.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person1481_bacteria_3867.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person1496_bacteria_3910.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person1619_bacteria_4268.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person1628_bacteria_4298.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person162_virus_322.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person258_bacteria_1208.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person258_bacteria_1209.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person264_bacteria_1231.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person266_bacteria_1238.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person30_bacteria_157.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person357_virus_735.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person401_virus_798.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person688_virus_1282.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\train\PNEUMONIA\person834_bacteria_2748.jpeg",  # train/PNEUMONIA - duplicate of train/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\test\NORMAL\NORMAL2-IM-0096-0001.jpeg",  # test/NORMAL - duplicate of test/NORMAL
        r"\NCKH\Do_an\data\chest_xray\test\NORMAL\NORMAL2-IM-0173-0001-0002.jpeg",  # test/NORMAL - duplicate of test/NORMAL
        r"\NCKH\Do_an\data\chest_xray\test\NORMAL\NORMAL2-IM-0246-0001-0002.jpeg",  # test/NORMAL - duplicate of test/NORMAL
        r"\NCKH\Do_an\data\chest_xray\test\PNEUMONIA\person128_bacteria_607.jpeg",  # test/PNEUMONIA - duplicate of test/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\test\PNEUMONIA\person134_bacteria_644.jpeg",  # test/PNEUMONIA - duplicate of test/PNEUMONIA
        r"\NCKH\Do_an\data\chest_xray\test\PNEUMONIA\person1661_virus_2873.jpeg",  # test/PNEUMONIA - duplicate of test/PNEUMONIA
    ]
    
    print(f"Will remove {len(files_to_remove)} duplicate files...")
    
    for file_path in files_to_remove:
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
                print(f"Removed: {file_path}")
            else:
                print(f"File not found: {file_path}")
        except Exception as e:
            print(f"Error removing {file_path}: {e}")
    
    print("\nDuplicate removal completed!")

if __name__ == "__main__":
    # Uncomment the line below to actually remove files
    # remove_duplicates()
    print("Script generated. Review the files list above and uncomment the remove_duplicates() call to execute.")
