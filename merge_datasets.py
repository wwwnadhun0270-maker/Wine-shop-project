import os
import yaml
import shutil
from pathlib import Path

# Paths to input datasets and output dataset
dataset1_path = Path("c:/New folder (3)/TDAV_segment.v13i.yolov8")
dataset2_path = Path("c:/New folder (3)/bottles.v1i.yolov8")
merged_dataset_path = Path("c:/New folder (3)/combined_dataset")

def load_yaml(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def merge_datasets():
    print("Loading YAML files...")
    yaml1 = load_yaml(dataset1_path / "data.yaml")
    yaml2 = load_yaml(dataset2_path / "data.yaml")

    # Merge class names
    names1 = yaml1.get('names', [])
    names2 = yaml2.get('names', [])
    
    # Handle dictionary format or list format in names
    if isinstance(names1, dict):
        names1_list = [names1[i] for i in range(len(names1))]
    else:
        names1_list = names1
        
    if isinstance(names2, dict):
        names2_list = [names2[i] for i in range(len(names2))]
    else:
        names2_list = names2

    # Create a unique list of classes, maintaining order
    combined_names = []
    for name in names1_list + names2_list:
        if name not in combined_names:
            combined_names.append(name)
    
    print(f"Dataset 1 classes: {len(names1_list)}")
    print(f"Dataset 2 classes: {len(names2_list)}")
    print(f"Combined classes: {len(combined_names)}")
    
    # Create mapping from old index to new index for each dataset
    map1 = {i: combined_names.index(name) for i, name in enumerate(names1_list)}
    map2 = {i: combined_names.index(name) for i, name in enumerate(names2_list)}

    # Create output directories
    for split in ['train', 'valid', 'test']:
        for subdir in ['images', 'labels']:
            os.makedirs(merged_dataset_path / split / subdir, exist_ok=True)

    # Function to copy files and update labels
    def process_dataset(src_path, mapping, prefix=""):
        for split in ['train', 'valid', 'test']:
            print(f"Processing {prefix} {split}...")
            images_dir = src_path / split / "images"
            labels_dir = src_path / split / "labels"
            
            if not images_dir.exists():
                print(f"  Warning: {images_dir} does not exist.")
                continue

            for img_file in os.listdir(images_dir):
                if not img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                
                # Copy image
                new_img_name = f"{prefix}_{img_file}"
                shutil.copy2(images_dir / img_file, merged_dataset_path / split / "images" / new_img_name)
                
                # Copy and update label
                lbl_file = img_file.rsplit('.', 1)[0] + '.txt'
                src_lbl_path = labels_dir / lbl_file
                dst_lbl_path = merged_dataset_path / split / "labels" / f"{prefix}_{lbl_file}"
                
                if src_lbl_path.exists():
                    with open(src_lbl_path, 'r') as f_in, open(dst_lbl_path, 'w') as f_out:
                        for line in f_in:
                            parts = line.strip().split()
                            if parts:
                                old_class_id = int(parts[0])
                                # Map to new ID, keep BBox coords
                                new_class_id = mapping.get(old_class_id, -1)
                                if new_class_id != -1:
                                    parts[0] = str(new_class_id)
                                    f_out.write(" ".join(parts) + "\n")

    print("\nProcessing Dataset 1 (TDAV)...")
    process_dataset(dataset1_path, map1, prefix="ds1")
    
    print("\nProcessing Dataset 2 (bottles)...")
    process_dataset(dataset2_path, map2, prefix="ds2")

    # Create new combined data.yaml
    combined_yaml = {
        'path': str(merged_dataset_path),
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'nc': len(combined_names),
        'names': combined_names
    }
    
    with open(merged_dataset_path / 'data.yaml', 'w', encoding='utf-8') as f:
        yaml.dump(combined_yaml, f, sort_keys=False)
        
    print(f"\nMerging complete! Combined dataset saved to {merged_dataset_path}")
    print(f"Combined data.yaml created with {len(combined_names)} classes.")

if __name__ == "__main__":
    merge_datasets()
