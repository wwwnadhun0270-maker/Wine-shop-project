import os
import yaml
import shutil
from pathlib import Path

# --- CONFIGURATION ---
DATASET_PATH = r"C:\New folder (3)\combined_dataset"
TARGET_BRANDS = [
    "Smirnoff", "Absolut", "Grey Goose", "Bacardi", "Captain Morgan",
    "Johnnie Walker", "Jack Daniels", "Jim Beam", "Hennessy", "Remy Martin",
    "Baileys", "Jagermeister", "Malibu", "Jose Cuervo", "Tanqueray",
    "Dewars", "Chivas Regal", "Ballantines", "Jameson", "Gal Arrack"
]
OTHER_CLASS_ID = 20

def optimize_dataset():
    yaml_path = os.path.join(DATASET_PATH, "data.yaml")
    backup_yaml_path = os.path.join(DATASET_PATH, "data.yaml.bak")
    
    if os.path.exists(yaml_path) and not os.path.exists(backup_yaml_path):
        shutil.copy2(yaml_path, backup_yaml_path)
        print(f"Backed up {yaml_path} to {backup_yaml_path}")
    
    # 1. Load existing YAML
    with open(yaml_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    
    if isinstance(data['names'], dict):
        old_names = [data['names'][i] for i in range(len(data['names']))]
    else:
        old_names = data['names']
    
    print(f"Loaded {len(old_names)} original classes from data.yaml")
    
    # 2. Create ID Mapping (Old ID -> New ID)
    id_map = {}
    
    for old_id, name in enumerate(old_names):
        new_id = OTHER_CLASS_ID
        name_lower = str(name).lower().replace("_", " ")
        
        # Exact/special check for Gal Arrack
        if 'gal arrack' in name_lower or ('gal' in name_lower and 'arrack' in name_lower) or name_lower == "'gal 'arrack":
            new_id = 19
        else:
            for idx, brand in enumerate(TARGET_BRANDS):
                if brand.lower() in name_lower:
                    new_id = idx
                    break
                    
        id_map[old_id] = new_id

    # 3. Update data.yaml content
    data['nc'] = 21
    
    # YOLOv8 format usually takes a list or a dict for names
    if isinstance(data.get('names'), dict):
        new_names = {i: name for i, name in enumerate(TARGET_BRANDS + ["Other"])}
    else:
        new_names = TARGET_BRANDS + ["Other"]
        
    data['names'] = new_names
    
    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(data, f, sort_keys=False)
    
    print(f"Updated {yaml_path} with 21 classes.")

    # 4. Process Label Files
    label_dirs = ['train/labels', 'valid/labels', 'test/labels']
    processed_count = 0
    brand_counts = {i: 0 for i in range(21)}

    for sub_dir in label_dirs:
        dir_path = os.path.join(DATASET_PATH, sub_dir)
        if not os.path.exists(dir_path):
            print(f"Directory not found: {dir_path}")
            continue
            
        files = list(Path(dir_path).glob("*.txt"))
        print(f"Processing {len(files)} files in {sub_dir}...")
        
        for i, label_file in enumerate(files):
            with open(label_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            new_lines = []
            for line in lines:
                parts = line.strip().split()
                if not parts: continue
                
                old_cls = int(parts[0])
                new_cls = id_map.get(old_cls, OTHER_CLASS_ID)
                brand_counts[new_cls] += 1
                
                # Reconstruct line with new class ID
                new_line = f"{new_cls} {' '.join(parts[1:])}\n"
                new_lines.append(new_line)
            
            with open(label_file, 'w', encoding='utf-8') as f:
                f.writelines(new_lines)
            processed_count += 1
            
            if (i + 1) % 1000 == 0:
                print(f"  Processed {i + 1}/{len(files)} files in {sub_dir}...")

    print(f"\nSuccessfully remapped {processed_count} label files.")
    print("Class distribution mapping (Total bounding boxes):")
    for i in range(21):
        name = "Other" if i == 20 else TARGET_BRANDS[i]
        print(f"  {i} ({name}): {brand_counts[i]}")

if __name__ == "__main__":
    optimize_dataset()
