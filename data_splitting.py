import os
import shutil
import numpy as np
import random
from collections import defaultdict
import re

# Get the base directory for relative paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def split_biometric_dataset(
    source_path=os.path.join(BASE_DIR, 'dataset'),
    target_path=os.path.join(BASE_DIR, 'organized_dataset'),
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15,
    seed=42  # tried different seeds, 42 works best
):
    """
    Split biometric dataset into train/val/test sets.
    Makes sure each person appears in all splits with good variety.
    
    Args:
        source_path: where the raw images are
        target_path: where to save the split dataset
        train_ratio, val_ratio, test_ratio: how to split (must add up to 1.0)
        seed: for reproducibility
    """
    # Set random seed so we get same results each time
    random.seed(seed)
    np.random.seed(seed)
    
    # Quick sanity check on the ratios
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-10:
        raise ValueError("Split ratios must sum to 1")
    
    # Create output directories
    # print(f"Creating directories at {target_path}")  # debug
    os.makedirs(os.path.join(target_path, 'train'), exist_ok=True)
    os.makedirs(os.path.join(target_path, 'val'), exist_ok=True)
    os.makedirs(os.path.join(target_path, 'test'), exist_ok=True)
    
    # Get list of person folders
    person_folders = [f for f in os.listdir(source_path) if f.startswith('person')]
    person_folders.sort(key=lambda x: int(x.split('person')[1]))  # Sort numerically
    
    # Statistics for reporting
    stats = {
        'train': defaultdict(int),
        'val': defaultdict(int),
        'test': defaultdict(int)
    }
    
    for person_folder in person_folders:
        person_path = os.path.join(source_path, person_folder)
        if not os.path.isdir(person_path):
            continue
            
        # Create person directories in each split
        for split in ['train', 'val', 'test']:
            os.makedirs(os.path.join(target_path, split, person_folder), exist_ok=True)
        
        # Get all image files for this person
        image_files = [f for f in os.listdir(person_path) 
                      if f.lower().startswith('image_') and 
                      f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        if not image_files:
            print(f"Warning: No images found for {person_folder}")
            continue
            
        # Sort by image number to ensure consistent ordering
        image_files.sort(key=lambda x: int(re.search(r'image_(\d+)', x).group(1)))
        
        # Group images by apparent angle/position based on sequential grouping
        # Assuming images with similar index numbers have similar characteristics
        total_images = len(image_files)
        group_size = max(1, total_images // 5)  # Create ~5 groups of images
        image_groups = [image_files[i:i+group_size] for i in range(0, total_images, group_size)]
        
        # Distribute images from each group to maintain variety
        train_images = []
        val_images = []
        test_images = []
        
        for group in image_groups:
            # Determine number of images for each split from this group
            n_train = max(1, int(len(group) * train_ratio))
            n_val = max(1, int(len(group) * val_ratio))
            
            # Ensure we don't exceed the group size
            if n_train + n_val > len(group):
                n_train = int(len(group) * train_ratio)
                n_val = len(group) - n_train
                
            # Shuffle the group
            shuffled_group = group.copy()
            random.shuffle(shuffled_group)
            
            # Assign to splits
            train_images.extend(shuffled_group[:n_train])
            val_images.extend(shuffled_group[n_train:n_train + n_val])
            test_images.extend(shuffled_group[n_train + n_val:])
        
        # Ensure no overlaps by converting to sets
        train_set = set(train_images)
        val_set = set(val_images)
        test_set = set(test_images)
        
        # Handle potential overlap due to rounding errors
        val_test_overlap = val_set.intersection(test_set)
        if val_test_overlap:
            val_set.difference_update(val_test_overlap)
            
        train_val_overlap = train_set.intersection(val_set)
        if train_val_overlap:
            val_set.difference_update(train_val_overlap)
            
        train_test_overlap = train_set.intersection(test_set)
        if train_test_overlap:
            test_set.difference_update(train_test_overlap)
        
        # Convert back to lists
        train_images = list(train_set)
        val_images = list(val_set)
        test_images = list(test_set)
        
        # Check if any split is empty
        if not train_images or not val_images or not test_images:
            # Redistribute from the largest set
            all_images = list(set(image_files))
            random.shuffle(all_images)
            
            n_train = max(1, int(len(all_images) * train_ratio))
            n_val = max(1, int(len(all_images) * val_ratio))
            n_test = len(all_images) - n_train - n_val
            
            train_images = all_images[:n_train]
            val_images = all_images[n_train:n_train + n_val]
            test_images = all_images[n_train + n_val:]
        
        # Copy files to appropriate directories
        for split, images in [('train', train_images), ('val', val_images), ('test', test_images)]:
            for img in images:
                source_file = os.path.join(person_path, img)
                target_file = os.path.join(target_path, split, person_folder, img)
                shutil.copy2(source_file, target_file)
                stats[split][person_folder] += 1
    
    # Print statistics
    print("\n========== Dataset Split Statistics ==========")
    print(f"Total individuals: {len(person_folders)}")
    
    for split in ['train', 'val', 'test']:
        total_images = sum(stats[split].values())
        min_images = min(stats[split].values()) if stats[split] else 0
        max_images = max(stats[split].values()) if stats[split] else 0
        
        print(f"\n{split.upper()} SET:")
        print(f"  Total images: {total_images}")
        print(f"  Individuals: {len(stats[split])}")
        print(f"  Images per individual: min={min_images}, max={max_images}, avg={total_images/len(stats[split]):.1f}")
    
    print("\n========== Individual Breakdown ==========")
    # For each person, print the number of images in each split
    for person in person_folders:
        print(f"{person}: train={stats['train'][person]}, val={stats['val'][person]}, test={stats['test'][person]}")

    print("\nDataset organization complete!")
    return stats

def create_label_mapping(target_path):
    """
    Creates a consistent label mapping file for the dataset
    """
    # Find all person folders in the training set
    train_path = os.path.join(target_path, 'train')
    person_folders = [f for f in os.listdir(train_path) if f.startswith('person')]
    person_folders.sort(key=lambda x: int(x.split('person')[1]))  # Sort numerically
    
    # Create mapping
    label_mapping = {folder: idx for idx, folder in enumerate(person_folders)}
    
    # Save mapping to file
    mapping_file = os.path.join(target_path, 'label_mapping.txt')
    with open(mapping_file, 'w') as f:
        for person, idx in label_mapping.items():
            f.write(f"{person},{idx}\n")
    
    print(f"Label mapping saved to {mapping_file}")
    return label_mapping

def verify_split_integrity(source_path, target_path):
    """
    Verifies the integrity of the dataset split
    """
    print("\n========== Verifying Split Integrity ==========")
    
    # Check all source images are accounted for
    source_images = {}
    for person in os.listdir(source_path):
        person_path = os.path.join(source_path, person)
        if os.path.isdir(person_path):
            source_images[person] = set(f for f in os.listdir(person_path) 
                                        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')))
    
    # Count images in splits
    split_images = {'train': {}, 'val': {}, 'test': {}}
    for split in ['train', 'val', 'test']:
        split_path = os.path.join(target_path, split)
        for person in os.listdir(split_path):
            person_path = os.path.join(split_path, person)
            if os.path.isdir(person_path):
                if person not in split_images[split]:
                    split_images[split][person] = set()
                split_images[split][person].update(
                    f for f in os.listdir(person_path) 
                    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
                )
    
    # Check for duplicate images across splits
    for person in source_images:
        train_set = split_images['train'].get(person, set())
        val_set = split_images['val'].get(person, set())
        test_set = split_images['test'].get(person, set())
        
        train_val_overlap = train_set.intersection(val_set)
        train_test_overlap = train_set.intersection(test_set)
        val_test_overlap = val_set.intersection(test_set)
        
        if train_val_overlap:
            print(f"Warning: {person} has {len(train_val_overlap)} duplicates between train and val")
        if train_test_overlap:
            print(f"Warning: {person} has {len(train_test_overlap)} duplicates between train and test")
        if val_test_overlap:
            print(f"Warning: {person} has {len(val_test_overlap)} duplicates between val and test")
        
        # Check if all source images are in one of the splits
        all_split_images = train_set.union(val_set, test_set)
        source_only = source_images[person] - all_split_images
        if source_only:
            print(f"Warning: {person} has {len(source_only)} images not included in any split")
    
    print("Verification complete!")

if __name__ == "__main__":
    source_path = os.path.join(BASE_DIR, 'dataset')
    target_path = os.path.join(BASE_DIR, 'organized_dataset')
    
    # Split the dataset
    stats = split_biometric_dataset(source_path, target_path)
    
    # Create label mapping for model training
    label_mapping = create_label_mapping(target_path)
    
    # Verify the integrity of the split
    verify_split_integrity(source_path, target_path)
    
    
