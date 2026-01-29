import cv2
import os
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def preprocess_image(img_path, output_path, output_size=(160, 160)):
    """
    Preprocess palmprint image - applies CLAHE and resizes
    Originally tried different sizes (128, 224) but 160 works best
    """
    # Load the image
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error reading {img_path}")
        return False
    
    # Make it grayscale
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    
    # CLAHE helps with contrast - makes features more visible
    # clipLimit=2.0 prevents over-enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # Resize to standard size
    resized = cv2.resize(enhanced, output_size)
    
    # Convert back to 3 channels for EfficientNet (if needed)
    if len(resized.shape) == 2:
        resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
    
    # Save preprocessed image
    cv2.imwrite(output_path, resized)
    return True

def preprocess_dataset(data_dir, output_dir, num_workers=8):
    """
    Preprocess all images in the organized dataset
    
    Args:
        data_dir: Path to organized dataset (with train/val/test folders)
        output_dir: Path to save preprocessed dataset
        num_workers: Number of parallel workers
    """
    # Create output directories with same structure
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(output_dir, split), exist_ok=True)
        
        split_dir = os.path.join(data_dir, split)
        for person_folder in os.listdir(split_dir):
            person_dir = os.path.join(split_dir, person_folder)
            if not os.path.isdir(person_dir):
                continue
                
            # Create output person directory
            out_person_dir = os.path.join(output_dir, split, person_folder)
            os.makedirs(out_person_dir, exist_ok=True)
    
    # Collect all image paths
    tasks = []
    for split in ['train', 'val', 'test']:
        split_dir = os.path.join(data_dir, split)
        out_split_dir = os.path.join(output_dir, split)
        
        for person_folder in os.listdir(split_dir):
            person_dir = os.path.join(split_dir, person_folder)
            if not os.path.isdir(person_dir):
                continue
                
            out_person_dir = os.path.join(out_split_dir, person_folder)
            
            for img_file in os.listdir(person_dir):
                if img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    input_path = os.path.join(person_dir, img_file)
                    output_path = os.path.join(out_person_dir, img_file)
                    tasks.append((input_path, output_path))
    
    # Process images in parallel
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        list(tqdm(executor.map(lambda x: preprocess_image(x[0], x[1]), tasks), 
                 total=len(tasks), 
                 desc="Preprocessing images"))
    
    print(f"Preprocessing complete! Saved to {output_dir}")

if __name__ == "__main__":
    # Define paths
    data_dir = os.path.join(BASE_DIR, 'organized_dataset')
    output_dir = os.path.join(BASE_DIR, 'preprocessed_dataset')
    
    # Run preprocessing
    preprocess_dataset(data_dir, output_dir)
    
    

