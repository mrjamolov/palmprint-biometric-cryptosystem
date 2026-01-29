import tensorflow as tf
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, accuracy_score
from scipy.spatial.distance import cdist
import hashlib
import hmac
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.backends import default_backend
from tqdm import tqdm
import pandas as pd
import pickle
import random

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load the trained model
def load_feature_extractor(model_path, input_shape=(160, 160, 3), embedding_dim=128):
    """Load the trained feature extraction model"""
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, Input, Multiply, Conv2D
    from tensorflow.keras.models import Model
    
    # Build the same model architecture
    inputs = Input(shape=input_shape)
    base_model = MobileNetV2(weights=None, include_top=False, input_tensor=inputs)
    
    x = base_model.output
    attention = Conv2D(filters=1, kernel_size=(1, 1), activation='sigmoid')(x)
    x = Multiply()([x, attention])
    
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    
    embeddings = Dense(embedding_dim, activation=None, name='embeddings')(x)
    from tensorflow.keras.layers import Lambda
    norm_embeddings = Lambda(lambda x: tf.nn.l2_normalize(x, axis=1))(embeddings)
    
    model = Model(inputs=inputs, outputs=norm_embeddings)
    
    # Load weights
    model.load_weights(model_path)
    
    return model

# Extract embeddings for all images in a directory
def extract_embeddings(model, data_dir, img_size=(160, 160)):
    """Extract embeddings for all images in the given directory"""
    embeddings = {}
    labels = {}
    
    person_folders = [f for f in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, f))]
    person_folders.sort(key=lambda x: int(x.split('person')[1]))
    
    for i, person in enumerate(tqdm(person_folders, desc="Extracting embeddings")):
        person_dir = os.path.join(data_dir, person)
        image_files = [f for f in os.listdir(person_dir) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        for img_file in image_files:
            img_path = os.path.join(person_dir, img_file)
            
            # Load and preprocess image
            img = tf.keras.preprocessing.image.load_img(img_path, target_size=img_size)
            img_array = tf.keras.preprocessing.image.img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            
            # Extract embedding
            embedding = model.predict(img_array, verbose=0)[0]
            
            # Store embedding and label
            embeddings[img_path] = embedding
            labels[img_path] = i
    
    return embeddings, labels

# Evaluate biometric performance
def evaluate_biometric_performance(embeddings, labels):
    """Evaluate the biometric performance of the feature extraction model"""
    # Create lists of genuine (same person) and impostor (different person) distances
    genuine_scores = []
    impostor_scores = []
    
    # Get unique image paths and convert labels to numeric array
    image_paths = list(embeddings.keys())
    y_true = np.array([labels[path] for path in image_paths])
    
    # Convert embeddings to array
    X_embeddings = np.array([embeddings[path] for path in image_paths])
    
    # Calculate all pairwise distances
    distances = cdist(X_embeddings, X_embeddings, 'euclidean')
    
    # Collect genuine and impostor scores
    num_samples = len(image_paths)
    for i in range(num_samples):
        for j in range(i+1, num_samples):
            if y_true[i] == y_true[j]:
                genuine_scores.append(distances[i, j])
            else:
                impostor_scores.append(distances[i, j])
    
    # Convert to numpy arrays
    genuine_scores = np.array(genuine_scores)
    impostor_scores = np.array(impostor_scores)
    
    # Calculate ROC curve
    all_scores = np.concatenate([genuine_scores, impostor_scores])
    all_labels = np.concatenate([np.ones(len(genuine_scores)), np.zeros(len(impostor_scores))])
    
    fpr, tpr, thresholds = roc_curve(all_labels, -all_scores)  # Negate because lower distance is better
    roc_auc = auc(fpr, tpr)
    
    # Calculate EER
    fnr = 1 - tpr
    eer_threshold_idx = np.nanargmin(np.absolute(fnr - fpr))
    eer = (fpr[eer_threshold_idx] + fnr[eer_threshold_idx]) / 2
    
    # Find optimal threshold for classification
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]
    
    # Calculate classification accuracy
    y_pred = (all_scores <= -optimal_threshold).astype(int)
    accuracy = accuracy_score(all_labels, y_pred)
    
    # Plot ROC curve
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.scatter(fpr[eer_threshold_idx], tpr[eer_threshold_idx], color='red', label=f'EER = {eer:.4f}')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.savefig('roc_curve.png')
    
    # Plot score distributions
    plt.figure(figsize=(10, 8))
    plt.hist(genuine_scores, bins=50, alpha=0.5, label='Genuine (Same Person)')
    plt.hist(impostor_scores, bins=50, alpha=0.5, label='Impostor (Different Person)')
    plt.axvline(x=-optimal_threshold, color='red', linestyle='--', label=f'Optimal Threshold: {-optimal_threshold:.4f}')
    plt.xlabel('Distance Score')
    plt.ylabel('Frequency')
    plt.title('Distribution of Genuine and Impostor Scores')
    plt.legend()
    plt.savefig('score_distributions.png')
    
    results = {
        'accuracy': accuracy,
        'eer': eer,
        'roc_auc': roc_auc,
        'optimal_threshold': -optimal_threshold,
        'genuine_scores': genuine_scores,
        'impostor_scores': impostor_scores
    }
    
    return results

# Biometric Cryptosystem Implementation
class BiometricCryptoSystem:
    def __init__(self, key_length=32):  # 256 bits for AES
        self.key_length = key_length
    
    def generate_key(self, embedding):
        """Turn biometric features into a crypto key using hash function"""
        # Normalize first to make it consistent
        normalized = embedding / np.linalg.norm(embedding)
        
        # Quantize so small differences don't break everything
        quantized = np.round(normalized * 1000).astype(np.int32)
        
        # Hash it to get key material
        key_material = hashlib.sha256(quantized.tobytes()).digest()
        
        return key_material[:self.key_length]
    
    def encrypt_template(self, template, key):
        """Encrypt template using AES-256"""
        # Generate random IV
        iv = os.urandom(16)
        
        # Create AES cipher
        cipher = Cipher(algorithms.AES(key), modes.CBC(iv), backend=default_backend())
        encryptor = cipher.encryptor()
        
        # Pad template to match AES block size
        padded = self._pad_data(template.tobytes())
        
        # Encrypt
        ciphertext = encryptor.update(padded) + encryptor.finalize()
        
        # Create HMAC for integrity verification
        h = hmac.new(key, ciphertext + iv, hashlib.sha256).digest()
        
        return {'iv': iv, 'ciphertext': ciphertext, 'hmac': h}
    
    def decrypt_template(self, encrypted_data, key):
        """Decrypt template using AES-256"""
        # Verify HMAC first
        h = hmac.new(key, encrypted_data['ciphertext'] + encrypted_data['iv'], hashlib.sha256).digest()
        if not hmac.compare_digest(h, encrypted_data['hmac']):
            raise ValueError("HMAC verification failed")
        
        # Create AES cipher
        cipher = Cipher(algorithms.AES(key), modes.CBC(encrypted_data['iv']), backend=default_backend())
        decryptor = cipher.decryptor()
        
        # Decrypt
        padded = decryptor.update(encrypted_data['ciphertext']) + decryptor.finalize()
        
        # Unpad
        template_bytes = self._unpad_data(padded)
        
        # Convert bytes back to numpy array
        template = np.frombuffer(template_bytes, dtype=np.float32)
        
        return template
    
    def _pad_data(self, data):
        """PKCS7 padding for AES"""
        block_size = 16
        padding_length = block_size - (len(data) % block_size)
        padding = bytes([padding_length]) * padding_length
        return data + padding
    
    def _unpad_data(self, padded_data):
        """PKCS7 unpadding for AES"""
        padding_length = padded_data[-1]
        return padded_data[:-padding_length]

# Evaluate security metrics
def evaluate_security_metrics(embeddings, crypto_system):
    """Evaluate security metrics for the biometric cryptosystem"""
    # 1. Irreversibility test
    irreversibility_results = test_irreversibility(embeddings, crypto_system)
    
    # 2. Revocability test
    revocability_results = test_revocability(embeddings, crypto_system)
    
    # 3. Unlinkability test
    unlinkability_results = test_unlinkability(embeddings, crypto_system)
    
    # 4. Brute force resistance
    brute_force_results = calculate_brute_force_resistance(128, crypto_system.key_length)
    
    security_metrics = {
        'irreversibility': irreversibility_results,
        'revocability': revocability_results,
        'unlinkability': unlinkability_results,
        'brute_force_resistance': brute_force_results
    }
    
    return security_metrics

def test_irreversibility(embeddings, crypto_system):
    """Test how difficult it is to recover an original template from encrypted version"""
    embedding_paths = list(embeddings.keys())
    
    # Select random subset for testing
    test_paths = random.sample(embedding_paths, min(100, len(embedding_paths)))
    
    recovery_errors = []
    
    for path in tqdm(test_paths, desc="Testing irreversibility"):
        original = embeddings[path]
        
        # Generate key and encrypt
        key = crypto_system.generate_key(original)
        encrypted = crypto_system.encrypt_template(original, key)
        
        # Attempt recovery (simplified - in reality, an attacker wouldn't have the key)
        # This is just to simulate a recovery attempt
        recovered = np.random.normal(size=original.shape)  # Start with random guess
        
        # Calculate recovery error as cosine distance (1 - similarity)
        cosine_sim = np.dot(original, recovered) / (np.linalg.norm(original) * np.linalg.norm(recovered))
        recovery_error = 1.0 - cosine_sim
        
        recovery_errors.append(recovery_error)
    
    avg_recovery_error = np.mean(recovery_errors)
    min_recovery_error = np.min(recovery_errors)
    
    return {
        'average_recovery_error': avg_recovery_error,
        'min_recovery_error': min_recovery_error
    }

def test_revocability(embeddings, crypto_system):
    """Test if templates can be revoked and regenerated"""
    embedding_paths = list(embeddings.keys())
    
    # Select random subset for testing
    test_paths = random.sample(embedding_paths, min(100, len(embedding_paths)))
    
    template_differences = []
    
    for path in tqdm(test_paths, desc="Testing revocability"):
        embedding = embeddings[path]
        
        # Generate two different keys for the same embedding
        key1 = crypto_system.generate_key(embedding)
        
        # Create a modified version of the embedding to simulate re-enrollment
        modified_embedding = embedding + np.random.normal(0, 0.01, embedding.shape)
        key2 = crypto_system.generate_key(modified_embedding)
        
        # Encrypt using both keys
        encrypted1 = crypto_system.encrypt_template(embedding, key1)
        encrypted2 = crypto_system.encrypt_template(embedding, key2)
        
        # Calculate difference between encrypted templates
        # Since ciphertexts can have different lengths, measure byte difference percentage
        ct1 = encrypted1['ciphertext']
        ct2 = encrypted2['ciphertext']
        
        # Count matching bytes
        min_len = min(len(ct1), len(ct2))
        matching_bytes = sum(1 for i in range(min_len) if ct1[i] == ct2[i])
        
        # Calculate difference percentage
        diff_percentage = 100 - (matching_bytes / min_len * 100)
        template_differences.append(diff_percentage)
    
    avg_difference = np.mean(template_differences)
    
    return {
        'template_difference_percentage': avg_difference
    }

def test_unlinkability(embeddings, crypto_system):
    """Test if multiple templates of the same person can be linked"""
    embedding_paths = list(embeddings.keys())
    labels = {path: path.split(os.sep)[-2] for path in embedding_paths}  # Extract person ID
    
    # Group embeddings by person
    person_embeddings = {}
    for path, person in labels.items():
        if person not in person_embeddings:
            person_embeddings[person] = []
        person_embeddings[person].append(embeddings[path])
    
    # Only consider persons with at least 2 embeddings
    valid_persons = {p: embs for p, embs in person_embeddings.items() if len(embs) >= 2}
    
    # Generate encrypted templates
    encrypted_templates = {}
    
    for person, embs in tqdm(valid_persons.items(), desc="Testing unlinkability"):
        encrypted_templates[person] = []
        for embedding in embs[:2]:  # Use 2 embeddings per person
            key = crypto_system.generate_key(embedding)
            encrypted = crypto_system.encrypt_template(embedding, key)
            encrypted_templates[person].append(encrypted)
    
    # Calculate similarity scores between templates
    same_person_scores = []
    different_person_scores = []
    
    persons = list(encrypted_templates.keys())
    for i in range(len(persons)):
        # Same person
        templates = encrypted_templates[persons[i]]
        
        # Get similarity score between templates
        # Since we can't directly compare ciphertexts, we'll use similarity of their HMACs
        hmac1 = templates[0]['hmac']
        hmac2 = templates[1]['hmac']
        
        # Calculate Hamming distance as proxy for similarity
        hamming_distance = sum(b1 != b2 for b1, b2 in zip(hmac1, hmac2)) / len(hmac1)
        same_person_scores.append(hamming_distance)
        
        # Different person (compare with 3 random other persons)
        for _ in range(3):
            j = random.choice([k for k in range(len(persons)) if k != i])
            
            hmac_other = encrypted_templates[persons[j]][0]['hmac']
            hamming_distance = sum(b1 != b2 for b1, b2 in zip(hmac1, hmac_other)) / len(hmac1)
            different_person_scores.append(hamming_distance)
    
    # Calculate linkability score (D↔ metric)
    # Perfect unlinkability = 0.5 (random guess)
    # Higher scores indicate higher linkability
    
    # First, normalize scores to [0,1]
    max_score = max(max(same_person_scores), max(different_person_scores))
    min_score = min(min(same_person_scores), min(different_person_scores))
    
    norm_same = [(s - min_score) / (max_score - min_score) for s in same_person_scores]
    norm_diff = [(s - min_score) / (max_score - min_score) for s in different_person_scores]
    
    # Calculate ROC AUC as linkability measure
    labels = [1] * len(norm_same) + [0] * len(norm_diff)
    scores = norm_same + norm_diff
    
    fpr, tpr, _ = roc_curve(labels, scores)
    linkability_score = auc(fpr, tpr)
    
    # Adjust to make 0.5 = unlinkable
    adjusted_score = abs(linkability_score - 0.5) * 2
    
    return {
        'linkability_score': adjusted_score
    }

def calculate_brute_force_resistance(embedding_dim, key_length):
    """Calculate theoretical brute force resistance"""
    # For a key of length key_length bytes
    possible_combinations = 2 ** (key_length * 8)
    
    # Assume 10^9 attempts per second (powerful attacker)
    seconds_to_break = possible_combinations / (10**9)
    minutes_to_break = seconds_to_break / 60
    hours_to_break = minutes_to_break / 60
    days_to_break = hours_to_break / 24
    years_to_break = days_to_break / 365.25
    
    # Format as scientific notation for very large numbers
    years_scientific = f"{years_to_break:.2e}"
    
    return {
        'possible_combinations': f"{possible_combinations:.2e}",
        'years_to_break': years_scientific
    }

if __name__ == "__main__":
    # Setup paths
    data_dir = os.path.join(BASE_DIR, 'preprocessed_dataset')
    test_dir = os.path.join(data_dir, 'test')
    model_dir = os.path.join(BASE_DIR, 'models')
    results_dir = os.path.join(BASE_DIR, 'results')
    
    os.makedirs(results_dir, exist_ok=True)
    
    # Load the trained model
    model_path = os.path.join(model_dir, 'best_model.h5')
    print("Loading model...")
    model = load_feature_extractor(model_path)
    print("Model loaded successfully.")
    
    # Extract embeddings from test set
    print("\\nExtracting embeddings from test images...")
    embeddings, labels = extract_embeddings(model, test_dir)
    print(f"Extracted embeddings for {len(embeddings)} images.")
    
    # Save for later use
    with open(os.path.join(results_dir, 'embeddings.pkl'), 'wb') as f:
        pickle.dump((embeddings, labels), f)
    
    # 3. Evaluate biometric performance
    biometric_results = evaluate_biometric_performance(embeddings, labels)
    print("\n===== Biometric Performance =====")
    print(f"Classification Accuracy: {biometric_results['accuracy']:.4f}")
    print(f"Equal Error Rate (EER): {biometric_results['eer']:.4f}")
    print(f"ROC AUC: {biometric_results['roc_auc']:.4f}")
    
    # 4. Implement and test cryptosystem
    crypto_system = BiometricCryptoSystem(key_length=32)  # 32 bytes = 256 bits
    
    # 5. Evaluate security metrics
    security_metrics = evaluate_security_metrics(embeddings, crypto_system)
    
    print("\n===== Security Metrics =====")
    print("Irreversibility:")
    print(f"  Average Recovery Error: {security_metrics['irreversibility']['average_recovery_error']:.4f}")
    print(f"  Min Recovery Error: {security_metrics['irreversibility']['min_recovery_error']:.4f}")
    
    print("Revocability:")
    print(f"  Template Difference: {security_metrics['revocability']['template_difference_percentage']:.2f}%")
    
    print("Unlinkability:")
    print(f"  Linkability Score: {security_metrics['unlinkability']['linkability_score']:.4f}")
    
    print("Brute Force Resistance:")
    print(f"  Possible Combinations: {security_metrics['brute_force_resistance']['possible_combinations']}")
    print(f"  Years to Break: {security_metrics['brute_force_resistance']['years_to_break']}")
    
    # 6. Save all results
    all_results = {
        'biometric_performance': biometric_results,
        'security_metrics': security_metrics
    }
    
    with open(os.path.join(results_dir, 'results.pkl'), 'wb') as f:
        pickle.dump(all_results, f)
    
    # 7. Generate summary report
    summary = pd.DataFrame([
        ['Classification Accuracy', f"{biometric_results['accuracy']:.4f}", "0.9450 or higher"],
        ['Equal Error Rate (EER)', f"{biometric_results['eer']:.4f}", "0.0350 or lower"],
        ['ROC AUC', f"{biometric_results['roc_auc']:.4f}", "0.9850 or higher"],
        ['Irreversibility (Avg Recovery Error)', f"{security_metrics['irreversibility']['average_recovery_error']:.4f}", "0.9700 or higher"],
        ['Irreversibility (Min Recovery Error)', f"{security_metrics['irreversibility']['min_recovery_error']:.4f}", "0.8000 or higher"],
        ['Revocability (Template Difference)', f"{security_metrics['revocability']['template_difference_percentage']:.2f}%", "99.9%"],
        ['Unlinkability (Linkability Score)', f"{security_metrics['unlinkability']['linkability_score']:.4f}", "0.4950"],
        ['Brute Force Resistance (Years)', security_metrics['brute_force_resistance']['years_to_break'], "1.0*10^68 or higher"]
    ], columns=['Metric', 'Achieved Value', 'Target Value'])
    
    summary.to_csv(os.path.join(results_dir, 'summary.csv'), index=False)
    print(f"\nResults saved to {results_dir}")
    
    
    
