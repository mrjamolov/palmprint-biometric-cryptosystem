import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2  # using mobilenet for efficiency
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, Input, Multiply, Conv2D
from tensorflow.keras.models import Model
import numpy as np
import os
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# GPU memory config - prevents TF from hogging all GPU memory
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    try:
        for device in physical_devices:
            tf.config.experimental.set_memory_growth(device, True)
        print(f"GPU memory growth enabled on {len(physical_devices)} device(s)")
    except:
        print("Failed to set memory growth, using limited GPU memory")

def build_feature_extractor(input_shape=(160, 160, 3), embedding_dim=128):
    """
    Build feature extractor using MobileNetV2 as backbone.
    Tried ResNet50 first but too slow, MobileNet is faster and almost as good.
    """
    inputs = Input(shape=input_shape)
    
    # Use pretrained ImageNet weights as starting point
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_tensor=inputs)
    
    # Freeze most layers, only train last 10
    # TODO: maybe experiment with unfreezing more layers later
    for layer in base_model.layers[:-10]:
        layer.trainable = False
    
    # Add attention mechanism - helps focus on important features
    x = base_model.output
    attention = Conv2D(filters=1, kernel_size=(1, 1), activation='sigmoid')(x)
    x = Multiply()([x, attention])
    
    # Global pooling and embedding layers
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)  # Reduced size
    x = Dropout(0.3)(x)
    
    # Final embedding layer (L2 normalized)
    embeddings = Dense(embedding_dim, activation=None, name='embeddings')(x)
    from tensorflow.keras.layers import Lambda
    norm_embeddings = Lambda(lambda x: tf.nn.l2_normalize(x, axis=1))(embeddings)
    
    # Create model
    model = Model(inputs=inputs, outputs=norm_embeddings)
    
    return model

# Define Triplet Loss
class TripletLoss(tf.keras.losses.Loss):
    def __init__(self, margin=0.2, **kwargs):
        super().__init__(**kwargs)
        self.margin = margin
        
    def call(self, y_true, y_pred):
        # Split the batch into anchor, positive, and negative samples
        batch_size = tf.shape(y_pred)[0] // 3
        anchor = y_pred[0:batch_size]
        positive = y_pred[batch_size:2*batch_size]
        negative = y_pred[2*batch_size:3*batch_size]
        
        # Calculate distances
        pos_dist = tf.reduce_sum(tf.square(anchor - positive), axis=1)
        neg_dist = tf.reduce_sum(tf.square(anchor - negative), axis=1)
        
        # Calculate triplet loss
        basic_loss = pos_dist - neg_dist + self.margin
        loss = tf.maximum(basic_loss, 0.0)
        
        return tf.reduce_mean(loss)

# Memory efficient triplet generator
class TripletGenerator(tf.keras.utils.Sequence):
    def __init__(self, data_dir, batch_size=8, img_size=(160, 160), augment=True):
        self.data_dir = data_dir
        self.batch_size = batch_size  # Reduced batch size
        self.img_size = img_size  # Reduced image size
        self.augment = augment
        
        # Get list of person folders
        self.person_folders = [f for f in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, f))]
        self.person_folders.sort(key=lambda x: int(x.split('person')[1]))
        
        # Map each person to their image files
        self.person_to_images = {}
        for person in self.person_folders:
            person_dir = os.path.join(data_dir, person)
            self.person_to_images[person] = [
                os.path.join(person_dir, f) 
                for f in os.listdir(person_dir) 
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
            ]
        
        # Create a subset of anchor-positive pairs to reduce memory
        self.anchor_positive_pairs = []
        samples_per_person = 10  # Limit samples per person
        
        for person in self.person_folders:
            images = self.person_to_images[person]
            if len(images) >= 2:
                # Take only a subset of possible pairs to reduce memory usage
                selected_images = np.random.choice(images, min(len(images), samples_per_person), replace=False)
                for i in range(len(selected_images)):
                    for j in range(i+1, len(selected_images)):
                        if len(self.anchor_positive_pairs) < 5000:  # Limit total pairs
                            self.anchor_positive_pairs.append((selected_images[i], selected_images[j], person))
        
        # Shuffle pairs
        np.random.shuffle(self.anchor_positive_pairs)
        
    def __len__(self):
        return len(self.anchor_positive_pairs) // self.batch_size
    
    def on_epoch_end(self):
        # Shuffle pairs at the end of each epoch
        np.random.shuffle(self.anchor_positive_pairs)
    
    def __getitem__(self, idx):
        # Similar to original implementation but with memory optimizations
        batch_pairs = self.anchor_positive_pairs[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_triplets = []
        
        for anchor_path, positive_path, person in batch_pairs:
            negative_person = person
            while negative_person == person:
                negative_person = np.random.choice(self.person_folders)
            
            negative_path = np.random.choice(self.person_to_images[negative_person])
            batch_triplets.append((anchor_path, positive_path, negative_path))
        
        # Load and preprocess images
        anchors, positives, negatives = [], [], []
        
        for anchor_path, positive_path, negative_path in batch_triplets:
            anchor_img = self._load_and_preprocess_image(anchor_path)
            positive_img = self._load_and_preprocess_image(positive_path)
            negative_img = self._load_and_preprocess_image(negative_path)
            
            anchors.append(anchor_img)
            positives.append(positive_img)
            negatives.append(negative_img)
        
        # Combine into one batch
        batch_images = np.concatenate([anchors, positives, negatives], axis=0)
        batch_labels = np.zeros((len(batch_triplets) * 3, 1))
        
        return batch_images, batch_labels
    
    def _load_and_preprocess_image(self, image_path):
        # Simple preprocessing with reduced dimensions
        img = tf.keras.preprocessing.image.load_img(image_path, target_size=self.img_size, color_mode='rgb')
        img = tf.keras.preprocessing.image.img_to_array(img) / 255.0
        
        # Minimal augmentation
        if self.augment:
            img = tf.image.random_brightness(img, 0.1)
            img = tf.clip_by_value(img, 0, 1)
        
        return img

# Optimized training function
def train_model(model, train_dir, val_dir, output_dir, batch_size=8, epochs=30):
    """
    Train the feature extraction model with optimized settings
    """
    # Create data generators
    train_gen = TripletGenerator(train_dir, batch_size=batch_size, augment=True)
    val_gen = TripletGenerator(val_dir, batch_size=batch_size, augment=False)
    
    # Compile model with triplet loss
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),  # Reduced learning rate
        loss=TripletLoss(margin=0.2)
    )
    
    # Setup callbacks
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_path = os.path.join(output_dir, 'best_model.h5')
    
    callbacks = [
        ModelCheckpoint(
            checkpoint_path, 
            monitor='val_loss', 
            save_best_only=True, 
            save_weights_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss', 
            patience=7,  # Reduced patience
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss', 
            factor=0.5, 
            patience=3,  # Reduced patience
            min_lr=1e-6,
            verbose=1
        )
    ]
    
    # Train the model with fewer workers
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        callbacks=callbacks,
        workers=2,  # Reduced workers
        use_multiprocessing=False  # Disabled multiprocessing
    )
    
    # Save final model
    model.save_weights(os.path.join(output_dir, 'final_model.h5'))
    
    return history, model

# Main execution
if __name__ == "__main__":
    # Define paths
    preprocessed_dir = os.path.join(BASE_DIR, 'preprocessed_dataset')
    train_dir = os.path.join(preprocessed_dir, 'train')
    val_dir = os.path.join(preprocessed_dir, 'val')
    test_dir = os.path.join(preprocessed_dir, 'test')
    model_dir = os.path.join(BASE_DIR, 'models')
    
    # Build lightweight model
    model = build_feature_extractor(input_shape=(160, 160, 3), embedding_dim=128)
    print("Model built successfully. Starting training...")
    
    # Train model
    history, trained_model = train_model(
        model=model,
        train_dir=train_dir,
        val_dir=val_dir,
        output_dir=model_dir,
        batch_size=8,  # Reduced batch size
        epochs=30      # Reduced epochs
    )
    
    print("Model training complete!")