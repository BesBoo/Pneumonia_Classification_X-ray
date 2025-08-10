from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Dropout, BatchNormalization,
    Flatten, Dense, Input, GlobalAveragePooling2D,
    LayerNormalization, Activation
)
from tensorflow.keras.applications import DenseNet121, EfficientNetB0, ResNet50V2
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from tensorflow.keras.applications.resnet_v2 import preprocess_input as resnet_preprocess
from tensorflow.keras.regularizers import l2
import tensorflow as tf

def build_baseline_model(input_shape=(224, 224, 3)):
    """Enhanced baseline CNN model"""
    model = Sequential([
        Input(shape=input_shape),
        
        # Block 1
        Conv2D(32, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(1e-4)),
        BatchNormalization(),
        Conv2D(32, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(1e-4)),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        
        # Block 2
        Conv2D(64, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(1e-4)),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(1e-4)),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        
        # Block 3
        Conv2D(128, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(1e-4)),
        BatchNormalization(),
        Conv2D(128, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(1e-4)),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.3),
        
        # Classification head
        GlobalAveragePooling2D(),
        Dense(64, kernel_regularizer=l2(1e-4)),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    return model


def build_pretrained_model(input_shape=(224, 224, 3), model_type='densenet'):
    if model_type == 'densenet':
        base_model = DenseNet121(weights='imagenet', include_top=False, input_shape=input_shape)
        preprocessing_fn = densenet_preprocess
    elif model_type == 'efficientnet':
        base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=input_shape)
        preprocessing_fn = efficientnet_preprocess
    elif model_type == 'resnet':
        base_model = ResNet50V2(weights='imagenet', include_top=False, input_shape=input_shape)
        preprocessing_fn = resnet_preprocess
    else:
        raise ValueError("model_type must be 'densenet', 'efficientnet', or 'resnet'")

    base_model.trainable = False

    inputs = base_model.input
    x = base_model.output
    x = GlobalAveragePooling2D()(x)

    x1 = Dense(256, kernel_regularizer=l2(1e-4))(x)
    x1 = LayerNormalization()(x1)
    x1 = Activation('relu')(x1)
    x1 = Dropout(0.3)(x1)

    x2 = Dense(128, kernel_regularizer=l2(1e-4))(x1)
    x2 = LayerNormalization()(x2)
    x2 = Activation('relu')(x2)
    x2 = Dropout(0.4)(x2)

    x_skip = x2 if x.shape[-1] != 128 else x + x2
    predictions = Dense(1, activation='sigmoid', name='predictions')(x_skip)

    model = Model(inputs=inputs, outputs=predictions, name=f'{model_type}_pneumonia_classifier')
    return model, base_model 

def get_preprocessing_function(model_type='densenet'):
    """Get appropriate preprocessing function"""
    if model_type == 'densenet':
        return densenet_preprocess
    elif model_type == 'efficientnet':
        return efficientnet_preprocess
    elif model_type == 'resnet':
        return resnet_preprocess
    else:
        return densenet_preprocess

# Model comparison utility
def compare_model_complexity():
    """Compare different model architectures"""
    models = {
    'Baseline CNN': build_baseline_model(),
    'DenseNet121': build_pretrained_model(model_type='densenet')[0],
    'EfficientNetB0': build_pretrained_model(model_type='efficientnet')[0],
    'ResNet50V2': build_pretrained_model(model_type='resnet')[0],
}
    
    print("📊 Model Complexity Comparison:")
    print("-" * 60)
    print(f"{'Model':<15} {'Parameters':<12} {'Size (MB)':<10} {'FLOPs':<10}")
    print("-" * 60)
    
    for name, model in models.items():
        params = model.count_params()
        size_mb = params * 4 / (1024 * 1024)  # Rough estimate
        print(f"{name:<15} {params:>10,} {size_mb:>8.1f} MB {'N/A':<10}")
    
    return models

if __name__ == "__main__":
    compare_model_complexity()