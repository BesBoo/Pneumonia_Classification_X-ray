import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.densenet import preprocess_input

# Hàm hỗ trợ để lấy danh sách đường dẫn ảnh và nhãn
def _get_image_paths_and_labels(directory):
    """Lấy tất cả đường dẫn ảnh và nhãn tương ứng từ một thư mục."""
    image_paths = []
    labels = []
    class_names = sorted(os.listdir(directory))
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    print(f" Đang quét thư mục: {directory}")
    for class_name in class_names:
        class_dir = os.path.join(directory, class_name)
        if os.path.isdir(class_dir):
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_paths.append(os.path.join(class_dir, img_name))
                    labels.append(class_to_idx[class_name])
    print(f"   Tìm thấy {len(image_paths)} ảnh.")
    return np.array(image_paths), np.array(labels)

def load_and_preprocess_image(image_path, label, image_size=(160, 160), preprocessing_fn=None):
    """Tải, giải mã và tiền xử lý một ảnh."""
    img = tf.io.read_file(image_path)
    img = tf.image.decode_jpeg(img, channels=3) # Hoặc decode_png nếu có ảnh png
    img = tf.image.resize(img, image_size)
    if preprocessing_fn:
        img = preprocessing_fn(img) # Densnet preprocess_input
    else:
        img = img / 255.0 # Chuẩn hóa đơn giản nếu không có hàm tiền xử lý cụ thể
    return img, label

def augment_image(image, label):
    """Áp dụng các phép tăng cường dữ liệu ngẫu nhiên."""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.1)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
    # Thêm các phép tăng cường khác nếu cần, ví dụ:
    # image = tf.image.random_zoom(image, zoom_factor=(0.9, 1.1)) # Keras 3.x có thể dùng tf.keras.layers.RandomZoom
    return image, label

def get_data_generators(
    base_path="/NCKH/Do_an/data/chest_xray",
    image_size=(160, 160),
    batch_size=32,
    augment=True,
    preprocessing=True
):
    print("Bắt đầu chuẩn bị data generators với tf.data.Dataset...")

    preprocessing_fn = preprocess_input if preprocessing else None

    # Lấy danh sách đường dẫn và nhãn cho từng tập
    train_image_paths, train_labels = _get_image_paths_and_labels(os.path.join(base_path, "train"))
    val_image_paths, val_labels = _get_image_paths_and_labels(os.path.join(base_path, "val"))
    test_image_paths, test_labels = _get_image_paths_and_labels(os.path.join(base_path, "test"))


    train_ds = tf.data.Dataset.from_tensor_slices((train_image_paths, train_labels))
    val_ds = tf.data.Dataset.from_tensor_slices((val_image_paths, val_labels))
    test_ds = tf.data.Dataset.from_tensor_slices((test_image_paths, test_labels))


    train_ds = train_ds.map(lambda x, y: load_and_preprocess_image(x, y, image_size, preprocessing_fn),
                            num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = val_ds.map(lambda x, y: load_and_preprocess_image(x, y, image_size, preprocessing_fn),
                        num_parallel_calls=tf.data.AUTOTUNE)
    test_ds = test_ds.map(lambda x, y: load_and_preprocess_image(x, y, image_size, preprocessing_fn),
                         num_parallel_calls=tf.data.AUTOTUNE)

    # Áp dụng tăng cường dữ liệu cho tập huấn luyện nếu được bật
    if augment:
        train_ds = train_ds.map(augment_image, num_parallel_calls=tf.data.AUTOTUNE)


    train_ds = train_ds.cache().shuffle(buffer_size=1024).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.cache().batch(batch_size).prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.cache().batch(batch_size).prefetch(tf.data.AUTOTUNE)

    print("Hoàn tất chuẩn bị data generators.")
    return train_ds, val_ds, test_ds, train_labels

