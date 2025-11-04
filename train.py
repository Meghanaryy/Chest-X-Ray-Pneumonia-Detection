import os
import tensorflow as tf
import shutil

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split

path = 'chest_xray/'
train_path = os.path.join(path, 'train')
test_path = os.path.join(path, 'test')
val_path = os.path.join(path, 'val')

# buat validation data dari train data (0.2)
if not os.path.exists(val_path): 
    os.makedirs(val_path, exist_ok=True)
    for category in ["NORMAL", "PNEUMONIA"]:
        os.makedirs(os.path.join(val_path, category), exist_ok=True)
        train_category = os.path.join(train_path, category)
        files = os.listdir(train_category)
        val_split = int(0.2*len(files))
        val_files = files[:val_split]

        for file in val_files:
            shutil.move(os.path.join(train_category, file), os.path.join(val_path, category))

train_data = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    zoom_range=0.1,
    shear_range=0.1,
    horizontal_flip=True
)
val_data = ImageDataGenerator(rescale=1./255)
test_data = ImageDataGenerator(rescale=1./255)

train_gen = train_data.flow_from_directory(train_path, target_size=(150,150), batch_size=32, class_mode='binary')
val_gen = val_data.flow_from_directory(val_path, target_size=(150,150), batch_size=32, class_mode='binary')
test_gen = test_data.flow_from_directory(test_path, target_size=(150,150), batch_size=32, class_mode='binary', shuffle=False)

model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(150,150,3)),
    layers.MaxPooling2D(2, 2),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    loss = 'binary_crossentropy',
    optimizer = 'adam',
    metrics = ['accuracy']
)

history = model.fit(
    train_gen, 
    validation_data = val_gen,
    epochs = 10
)

model.save('chest_xray_model.h5')
print("Model chest_xray_model.h5 saved.")