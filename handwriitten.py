import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# Load EMNIST (letters) dataset via tensorflow_datasets
import tensorflow_datasets as tfds

# Load dataset
(ds_train, ds_test), ds_info = tfds.load(
    'emnist/letters',
    split=['train', 'test'],
    shuffle_files=True,
    as_supervised=True,
    with_info=True
)

# Preprocessing function
def preprocess(image, label):
    image = tf.cast(image, tf.float32) / 255.0  # normalize
    image = tf.expand_dims(image, -1)           # add channel dimension
    label = label - 1  # labels go from 1–26, shift to 0–25
    return image, label

# Apply preprocessing
ds_train = ds_train.map(preprocess).shuffle(10000).batch(128).prefetch(tf.data.AUTOTUNE)
ds_test = ds_test.map(preprocess).batch(128).prefetch(tf.data.AUTOTUNE)

# Build CNN model
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(26, activation='softmax')
])

# Compile model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Train model
history = model.fit(ds_train, epochs=10, validation_data=ds_test)

# Evaluate model
test_loss, test_acc = model.evaluate(ds_test)
print("Test accuracy:", test_acc)

# Plot training history
plt.plot(history.history['accuracy'], label='train acc')
plt.plot(history.history['val_accuracy'], label='val acc')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()
