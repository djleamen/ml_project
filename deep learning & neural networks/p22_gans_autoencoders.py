'''
Generative Adversarial Networks (GANs) and Autoencoders Implementation
From AI and Machine Learning Algorithms and Techniques by Microsoft on Coursera
'''

import numpy as np
from keras import layers, models
from keras.datasets import mnist

# Define the generator model
def build_generator():
    """Builds the generator model for GAN."""
    model = models.Sequential([
        layers.Dense(128, activation='relu', input_shape=(100,)),
        layers.Dense(784, activation='sigmoid')  # Output: 28x28 flattened image
    ])
    return model

# Define the discriminator model
def build_discriminator():
    """Builds the discriminator model for GAN."""
    model = models.Sequential([
        layers.Dense(128, activation='relu', input_shape=(784,)),  # Input: Flattened 28x28 image
        layers.Dense(1, activation='sigmoid')  # Output: Probability (real or fake)
    ])
    return model

# Load and preprocess dataset (MNIST for example)
(X_train, _), (X_test, _) = mnist.load_data()

# Normalize images to [0, 1], the range of the sigmoid outputs below, and flatten
# to (784,) for the discriminator input
X_train = np.array(X_train, dtype=np.float32)
X_train = X_train / 255.0
X_train = X_train.reshape(-1, 784)  # Flatten 28x28 images to vectors of size 784
X_test = np.array(X_test, dtype=np.float32)
X_test = X_test / 255.0
X_test = X_test.reshape(-1, 784)

# Check the shape of the dataset
print(f"X_train shape: {X_train.shape}")  # Should print: (60000, 784)

# Build the models
generator = build_generator()
discriminator = build_discriminator()

# Compile the discriminator
discriminator.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Create GAN model: stack generator and discriminator
gan = models.Sequential([generator, discriminator])

gan.compile(optimizer='adam', loss='binary_crossentropy')

# Training loop. The discriminator is unfrozen for its own steps and frozen while
# the generator learns: Keras 3 reads this flag on every model that shares the
# layers, so freezing it once would stop the discriminator from ever learning.
EPOCHS = 1000
BATCH_SIZE = 32
HALF_BATCH = BATCH_SIZE // 2

for epoch in range(EPOCHS):
    # Train discriminator with real images
    idx = np.random.randint(0, X_train.shape[0], HALF_BATCH)  # Random real images
    real_imgs = X_train[idx]
    real_labels = np.ones((HALF_BATCH, 1))  # Real labels (1s)

    # Train discriminator with fake images
    noise = np.random.normal(0, 1, (HALF_BATCH, 100))  # Random noise input
    fake_imgs = np.asarray(generator(noise))  # Much faster than predict() for one batch
    fake_labels = np.zeros((HALF_BATCH, 1))  # Fake labels (0s)

    # Train the discriminator on real and fake images
    discriminator.trainable = True
    d_loss_real = discriminator.train_on_batch(real_imgs, real_labels)
    d_loss_fake = discriminator.train_on_batch(fake_imgs, fake_labels)

    # Train the generator (the generator wants to fool the discriminator)
    noise = np.random.normal(0, 1, (BATCH_SIZE, 100))  # Generate new noise
    discriminator.trainable = False
    gan_labels = np.ones((BATCH_SIZE, 1))  # We want the generator to produce "real" images
    g_loss = gan.train_on_batch(noise, gan_labels)

    # Log progress every 100 epochs
    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Discriminator Loss: {d_loss_real[0]}, Generator Loss: {g_loss}")

# Define the encoder
def build_encoder():
    """Builds the encoder model for Autoencoder."""
    input_img = layers.Input(shape=(784,))
    encoded = layers.Dense(128, activation='relu')(input_img)
    encoded = layers.Dense(64, activation='relu')(encoded)
    return models.Model(input_img, encoded)

# Define the decoder
def build_decoder():
    """Builds the decoder model for Autoencoder."""
    encoded_input = layers.Input(shape=(64,))
    decoded = layers.Dense(128, activation='relu')(encoded_input)
    decoded = layers.Dense(784, activation='sigmoid')(decoded)
    return models.Model(encoded_input, decoded)

# Build the full autoencoder
encoder = build_encoder()
decoder = build_decoder()

input_img = layers.Input(shape=(784,))
encoded_img = encoder(input_img)
decoded_img = decoder(encoded_img)

autoencoder = models.Model(input_img, decoded_img)

# Compile and train the autoencoder
autoencoder.compile(optimizer='adam', loss='mse')

# Train the autoencoder
autoencoder.fit(X_train, X_train, epochs=50, batch_size=256, validation_data=(X_test, X_test))
