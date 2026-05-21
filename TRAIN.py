import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import pickle
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import tensorflow as tf

# Set dataset directories
train_dir = 'Train'
test_dir = 'Test'

# Define image dimensions and batch size
img_width, img_height = 224, 224  # ResNet expects 224x224
batch_size = 32

# Function to load data
def load_data(train_dir, test_dir):
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    test_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(img_width, img_height),
        batch_size=batch_size,
        class_mode='categorical'
    )

    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=(img_width, img_height),
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )

    # Save class names
    class_names = list(train_generator.class_indices.keys())
    with open('class_names.pkl', 'wb') as f:
        pickle.dump(class_names, f)

    return train_generator, test_generator, class_names

# Function to create and train ResNet model
def train_Resnet(train_generator, test_generator, class_names):
    # Load pretrained ResNet50 without the top layers
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(img_width, img_height, 3))
    
    # Freeze base model layers
    for layer in base_model.layers:
        layer.trainable = False

    # Build model
    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dense(512, activation='relu'),
        Dropout(0.5),
        Dense(len(class_names), activation='softmax')
    ])

    # Compile model
    model.compile(optimizer=Adam(learning_rate=0.0001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    # Train model
    history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // batch_size,
        epochs=25,  # Adjust epochs as needed
        validation_data=test_generator,
        validation_steps=test_generator.samples // batch_size
    )

    return model, history

# Function to plot accuracy and loss
def plot_graphs(history):
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.savefig('accuracy_plot.png')
    plt.close()

    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig('loss_plot.png')
    plt.close()

# Save trained model
def save_model(model, model_name='Bonefracture_ResNet50'):
    model.save(f'{model_name}.h5')

# Evaluate model and generate confusion matrix
def evaluate_model(model, test_generator):
    Y_pred = model.predict(test_generator)
    y_pred = np.argmax(Y_pred, axis=1)
    
    print('Confusion Matrix')
    print(confusion_matrix(test_generator.classes, y_pred))
    
    print('Classification Report')
    target_names = list(test_generator.class_indices.keys())
    print(classification_report(test_generator.classes, y_pred, target_names=target_names))
    
    # Plot confusion matrix
    cm = confusion_matrix(test_generator.classes, y_pred)
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(len(target_names))
    plt.xticks(tick_marks, target_names, rotation=45)
    plt.yticks(tick_marks, target_names)
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.savefig('confusion_matrix.png')
    plt.close()

if __name__ == "__main__":
    train_generator, test_generator, class_names = load_data(train_dir, test_dir)
    trained_model, training_history = train_Resnet(train_generator, test_generator, class_names)
    plot_graphs(training_history)
    save_model(trained_model)
    evaluate_model(trained_model, test_generator)
