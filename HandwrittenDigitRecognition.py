import keras
from keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from keras import layers
from keras.models import Sequential
from keras.layers import Dense, Conv2D, MaxPooling2D, Dropout, Flatten

def baseline_model(num_pixels, num_classes):
    # Application 1 - Step 6a - Initialize the sequential model
    model = Sequential()

    # Application 1 - Step 6b - Define a hidden dense layer with 8 neurons
    model.add(Dense(8, input_dim=num_pixels, activation='relu'))

    # Application 1 - Step 6c - Define the output dense layer
    model.add(Dense(num_classes, activation='softmax'))

    # Application 1 - Step 6d - Compile the model
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    return model

def trainAndPredictMLP(X_train, Y_train, X_test, Y_test):
    # Application 1 - Step 3 - Reshape the MNIST dataset
    num_pixels = X_train.shape[1] * X_train.shape[2]
    X_train = X_train.reshape(X_train.shape[0], num_pixels).astype('float32')
    X_test = X_test.reshape(X_test.shape[0], num_pixels).astype('float32')

    # Application 1 - Step 4 - Normalize the input values
    X_train = X_train / 255
    X_test = X_test / 255

    # Application 1 - Step 5 - Transform the classes labels into a binary matrix
    Y_train = to_categorical(Y_train)
    Y_test =to_categorical(Y_test)
    num_classes = Y_test.shape[1]

    # Application 1 - Step 6 - Build the model architecture
    model = baseline_model(num_pixels, num_classes)

    # Application 1 - Step 7 - Train the model
    model.fit(X_train, Y_train, validation_data=(X_test, Y_test), epochs=10, batch_size=200, verbose=2)

    # Application 1 - Step 8 - System evaluation
    scores = model.evaluate(X_test, Y_test, verbose=0)
    print("Baseline MLP Error: %.2f%%" % (100 - scores[1] * 100))

    return

def CNN_model(input_shape, num_classes):
    # Application 2 - Step 5a - Initialize the sequential model
    model = Sequential()

    # Application 2 - Step 5b - Create the first hidden layer as a convolutional layer
    model.add(Conv2D(32, (5, 5), input_shape=input_shape, activation='relu'))

    # Application 2 - Step 5c - Define the pooling layer
    model.add(MaxPooling2D(pool_size=(2, 2)))

    # Application 2 - Step 5d - Define the Dropout layer
    model.add(Dropout(0.2))

    # Application 2 - Step 5e - Define the flatten layer
    model.add(Flatten())

    # Application 2 - Step 5f - Define a dense layer of size 128
    model.add(Dense(128, activation='relu'))

    # Application 2 - Step 5g - Define the output layer
    model.add(Dense(num_classes, activation='softmax'))

    # Application 2 - Step 5h - Compile the model
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    return model

def trainAndPredictCNN(X_train, Y_train, X_test, Y_test):
    # Application 2 - Step 2 - reshape the data [samples][width][height][channels]
    X_train = X_train.reshape(X_train.shape[0], 28, 28, 1).astype('float32')
    X_test = X_test.reshape(X_test.shape[0], 28, 28, 1).astype('float32')

    # Application 2 - Step 3 - normalize the input values
    X_train = X_train / 255
    X_test = X_test / 255

    # Application 2 - Step 4 - One hot encoding
    Y_train = to_categorical(Y_train)
    Y_test = to_categorical(Y_test)
    num_classes = Y_test.shape[1]

    # Application 2 - Step 5 - Call the cnn_model function
    input_shape = (28, 28, 1)
    model = CNN_model(input_shape, num_classes)

    # Application 2 - Step 6 - Train the model
    model.fit(X_train, Y_train, validation_data=(X_test, Y_test), epochs=10, batch_size=200, verbose=2)

    # Application 2 - Step 8 - Final evaluation
    scores = model.evaluate(X_test, Y_test, verbose=0)
    print("CNN Error: %.2f%%" % (100 - scores[1] * 100))

    return

def main():
    # Application 1 - Step 1 - Load the MNIST dataset
    (X_train, Y_train), (X_test, Y_test) = mnist.load_data()

    # Step 2 - MLP pipeline
    trainAndPredictMLP(X_train, Y_train, X_test, Y_test)

    # Reload data for CNN to ensure it's in original shape before CNN reshaping
    (X_train, Y_train), (X_test, Y_test) = mnist.load_data()

    # Application 2 - Step 1 - CNN pipeline
    trainAndPredictCNN(X_train, Y_train, X_test, Y_test)

if __name__ == '__main__':
    main()

    