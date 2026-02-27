import keras
from keras.datasets import mnist
from keras import utils
from keras import layers
import numpy as np
#####################################################################################################################
#####################################################################################################################


#####################################################################################################################
#####################################################################################################################
def baseline_model(num_pixels, num_classes):

    model = keras.models.Sequential()

    # Exercise 4 - Change the activation function here
    # Options to test: 'relu', 'sigmoid', 'tanh'
    model.add(layers.Dense(8, input_dim=num_pixels, kernel_initializer='normal', activation='sigmoid'))

    # Keep the output layer as softmax
    model.add(layers.Dense(num_classes, kernel_initializer='normal', activation='softmax'))

    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    return model
#####################################################################################################################
#####################################################################################################################



def loadModelAndPredict(num_pixels, num_classes, X_test):
    # Re-initialize the same architecture used to save the weights
    model = baseline_model(num_pixels, num_classes)
    
    # Load the weights saved in Exercise 4
    model.load_weights("model.weights.h5") # Ensure the filename matches your save
    
    # Select the first 5 images from the test set
    samples = X_test[:5]
    
    # Make predictions (returns probabilities for each class)
    predictions = model.predict(samples)
    
    # Use argmax to find the digit with the highest probability
    predicted_digits = np.argmax(predictions, axis=1)
    
    print("Predicted digits for the first 5 samples:", predicted_digits)
    return predicted_digits

#####################################################################################################################
#####################################################################################################################
def trainAndPredictMLP(X_train, Y_train, X_test, Y_test):

    num_pixels = X_train.shape[1] * X_train.shape[2]
    X_train = X_train.reshape((X_train.shape[0], num_pixels)).astype('float32')
    X_test = X_test.reshape((X_test.shape[0], num_pixels)).astype('float32')

    #TODO - Application 1 - Step 4 - Normalize the input values
    # Scale pixel values from 0-255 to 0-1
    X_train = X_train / 255
    X_test = X_test / 255

    #TODO - Application 1 - Step 5 - Transform the classes labels into a binary matrix
    Y_train = utils.to_categorical(Y_train)
    Y_test = utils.to_categorical(Y_test)

    num_classes = Y_test.shape[1]

    #TODO - Application 1 - Step 6 - Build the model architecture - Call the baseline_model function
    model = baseline_model(num_pixels, num_classes)

    #TODO - Application 1 - Step 7 - Train the model
    model.fit(X_train, Y_train, validation_data=(X_test, Y_test), epochs=10, batch_size=200, verbose=2)

    #TODO - Application 1 - Step 8 - System evaluation - compute and display the prediction error
    scores = model.evaluate(X_test, Y_test, verbose=0)
    print("Baseline Error: %.2f%%" % (100 - scores[1] * 100))


    return
#####################################################################################################################
#####################################################################################################################


#####################################################################################################################
#####################################################################################################################
def CNN_model(num_classes):
    model = keras.models.Sequential()

    # 1. First Convolutional Layer (8 kernels, 3x3)
    model.add(layers.Conv2D(8, (3, 3), input_shape=(28, 28, 1), activation='relu'))
    
    # 2. First Pooling Layer (2x2)
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))

    # 3. SECOND Convolutional Layer (16 kernels, 3x3)
    model.add(layers.Conv2D(16, (3, 3), activation='relu'))

    # 4. SECOND Pooling Layer (2x2)
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))

    # 5. Dropout Layer (20%)
    model.add(layers.Dropout(0.2))

    # 6. Flatten Layer
    model.add(layers.Flatten())

    # 7. First Dense Layer (128 neurons)
    model.add(layers.Dense(128, activation='relu'))

    # 8. SECOND Dense Layer (50 neurons)
    model.add(layers.Dense(50, activation='relu'))

    # 9. Output Layer (10 neurons)
    model.add(layers.Dense(num_classes, activation='softmax'))

    # Compile the model
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    
    return model
#####################################################################################################################
#####################################################################################################################



#####################################################################################################################
#####################################################################################################################
def trainAndPredictCNN(X_train, Y_train, X_test, Y_test):
    # TODO - Application 2 - Step 2 - Reshape the MNIST dataset
    # Reshape to (60000, 28, 28, 1) and (10000, 28, 28, 1)
    X_train = X_train.reshape(X_train.shape[0], 28, 28, 1).astype('float32')
    X_test = X_test.reshape(X_test.shape[0], 28, 28, 1).astype('float32')


    # Application 2 - Step 3 - Normalize the input values from 0-255 to 0-1
    X_train = X_train / 255
    X_test = X_test / 255

    #TODO - Application 2 - Step 4 - One hot encoding - Transform the classes labels into a binary matrix
    Y_train = utils.to_categorical(Y_train)
    Y_test = utils.to_categorical(Y_test)
    num_classes = Y_test.shape[1]

    #TODO - Application 2 - Step 5 - Call the cnn_model function
    model = CNN_model(num_classes)

    # Exercise 8 - Modify the number of epochs to observe performance
    # Update this value to: 1, 2, 5, 10, or 20 to fill out Table 5
    model.fit(X_train, Y_train, validation_data=(X_test, Y_test), epochs=10, batch_size=200, verbose=2)

    # TODO - Application 2 - Step 6 - Train the model
    # The CNN is fit over 5 epochs with updates every 200 images
    # model.fit(X_train, Y_train, validation_data=(X_test, Y_test), epochs=5, batch_size=200, verbose=2)

    #TODO - Application 2 - Step 8 - Final evaluation of the model - compute and display the prediction error
    scores = model.evaluate(X_test, Y_test, verbose=0)
    
    # Compute and display the prediction error (100% - Accuracy%)
    print("CNN Error: {:.2f}%".format(100 - scores[1] * 100))

    return
#####################################################################################################################
#####################################################################################################################


#####################################################################################################################
#####################################################################################################################
def main():

    #TODO - Application 1 - Step 1 - Load the MNIST dataset in Keras
    (X_train, Y_train), (X_test, Y_test) = mnist.load_data()

    #TODO - Application 1 - Step 2 - Train and predict on a MLP - Call the trainAndPredictMLP function
    # trainAndPredictMLP(X_train, Y_train, X_test, Y_test)

    #TODO - Application 2 - Step 1 - Train and predict on a CNN - Call the trainAndPredictCNN function
    trainAndPredictCNN(X_train, Y_train, X_test, Y_test)


    return
#####################################################################################################################
#####################################################################################################################



#####################################################################################################################
#####################################################################################################################
if __name__ == '__main__':
    main()
#####################################################################################################################
#####################################################################################################################
