import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix


def MarvellousClassifier(DataPath):

    Border = "-" * 70

    ###############################################################
    # STEP 1 : Load the Dataset
    ###############################################################

    print(Border)
    print("STEP 1 : Load the Dataset")
    print(Border)

    df = pd.read_csv(DataPath)

    print("Dataset loaded successfully")
    print()
    print("Some entries from Dataset : ")
    print(df.head())

    ###############################################################
    # STEP 2 : Clean, Prepare and Manipulate Data
    ###############################################################

    print(Border)
    print("STEP 2 : Clean, Prepare and Manipulate Data")
    print(Border)

    # Remove unnecessary serial number column
    df.drop(columns=["Unnamed: 0"], inplace=True)

    # Remove missing values
    df.dropna(inplace=True)

    print("Data after cleaning : ")
    print(df)

    ###############################################################
    # STEP 3 : Encode Categorical Data
    ###############################################################

    print(Border)
    print("STEP 3 : Encode Categorical Data")
    print(Border)

    WeatherEncoder = LabelEncoder()
    TemperatureEncoder = LabelEncoder()
    PlayEncoder = LabelEncoder()

    df["Weather"] = WeatherEncoder.fit_transform(df["Weather"])
    df["Temperature"] = TemperatureEncoder.fit_transform(df["Temperature"])
    df["Play"] = PlayEncoder.fit_transform(df["Play"])

    print("Encoded Dataset : ")
    print(df)

    print()
    print("Weather Encoding : ")
    print(dict(zip(
        WeatherEncoder.classes_,
        WeatherEncoder.transform(WeatherEncoder.classes_)
    )))

    print()
    print("Temperature Encoding : ")
    print(dict(zip(
        TemperatureEncoder.classes_,
        TemperatureEncoder.transform(TemperatureEncoder.classes_)
    )))

    print()
    print("Play Encoding : ")
    print(dict(zip(
        PlayEncoder.classes_,
        PlayEncoder.transform(PlayEncoder.classes_)
    )))

    ###############################################################
    # STEP 4 : Separate Independent and Dependent Variables
    ###############################################################

    print(Border)
    print("STEP 4 : Separate Independent and Dependent Variables")
    print(Border)

    X = df[["Weather", "Temperature"]]
    Y = df["Play"]

    print("Shape of X : ", X.shape)
    print("Shape of Y : ", Y.shape)

    print("Input Columns : ", X.columns.tolist())
    print("Output Column : Play")

    ###############################################################
    # STEP 5 : Train the Model
    ###############################################################

    print(Border)
    print("STEP 5 : Train the Model")
    print(Border)

    # Use complete dataset for training
    model = KNeighborsClassifier(n_neighbors=3)

    model.fit(X, Y)

    print("Model trained successfully")

    ###############################################################
    # STEP 6 : Accept Input from User
    ###############################################################

    print(Border)
    print("STEP 6 : Accept Input from User")
    print(Border)

    WeatherValue = input("Enter Weather : ").strip().capitalize()
    TemperatureValue = input("Enter Temperature : ").strip().capitalize()

    ###############################################################
    # STEP 7 : Convert User Input into Numeric Values
    ###############################################################

    print(Border)
    print("STEP 7 : Convert User Input")
    print(Border)

    WeatherValue = WeatherEncoder.transform([WeatherValue])[0]

    TemperatureValue = TemperatureEncoder.transform(
        [TemperatureValue]
    )[0]

    print("Encoded Weather : ", WeatherValue)
    print("Encoded Temperature : ", TemperatureValue)

    ###############################################################
    # STEP 8 : Prediction
    ###############################################################

    print(Border)
    print("STEP 8 : Prediction")
    print(Border)

    NewData = [[WeatherValue, TemperatureValue]]

    Prediction = model.predict(NewData)

    Result = PlayEncoder.inverse_transform(Prediction)

    print("Predicted Result : ", Result[0])

    ###############################################################
    # STEP 9 : Accuracy
    ###############################################################

    print(Border)
    print("STEP 9 : Calculate Accuracy")
    print(Border)

    Y_pred = model.predict(X)

    Accuracy = accuracy_score(Y, Y_pred)

    print("Accuracy : ", Accuracy * 100)

    ###############################################################
    # STEP 10 : Confusion Matrix
    ###############################################################

    print(Border)
    print("STEP 10 : Confusion Matrix")
    print(Border)

    cm = confusion_matrix(Y, Y_pred)

    print(cm)


def main():

    MarvellousClassifier("MarvellousInfosystems_PlayPredictor.csv")


if __name__ == "__main__":
    main()
    