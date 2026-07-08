import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from sklearn.preprocessing import StandardScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

import pickle

df = pd.read_csv("EventIQ_Ticket_Sales_Dataset.csv")

df['Forecast_Demand'] = df['Forecast_Demand'].map({
    'Low': 0,
    'Medium': 1,
    'High': 2
})

df['Event_Type'] = df['Event_Type'].astype('category').cat.codes


#Feature Selection
X = df[['Ticket_Price', 'Event_Type', 'Occupancy_Rate']]



#Target
Y = df['Forecast_Demand']



X_train,X_test,Y_train,Y_test = train_test_split(
    X,
    Y,
    train_size=0.8,
    random_state=3
)
print("Training: ",len(X_train))
print("Testing: ",len(X_test))

scaler = StandardScaler()
X_train =scaler.fit_transform(X_train)
X_test =scaler.transform(X_test)




# Deep Learning

model = Sequential()

# Input layer
model.add(Dense(16,activation='relu',input_dim=3))

#hidden layer
model.add(Dense(8,activation='relu'))

# output layer
model.add(Dense(3,activation='softmax'))

# comple
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']

)

model.fit(
    X_train,
    Y_train,
    epochs=20,
    verbose=1
)

model.save("dl_train.h5")
print(".h5 saved")
pickle.dump(scaler,open("dl_train.pkl","wb"))
print(".pkl saved")
