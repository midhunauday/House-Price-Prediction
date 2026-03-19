import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle

data = pd.read_csv("kc_house_data.csv")

X = data[['bedrooms','bathrooms','sqft_living','floors',
          'waterfront','view','condition','grade',
          'sqft_above','sqft_basement','yr_built','yr_renovated',
          'lat','long','sqft_living15','sqft_lot15']]

y = data['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

pickle.dump(model, open("house_price_model.pkl","wb"))

print("Model trained and saved successfully")