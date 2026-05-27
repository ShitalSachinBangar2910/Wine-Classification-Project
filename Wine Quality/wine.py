#title - wine classification using logistic regression
#objective - predict wine type (white vs red) based on chemical properties
#tools used - python,pandas,numpy,scikit-learn,pickle
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
import pickle
# import the data
df_wine = pd.read_csv(  ) #load data
print(df_wine.head()) #preview data
df = df_wine.copy()# create copy for processing
# ------split data-----
X = df.drop('type', axis=1) #feature
y = df['type'] #target

print(df.info())
col_names = X.columns.tolist()
print(col_names)

x_scale = StandardScaler() #Standardize features - to ensure all features on same scale
# features equally distributed throuout the model .preven features with large ranges from dominating
X_scaled = x_scale.fit_transform(X)

lr_clf = LogisticRegression() #algorithm -logistic regression.uses linear regression but applies 
#logistic function to map prediction into probability between 0 and 1

#split dataset into training (80%)and testing(20%)
train_x, test_x, train_y, test_y = train_test_split(X_scaled,y, test_size=0.2)
lr_clf.fit(train_x, train_y)
pred_y = lr_clf.predict(test_x)
print(accuracy_score(pred_y, test_y)) #evaluate with accuracy score 
#accuracy score measures the proportion of correctly predicted instances out of the total prediction

feature_range = {}

for col in X.columns:
    feature_range[col] = {
        "min": (X[col].min()),
        "max": (X[col].max())
    }
# pickle is commonly use to save trained model,scaler and preprocessing object.
#so they be reuse later without retraining
pickle.dump(feature_range, open('feature_range.pkl', 'wb'))
pickle.dump(lr_clf, open('lr_clf.pkl', 'wb'))
pickle.dump(x_scale, open('x_scalar.pkl', 'wb'))
pickle.dump(col_names, open('col_names.pkl', 'wb'))