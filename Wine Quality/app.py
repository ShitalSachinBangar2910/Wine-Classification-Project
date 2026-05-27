import streamlit as st 
import numpy as np
import pickle

# load the files
col_names = pickle.load(open('col_names.pkl', 'rb'))
feature_range = pickle.load(open('feature_range.pkl', 'rb'))
x_scalar= pickle.load(open('x_scalar.pkl', 'rb'))
lr_mdl = pickle.load(open('lr_clf.pkl', 'rb'))
# User Interface
st.title('Wine Classification Project') # app title
st.write("Enter the values within the suggested range") # instructions
inputs = [] #collect feature values
for col in col_names:
    min_val = feature_range[col]["min"]
    max_val = feature_range[col]["max"]
    #print(min_val, max_val)
    val = st.text_input(f"{col} (Range : {min_val:.2f} - {max_val:.2f})", "0")
    inputs.append(val.strip())

print(inputs)
# create a predict
if st.button("Predict"):
    try:
        floats_inp=[]
        for i, col in enumerate(col_names):
            value = float(inputs[i])
            min_val = feature_range[col]["min"]
            max_val = feature_range[col]["max"]

            if value<min_val or value>max_val:
                st.warning(f"{col} value is out of range")
            
            floats_inp.append(value)
        
        input_arr = np.array(floats_inp).reshape(1,-1) # converts 1d array to 2d array becoz most of the model expect 
        print(input_arr)
        inp_scaled = x_scalar.transform(input_arr)

        prediction = lr_mdl.predict(inp_scaled)[0]
        print(prediction)

        # design the output
        if prediction == "white":
            st.error("White wine")
        else:
            st.success("Red wine")
    except Exception as e:
        st.error(f"Error: {e}")