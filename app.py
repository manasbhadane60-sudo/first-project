import flask as fk
from flask import request, jsonify
import joblib
import numpy as np

app = fk.Flask(__name__)

model=joblib.load('iris_model.pkl')
scalar=joblib.load('scaler.pkl')

specis_mapping = {0: 'setosa', 1: 'versicolor', 2: 'virginica'}

@app.route('/predict', methods=['POST'])
def home():
    result= None
    lables= None
    if request.method == 'POST':
        f1=float(request.json['f1'])
        f2=float(request.json['f2'])    
        f3=float(request.json['f3'])
        f4=float(request.json['f4'])    

        X=scalar.transform(np.array([[f1, f2, f3, f4]]))
        result=model.predict(X)
        lables=specis_mapping[result[0]]

    return jsonify({'species': lables})

if __name__ == '__main__':
    app.run(debug=True)

