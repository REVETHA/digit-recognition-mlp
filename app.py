import streamlit as st
import numpy as np
import joblib
import cv2
from streamlit_drawable_canvas import st_canvas

st.title("Handwritten Digit Recognition using MLP")

model = joblib.load("models/mlp_model.pkl")

st.write("Draw a digit and press Predict")

canvas_result = st_canvas(
    stroke_width=18,
    stroke_color="white",
    background_color="black",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

if st.button("Predict"):

    if canvas_result.image_data is not None:

        img = canvas_result.image_data.astype("uint8")

        # convert RGBA to grayscale
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # invert colors
        img = 255 - img

        # threshold
        _, img = cv2.threshold(img, 30, 255, cv2.THRESH_BINARY)

        # find digit area
        coords = cv2.findNonZero(img)

        if coords is not None:

            x, y, w, h = cv2.boundingRect(coords)

            digit = img[y:y+h, x:x+w]

            # scale digit to fit inside 20x20
            if h > w:
                new_h = 20
                new_w = int(w * (20/h))
            else:
                new_w = 20
                new_h = int(h * (20/w))

            digit = cv2.resize(digit, (new_w, new_h))

            # create blank 28x28
            canvas = np.zeros((28,28))

            # center digit
            x_offset = (28 - new_w)//2
            y_offset = (28 - new_h)//2

            canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = digit

            # normalize
            canvas = canvas / 255.0

            input_img = canvas.reshape(1,784)

            prediction = model.predict(input_img)

            st.subheader(f"Predicted Digit: {prediction[0]}")

            st.image(canvas, width=150)
