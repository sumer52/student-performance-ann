# 2-minute demo script

1. **Problem and data (20 sec):** “The project predicts the dataset-provided Low, Medium, or High category from ten academic/behavioral features. There are 15,000 student records. I exclude `student_id` because it is an identifier, and scale inputs using a StandardScaler fitted only on training data.”
2. **Training design (35 sec):** Show `notebooks/ann_training.ipynb`. Explain the stratified 70/15/15 split, Logistic Regression baseline, two-ReLU-layer ANN with Softmax, sparse categorical cross-entropy, Adam, and early stopping. Architecture choices are selected on validation macro-F1, not test data.
3. **Results (25 sec):** “On the same 2,250-row test set, ANN accuracy is 70.53% and macro F1 is 70.72%; Logistic Regression is 70.67% accurate and has 70.75% macro F1. They are similar, so the ANN does not clearly beat the simpler baseline. Medium is the weakest class.”
4. **Inference (30 sec):** Run `streamlit run app.py`, enter features, and show the category and class scores. Explain the model and scaler are loaded from `models/`.
5. **API (10 sec):** Start `uvicorn api:app --reload`; open `/docs`, submit `data/example_request.json` to `POST /predict`.

**Concept explanation:** Inputs move forward through weighted dense neurons and ReLU activations; Softmax converts the final logits to three scores. Cross-entropy quantifies error; backpropagation computes gradients; Adam updates weights and biases.

**Caveat to state:** Scores are not calibrated probabilities and are not a validated real-world risk estimate. The project is for learning only and should not make decisions about students.
