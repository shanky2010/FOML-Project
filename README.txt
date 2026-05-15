===============================================================
  HEART DISEASE PREDICTION — MINI PROJECT
  EXACT STEPS TO RUN EVERYTHING
===============================================================

FOLDER STRUCTURE (create this on your PC):
-------------------------------------------
heart_disease_project/
    heart.csv                    ← download this (see Step 0)
    step1_load_and_eda.py
    step2_preprocess_and_train.py
    step3_evaluate.py
    app.py
    requirements.txt

===============================================================
STEP 0 — Download the dataset
===============================================================
1. Go to: https://archive.ics.uci.edu/ml/datasets/heart+disease
2. Download: processed.cleveland.data
3. Rename that file to: heart.csv
4. Place it inside your heart_disease_project/ folder

===============================================================
STEP 0.5 — Install libraries (run ONCE)
===============================================================
Open your terminal / command prompt, navigate to the project
folder, then run:

    pip install -r requirements.txt

===============================================================
STEP 1 — Load data and explore (EDA)
===============================================================
Open: step1_load_and_eda.py
Run:  python step1_load_and_eda.py

What happens:
  - Loads heart.csv and cleans it
  - Prints shape, statistics, class balance
  - Shows 3 plots (class distribution, heatmap, scatter)
  - Saves: heart_clean.csv (used in next step)
  - Saves: plot_class_distribution.png
           plot_correlation_heatmap.png
           plot_age_chol.png

===============================================================
STEP 2 — Train all 3 models
===============================================================
Open: step2_preprocess_and_train.py
Run:  python step2_preprocess_and_train.py

What happens:
  - Splits data 80% train / 20% test
  - Scales features with StandardScaler
  - Finds best k for KNN using cross-validation
  - Trains KNN, Naive Bayes, Decision Tree
  - Visualises the Decision Tree (save this for viva!)
  - Saves: models.pkl (all models + scaler in one file)
           plot_knn_k_tuning.png
           plot_decision_tree.png

===============================================================
STEP 3 — Evaluate and compare models
===============================================================
Open: step3_evaluate.py
Run:  python step3_evaluate.py

What happens:
  - Loads models.pkl and tests on unseen data
  - Prints accuracy, precision, recall, F1 for all 3 models
  - Saves: plot_model_comparison.png
           plot_confusion_matrices.png
           plot_roc_curves.png
  - Tells you which model is best

===============================================================
STEP 4 — Run the viva demo app
===============================================================
Run:  streamlit run app.py

What happens:
  - Opens a web page in your browser automatically
  - You can change age, BP, cholesterol with sliders
  - Click "Predict Risk" → see live prediction
  - Change algorithm in the sidebar (KNN / NB / DT)
  - Press Ctrl+C in terminal to stop the app

===============================================================
TIPS FOR VIVA
===============================================================
1. Show plot_decision_tree.png — examiner loves this
2. Show plot_roc_curves.png — all 3 models on one graph
3. Open app.py in Streamlit live during viva
4. Be ready to explain: "Why is accuracy not enough?" → show
   confusion matrix for imbalanced predictions
5. Explain what each feature means (e.g. cp = chest pain type,
   thalach = max heart rate, oldpeak = ST depression)
