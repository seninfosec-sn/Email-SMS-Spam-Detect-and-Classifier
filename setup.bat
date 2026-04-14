@echo off
echo ============================================
echo  SMS / Email Spam Detector - Setup
echo ============================================

echo.
echo [1/3] Installation des dependances...
pip install -r requirements.txt

echo.
echo [2/3] Telechargement des ressources NLTK...
python -c "from preprocess import download_nltk_resources; download_nltk_resources(); print('NLTK OK')"

echo.
echo [3/3] Entrainement du modele...
python train.py

echo.
echo ============================================
echo  Lancement de l'application...
echo ============================================
streamlit run app.py
