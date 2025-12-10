call .venv\Scripts\activate.bat

if exist "requirements.txt" (
    pip install -r requirements.txt
)

streamlit run src/main_st.py

pause