import sys
import os

# Add the current directory to sys.path so that src modules can be imported
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

# Import the dashboard script which runs the Streamlit app
# Note: In Streamlit, importing a script that has st. calls will execute them.
# However, for cleaner execution, normally one runs `streamlit run src/dashboard.py`.
# But for Streamlit Cloud, having a root app.py is sometimes easier.
# We will use os.system to call the specific path if direct import issues arise,
# but direct execution of the file content is better.

if __name__ == "__main__":
    from src import dashboard
