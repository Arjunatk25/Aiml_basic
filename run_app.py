"""
Simple script to run the Streamlit application
"""
import subprocess
import sys
import os

def main():
    """Run the Streamlit application"""
    
    print("🚀 Starting Customer Purchase Prediction App...")
    print("📊 Loading models and initializing interface...")
    
    # Change to the correct directory
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    # Run Streamlit app
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", "8501"], check=True)
    except KeyboardInterrupt:
        print("\n👋 Application stopped by user")
    except Exception as e:
        print(f"❌ Error running application: {e}")

if __name__ == "__main__":
    main()