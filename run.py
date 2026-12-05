import os
import sys
import subprocess

def main():
    root_dir = os.path.dirname(os.path.abspath(__file__))
    backend_dir = os.path.join(root_dir, "backend")
    
    # Locate virtual environment python interpreter
    if sys.platform == "win32":
        venv_python = os.path.join(root_dir, ".venv", "Scripts", "python.exe")
    else:
        venv_python = os.path.join(root_dir, ".venv", "bin", "python")
        
    if not os.path.exists(venv_python):
        print(f"Error: Virtual environment python not found at {venv_python}")
        print("Please ensure you run setup or install python packages first.")
        sys.exit(1)
        
    print("--------------------------------------------------")
    print("  Face-Auth Attendance Portal & Admin Console")
    print("  URL: http://localhost:8000")
    print("  Press Ctrl+C to terminate the application")
    print("--------------------------------------------------")
    
    # Run uvicorn inside the backend directory using venv Python
    try:
        subprocess.run([
            venv_python, 
            "-m", "uvicorn", 
            "main:app", 
            "--host", "0.0.0.0", 
            "--port", "8000", 
            "--reload"
        ], cwd=backend_dir)
    except KeyboardInterrupt:
        print("\nStopping Face-Auth Attendance Portal server...")

if __name__ == "__main__":
    main()
