import subprocess
import sys

def install_dependencies():

    print("Installing system packages...")

    subprocess.run(
        [
            "apt",
            "update",
            "-y"
        ],
        check=True
    )

    subprocess.run(
        [
            "apt",
            "install",
            "-y",
            "ffmpeg",
        ],
        check=True
    )
    
    print("Installing Python packages...")

    packages = [
        "streamlit==1.50.0",
        "torch",
        "torchvision",
        "timm",
        "pillow",
        "google-generativeai",
        "opencv-python-headless",
        "pandas",
        "python-dotenv",
        "fpdf",
        "openai",
        "opencv-fixer==0.2.5",
    ]

    subprocess.run(
        [sys.executable, "-m", "pip", "install"] + packages,
        check=True
    )

    print("Running OpenCV Fixer...")

    subprocess.run(
        [
            sys.executable,
            "-c",
            "from opencv_fixer import AutoFix; AutoFix()"
        ],
        check=True
    )

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "numpy==1.23.4"],
        check=True
    )

    print("Installation completed successfully.")


install_dependencies()