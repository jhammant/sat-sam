from setuptools import setup, find_packages

setup(
    name="sat-sam",
    version="0.1.0",
    description="Satellite image analysis with Meta SAM2 — auto-segment buildings, roads, ships, water from overhead imagery",
    author="Jonathan Hammant",
    author_email="echo@openclaw.ai",
    url="https://github.com/jhammant/sat-sam",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0",
        "opencv-python-headless>=4.8",
        "scikit-image>=0.21",
        "numpy>=1.24",
        "matplotlib>=3.7",
        "Pillow>=10.0",
    ],
    extras_require={
        "server": ["flask>=3.0"],
    },
    entry_points={
        "console_scripts": [
            "sat-sam=scripts.run_analysis:main",
        ],
    },
)
