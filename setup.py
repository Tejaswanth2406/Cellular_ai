from setuptools import setup, find_packages

setup(
    name="cdcf",
    version="1.0.0",
    description="Constraint-Driven Cognitive Field — A cellular AI architecture framework",
    packages=find_packages(),
    python_requires=">=3.11",
    install_requires=[
        "rich>=13.7.0",
        "fastapi>=0.111.0",
        "uvicorn>=0.29.0",
        "pydantic>=2.7.0",
    ],
    entry_points={
        "console_scripts": ["cdcf=main:main"]
    },
)
