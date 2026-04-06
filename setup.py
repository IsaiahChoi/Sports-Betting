"""Setup configuration for sports-betting-portfolio-optimizer."""

from setuptools import setup, find_packages
from pathlib import Path

# Read README for long description
readme = Path(__file__).parent / "README.md"
long_description = readme.read_text(encoding="utf-8") if readme.exists() else ""

setup(
    name="sports-betting-portfolio-optimizer",
    version="1.0.0",
    author="Sports Betting Portfolio Optimizer",
    description=(
        "Kelly criterion variants, multi-bet portfolio optimization with "
        "correlation modeling, and Bayesian extensions for sports betting bankroll management."
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(where="."),
    package_dir={"": "."},
    python_requires=">=3.10",
    install_requires=[
        "pandas>=2.0",
        "numpy>=1.24",
        "scipy>=1.10",
        "matplotlib>=3.7",
        "seaborn>=0.12",
        "PyYAML>=6.0",
        "tqdm>=4.65",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0",
            "jupyter>=1.0",
        ],
        "full": [
            "cvxpy>=1.4",
        ],
    },
    entry_points={
        "console_scripts": [
            "generate-sample-data=src.bet_modeling.synthetic_generator:_cli_generate",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Mathematics",
        "Intended Audience :: Financial and Insurance Industry",
    ],
    keywords=[
        "sports betting", "kelly criterion", "portfolio optimization",
        "bankroll management", "CVaR", "Bayesian", "risk management",
    ],
)
