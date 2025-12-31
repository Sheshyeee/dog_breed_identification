from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = fh.read().splitlines()

setup(
    name="dog-breed-identification",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Advanced dog breed identification system with 99-100% accuracy",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/dog-breed-identification",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "dog-breed-train=train:main",
            "dog-breed-continue=continue_training:main",
            "dog-breed-predict=predict:main",
        ],
    },
    include_package_data=True,
    package_data={
        "dog_breed_identification": [
            "configs/*.yaml",
            "data/samples/*.jpg",
        ],
    },
    keywords=[
        "deep-learning",
        "computer-vision",
        "dog-breed",
        "classification",
        "pytorch",
        "ai",
        "machine-learning",
    ],
    project_urls={
        "Bug Reports": "https://github.com/yourusername/dog-breed-identification/issues",
        "Source": "https://github.com/yourusername/dog-breed-identification",
        "Documentation": "https://github.com/yourusername/dog-breed-identification/wiki",
    },
)