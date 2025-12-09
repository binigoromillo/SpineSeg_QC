from setuptools import find_packages, setup

setup(
    name="SpineSeg_QC",
    version="0.0.1",
    description="",
    author="Blanca Inigo",
    author_email="binigo1@jhu.edu",
    url="https://github.com/binigoromillo/SpineSeg_QC",
    install_requires=[
        "torch", 
        # "anatomix @ https://github.com/neel-dey/anatomix.git"
        ],
    packages=find_packages("src"),
    package_dir={"": "src"},
    entry_points={
        "console_scripts": [
        ]
    },
)
