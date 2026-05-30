from setuptools import setup, find_packages

setup(
    name="e57repose",
    version="0.1.0",
    description=(
        "Refine and rewrite scanner pose translations in E57 point cloud files "
        "using visibility-based optimisation."
    ),
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    author="Scott McAvoy",
    url="https://github.com/smcavoy/e57repose",
    license="MIT",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24",
        "scipy>=1.10",
        "pye57>=0.4",
        "laspy[lazrs]>=2.4",
    ],
    entry_points={
        "console_scripts": [
            "e57repose       = e57repose.repose:main",
            "e57repose-opt   = e57repose.optimize_scanner_pos:main",
            "e57repose-batch = e57repose.batch:main",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: GIS",
        "Topic :: Multimedia :: Graphics :: 3D Modeling",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
    keywords=[
        "e57", "lidar", "point cloud", "scanner", "pose",
        "cultural heritage", "photogrammetry", "3d documentation",
    ],
)
