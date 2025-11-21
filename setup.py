from setuptools import setup, find_packages

setup(
    name='egohieraloc',
    version='1.0.0',
    description='EgoHieraLoc: Cortically Inspired Hierarchical Framework for Egocentric Episodic Memory Localization',
    author='Yifei Cao',
    packages=find_packages(),
    install_requires=[
        'torch>=1.10.0',
        'torchvision>=0.11.0',
        'numpy>=1.21.0',
        'opencv-python>=4.5.0',
        'scikit-image>=0.18.0',
        'scipy>=1.7.0',
        'PyYAML>=5.4.0',
        'tqdm>=4.62.0',
        'matplotlib>=3.4.0',
        'Pillow>=8.3.0',
        'timm>=0.5.4',
        'einops>=0.4.1',
    ],
    python_requires='>=3.8',
)