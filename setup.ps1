
# This script sets up a venv on your machine with matched versioning to me, so that all our code functions, splits, etc the same 
#  YOU DO NEED PYTHON 3.12 INSTALLED BEFORE HAND!!
py -3.12 -m venv .venv

.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Configure strip Jupyter notebook outputs - PROTECTION OF THE DATASET
.\.venv\Scripts\python.exe -m nbstripout --install

.\.venv\Scripts\python.exe -m ipykernel install --user --name stereoqueer --display-name "Python (StereoQueerEval)"

Write-Host "Setup complete! Select Python (StereoQueerEval) in Jupyter."
