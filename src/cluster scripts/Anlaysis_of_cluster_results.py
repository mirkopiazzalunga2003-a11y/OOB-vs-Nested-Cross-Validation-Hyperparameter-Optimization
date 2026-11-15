import os
os.chdir(r"C:\\Users\\mirko\\Desktop\\cross-validation-research")
from src.functions.imports import *

cv_all = pd.read_csv("results//cv_all.csv")
oob_all = pd.read_csv("results//oob_all.csv")



