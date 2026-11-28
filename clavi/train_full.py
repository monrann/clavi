import sys, os, joblib, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from treatment_model import TreatmentModel
from cdc_engine import parse_case
xmldir, labels, out = sys.argv[1], sys.argv[2], sys.argv[3]
lab = pd.read_csv(labels, sep=";")
m = TreatmentModel().fit([parse_case(os.path.join(xmldir, f"{p}_documents_content.xml"))[1] for p in lab.pseudonym])
joblib.dump(m, out); print("uloženo", out)
