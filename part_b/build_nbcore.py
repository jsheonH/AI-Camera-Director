"""Build nbcore.py from the Part B notebook so the experiment reuses its code unchanged.

Usage: python build_nbcore.py path/to/CIS5810_PartB_Features_Ranker.ipynb
Needs bus.jpg, zidane.jpg, messi5.jpg and basketball1.png in the working folder
(the notebook's cell 6.1 lists their download URLs).
YOLO is not run here: the six subject boxes are the ones the notebook printed in 6.1.
"""
import json, sys

nb = json.load(open(sys.argv[1]))
C = lambda i: "".join(nb["cells"][i]["source"])
parts = [
    "import os, cv2\nimport numpy as np\nimport matplotlib\nmatplotlib.use('Agg')\nimport matplotlib.pyplot as plt\n",
    "BOXES={'bus':[0.059,0.369,0.303,0.836],'zidane':[0.09,0.274,0.871,0.989],'astronaut':[0.01,0.027,0.71,0.999],"
    "'camera':[0.003,0.122,0.575,1.0],'messi':[0.118,0.174,0.843,0.983],'basketball':[0.681,0.049,1.0,0.98]}\n"
    "def detect_subject(img,*a,**k):\n    return np.array(BOXES['bus'],float)\n"
    "def detect_subject_info(img,*a,**k):\n    return {'ok':True,'box':np.array(BOXES['bus'],float),'confidence':0.9,'failure_reason':None,'source':'stub'}\n",
]
for i in [13, 15, 17, 19, 21, 24, 26, 28, 33, 35]:          # features, pair format, rankers
    parts.append(f"\n# ==== notebook cell {i} ====\n" + C(i))
c40 = C(40).replace(
    "portrait_boxes = {k: detect_subject(cv2.cvtColor(v, cv2.COLOR_RGB2BGR)) for k, v in portraits.items()}",
    "portrait_boxes = {k: np.array(BOXES[k],float) for k in portraits}")
parts.append("\n# ==== notebook cell 40 (scenes) ====\n" + c40)
c42 = C(42)
parts.append("\n# ==== notebook cell 42 (simulated users, definitions only) ====\n" + c42[:c42.find("# Oracle accuracy")])
open("nbcore.py", "w").write("\n".join(parts))
print("wrote nbcore.py")
