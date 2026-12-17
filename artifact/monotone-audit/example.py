from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from monoaudit import audit, repair
rng=np.random.default_rng(7)
X=pd.DataFrame({'dose':rng.uniform(0,1,160),'context':rng.normal(size=160)})
y=2*X.dose+.3*X.context+rng.normal(0,.25,len(X))
model=HistGradientBoostingRegressor(max_iter=30,max_leaf_nodes=7,random_state=7).fit(X,y)
probe=X.iloc[:40].copy()
print(audit(model,probe,{'dose':1}).to_markdown())
for kind in ('pava','sort'):
 fixed=repair(model,X,{'dose':1},kind=kind)
 print(kind,audit(fixed,probe,{'dose':1},train=X).aggregate)
