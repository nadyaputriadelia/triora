"""Rebuild research predictions using the selected notebook configuration.
No clinical or new-patient inputs; only benchmark samples are scored.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, brier_score_loss, precision_recall_curve
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
FEATURES = ['perimeter_worst','concave points_worst','radius_se','texture_worst']
def main():
    data = pd.read_csv(ROOT/'data/breast-cancer.csv')
    X,y = data[FEATURES], data.diagnosis.map({'B':0,'M':1})
    xt,xs,yt,ys = train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    models = {
        'Logistic Regression': Pipeline([('scaler',StandardScaler()),('model',LogisticRegression(C=.1,class_weight='balanced',max_iter=5000,random_state=42))]),
        'Random Forest': RandomForestClassifier(n_estimators=300,min_samples_leaf=4,max_features='sqrt',max_depth=6,class_weight=None,random_state=42,n_jobs=1),
        'XGBoost': XGBClassifier(subsample=.85,scale_pos_weight=1.68,n_estimators=200,min_child_weight=3,max_depth=3,learning_rate=.05,colsample_bytree=.7,eval_metric='logloss',random_state=42,n_jobs=1),
    }
    cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    oof, test = [], []
    for name, model in models.items():
        cal=CalibratedClassifierCV(estimator=clone(model),method='sigmoid',cv=5)
        raw=cross_val_predict(model,xt,yt,cv=cv,method='predict_proba')[:,1]
        calibrated=cross_val_predict(cal,xt,yt,cv=cv,method='predict_proba')[:,1]
        version=cal if brier_score_loss(yt,calibrated)<brier_score_loss(yt,raw) else model
        p=calibrated if version is cal else raw
        fitted=clone(version).fit(xt,yt)
        q=fitted.predict_proba(xs)[:,1]
        prec, recall, thr = precision_recall_curve(yt,p)
        lo=np.floor(thr[recall[:-1]>=.98].max()*100)/100; hi=np.ceil(thr[prec[:-1]>=.95].min()*100)/100
        print(name, 'OOF Brier',brier_score_loss(yt,raw),brier_score_loss(yt,calibrated),'thresholds',lo,hi,'test AUC',roc_auc_score(ys,q))
        oof.append(pd.DataFrame({'row':xt.index,'model':name,'actual':yt.to_numpy(),'probability':p,'raw':raw,'calibrated':calibrated}))
        test.append(pd.DataFrame({'row':xs.index,'model':name,'actual':ys.to_numpy(),'probability':q}))
    pd.concat(oof,ignore_index=True).to_csv(ROOT/'data/oof_predictions.csv',index=False,float_format='%.12g')
    pd.concat(test,ignore_index=True).to_csv(ROOT/'data/test_predictions.csv',index=False,float_format='%.12g')
    xg=test[-1]; z=np.where(xg.probability<.12,0,np.where(xg.probability<=.49,1,2))
    print('XGB test zones:',pd.crosstab(z,xg.actual))
    xg=oof[-1];print('XGB OOF missed at .50/.12:',((xg.probability<.50)&(xg.actual==1)).sum(),((xg.probability<.12)&(xg.actual==1)).sum())
if __name__=='__main__': main()
