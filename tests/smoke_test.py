"""Run with: python tests/smoke_test.py"""
from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest
ROOT=Path(__file__).resolve().parents[1]
pages=["Overview","Dataset explorer","Feature selection","Model comparison","Threshold lab","Held-out results","Case explorer"]
for page in pages:
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=45).run()
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception, (page,[e.message for e in app.exception])
    if page=="Threshold lab":
        app.slider[0].set_value((.2,.6)).run()
        assert not app.exception
    if page=="Dataset explorer":
        app.multiselect[0].set_value([]).run()
        assert not app.exception
    if page=="Case explorer":
        app.radio[0].set_value("Training OOF").run()
        assert not app.exception
    print("PASS",page)
oof=pd.read_csv(ROOT/'data/oof_predictions.csv').query("model=='XGBoost'")
test=pd.read_csv(ROOT/'data/test_predictions.csv').query("model=='XGBoost'")
assert len(oof)==455 and len(test)==114
assert not set(oof.row)&set(test.row)
assert ((oof.probability<.5)&(oof.actual==1)).sum()==10
assert ((oof.probability<.12)&(oof.actual==1)).sum()==3
assert ((test.probability<.12)&(test.actual==1)).sum()==2
assert ((test.probability>=.12)&(test.probability<=.49)).sum()==5
assert ((test.probability>.49)&(test.actual==1)).sum()==40
print("PASS notebook reproduction")
