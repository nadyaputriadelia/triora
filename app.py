from pathlib import Path
import html
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score, brier_score_loss, confusion_matrix
from sklearn.calibration import calibration_curve

ROOT = Path(__file__).resolve().parent
NAVY, INDIGO, BLUE, CORAL, YELLOW = "#24305E","#374785","#A8D0E6","#F76C6C","#F8E9A1"
PAPER="#FBF9F3"
FONT="Be Vietnam Pro, Arial, sans-serif"
FEATURES=["perimeter_worst","concave points_worst","radius_se","texture_worst"]
LABELS={"perimeter_worst":"Perimeter · worst","concave points_worst":"Concave points · worst","radius_se":"Radius · standard error","texture_worst":"Texture · worst"}
MODELS=["Logistic Regression","Random Forest","XGBoost"]
MODEL_COLORS={"Logistic Regression":INDIGO,"Random Forest":BLUE,"XGBoost":CORAL}
ZONE_NAMES=["Low risk","Observation","High risk"]
ZCOL=dict(zip(ZONE_NAMES,[BLUE,YELLOW,CORAL]))
CLASS_COL={"Benign":BLUE,"Malignant":CORAL}
LOW,HIGH=.12,.49
PAGES=["Overview","Dataset explorer","Feature selection","Model comparison","Threshold lab","Held-out results","Case explorer"]

st.set_page_config(page_title="MammoAtlas | Three-zone risk research",page_icon="◉",layout="wide")
st.markdown("<style>"+(ROOT/"assets/style.css").read_text()+"</style>",unsafe_allow_html=True)

@st.cache_data
def load():
    d=pd.read_csv(ROOT/"data/breast-cancer.csv")
    d["Actual diagnosis"]=d.diagnosis.map({"B":"Benign","M":"Malignant"})
    oof=pd.read_csv(ROOT/"data/oof_predictions.csv")
    test=pd.read_csv(ROOT/"data/test_predictions.csv")
    for z in (oof,test):
        z["Actual diagnosis"]=z.actual.map({0:"Benign",1:"Malignant"})
    return d,oof,test
D,OOF,TEST=load()
ALL=[f for f in D if f not in ("diagnosis","Actual diagnosis")]
XOOF=OOF[OOF.model=="XGBoost"].copy()
XTEST=TEST[TEST.model=="XGBoost"].copy()

def label(f): return LABELS.get(f,f.replace("_"," · ").capitalize())
def chart(fig,height=370):
    fig.update_layout(height=height,template="plotly_white",font=dict(family=FONT,color=NAVY,size=13),
        paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",margin=dict(l=12,r=14,t=24,b=12),
        legend=dict(orientation="h",y=-.19,x=0),hoverlabel=dict(bgcolor=NAVY,font_color="white"))
    if not any(t.type in ("pie","indicator","heatmap") for t in fig.data):
        fig.update_xaxes(gridcolor="rgba(36,48,94,0.08)",zeroline=False,automargin=True)
        fig.update_yaxes(gridcolor="rgba(36,48,94,0.08)",zeroline=False,automargin=True)
    st.plotly_chart(fig,width="stretch",config={"displaylogo":False,"displayModeBar":False,"scrollZoom":False})

def title(kicker, heading, subtitle):
    st.markdown(f'<div class="page-head"><div class="section-kicker">{html.escape(kicker)}</div><h1>{html.escape(heading)}</h1><p>{html.escape(subtitle)}</p></div>',unsafe_allow_html=True)
def kpi(col, title, value, note, color, dark=False):
    col.markdown(f'<div class="kpi" style="background:{color};color:{"#FBF9F3" if dark else NAVY}"><div class="k-label">{title}</div><div class="k-value">{value}</div><div class="k-note">{note}</div></div>',unsafe_allow_html=True)
def info(txt): st.markdown(f'<div class="statusline">{txt}</div>',unsafe_allow_html=True)
def zone(p,lo=LOW,hi=HIGH): return np.where(p<lo,ZONE_NAMES[0],np.where(p<=hi,ZONE_NAMES[1],ZONE_NAMES[2]))
def zonetable(df,lo=LOW,hi=HIGH):
    z=df.assign(Zone=zone(df.probability,lo,hi))
    return pd.crosstab(z.Zone,z["Actual diagnosis"]).reindex(index=ZONE_NAMES,columns=["Benign","Malignant"],fill_value=0)
def zonebar(lo=LOW,hi=HIGH):
    st.markdown(f'<div class="zone-track"><div class="zone-seg" style="width:{lo*100}%;background:{BLUE}">Low</div><div class="zone-seg" style="width:{(hi-lo)*100}%;background:{YELLOW}">Observation</div><div class="zone-seg" style="width:{(1-hi)*100}%;background:{CORAL}">High</div></div><div class="zone-note"><span>0%</span><span>Boundaries: {lo:.0%} / {hi:.0%}</span><span>100%</span></div>',unsafe_allow_html=True)
def histogram(df,lo=LOW,hi=HIGH):
    fig=px.histogram(df,x="probability",color="Actual diagnosis",color_discrete_map=CLASS_COL,
                     nbins=35,barmode="overlay",opacity=.82,labels={"probability":"Predicted probability"})
    for a,b,c in ((0,lo,BLUE),(lo,hi,YELLOW),(hi,1,CORAL)):
        fig.add_vrect(x0=a,x1=b,fillcolor=c,opacity=.17,line_width=0,layer="below")
    for t in (lo,hi): fig.add_vline(x=t,line_color=INDIGO,line_dash="dash",line_width=2)
    fig.update_xaxes(range=[0,1],tickformat=".0%")
    fig.update_yaxes(title="Samples")
    chart(fig)
def zonechart(tab):
    fig=go.Figure()
    for cls,color in CLASS_COL.items():
        fig.add_bar(name=cls,x=tab.index,y=tab[cls],marker_color=color,text=tab[cls],
                    textposition="auto",textfont_color=NAVY)
    fig.update_layout(barmode="stack",yaxis_title="Samples")
    chart(fig)
def stat_table(df,lo=LOW,hi=HIGH):
    t=zonetable(df,lo,hi); ans=t.copy()
    ans["Total"]=t.sum(axis=1); ans["Share"]=ans.Total/len(df)
    ans["Observed malignant rate"]=t.Malignant/ans.Total.replace(0,np.nan)
    return ans
def fmt(v): return "—" if pd.isna(v) else f"{v:.1%}"
def probability_metrics(df, threshold=.5):
    y,p=df.actual,df.probability
    tn,fp,fn,tp=confusion_matrix(y,p>=threshold,labels=[0,1]).ravel()
    return dict(TN=tn,FP=fp,FN=fn,TP=tp,Recall=tp/(tp+fn),Precision=tp/(tp+fp) if tp+fp else np.nan,
                Accuracy=(tn+tp)/len(y),Specificity=tn/(tn+fp),AUC=roc_auc_score(y,p),AP=average_precision_score(y,p),Brier=brier_score_loss(y,p))
def composition(df):
    s=df["Actual diagnosis"].value_counts().reindex(["Benign","Malignant"])
    fig=go.Figure(go.Pie(labels=s.index,values=s.values,hole=.68,marker_colors=[BLUE,CORAL],
        textinfo="percent",textfont_color=NAVY,sort=False,hovertemplate="%{label}: %{value}<extra></extra>"))
    fig.add_annotation(text=f"<b>{len(df)}</b><br>samples",x=.5,y=.5,showarrow=False,font=dict(size=21,color=NAVY))
    chart(fig,315)

with st.sidebar:
    st.markdown('<div class="brand"><span class="brand-dot">◉</span>MammoAtlas</div><div class="brand-sub">Breast cancer risk stratification<br>Data Mining & Visualization · ITS</div>',unsafe_allow_html=True)
    page=st.radio("Explore the study",PAGES,label_visibility="collapsed")
    st.divider()
    st.caption("WDBC benchmark • 569 samples • 30 features")
    st.caption("Research and classroom demonstration only. Not for medical diagnosis or individual care.")

if page=="Overview":
    st.markdown("""<div class="hero"><div class="hero-copy">
    <div class="eyebrow">Data mining &amp; visualization · Breast cancer study</div>
    <h1>Beyond a binary<br>decision. <em>Three zones.</em></h1>
    <p>Explore the morphology of fine needle aspirate samples, compare classification models, and see how two thresholds reshape uncertainty in the Wisconsin Diagnostic Breast Cancer benchmark.</p>
    <div class="research-tag">XGBoost · OOF threshold tuning · Held-out validation</div>
    </div><div class="hero-art" aria-label="Conceptual animation of cell nuclei, not a medical image"><div class="ring"></div><div class="cell c1"></div><div class="cell irregular c2"></div><div class="cell irregular c3"></div><div class="cell c4"></div><div class="cell irregular c5"></div><div class="cell c6"></div><div class="art-label">Illustrative cell nuclei · stylized, not actual microscopy</div></div></div>""",unsafe_allow_html=True)
    info("Educational research dashboard. All results describe the historical WDBC dataset, not an individual person's diagnosis.")
    c=st.columns(4)
    kpi(c[0],"Dataset", "569","357 benign · 212 malignant",BLUE)
    kpi(c[1],"Selected features","4 / 30","Correlation filter & RFE",YELLOW)
    kpi(c[2],"Held-out ROC-AUC",f"{roc_auc_score(XTEST.actual,XTEST.probability):.4f}","XGBoost · n = 114",CORAL)
    kpi(c[3],"OOF decision boundaries","12% · 49%","Frozen before test evaluation",INDIGO,True)
    l,r=st.columns([.9,1.1])
    with l,st.container(border=True):
        st.subheader("The study population")
        composition(D)
    with r,st.container(border=True):
        st.subheader("A third decision for uncertainty")
        zonebar()
        st.markdown("**Low risk**: score below 12% · **Observation**: 12% through 49% · **High risk**: above 49%.")
        st.markdown("On training OOF predictions, missed malignant samples fell from **10 to 3**, with **8.4%** deferred to observation. On the held-out set, **two malignant samples** still fell in the low-risk zone.")
        st.caption("These are benchmark model categories, not clinical recommendations.")
    st.subheader("Research workflow")
    for col,(a,b) in zip(st.columns(4),[("Preprocess","Clean & stratify 80:20"),("Select","30 → 21 → 4 features"),("Compare","Tune, cross-validate & evaluate calibration"),("Evaluate","OOF thresholds → frozen hold-out test")]):
        col.markdown(f'<div class="mini-card"><strong>{a}</strong><p>{b}</p></div>',unsafe_allow_html=True)

elif page=="Dataset explorer":
    title("Exploratory analysis","Inside the dataset","Explore all 30 nuclear morphology measurements and their differences across recorded diagnostic classes.")
    g,choice=st.columns(2)
    subset=g.selectbox("Feature group",["All 30","Mean","Standard error","Worst"])
    suffix={"Mean":"_mean","Standard error":"_se","Worst":"_worst"}
    columns=ALL if subset=="All 30" else [x for x in ALL if x.endswith(suffix[subset])]
    f=choice.selectbox("Measurement",columns,format_func=label)
    classes=st.multiselect("Recorded diagnosis",["Benign","Malignant"],default=["Benign","Malignant"])
    data=D[D["Actual diagnosis"].isin(classes)]
    if data.empty: st.warning("Select at least one recorded diagnosis.")
    else:
        a,b=st.columns(2)
        with a,st.container(border=True):
            st.subheader("Distribution")
            chart(px.histogram(data,x=f,color="Actual diagnosis",barmode="overlay",opacity=.75,color_discrete_map=CLASS_COL,labels={f:label(f)}))
        with b,st.container(border=True):
            st.subheader("Class comparison")
            chart(px.box(data,x="Actual diagnosis",y=f,color="Actual diagnosis",color_discrete_map=CLASS_COL,points="outliers",labels={f:label(f)}))
        bvals=D.loc[D.diagnosis=="B",f];mvals=D.loc[D.diagnosis=="M",f]
        u,p=mannwhitneyu(mvals,bvals,alternative="two-sided")
        e=2*u/(len(mvals)*len(bvals))-1
        k=st.columns(3)
        kpi(k[0],"Benign median",f"{bvals.median():.4g}","Full benchmark",BLUE)
        kpi(k[1],"Malignant median",f"{mvals.median():.4g}","Full benchmark",CORAL)
        kpi(k[2],"Rank-biserial effect",f"{e:.3f}",f"Mann–Whitney p = {p:.2e}",YELLOW)
        st.caption("Exploratory class summaries use all 569 samples; they are not a model validation set.")
    st.subheader("Feature relationships")
    x=st.selectbox("Horizontal axis",ALL,index=ALL.index("perimeter_worst"),format_func=label)
    y=st.selectbox("Vertical axis",ALL,index=ALL.index("concave points_worst"),format_func=label)
    if not data.empty: chart(px.scatter(data,x=x,y=y,color="Actual diagnosis",color_discrete_map=CLASS_COL,opacity=.75,labels={x:label(x),y:label(y)}),430)
    with st.expander("Explore and download benchmark data"):
        st.dataframe(data[["Actual diagnosis"]+columns],hide_index=True,width="stretch")
        st.download_button("Download filtered CSV",data[["Actual diagnosis"]+columns].to_csv(index=False),"wdbc_filtered.csv","text/csv")

elif page=="Feature selection":
    title("Dimensionality reduction","From 30 measurements to four","The notebook removes correlated variables, then applies recursive feature elimination and assesses selection stability.")
    c=st.columns(3)
    kpi(c[0],"Original features","30","Ten base measurements × three summaries",BLUE)
    kpi(c[1],"After correlation filter","21","9 redundant features removed",YELLOW)
    kpi(c[2],"Final RFE subset","4","Smallest k within 0.005 of maximum CV AUC",INDIGO,True)
    a,b=st.columns(2)
    with a,st.container(border=True):
        st.subheader("Training-set correlation")
        subset=st.radio("Show features",["Final 4","All 30"],horizontal=True)
        fs=FEATURES if subset=="Final 4" else ALL
        corr=D.loc[XOOF.row,fs].corr()
        fig=go.Figure(go.Heatmap(z=corr.values,x=[label(f) if subset=="Final 4" else f for f in fs],y=[label(f) if subset=="Final 4" else f for f in fs],zmin=-1,zmax=1,colorscale=[[0,CORAL],[.5,PAPER],[1,INDIGO]],text=np.round(corr,2) if subset=="Final 4" else None,texttemplate="%{text}" if subset=="Final 4" else None))
        chart(fig,410 if subset=="Final 4" else 660)
    with b,st.container(border=True):
        st.subheader("Selection stability")
        s=pd.DataFrame({"Feature":[label(x) for x in FEATURES]+["Area · standard error"],"Frequency":[100,100,80,100,20],"Selected":["Yes"]*4+["No"]})
        chart(px.bar(s.sort_values("Frequency"),x="Frequency",y="Feature",color="Selected",orientation="h",color_discrete_map={"Yes":INDIGO,"No":BLUE},text_auto=True,labels={"Frequency":"Selected in 10 subsamples (%)"}),410)
    st.subheader("What each feature represents")
    descriptions=["Largest-value summary of cell-nucleus perimeter.","Largest-value summary of concave contour points.","Standard-error summary of nucleus radius.","Largest-value summary of gray-scale texture variation."]
    for col,(f,d) in zip(st.columns(4),zip(FEATURES,descriptions)):
        col.markdown(f'<div class="mini-card"><strong>{label(f)}</strong><p>{d}</p></div>',unsafe_allow_html=True)
    st.subheader("Permutation importance · held-out set")
    imp=pd.DataFrame({"Feature":[label(x) for x in FEATURES],"XGBoost":[.0494,.0532,.0059,.0067],"Logistic Regression":[.057,.0811,.0068,.0111],"Random Forest":[.1158,.0719,.004,.0044]})
    melt=imp.melt("Feature",var_name="Model",value_name="AUC decrease")
    chart(px.bar(melt,x="AUC decrease",y="Feature",color="Model",barmode="group",orientation="h",color_discrete_map=MODEL_COLORS),390)
    st.caption("Reported notebook values: average ROC-AUC decrease across 30 permutations. Not a causal effect.")

elif page=="Model comparison":
    title("Model evaluation","Which model earns the decision?","Compare discrimination, probability calibration and held-out behavior for the three candidate algorithms.")
    cv=pd.DataFrame({"Model":MODELS,"ROC-AUC":[.9945,.9899,.9914],"PR-AUC":[.9924,.9863,.9885],"Brier":[.0376,.0373,.0317],"ROC-AUC SD":[.0045,.0054,.0056],"PR-AUC SD":[.0056,.0068,.0069],"Brier SD":[.0081,.0112,.0103]})
    m=st.selectbox("Repeated 5 × 5 CV metric",["ROC-AUC","PR-AUC","Brier"])
    a,b=st.columns(2)
    with a,st.container(border=True):
        st.subheader("Repeated cross-validation")
        fig=px.bar(cv,x="Model",y=m,error_y=m+" SD",color="Model",color_discrete_map=MODEL_COLORS,text_auto=".4f")
        fig.update_layout(showlegend=False);chart(fig,350)
        st.caption("Notebook-reported mean ± SD. Lower Brier is better; higher AUC is better.")
    with b,st.container(border=True):
        st.subheader("OOF probability calibration")
        selected=st.selectbox("Algorithm",MODELS,index=2)
        d=OOF[OOF.model==selected]
        fig=go.Figure()
        fig.add_scatter(x=[0,1],y=[0,1],mode="lines",name="Ideal",line=dict(color="#9A9BA5",dash="dash"))
        for variant,color in [("raw",INDIGO),("calibrated",CORAL)]:
            frac,mean=calibration_curve(d.actual,d[variant],n_bins=8,strategy="quantile")
            bs=brier_score_loss(d.actual,d[variant])
            fig.add_scatter(x=mean,y=frac,mode="lines+markers",name=f"{variant.title()} ({bs:.4f})",line_color=color)
        fig.update_xaxes(title="Mean predicted score",range=[0,1]);fig.update_yaxes(title="Observed malignant fraction",range=[0,1]);chart(fig,350)
    info("Model chosen: XGBoost, raw version. Its repeated-CV ROC-AUC is within 0.005 of the best model; its selected OOF Brier score is 0.0310.")
    st.subheader("Held-out discrimination")
    curve=st.radio("Curve",["ROC","Precision–recall"],horizontal=True)
    fig=go.Figure()
    if curve=="ROC": fig.add_scatter(x=[0,1],y=[0,1],mode="lines",name="Chance",line=dict(color="#999999",dash="dash"))
    for model in MODELS:
        d=TEST[TEST.model==model]
        if curve=="ROC":
            x,y,_=roc_curve(d.actual,d.probability);value=roc_auc_score(d.actual,d.probability)
        else:
            y,x,_=precision_recall_curve(d.actual,d.probability);value=average_precision_score(d.actual,d.probability)
        fig.add_scatter(x=x,y=y,mode="lines",name=f"{model} ({value:.4f})",line=dict(color=MODEL_COLORS[model],width=3))
    fig.update_xaxes(title="False positive rate" if curve=="ROC" else "Recall",range=[0,1]);fig.update_yaxes(title="True positive rate" if curve=="ROC" else "Precision",range=[0,1]);chart(fig,450)
    st.caption("The held-out set is not used to choose the model or decision thresholds.")

elif page=="Threshold lab":
    title("Out-of-fold training predictions","Design the uncertainty zone","Move the two boundaries and examine the trade-off using the original 455 out-of-fold training scores. The held-out evaluation remains frozen.")
    low,high=st.slider("Exploratory lower and upper score boundaries",0.0,1.0,(LOW,HIGH),.01,format="%.2f")
    if low>=high: st.error("The lower boundary must be smaller than the upper boundary.");st.stop()
    zonebar(low,high)
    t=stat_table(XOOF,low,high)
    c=st.columns(4)
    npv=1-t.loc["Low risk","Observed malignant rate"]
    kpi(c[0],"Malignant below lower bound",str(t.loc["Low risk","Malignant"]),"OOF dataset; 10 at default 0.50",CORAL)
    kpi(c[1],"Observation share",fmt(t.loc["Observation","Share"]),"Cases in the deferred category",YELLOW)
    kpi(c[2],"Low-zone NPV",fmt(npv),"Recorded benign share",BLUE)
    kpi(c[3],"High-zone PPV",fmt(t.loc["High risk","Observed malignant rate"]),"Recorded malignant share",INDIGO,True)
    a,b=st.columns(2)
    with a,st.container(border=True):
        st.subheader("Score distribution")
        histogram(XOOF,low,high)
    with b,st.container(border=True):
        st.subheader("Class composition by zone")
        zonechart(t[["Benign","Malignant"]])
    st.subheader("Precision and recall by binary cutoff")
    prec,rec,thr=precision_recall_curve(XOOF.actual,XOOF.probability)
    fig=go.Figure()
    for vals,name,col in [(rec[:-1],"Recall",CORAL),(prec[:-1],"Precision",INDIGO)]:
        fig.add_scatter(x=thr,y=vals,name=name,mode="lines",line=dict(color=col,width=3))
    for xx in [low,high]: fig.add_vline(x=xx,line_color=NAVY,line_dash="dot")
    fig.add_hline(y=.98,line_dash="dot",line_color=CORAL);fig.add_hline(y=.95,line_dash="dot",line_color=INDIGO)
    fig.update_xaxes(title="Binary cutoff",range=[0,1],tickformat=".0%");fig.update_yaxes(title="Metric",range=[0,1.03],tickformat=".0%");chart(fig,400)
    st.caption("The research thresholds use 98% target recall and 95% target precision on OOF predictions, rounded conservatively. Moving this slider is an exploratory sensitivity analysis, not medical guidance.")

elif page=="Held-out results":
    title("Independent validation","What happened on unseen samples?","The chosen XGBoost model and the 0.12 / 0.49 decision thresholds were frozen before the hold-out test (114 samples).")
    t=stat_table(XTEST); m=probability_metrics(XTEST)
    c=st.columns(4)
    kpi(c[0],"ROC-AUC",f"{m['AUC']:.4f}","Test discrimination",BLUE)
    kpi(c[1],"Observation","5","4.4% of test samples",YELLOW)
    kpi(c[2],"Low-zone malignant","2","Missed score despite threshold tuning",CORAL)
    kpi(c[3],"High-zone PPV",fmt(t.loc["High risk","Observed malignant rate"]),"40 of 40 recorded malignant",INDIGO,True)
    a,b=st.columns(2)
    with a,st.container(border=True):
        st.subheader("Frozen score distribution");histogram(XTEST)
    with b,st.container(border=True):
        st.subheader("Observed diagnoses in each zone");zonechart(t[["Benign","Malignant"]])
    st.dataframe(t.style.format({"Share":"{:.1%}","Observed malignant rate":"{:.1%}"}),width="stretch")
    st.subheader("Binary classification at each threshold")
    for col,threshold in zip(st.columns(2),[.5,LOW]):
        with col,st.container(border=True):
            st.markdown(f"**Score ≥ {threshold:.2f}**")
            cm=confusion_matrix(XTEST.actual,XTEST.probability>=threshold,labels=[0,1])
            fig=go.Figure(go.Heatmap(z=cm,x=["Predicted B","Predicted M"],y=["Actual B","Actual M"],colorscale=[[0,PAPER],[1,BLUE]],text=cm,texttemplate="%{text}",showscale=False))
            chart(fig,280)
            mm=probability_metrics(XTEST,threshold);st.caption(f"Recall {mm['Recall']:.1%} · FP {mm['FP']} · FN {mm['FN']}")
    info("Both thresholds missed the same two malignant cases. At 0.12, binary false positives increased from 0 to 5; the three-zone framework distinguishes observation from high risk rather than automatically calling all five malignant.")
    st.subheader("Bootstrap uncertainty (notebook, 2,000 resamples)")
    boot=pd.DataFrame({"Metric":["Recall @0.50","Recall @0.12","ROC-AUC","FN in low risk","Observation (%)"],"Mean":[.9522,.9522,.9935,2.002,4.3197],"95% CI lower":[.8749,.8749,.9799,0,.8772],"95% CI upper":[1,1,1,5,8.7719]})
    st.dataframe(boot,hide_index=True,width="stretch")
    st.caption("The notebook uses ordinary case bootstrap resampling; it skips samples containing only one class. Small sample size and lack of external validation limit generalization.")

elif page=="Case explorer":
    title("Benchmark case explorer","Look inside a recorded sample","Inspect precomputed scores for de-identified historical WDBC samples. This page does not accept personal information, new measurements, or clinical inputs.")
    source=st.radio("Evaluation partition",["Held-out test","Training OOF"],horizontal=True)
    scores=XTEST if source=="Held-out test" else XOOF
    chosen_zone=st.selectbox("Filter model zone",["All"]+ZONE_NAMES)
    sample=scores.assign(Zone=zone(scores.probability))
    if chosen_zone!="All":sample=sample[sample.Zone==chosen_zone]
    options=sample.row.tolist()
    if not options: st.warning("No sample in this zone.")
    else:
        row=st.selectbox("Benchmark sample",options,format_func=lambda x:f"Sample {int(x)+1:03d}")
        record=sample[sample.row==row].iloc[0]
        a,b=st.columns([1,1.15])
        with a,st.container(border=True):
            st.subheader("Recorded model score")
            p=float(record.probability)
            fig=go.Figure(go.Indicator(mode="gauge+number",value=p*100,number={"suffix":"%","valueformat":".2f","font":{"color":NAVY}},gauge={"axis":{"range":[0,100]},"bar":{"color":NAVY,"thickness":.18},"steps":[{"range":[0,12],"color":BLUE},{"range":[12,49],"color":YELLOW},{"range":[49,100],"color":CORAL}]}))
            chart(fig,290)
            st.markdown(f"**Model zone:** {record.Zone}  \n**Recorded class:** {record['Actual diagnosis']}")
        with b,st.container(border=True):
            st.subheader("Selected nuclear measurements")
            vals=D.loc[row,FEATURES]
            for f in FEATURES:
                st.metric(label(f),f"{vals[f]:.5g}")
            st.caption("Values are the archived numerical features in this benchmark, not manually entered measurements.")
        st.subheader("Position within the benchmark distribution")
        f=st.selectbox("Compare feature",FEATURES,format_func=label)
        fig=px.histogram(D,x=f,color="Actual diagnosis",color_discrete_map=CLASS_COL,barmode="overlay",opacity=.72,labels={f:label(f)})
        fig.add_vline(x=D.loc[row,f],line_width=3,line_color=NAVY,annotation_text="Selected sample")
        chart(fig)
    info("For study demonstration only. A historical score is not evidence of the risk or diagnosis of any other person.")

st.markdown('<div class="footer">MammoAtlas · Statistical learning research dashboard · WDBC benchmark (Kaggle / UCI) · Data Mining &amp; Visualization, ITS.<br>Educational use only. No external clinical validation. <a href="https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic" target="_blank">Original dataset reference</a></div>',unsafe_allow_html=True)
