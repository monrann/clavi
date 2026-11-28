import sys, os, glob, collections, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cdc_engine import analyse, GRADES
xmldir, labels = sys.argv[1], sys.argv[2]
lab = pd.read_csv(labels, sep=';'); lab['grade']=lab['grade'].astype(str)
rows=[]
for _, r in lab.iterrows():
    a = analyse(os.path.join(xmldir, f"{r.pseudonym}_documents_content.xml"))
    rows.append((r.pseudonym, r.grade, a['grade'], bool(a['alternatives']), r.dindo_clavien_raw))
df=pd.DataFrame(rows,columns=['id','true','pred','uncertain','raw'])
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
print('acc',round(accuracy_score(df.true,df.pred),3),'macroF1',round(f1_score(df.true,df.pred,average='macro',labels=GRADES,zero_division=0),3),'uncertain',df.uncertain.sum())
print(pd.DataFrame(confusion_matrix(df.true,df.pred,labels=GRADES),index=GRADES,columns=GRADES).to_string())
err=df[df.true!=df.pred]
print('\nchyby podle šablony:'); print(err.groupby(['raw','pred']).size().sort_values(ascending=False).head(25).to_string())
err.to_csv('errors.csv',index=False)
