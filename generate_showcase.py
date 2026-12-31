from pathlib import Path
import numpy as np, pandas as pd, joblib, json
from datetime import datetime,timedelta
root=Path.cwd()
b=joblib.load(root/'models/round5/models.joblib')
m=b['models'][b['selected_model']]
rng=np.random.default_rng(175)
n=180
names=m.feature_name()
frame=pd.DataFrame(np.nan,index=range(n),columns=names,dtype='float32')
amount=np.round(rng.lognormal(4.7,1.03,n),2)
frame['TransactionAmt']=amount
for c,choices in {'ProductCD':['W','C','R','H','S'],'card4':['visa','mastercard','discover'],'card6':['debit','credit'],'DeviceType':['desktop','mobile'],'P_emaildomain':['gmail.com','yahoo.com','outlook.com'],'R_emaildomain':['gmail.com','yahoo.com','outlook.com']}.items():
    vals=rng.choice(choices,n)
    frame[c]=pd.Index(b['categories'][c]).get_indexer(vals).astype('float32')
    frame.loc[frame[c]<0,c]=np.nan
    if c=='ProductCD': products=vals
    if c=='card4': cards=vals
    if c=='DeviceType': devices=vals
for c in names:
    if c.startswith('C') and c[1:].isdigit(): frame[c]=rng.choice([0,1,2,3,5,10,24,50],n,p=[.12,.32,.24,.13,.08,.05,.04,.02])
    if c.startswith('D') and c[1:].isdigit(): frame[c]=rng.choice([0,1,10,50,100,250,400,np.nan],n)
    if c.startswith('V') and c[1:].isdigit(): frame[c]=rng.choice([0,1,2,3,5,np.nan],n,p=[.37,.32,.1,.03,.01,.17])
    if c.endswith('_prior_count') or '_count_' in c: frame[c]=rng.choice([0,1,2,5,12,24],n)
    if c.endswith('_amt_ratio'): frame[c]=rng.uniform(.4,4,n)
    if c.endswith('_prior_amt_mean'): frame[c]=amount/rng.uniform(.5,3,n)
    if c.endswith('_seconds_since_last'): frame[c]=rng.integers(60,500000,n)
    if c.endswith('_relative_day'): frame[c]=rng.integers(-100,250,n)
frame['card1']=rng.integers(1000,18000,n); frame['card2']=rng.integers(100,600,n)
frame['card3']=150; frame['card5']=rng.choice([102,166,226],n); frame['addr1']=rng.integers(100,500,n); frame['addr2']=87
frame['amount_millis']=np.round((amount%1)*1000)
scores=m.predict(frame,num_threads=1)
merchants=['Northstar Market','Cedar & Co.','Pixel Supply','Atlas Travel','Juniper Goods','Summit Digital','Oakline Retail','Harbor Books','Fieldstone Home','Luna Studio','Westbrook Sports','Bluebell Media']
rows=[]
for i,p in enumerate(scores):
    rows.append({'id':f'TX-{1001+i}','merchant':merchants[i%len(merchants)],'amount':float(amount[i]),'product':str(products[i]),'card':str(cards[i]),'device':str(devices[i]),'time':(datetime(2026,6,15,8)+timedelta(minutes=int(i*11+rng.integers(0,10)))).isoformat(),'score':float(p),'status':'Pending'})
out=Path('showcase-output')
out.mkdir(exist_ok=True)
(out/'data.js').write_text('window.NTI_DATA = '+json.dumps({'transactions':rows,'comparison':json.loads((root/'reports/round5/comparison.json').read_text())},separators=(',',':'))+';\n')
print('Scores:',np.quantile(scores,[0,.25,.5,.75,.9,1]),'rows:',len(rows))
