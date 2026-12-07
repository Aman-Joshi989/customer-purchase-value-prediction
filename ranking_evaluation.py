"""Does the purchase-value model actually rank customers well enough to allocate budget?"""
import numpy as np, pandas as pd, joblib, json
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import GradientBoostingRegressor
import xgboost as xgb
from sklearn.model_selection import RandomizedSearchCV, KFold

RS=42
df = pd.read_csv('/home/claude/data_ori/online_retail_II.csv', encoding='ISO-8859-1')
df.columns=[c.strip() for c in df.columns]
df["InvoiceDate"]=pd.to_datetime(df.InvoiceDate, errors="coerce")
df["Invoice"]=df.Invoice.astype(str)
df=df[~df.Invoice.str.startswith("C")].dropna(subset=["Customer ID","InvoiceDate"])
df=df[(df.Quantity>0)&(df.Price>0)]
df["Customer ID"]=df["Customer ID"].astype(int); df["LineTotal"]=df.Quantity*df.Price

fe, te_ = pd.Timestamp("2011-06-01"), pd.Timestamp("2011-12-01")
feat=df[df.InvoiceDate<fe]; targ=df[(df.InvoiceDate>=fe)&(df.InvoiceDate<te_)]
g=feat.groupby("Customer ID")
X=pd.DataFrame({
 "recency_days":(fe-g.InvoiceDate.max()).dt.days,"tenure_days":(fe-g.InvoiceDate.min()).dt.days,
 "frequency":g.Invoice.nunique(),"monetary":g.LineTotal.sum(),
 "avg_order_value":g.LineTotal.sum()/g.Invoice.nunique(),"total_items":g.Quantity.sum(),
 "distinct_products":g.StockCode.nunique(),"avg_unit_price":g.Price.mean(),
 "max_order_value":feat.groupby(["Customer ID","Invoice"]).LineTotal.sum().groupby("Customer ID").max(),
 "country":g.Country.agg(lambda s:s.mode().iat[0])})
X["purchases_per_month"]=X.frequency/((X.tenure_days/30).clip(lower=1))
X["days_between_orders"]=X.tenure_days/X.frequency.clip(lower=1)
y=targ.groupby("Customer ID").LineTotal.sum().reindex(X.index).fillna(0.0)

Xm=X.copy()
Xm["country"]=OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1).fit_transform(Xm[["country"]])
Xm=Xm.fillna(Xm.median(numeric_only=True))
ylog=np.log1p(y)
Xtr,Xte,ytr,yte=train_test_split(Xm,ylog,test_size=0.2,random_state=RS)
cv=KFold(5,shuffle=True,random_state=RS)
search=RandomizedSearchCV(xgb.XGBRegressor(random_state=RS,n_jobs=-1,verbosity=0),
  {"n_estimators":[200,400,600,800],"max_depth":[3,4,5,6,8],"learning_rate":[0.01,0.03,0.05,0.1],
   "subsample":[0.6,0.8,1.0],"colsample_bytree":[0.6,0.8,1.0],"min_child_weight":[1,3,5,7]},
  n_iter=40,cv=cv,scoring="r2",random_state=RS,n_jobs=-1).fit(Xtr,ytr)
m=search.best_estimator_.fit(Xtr,ytr)
pred=np.expm1(m.predict(Xte)); actual=np.expm1(yte)

print("="*60); print("RANKING EVALUATION"); print("="*60)
rho,p_rho = stats.spearmanr(pred, actual)
tau,p_tau = stats.kendalltau(pred, actual)
print(f"Spearman rank correlation : {rho:.4f}  (p = {p_rho:.2e})")
print(f"Kendall tau               : {tau:.4f}  (p = {p_tau:.2e})")

d=pd.DataFrame({"pred":pred,"actual":actual.values}).sort_values("pred",ascending=False).reset_index(drop=True)
d["decile"]=pd.qcut(d.index, 10, labels=False)+1
tot=d.actual.sum()
dec=d.groupby("decile").agg(n=("actual","size"),revenue=("actual","sum"),mean_actual=("actual","mean"))
dec["share_of_revenue"]=dec.revenue/tot
dec["cum_share"]=dec.share_of_revenue.cumsum()
dec["lift"]=dec.share_of_revenue/0.10
print("\nBy predicted decile (1 = highest predicted):")
print(dec.round({"revenue":0,"mean_actual":1,"share_of_revenue":4,"cum_share":4,"lift":2}).to_string())

top1=dec.loc[1,"share_of_revenue"]; top2=dec.loc[2,"cum_share"]
print(f"\nTop-decile capture : {top1:.1%} of actual future revenue (random = 10%), lift {top1/0.10:.2f}x")
print(f"Top-2-decile capture: {top2:.1%} (random = 20%), lift {top2/0.20:.2f}x")

# bootstrap the top-decile capture
rng=np.random.default_rng(RS); caps=[]
arr_p, arr_a = d.pred.values, d.actual.values
for _ in range(2000):
    b=rng.integers(0,len(arr_a),len(arr_a))
    pp,aa=arr_p[b],arr_a[b]
    k=max(1,len(aa)//10); idx=np.argsort(-pp)[:k]
    caps.append(aa[idx].sum()/aa.sum())
lo,hi=np.percentile(caps,[2.5,97.5])
print(f"Bootstrap 95% CI on top-decile capture: [{lo:.1%}, {hi:.1%}]")
print("\nVERDICT:", "ranking claim is supported" if lo > 0.20 else
      "ranking is better than random but check the magnitude before claiming it")
