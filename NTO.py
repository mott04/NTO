import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.feature_extraction.text import TfidfVectorizer
import lightgbm as lgb
import warnings
def age_group(age):
    if age < 18:
        return 'teen'
    elif age < 25:
        return 'young'
    elif age < 35:
        return 'adult'
    elif age < 50:
        return 'middle'
    else:
        return 'senior'
warnings.filterwarnings('ignore')
tr = pd.read_csv('train.csv')
t = pd.read_csv('test.csv')
b = pd.read_csv('books.csv')
bg = pd.read_csv('book_genres.csv')
g = pd.read_csv('genres.csv')
bd = pd.read_csv('book_descriptions.csv')
u = pd.read_csv('users.csv')
tr = tr[tr['has_read'] == 1].copy()
tr['timestamp'] = pd.to_datetime(tr['timestamp'])
b = b.merge(bd, on='book_id', how='left')
tg = g.nlargest(30, 'books_count')['genre_id'].tolist()
gm = bg[bg['genre_id'].isin(tg)].copy()
gm = gm.pivot_table(index='book_id', columns='genre_id', aggfunc='size', fill_value=0)
gm.columns = [f'genre_{g}' for g in gm.columns]
b = b.merge(gm, on='book_id', how='left')
for i in gm.columns:
    if i in b.columns:
        b[i] = b[i].fillna(0)
    else:
        b[i] = 0
bgc = bg.groupby('book_id')['genre_id'].count().reset_index()
bgc.columns = ['book_id', 'genre_count']
b = b.merge(bgc, on='book_id', how='left')
b['genre_count'] = b['genre_count'].fillna(0)
b['description_short'] = b['description'].fillna('').str[:1000]
tf = TfidfVectorizer(max_features=50)
tfm = tf.fit_transform(b['description_short'])
desf = pd.DataFrame(tfm.toarray(), columns=[f'desc_tfidf_{i}' for i in range(tfm.shape[1])])
desf['book_id'] = b['book_id'].values
b = b.merge(desf, on='book_id', how='left')
b['description_length'] = b['description'].fillna('').apply(len)
cy = datetime.now().year
b['book_age'] = cy - b['publication_year']
b['publication_year'] = b['publication_year'].fillna(b['publication_year'].median())
uf = tr.groupby('user_id').agg({'rating': ['mean', 'std', 'min', 'max', 'count'], 'book_id': 'nunique', 'timestamp': ['min', 'max']}).reset_index()
uf.columns = ['user_id', 'user_mean_rating', 'user_rating_std', 'user_min_rating', 'user_max_rating', 'user_rating_count', 'user_unique_books', 'user_first_read', 'user_last_read']
uf['user_rating_range'] = uf['user_max_rating'] - uf['user_min_rating']
uf['user_rating_std'] = uf['user_rating_std'].fillna(0)
uf['user_activity_days'] = (pd.to_datetime(uf['user_last_read']) - pd.to_datetime(uf['user_first_read'])).dt.days
uf = uf.merge(u, on='user_id', how='left')
uf['age_group'] = uf['age'].apply(age_group)
uf['age'] = uf['age'].fillna(uf['age'].median())
au = list(set(tr['user_id']).union(set(t['user_id'])))
ugp = pd.DataFrame(index=au)
for ui in tr['user_id'].unique():
    ub = tr[tr['user_id'] == ui][['book_id', 'rating']]
    if ub.empty:
        continue
    ubg = bg[bg['book_id'].isin(ub['book_id'])]
    if ubg.empty:
        continue
    m = ubg.merge(ub, on='book_id')
    gr = m.groupby('genre_id')['rating'].mean()
    for gi in tg:
        cn = f'user_genre_pref_{gi}'
        if cn not in ugp.columns:
            ugp[cn] = 0
        if gi in gr.index:
            ugp.at[ui, cn] = gr[gi]
for i in ugp.columns:
    ugp[i] = ugp[i].fillna(0)
tr = tr.merge(uf, on='user_id', how='left')
tr = tr.merge(b, on='book_id', how='left')
t = t.merge(uf, on='user_id', how='left')
t = t.merge(b, on='book_id', how='left')
trgp = ugp.reindex(tr['user_id']).reset_index(drop=True)
tgp = ugp.reindex(t['user_id']).reset_index(drop=True)
tr = pd.concat([tr, trgp], axis=1)
t = pd.concat([t, tgp], axis=1)
tr['read_hour'] = tr['timestamp'].dt.hour
tr['read_dayofweek'] = tr['timestamp'].dt.dayofweek
tr['read_month'] = tr['timestamp'].dt.month
t['read_hour'] = tr['read_hour'].median()
t['read_dayofweek'] = tr['read_dayofweek'].median()
t['read_month'] = tr['read_month'].median()
ctd = ['timestamp', 'has_read', 'description', 'description_short', 'title', 'author_name', 'user_first_read', 'user_last_read']
tr = tr.drop(columns=[col for col in ctd if col in tr.columns])
t = t.drop(columns=[col for col in ctd if col in t.columns])
ti = t[['user_id', 'book_id']].copy()
X = tr.drop(columns=['rating', 'user_id', 'book_id'])
y = tr['rating']
dc = ['user_id', 'book_id']
if 'rating' in t.columns:
    dc.append('rating')
xt = t.drop(columns=dc)
X = X.fillna(0)
xt = xt.fillna(0)
cc = ['gender', 'language', 'publisher', 'author_id', 'read_hour', 'read_dayofweek', 'read_month', 'age_group']
for i in cc:
    if i in X.columns:
        X[i] = X[i].astype('category')
        xt[i] = xt[i].astype('category')
mod = []
op = np.zeros(len(X))
scores = []
gkf = GroupKFold(n_splits=5)
for fold, (train_idx, vi) in enumerate(gkf.split(X, y, groups=tr['user_id'])):
    xtr, xv = X.iloc[train_idx], X.iloc[vi]
    ytr, yv = y.iloc[train_idx], y.iloc[vi]
    params = {'objective': 'regression', 'metric': ['rmse', 'mae'], 'boosting_type': 'gbdt', 'num_leaves': 31, 'learning_rate': 0.05, 'feature_fraction': 0.9, 'bagging_fraction': 0.8, 'bagging_freq': 5, 'verbosity': -1, 'random_state': 42 + fold,}
    if cc:
        params['categorical_feature'] = cc
    td = lgb.Dataset(xtr, label=ytr)
    vd = lgb.Dataset(xv, label=yv, reference=td)
    model = lgb.train(params, td, valid_sets=[vd], num_boost_round=1000, callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)])
    vp = model.predict(xv, num_iteration=model.best_iteration)
    op[vi] = vp
    frmse = np.sqrt(mean_squared_error(yv, vp))
    fmae = mean_absolute_error(yv, vp)
    fscore = 1 - 0.5 * (frmse / 10 + fmae / 10)
    scores.append(fscore)
    mod.append(model)
rmse = np.sqrt(mean_squared_error(y, op))
mae = mean_absolute_error(y, op)
score = 1 - 0.5 * (rmse / 10 + mae / 10)
print(f"Score: {score:.4f}")
params = {'objective': 'regression', 'metric': ['rmse', 'mae'], 'boosting_type': 'gbdt', 'num_leaves': 31, 'learning_rate': 0.05, 'feature_fraction': 0.9, 'bagging_fraction': 0.8, 'bagging_freq': 5, 'verbosity': -1, 'random_state': 42,}
if cc:
    params['categorical_feature'] = cc
fm = lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=1000)
tp = fm.predict(xt, num_iteration=fm.best_iteration)
tp = np.clip(tp, 1, 10)
sub = pd.DataFrame({'user_id': ti['user_id'],'book_id': ti['book_id'],'rating_predict': tp})
sub.to_csv('submission.csv', index=False)
