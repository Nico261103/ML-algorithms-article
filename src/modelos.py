from __future__ import annotations
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     StratifiedGroupKFold, GridSearchCV)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             matthews_corrcoef, precision_score, recall_score,
                             log_loss, confusion_matrix)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from .datos import CLASES


def _smote(cfg):
    s = cfg.get('particion', {}).get('smote', {})
    return SMOTE(sampling_strategy=s.get('sampling_strategy', 'not majority'),
                 k_neighbors=int(s.get('k_neighbors', 5)),
                 random_state=int(s.get('random_state', cfg['particion']['semilla'])))


def _clasificador(nombre, cfg, semilla, params=None):
    if nombre == 'dummy':
        est = DummyClassifier(strategy='most_frequent')
    elif nombre == 'decision_tree':
        est = DecisionTreeClassifier(random_state=semilla)
    elif nombre == 'random_forest':
        est = RandomForestClassifier(n_jobs=1, random_state=semilla)
    elif nombre == 'xgboost':
        from xgboost import XGBClassifier
        base = dict(cfg['modelos']['xgboost'])
        base.update(objective='multi:softprob', num_class=3,
                    eval_metric='mlogloss', random_state=semilla,
                    n_jobs=1, tree_method='hist')
        est = XGBClassifier(**base)
    elif nombre == 'mlp':
        est = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=0.05,
                            early_stopping=False, learning_rate_init=.001,
                            n_iter_no_change=35, tol=.0005, max_iter=800,
                            random_state=semilla)
    else:
        raise ValueError(f'Modelo no registrado: {nombre}')
    if params:
        est.set_params(**params)
    return est


def construir_modelo(nombre, cfg, semilla, params=None, con_smote=False):
    pasos = [('imputar', SimpleImputer(strategy='median')),
             ('escalar', StandardScaler())]
    if con_smote:
        pasos.append(('smote', _smote(cfg)))
    pasos.append(('clasificador', _clasificador(nombre, cfg, semilla, params)))
    return ImbPipeline(pasos) if con_smote else Pipeline(pasos)


def grilla(nombre):
    if nombre == 'decision_tree':
        g = {'clasificador__max_depth': [3, 5, 7, 10, None],
             'clasificador__min_samples_leaf': [1, 2, 3, 5, 10],
             'clasificador__criterion': ['gini', 'entropy']}
    elif nombre == 'random_forest':
        g = {'clasificador__n_estimators': [100, 200, 300, 400, 500],
             'clasificador__max_depth': [5, None],
             'clasificador__min_samples_leaf': [1, 2, 3, 4, 5],
             'clasificador__max_features': ['sqrt']}
    elif nombre == 'xgboost':
        g = {'clasificador__n_estimators': [100, 150, 200, 250, 300],
             'clasificador__max_depth': [2, 3, 4, 5, 6],
             'clasificador__learning_rate': [0.05, 0.10]}
    else:
        return None
    from sklearn.model_selection import ParameterGrid
    assert len(ParameterGrid(g)) == 50, f'{nombre}: la grilla no tiene 50 configuraciones'
    return g


def _sin_prefijo(params):
    return {k.split('__', 1)[1] if '__' in k else k: v for k, v in params.items()}


def metrica(y, pred, proba=None):
    y = np.asarray(y)
    pred = np.asarray(pred)
    d = dict(f1_macro=float(f1_score(y, pred, labels=[0, 1, 2], average='macro', zero_division=0)),
             accuracy=float(accuracy_score(y, pred)),
             balanced_accuracy=float(balanced_accuracy_score(y, pred)),
             mcc=float(matthews_corrcoef(y, pred)),
             precision_macro=float(precision_score(y, pred, labels=[0, 1, 2],
                                                    average='macro', zero_division=0)),
             recall_macro=float(recall_score(y, pred, labels=[0, 1, 2],
                                             average='macro', zero_division=0)))
    for j, n in enumerate(['flexion', 'flexion_cortante', 'cortante']):
        d['recall_' + n] = float(recall_score(y, pred, labels=[j], average='macro', zero_division=0))
        d['precision_' + n] = float(precision_score(y, pred, labels=[j], average='macro', zero_division=0))
        d['f1_' + n] = float(f1_score(y, pred, labels=[j], average='macro', zero_division=0))
        d['n_' + n] = int((y == j).sum())
    if proba is not None:
        proba = np.asarray(proba, dtype=float)
        proba = np.maximum(proba, 1e-12)
        proba = proba / proba.sum(axis=1, keepdims=True)
        d['log_loss'] = float(log_loss(y, proba, labels=[0, 1, 2]))
    return d


def _split_estratificado(df, cfg):
    y = df.falla.to_numpy()
    it, iv = train_test_split(np.arange(len(df)),
                              test_size=float(cfg['particion']['fraccion_prueba']),
                              random_state=int(cfg['particion']['semilla']),
                              stratify=y)
    return it, iv, None


def _csv(path, tabla):
    tabla.to_csv(path, index=False, float_format='%.8g')


def entrenar(df, cfg, root):
    root = Path(root)
    out = root / 'resultados'
    for p in ['modelos', 'metricas', 'procesados']:
        (out / p).mkdir(exist_ok=True, parents=True)

    cols = cfg['datos']['variables']
    semilla = int(cfg['particion']['semilla'])
    it, iv, test_fold = _split_estratificado(df, cfg)
    train = df.iloc[it].copy().reset_index(drop=True)
    test = df.iloc[iv].copy().reset_index(drop=True)
    _csv(out / 'procesados' / 'particion.csv', pd.concat([
        train[['id_peer', 'especimen', 'falla', 'huella']].assign(particion='entrenamiento'),
        test[['id_peer', 'especimen', 'falla', 'huella']].assign(particion='prueba')],
        ignore_index=True))

    X, y = train[cols], train.falla.to_numpy()
    n_pliegues = int(cfg['particion'].get('pliegues_cv', 5))
    folds = list(StratifiedKFold(n_splits=n_pliegues, shuffle=True,
                                 random_state=semilla).split(X, y))
    for k, (a, b) in enumerate(folds):
        if len(np.unique(y[a])) < 3 or len(np.unique(y[b])) < 3:
            raise ValueError(f'Pliegue {k}: clases incompletas en la CV estratificada.')

    scores, fold_rows, pred_rows, permutation_rows = [], [], [], []
    oof_cache, mejores_params = {}, {}

    for nombre in cfg['modelos']['comparar']:
        g = grilla(nombre)
        if g is not None:
            print(f'  · {nombre}: GridSearchCV, 50 configuraciones × {len(folds)} pliegues')
            search = GridSearchCV(
                estimator=construir_modelo(nombre, cfg, semilla, con_smote=True),
                param_grid=g, scoring='f1_macro', cv=folds, n_jobs=-1,
                refit=True, return_train_score=False, error_score='raise')
            search.fit(X, y)
            mejores_params[nombre] = search.best_params_
        else:
            print(f'  · {nombre}: ajuste fijo en {len(folds)} pliegues')
        params = _sin_prefijo(mejores_params.get(nombre, {}))

        oof = np.full(len(train), -1, dtype=int)
        prob = np.full((len(train), 3), np.nan)
        fold_f1 = []
        for k, (a, b) in enumerate(folds):
            modelo = construir_modelo(nombre, cfg, semilla + k, params=params,
                                      con_smote=g is not None)
            modelo.fit(X.iloc[a], y[a])
            oof[b] = modelo.predict(X.iloc[b]).astype(int)
            prob[b] = modelo.predict_proba(X.iloc[b])
            ev = metrica(y[b], oof[b], prob[b])
            fold_rows.append({'modelo': nombre, 'fold': k,
                              'n_train': len(a), 'n_val': len(b), **ev})
            fold_f1.append(ev['f1_macro'])
            if g is not None:
                imp = permutation_importance(
                    modelo, X.iloc[b], y[b], scoring='f1_macro', n_repeats=3,
                    random_state=semilla + 1000 + 31 * k, n_jobs=1)
                for j, var in enumerate(cols):
                    for rep, delta in enumerate(imp.importances[j]):
                        permutation_rows.append(dict(modelo=nombre, fold=k, variable=var,
                                                     repeticion=rep, caida_f1_macro=float(delta)))
        assert (oof >= 0).all() and np.isfinite(prob).all()
        eva = metrica(y, oof, prob)
        scores.append({'modelo': nombre,
                       'f1_cv_media': float(np.mean(fold_f1)),
                       'f1_cv_desv': float(np.std(fold_f1, ddof=1)),
                       'f1_oof': eva['f1_macro'],
                       'n_configuraciones': 50 if g is not None else 1,
                       **eva})
        oof_cache[nombre] = (oof, prob)
        for i, row in train.iterrows():
            pred_rows.append(dict(id_peer=int(row.id_peer), modelo=nombre,
                                  real=int(y[i]), predicho=int(oof[i]),
                                  prob_flexion=float(prob[i, 0]),
                                  prob_flexion_cortante=float(prob[i, 1]),
                                  prob_cortante=float(prob[i, 2])))

    lb = pd.DataFrame(scores).sort_values(['f1_cv_media', 'mcc'], ascending=False).reset_index(drop=True)
    winner = lb.iloc[0].modelo
    lb['ganador_por_cv'] = lb.modelo.eq(winner)
    _csv(out / 'metricas' / 'comparacion_modelos.csv', lb)
    _csv(out / 'metricas' / 'validacion_pliegues.csv', pd.DataFrame(fold_rows))
    _csv(out / 'metricas' / 'permutacion_validacion.csv', pd.DataFrame(permutation_rows))
    _csv(out / 'metricas' / 'predicciones_validacion.csv', pd.DataFrame(pred_rows))
    (out / 'metricas' / 'mejores_hiperparametros.json').write_text(
        json.dumps(mejores_params, ensure_ascii=False, indent=2), encoding='utf-8')

    study_rows = []
    n_study = min(4, int(train.estudio.nunique()))
    study_folds = list(StratifiedGroupKFold(n_splits=n_study, shuffle=True,
                       random_state=48).split(X, y, train['estudio']))
    for k, (a, b) in enumerate(study_folds):
        if len(np.unique(y[a])) < 3 or len(np.unique(y[b])) < 3:
            continue
        for nombre in ('decision_tree', 'random_forest', 'xgboost'):
            params = _sin_prefijo(mejores_params.get(nombre, {}))
            proxy = construir_modelo(nombre, cfg, semilla + k, params=params, con_smote=True)
            proxy.fit(X.iloc[a], y[a])
            pred = proxy.predict(X.iloc[b]).astype(int)
            prob = proxy.predict_proba(X.iloc[b])
            study_rows.append(dict(modelo=nombre, fold=k, n_ajuste=len(a), n_validacion=len(b),
                                   n_estudios_validacion=train.iloc[b].estudio.nunique(),
                                   **metrica(y[b], pred, prob)))
    study_all = pd.DataFrame(study_rows)
    study_df = study_all.loc[study_all.modelo.eq('xgboost')].copy()
    _csv(out / 'metricas' / 'sensibilidad_xgboost_por_estudio.csv', study_df)
    _csv(out / 'metricas' / 'comparacion_por_estudio.csv', study_all)
    study_summary = {
        'f1_study_mean': float(study_df.f1_macro.mean()),
        'f1_study_std': float(study_df.f1_macro.std(ddof=1)),
        'f1_huella_mean': float(lb.loc[lb.modelo.eq('xgboost'), 'f1_cv_media'].iloc[0]),
        'f1_huella_std': float(lb.loc[lb.modelo.eq('xgboost'), 'f1_cv_desv'].iloc[0])}
    (out / 'metricas' / 'sensibilidad_estudios_resumen.json').write_text(
        json.dumps(study_summary, ensure_ascii=False, indent=2), encoding='utf-8')

    modelos_principales = {}
    for nombre in ('decision_tree', 'random_forest', 'xgboost'):
        est = construir_modelo(nombre, cfg, semilla,
                               params=_sin_prefijo(mejores_params.get(nombre, {})))
        est.fit(X, y)
        modelos_principales[nombre] = est
        dump(est, out / 'modelos' / f'{nombre}_entrenamiento.joblib')
    final = modelos_principales[winner] if winner in modelos_principales else \
        construir_modelo(winner, cfg, semilla)
    if winner not in modelos_principales:
        final.fit(X, y)
    dump(final, out / 'modelos' / 'modelo_seleccionado.joblib')
    xgb = modelos_principales['xgboost']
    dump(xgb, out / 'modelos' / 'xgboost_para_figuras.joblib')

    testpred = final.predict(test[cols]).astype(int)
    testprob = final.predict_proba(test[cols])
    eva = metrica(test.falla.to_numpy(), testpred, testprob)
    _csv(out / 'metricas' / 'prueba_modelo_seleccionado.csv',
         pd.DataFrame([dict(modelo=winner, **eva)]))
    pred_test = test[['id_peer', 'especimen', 'falla']].rename(columns={'falla': 'real'}).copy()
    pred_test['predicho'] = testpred
    for i, n in enumerate(['prob_flexion', 'prob_flexion_cortante', 'prob_cortante']):
        pred_test[n] = testprob[:, i]
    _csv(out / 'metricas' / 'predicciones_prueba.csv', pred_test)
    _csv(out / 'metricas' / 'matriz_confusion_prueba.csv',
         pd.DataFrame(confusion_matrix(test.falla, testpred, labels=[0, 1, 2]),
                      index=CLASES, columns=CLASES))

    meta = {
        'n_original': 253, 'n_elegible': len(df),
        'n_train': len(train), 'n_test': len(test),
        'clases_entrenamiento': {CLASES[i]: int((y == i).sum()) for i in range(3)},
        'clases_prueba': {CLASES[i]: int((test.falla == i).sum()) for i in range(3)},
        'division': 'estratificada 80/20', 'semilla': semilla,
        'fold_prueba': test_fold,
        'pliegues_cv': n_pliegues,
        'smote': cfg.get('particion', {}).get('smote', {}),
        'configuraciones_por_modelo': 50,
        'modelo_seleccionado': winner,
        'regla': 'F1 macro promedio CV; desempate MCC OOF',
        'test_empleado_en_seleccion': False, 'test_es_validacion_externa': False,
        'variables': cols, 'python': platform.python_version()}
    (out / 'metricas' / 'manifiesto.json').write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')

    return dict(train=train, test=test, lb=lb, winner=winner, model=final,
                xgboost=xgb, study_df=study_df, study_all=study_all,
                study_summary=study_summary, modelos_principales=modelos_principales,
                oof_cache=oof_cache, fold_rows=pd.DataFrame(fold_rows),
                pred_test=pred_test, meta=meta, mejores_params=mejores_params)
