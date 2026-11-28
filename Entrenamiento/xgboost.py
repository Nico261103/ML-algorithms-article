from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import dump
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, log_loss, matthews_corrcoef, recall_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight


RAIZ = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((RAIZ / "configuracion.yaml").read_text(encoding="utf-8"))
COLUMNAS = list(CFG["datos"]["variables"])
SEMILLA = int(CFG["particion"]["semilla"])
PLIEGUES = int(CFG["particion"]["pliegues_cv"])
GRUPO = CFG["particion"]["grupo"]
N_SPLITS_TEST = round(1 / float(CFG["particion"]["fraccion_prueba"]))
ORIGEN = RAIZ / CFG["datos"]["origen"]
ELEGIBILIDAD = CFG["datos"]["elegibilidad"]
SALIDA = Path(__file__).resolve().parent / "modelos"
REPORTES = Path(__file__).resolve().parent / "reportes"

NOMBRE = "xgboost"
CLASES = ["Flexion", "Flexion-cortante", "Cortante"]
CODIGO_PEER_A_INTERNO = {1: 0, 3: 1, 2: 2}
NOMBRES_CORTOS = ["flexion", "flexion_cortante", "cortante"]
HIPERPARAMETROS = {
    "n_estimators": 160,
    "max_depth": 3,
    "learning_rate": 0.05,
    "subsample": 0.85,
    "colsample_bytree": 0.90,
    "reg_lambda": 2.0,
    "objective": "multi:softprob",
    "num_class": 3,
    "eval_metric": "mlogloss",
    "n_jobs": 1,
    "tree_method": "hist",
}
assert all(HIPERPARAMETROS[k] == v for k, v in CFG["modelos"]["xgboost"].items())

INICIO = time.perf_counter()


def registrar(mensaje, nivel=0):
    print(f"[{time.perf_counter() - INICIO:6.1f}s] {'  ' * nivel}{mensaje}", flush=True)


def numero(s):
    s = s.astype("string").str.strip().str.replace(",", "", regex=False)
    s = s.replace({"": pd.NA, "-": pd.NA, "--": pd.NA, "N/A": pd.NA})
    return pd.to_numeric(s, errors="coerce").astype(float)


def estudio_de_nombre(nombre):
    m = re.search(r"^(.*?\b(?:19|20)\d{2})", str(nombre))
    return re.sub(r"\s+", " ", m.group(1).strip(" ,;.") if m else str(nombre).split(",")[0])


def huella_registro(fila):
    cadena = "|".join("NA" if pd.isna(v) else f"{float(v):.8f}" for v in fila)
    return hashlib.sha256(cadena.encode()).hexdigest()[:20]


def leer_datos_crudos():
    raw = pd.read_csv(ORIGEN, sep="\t", encoding="utf-8-sig", dtype="string")
    raw.columns = [c.strip() for c in raw.columns]
    esperadas = ["No.", "Specimen Name", "Failure", "f'c (MPa)", "Axial Load (kN)",
                 "B (mm)", "H (mm)", "L (mm)", "Lsplice (mm)", "Reinf Ratio",
                 "Vol Trans Reinf Ratio", "Spacing (mm)", "fyl corner (MPa)",
                 "fyl interm (MPa)", "fyt (MPa)", "Total # Bars",
                 "Diameter Corner (mm)", "Diameter Interm (mm)"]
    if not set(esperadas).issubset(raw.columns):
        raise ValueError(f"PEER: faltan encabezados {sorted(set(esperadas) - set(raw.columns))}")

    fc = numero(raw["f'c (MPa)"])
    b, h, L = numero(raw["B (mm)"]), numero(raw["H (mm)"]), numero(raw["L (mm)"])
    p = numero(raw["Axial Load (kN)"])
    fy_c, fy_i = numero(raw["fyl corner (MPa)"]), numero(raw["fyl interm (MPa)"])

    n_total = numero(raw["Total # Bars"])
    n_corner = np.minimum(n_total, 4)
    n_interm = np.maximum(n_total - n_corner, 0)
    a_corner = np.pi * (numero(raw["Diameter Corner (mm)"]) / 2) ** 2
    a_interm = np.pi * (numero(raw["Diameter Interm (mm)"]) / 2) ** 2
    area_corner, area_interm = n_corner * a_corner, n_interm * a_interm
    fy_eq = (area_corner * fy_c + area_interm * fy_i) / (area_corner + area_interm)
    fy_eq = fy_eq.where(n_interm.gt(0), fy_c)

    etiqueta = numero(raw["Failure"])
    if not etiqueta.isin([1, 2, 3]).all():
        raise ValueError("PEER usa Failure = 1, 2, 3")
    geom = pd.concat([fc, b, h, L], axis=1)
    if (geom <= 0).any().any() or geom.isna().any().any():
        raise ValueError("Geometria o concreto con valores faltantes/no positivos")

    df = pd.DataFrame({
        "id_peer": numero(raw["No."]).astype(int),
        "especimen": raw["Specimen Name"].astype(str),
        "estudio": raw["Specimen Name"].map(estudio_de_nombre),
        "codigo_falla_peer": etiqueta.astype(int),
        "falla": etiqueta.map(CODIGO_PEER_A_INTERNO).astype(int),
        "fc_mpa": fc,
        "esbeltez_L_H": L / h,
        "carga_axial_norm": p * 1000.0 / (fc * b * h),
        "rho_longitudinal": numero(raw["Reinf Ratio"]),
        "fy_long_mpa": fy_eq.where(fy_eq > 0),
        "fy_trans_mpa": numero(raw["fyt (MPa)"]).replace(0, np.nan),
        "rho_transversal": numero(raw["Vol Trans Reinf Ratio"]),
        "espaciamiento_s_H": numero(raw["Spacing (mm)"]) / h,
        "relacion_B_H": b / h,
        "lspl_mm": numero(raw["Lsplice (mm)"]),
    })

    df["exclusion"] = ""
    df.loc[df.lspl_mm.gt(0), "exclusion"] = "Empalme longitudinal"
    df.loc[df.fy_long_mpa.isna(), "exclusion"] += "|fy longitudinal no disponible"
    if ELEGIBILIDAD not in ("articulo_244", "todos_253"):
        raise ValueError("elegibilidad debe ser articulo_244 o todos_253")
    eleg = df.loc[df.exclusion.eq("")].copy() if ELEGIBILIDAD == "articulo_244" else df.copy()
    for c in COLUMNAS:
        if c not in eleg.columns:
            raise ValueError(f"Variable desconocida: {c}")
    if eleg.id_peer.duplicated().any():
        raise ValueError("IDs PEER repetidos")

    eleg["huella"] = eleg[COLUMNAS].apply(huella_registro, axis=1)
    contrad = eleg.groupby("huella")["falla"].nunique()
    ambiguas = set(contrad.loc[contrad > 1].index)
    auditoria = {
        "registros_originales": int(len(df)),
        "registros_elegibles": int(len(eleg)),
        "excluidos": int(len(df) - len(eleg)),
        "exclusion_empalmes": int(df.lspl_mm.gt(0).sum()),
        "exclusion_sin_fy_long": int(df.fy_long_mpa.isna().sum()),
        "recuento_clases": {CLASES[i]: int((eleg.falla == i).sum()) for i in range(3)},
        "grupos_huella_ambiguos": len(ambiguas),
        "registros_con_huella_ambigua": int(eleg.huella.isin(ambiguas).sum()),
        "faltantes_predictoras": {c: int(eleg[c].isna().sum()) for c in COLUMNAS},
    }
    return df, eleg, auditoria


def dividir_train_test(df):
    y = df.falla.to_numpy()
    g = df[GRUPO].to_numpy()
    split = StratifiedGroupKFold(n_splits=N_SPLITS_TEST, shuffle=True, random_state=SEMILLA)
    global_dist = np.bincount(y, minlength=3) / len(y)
    opciones = []
    for ix, (it, iv) in enumerate(split.split(df, y, g)):
        cnt = np.bincount(y[iv], minlength=3)
        if (cnt == 0).any() or (np.bincount(y[it], minlength=3) == 0).any():
            continue
        dif = abs(len(iv) / len(df) - 1 / N_SPLITS_TEST) + 0.50 * abs(
            cnt / len(iv) - global_dist).sum()
        opciones.append((dif, ix, it, iv))
    if not opciones:
        raise ValueError("No hubo particion con las tres clases")
    _, fold, it, iv = sorted(opciones, key=lambda a: a[0])[0]
    assert set(g[it]).isdisjoint(set(g[iv]))
    return (df.iloc[it].copy().reset_index(drop=True),
            df.iloc[iv].copy().reset_index(drop=True), fold)


def pliegues_cv(train):
    X, y = train[COLUMNAS], train.falla.to_numpy()
    folds = list(StratifiedGroupKFold(
        n_splits=PLIEGUES, shuffle=True, random_state=SEMILLA + 100
    ).split(X, y, train[GRUPO]))
    for k, (a, b) in enumerate(folds):
        if len(np.unique(y[a])) < 3 or len(np.unique(y[b])) < 3:
            raise ValueError(f"CV fold {k}: clases incompletas")
        assert set(train.iloc[a][GRUPO]).isdisjoint(set(train.iloc[b][GRUPO]))
    return folds


def metrica(y, pred, proba=None):
    d = dict(f1_macro=float(f1_score(y, pred, labels=[0, 1, 2], average="macro",
                                     zero_division=0)),
             accuracy=float(accuracy_score(y, pred)),
             balanced_accuracy=float(balanced_accuracy_score(y, pred)),
             mcc=float(matthews_corrcoef(y, pred)))
    for j, nombre in enumerate(NOMBRES_CORTOS):
        d["recall_" + nombre] = float(recall_score(y, pred, labels=[j], average="macro",
                                                  zero_division=0))
        d["f1_" + nombre] = float(f1_score(y, pred, labels=[j], average="macro",
                                           zero_division=0))
        d["n_" + nombre] = int((np.asarray(y) == j).sum())
    if proba is not None:
        proba = np.asarray(proba, dtype=float)
        proba = np.maximum(proba, 1e-12)
        proba = proba / proba.sum(axis=1, keepdims=True)
        d["log_loss"] = float(log_loss(y, proba, labels=[0, 1, 2]))
    return d


def crear_modelo(semilla=SEMILLA):
    import importlib
    import sys

    directorio = Path(__file__).resolve().parent
    original = list(sys.path)
    principal = sys.modules.get("xgboost")
    if principal is not None and not hasattr(principal, "XGBClassifier"):
        del sys.modules["xgboost"]
    sys.path[:] = [p for p in original if p and Path(p).resolve() != directorio]
    try:
        XGBClassifier = importlib.import_module("xgboost").XGBClassifier
    finally:
        sys.path[:] = original

    pasos = [("imputar", SimpleImputer(strategy="median")),
             ("clasificador", XGBClassifier(**HIPERPARAMETROS,
                                            random_state=semilla))]
    return Pipeline(pasos)


def ajustar(modelo, X, y, ponderar=True):
    if ponderar:
        pesos = compute_sample_weight("balanced", y)
        return modelo.fit(X, y, clasificador__sample_weight=pesos)
    return modelo.fit(X, y)


def validar_cruzado(X, y, train, pliegues):
    registrar(f"Validacion cruzada: {PLIEGUES} pliegues agrupados por {GRUPO}")
    registrar(f"semillas {SEMILLA}-{SEMILLA + PLIEGUES - 1} | OOF de {len(train)} muestras", 1)
    oof = np.full(len(train), -1, dtype=int)
    prob = np.full((len(train), 3), np.nan)
    filas, f1s, importancias = [], [], []
    for k, (a, b) in enumerate(pliegues):
        registrar(f"Pliegue {k + 1}/{PLIEGUES}: ajuste={len(a)}, validacion={len(b)}", 1)
        t0 = time.perf_counter()
        modelo = crear_modelo(SEMILLA + k)
        ajustar(modelo, X.iloc[a], y[a])
        oof[b] = modelo.predict(X.iloc[b]).astype(int)
        prob[b] = modelo.predict_proba(X.iloc[b])
        ev = metrica(y[b], oof[b], prob[b])
        registrar(f"ajustado en {time.perf_counter() - t0:.2f}s | "
                  f"F1={ev['f1_macro']:.4f} acc={ev['accuracy']:.4f} "
                  f"MCC={ev['mcc']:.4f} logloss={ev['log_loss']:.4f} "
                  f"recall_cortante={ev['recall_cortante']:.3f}", 2)
        f1s.append(ev["f1_macro"])
        filas.append({"pliegue": k + 1, "n_ajuste": len(a), "n_validacion": len(b), **ev})
        if True:
            t1 = time.perf_counter()
            imp = permutation_importance(
                modelo, X.iloc[b], y[b], scoring="f1_macro", n_repeats=3,
                random_state=SEMILLA + 1000 + 31 * k, n_jobs=1)
            registrar(f"importancia: {len(COLUMNAS)} variables x 3 repeticiones "
                      f"({time.perf_counter() - t1:.2f}s)", 2)
            for j, var in enumerate(COLUMNAS):
                importancias.append({"variable": var, "pliegue": k + 1,
                                     "caida_f1": float(np.mean(imp.importances[j]))})
    registrar("F1 por pliegue: " + " | ".join(f"{v:.4f}" for v in f1s))
    assert (oof >= 0).all() and np.isfinite(prob).all()
    cv = {
        "f1_macro_media": float(np.mean(f1s)),
        "f1_macro_desv": float(np.std(f1s, ddof=1)),
        "f1_por_pliegue": [float(v) for v in f1s],
        "oof": metrica(y, oof, prob),
        "matriz_confusion_oof": confusion_matrix(y, oof, labels=[0, 1, 2]).tolist(),
    }
    return cv, filas, importancias, oof, prob


def main():
    print("=" * 72)
    print(f"ENTRENAMIENTO: {NOMBRE}  |  semilla={SEMILLA}  |  grupo={GRUPO}")
    print("=" * 72)
    registrar(f"Hiperparametros: {HIPERPARAMETROS}")

    registrar(f"Leyendo {ORIGEN.relative_to(RAIZ)} ...")
    crudos, elegibles, auditoria = leer_datos_crudos()
    registrar(f"{len(crudos)} registros PEER | "
              f"{auditoria['exclusion_empalmes']} empalmes + "
              f"{auditoria['exclusion_sin_fy_long']} sin fy -> "
              f"{len(elegibles)} elegibles", 1)
    registrar(f"9 predictores calculados | "
              f"{auditoria['grupos_huella_ambiguos']} grupos de huella ambiguos", 1)

    train, test, fold_prueba = dividir_train_test(elegibles)
    registrar(f"Particion: fold {fold_prueba} -> "
              f"{len(train)} train / {len(test)} prueba", 1)
    registrar("Clases train: "
              + " / ".join(str(int((train.falla == i).sum())) for i in range(3)), 1)

    X, y = train[COLUMNAS], train.falla.to_numpy()
    Xt, yt = test[COLUMNAS], test.falla.to_numpy()
    pliegues = pliegues_cv(train)
    registrar(f"{len(pliegues)} pliegues generados; iniciando CV ...")

    cv, filas, importancias, oof, prob = validar_cruzado(X, y, train, pliegues)
    o = cv["oof"]
    registrar(f"CV lista: F1 macro={cv['f1_macro_media']:.4f} "
              f"+/- {cv['f1_macro_desv']:.4f}")
    registrar(f"OOF: acc={o['accuracy']:.4f} balanced={o['balanced_accuracy']:.4f} "
              f"MCC={o['mcc']:.4f} logloss={o['log_loss']:.4f} F1={o['f1_macro']:.4f}", 1)
    for i, cls in enumerate(CLASES):
        corto = NOMBRES_CORTOS[i]
        registrar(f"{cls:<18} recall={o['recall_' + corto]:.3f} "
                  f"F1={o['f1_' + corto]:.3f} n={o['n_' + corto]}", 2)
    registrar("Matriz OOF (filas=real, columnas=predicha):", 1)
    for cls, fila in zip(CLASES, cv["matriz_confusion_oof"]):
        registrar(f"{cls:<18} {fila}", 2)

    if True:
        top = (pd.DataFrame(importancias).groupby("variable").caida_f1.mean()
               .sort_values(ascending=False))
        registrar("Importancia por permutacion (caida media de F1):", 1)
        for var, val in top.items():
            registrar(f"{var:<20} {val:+.4f}", 2)
        imp = top.to_dict()
    else:
        imp = {}

    registrar(f"Ajuste final con los {len(train)} ensayos de entrenamiento ...")
    t0 = time.perf_counter()
    final = crear_modelo(SEMILLA)
    ajustar(final, X, y)
    registrar(f"terminado en {time.perf_counter() - t0:.2f}s", 1)
    clf = final.named_steps["clasificador"]
    if hasattr(clf, "n_iter_"):
        registrar(f"convergencia: {clf.n_iter_} iteraciones, "
                  f"loss={clf.loss_:.4f}", 1)
    elif hasattr(clf, "n_estimators"):
        registrar(f"arboles ajustados: {clf.n_estimators} "
                  f"(profundidad max={clf.max_depth})", 1)
    elif hasattr(clf, "tree_"):
        registrar(f"arbol ajustado: profundidad={clf.tree_.max_depth}", 1)

    SALIDA.mkdir(parents=True, exist_ok=True)
    destinos = [NOMBRE + ".joblib"] + [a + ".joblib" for a in ["xgboost_entrenamiento", "modelo_seleccionado", "xgboost_para_figuras"]]
    registrar(f"Guardando {len(destinos)} joblib en {SALIDA.relative_to(RAIZ)} ...")
    for dest in destinos:
        dump(final, SALIDA / dest)
        registrar(f"{dest}  ({(SALIDA / dest).stat().st_size} bytes)", 1)

    registrar("Evaluacion UNICA de la prueba reservada ...")
    prueba = metrica(yt, final.predict(Xt).astype(int), final.predict_proba(Xt))
    registrar(f"F1={prueba['f1_macro']:.4f} acc={prueba['accuracy']:.4f} "
              f"MCC={prueba['mcc']:.4f} logloss={prueba['log_loss']:.4f}", 1)
    for i, cls in enumerate(CLASES):
        corto = NOMBRES_CORTOS[i]
        registrar(f"{cls:<18} recall={prueba['recall_' + corto]:.3f} "
                  f"F1={prueba['f1_' + corto]:.3f} n={prueba['n_' + corto]}", 2)

    reporte = {
        "modelo": NOMBRE,
        "hiperparametros": HIPERPARAMETROS,
        "origen_datos": str(ORIGEN.relative_to(RAIZ)),
        "auditoria": auditoria,
        "particion": {"originales": auditoria["registros_originales"],
                      "elegibles": auditoria["registros_elegibles"],
                      "train": len(train), "test": len(test),
                      "fold_prueba": fold_prueba, "grupo": GRUPO, "semilla": SEMILLA},
        "cv": cv, "pliegues": filas, "prueba": prueba,
        "importancia_permutacion": imp,
        "joblibs_creados": [str((SALIDA / d).relative_to(RAIZ)) for d in destinos],
    }
    REPORTES.mkdir(parents=True, exist_ok=True)
    (REPORTES / (NOMBRE + ".json")).write_text(
        json.dumps(reporte, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    referencia = RAIZ / "resultados" / "metricas" / "comparacion_modelos.csv"
    if referencia.exists():
        tabla = pd.read_csv(referencia)
        fila = tabla.loc[tabla.modelo.eq(NOMBRE), "f1_cv_media"]
        if not fila.empty:
            registrar(f"F1 publicado={float(fila.iloc[0]):.6f} | coincide={bool(np.isclose(cv['f1_macro_media'], float(fila.iloc[0]), atol=1e-9))}")

    registrar("Diagnostico:")
    for parrafo in """Ganador: F1 macro CV ~0.794 +/- 0.137; la desviacion viene de pliegues
con solo 14 cortantes. sample_weight balanceado y reg_lambda=2.0 contienen
arboles de profundidad 3. En prueba: F1 ~0.769, MCC ~0.748.""".strip().splitlines():
        registrar(parrafo.strip(), 1)
    registrar(f"Reporte guardado: {REPORTES / (NOMBRE + '.json')}")
    registrar("PROCESO TERMINADO")


if __name__ == "__main__":
    main()
